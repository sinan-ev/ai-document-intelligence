import json
import subprocess
import sys
from hashlib import sha256

import pytest

from app.core.exceptions import StorageError
from app.preprocessing.service import stage_manifest
from app.retrieval.checkpoint import read_checkpoint, write_checkpoint
from app.generation.workflow import retrieval_checkpointable


def test_checkpoint_reads_content_addressed_parts_under_a_long_path(tmp_path):
    parent = tmp_path / ("s" * 100)
    parent.mkdir()
    folder = parent / ("a" * 64)
    result = {"revision_id": "synthetic", "results": [{"evidence": [{"id": "record"}], "links": []}]}

    write_checkpoint(folder, "synthetic-key", result)

    assert read_checkpoint(folder, "synthetic-key", "synthetic") == result


def test_deduplicated_disk_parts_are_restartable_and_copies_are_independent(tmp_path):
    evidence = [{"id": "r1", "payload": {"value": "48"}}]
    entry = {"evidence": evidence, "links": [["a", "b"]]}
    result = {"revision_id": "r", "results": [entry, entry]}
    folder = tmp_path / "published"
    write_checkpoint(folder, "key", result)
    assert len(list(folder.glob("*/manifest.json"))) == 2
    code = "import json,sys; from pathlib import Path; from app.retrieval.checkpoint import read_checkpoint; print(json.dumps(read_checkpoint(Path(sys.argv[1]), 'key', 'r')))"
    assert json.loads(subprocess.check_output([sys.executable, "-c", code, str(folder)], timeout=30)) == result
    loaded = read_checkpoint(folder, "key", "r")
    loaded["results"][0]["evidence"][0]["payload"]["value"] = "49"
    assert loaded["results"][1]["evidence"][0]["payload"]["value"] == "48"
    assert read_checkpoint(folder, "key", "r") == result
    with pytest.raises(StorageError, match="identity mismatch"):
        read_checkpoint(folder, "key", "another-revision")
    part = next(folder.glob("*/manifest.json"))
    part.write_bytes(b"[]")
    (part.parent / "manifest.sha256").write_text(sha256(b"[]").hexdigest(), encoding="ascii")
    with pytest.raises(StorageError, match="part identity mismatch"):
        read_checkpoint(folder, "key", "r")


def test_retrieval_checkpoint_does_not_depend_on_optional_graph_availability():
    assert retrieval_checkpointable({"reranker_status": "complete", "results": [
        {"graph_status": "disabled"}, {"graph_status": "unavailable"}
    ]})
    assert not retrieval_checkpointable({"reranker_status": "failed", "results": []})


def test_exact_retrieval_preserves_numeric_hits_and_bounds_broad_text_hits(monkeypatch):
    from decimal import Decimal

    from sqlalchemy import Column, MetaData, Numeric, String, Table, Text, create_engine, insert
    from app.retrieval import service

    metadata = MetaData()
    records = Table("di_record", metadata, Column("revision_id", String), Column("id", String),
                    Column("numeric_value", Numeric), Column("raw_text", Text))
    engine = create_engine("sqlite://")
    metadata.create_all(engine)
    rows = [{"revision_id": "rev", "id": f"broad-{i}", "numeric_value": None,
             "raw_text": f"2024-25 schedule row {i}"} for i in range(48)]
    rows += [{"revision_id": "rev", "id": f"number-{i}", "numeric_value": Decimal("42"),
              "raw_text": f"exact amount record {i}"} for i in range(40)]
    rows.append({"revision_id": "rev", "id": "specific", "numeric_value": None,
                 "raw_text": "Net expenditure after tax, 2024-25"})
    with engine.begin() as db:
        db.execute(insert(records), rows)
    monkeypatch.setattr(service, "records", records)
    inputs = ((), ("2024-25", "net expenditure after tax"), (Decimal("42"),),
              ("2024-25", "net expenditure after tax"))
    statements = list(service.candidate_statement(0, "rev", inputs, None))
    assert len(statements) == 2
    with engine.connect() as db:
        hits = [db.execute(statement).all() for statement in statements]
    numeric = {row.id for row in hits[0]}
    text_ids = [row.id for row in hits[1]]
    assert len(numeric) == 40
    assert len(text_ids) == service.EXACT_LIMIT
    assert text_ids[0] == "specific"
    engine.dispose()


def test_serial_candidate_batches_preserve_rank_exact_hits_and_duplicate_tasks(monkeypatch):
    from contextlib import contextmanager
    from sqlalchemy import create_engine, literal, select
    from app.retrieval import service

    engine = create_engine("sqlite://")
    batches, settings = [], []

    class Connection:
        def __init__(self, connection):
            self.connection = connection

        def exec_driver_sql(self, statement):
            settings.append(statement)

        def execute(self, statement):
            assert statement.get_execution_options()["yield_per"] == 2
            rows = self.connection.execute(statement)
            batches.append(statement)
            return rows

    class Engine:
        @contextmanager
        def begin(self):
            with engine.begin() as connection:
                yield Connection(connection)

    def candidates(index, _revision, task, vector):
        for channel, priority, identifier in (
            (0, 1, f"{task}-later"), (0, 0, f"{task}-first"),
            (1, 0, f"{task}-vector"), (2, 0, f"{task}-numeric"),
            (2, 0, f"{task}-literal"), (2, 0, f"{task}-numeric"),
        ):
            yield select(literal(index).label("task"), literal(channel).label("channel"),
                         literal(identifier).label("id"), literal(priority).label("priority"))

    monkeypatch.setattr(service, "search_inputs", lambda task: task)
    monkeypatch.setattr(service, "candidate_statement", candidates)
    monkeypatch.setattr(service, "RETRIEVAL_FETCH_BATCH", 2)
    monkeypatch.setattr(service, "CANDIDATE_TASK_BATCH", 2)
    tasks = ["a", "b", "a", "c", "d", "e"]
    result = service.batch_candidates(Engine(), "revision", tasks, [None] * len(tasks))
    assert settings == ["SET LOCAL max_parallel_workers_per_gather = 0"]
    assert len(batches) == 3
    assert result == [([f"{task}-first", f"{task}-later"], [f"{task}-vector"],
                       {f"{task}-numeric", f"{task}-literal"}) for task in tasks]
    engine.dispose()


def test_read_evidence_streams_both_complete_populations(monkeypatch):
    from contextlib import nullcontext
    from app.retrieval import service

    data = [{"id": f"r{i}", "payload": {"value": i}} for i in range(12)]
    edges = [(f"r{i}", f"r{i+1}", "supported_by", f"r{i+1}") for i in range(11)]
    populations = iter([data, edges])

    class Rows:
        def __init__(self, rows):
            self.rows = rows

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def mappings(self):
            return iter(self.rows)

        def __iter__(self):
            return iter(self.rows)

    class Connection:
        def execute(self, statement):
            assert statement.get_execution_options()["yield_per"] == 3
            return Rows(next(populations))

    monkeypatch.setattr(service, "retrieval_read", lambda _: nullcontext(Connection()))
    monkeypatch.setattr(service, "RETRIEVAL_FETCH_BATCH", 3)
    assert service.read_evidence(None, "revision") == ({row["id"]: row for row in data}, edges)


def test_retrieval_keeps_related_sibling_values_without_global_financial_context():
    from types import SimpleNamespace

    from app.retrieval.service import retrieve_task

    def row(identifier, kind, text=""):
        return {"id": identifier, "kind": kind, "page": 1, "raw_text": text, "numeric_value": None,
                "payload": {"id": identifier, "kind": kind, "text": text, "attributes": {},
                            "links": {}, "bbox": [10, 10, 20, 20]}}

    evidence = {key: row(key, kind, text) for key, kind, text in [
        ("chunk", "chunk", "Target statement"), ("fact", "reported_fact", "42"),
        ("label", "unit", "Target metric"), ("sibling", "reported_fact", "41"),
        ("other-fact", "reported_fact", "999"), ("other-raw", "raw_reading", "999"),
    ]}
    edges = [("chunk", "fact", "owns_text_fragment", "fact"),
             ("fact", "label", "row_headers", "fact"),
             ("sibling", "label", "row_headers", "sibling"),
             ("other-fact", "other-label", "row_headers", "other-fact")]
    prepared = ((["chunk"], [], set()), ([], ["chunk"], {"chunk"}, None), None)
    result = retrieve_task(None, None, "r", SimpleNamespace(source_ids=[]), None,
                           use_graph=False, snapshot=(evidence, edges), prepared=prepared)
    selected = {item["id"] for item in result["evidence"]}
    assert {"chunk", "fact", "label", "sibling"} <= selected
    assert not {"other-fact", "other-raw"} & selected


def test_legacy_checkpoint_parts_still_verify(tmp_path):
    folder = tmp_path / "legacy"
    part = folder / "0-evidence-0"
    part.mkdir(parents=True)
    data = b'[{"id":"legacy"}]'
    stage_manifest(part, data)
    stage_manifest(folder, json.dumps({"format": 2, "key": "key", "result": {"revision_id": "r", "results": [
        {"evidence": [sha256(data).hexdigest()], "links": []},
    ]}}).encode())
    assert read_checkpoint(folder, "key", "r")["results"] == [{"evidence": [{"id": "legacy"}], "links": []}]

def test_union_graph_read_preserves_task_local_parity_and_fallback(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from app.retrieval import service

    def row(key, kind):
        return {"id": key, "kind": kind, "payload": {}, "numeric_value": None}

    evidence = {key: row(key, kind) for key, kind in
                [("a", "chunk"), ("b", "chunk"), ("a-source", "reported_fact"), ("b-source", "reported_fact")]}
    a_edge = ("a", "a-source", "supported_by", "a-source")
    b_edge = ("b", "b-source", "supported_by", "b-source")
    edges = [a_edge, b_edge]
    tasks = [SimpleNamespace(source_ids=[]), SimpleNamespace(source_ids=[])]
    candidates = [(["a"], [], {"a-source"}), (["b"], [], {"b-source"})]
    monkeypatch.setattr(service, "batch_candidates", lambda *_: candidates)
    db = SimpleNamespace(scalar=lambda *_: True)
    engine = SimpleNamespace(connect=lambda: nullcontext(db))
    calls = []

    def graph(_settings, revision, seeds):
        calls.append((revision, seeds))
        return {a_edge, b_edge, ("a", "ghost", "supported_by", "ghost")} if revision == "r1" else set(edges)

    monkeypatch.setattr(service, "graph_edges", graph)

    def retrieve(revision):
        prepared = service.request_candidates(engine, None, revision, tasks, [None, None], (evidence, edges), True)
        return [service.retrieve_task(engine, None, revision, task, None, snapshot=(evidence, edges), prepared=item)
                for task, item in zip(tasks, prepared, strict=True)]

    first, second = retrieve("r1")
    assert (first["graph_status"], second["graph_status"]) == ("projection_mismatch", "complete")
    assert first["exact_record_ids"] == ["a-source"]
    assert "ghost" not in first["graph_context_ids"]
    assert [row["graph_status"] for row in retrieve("r2")] == ["complete", "complete"]
    assert calls == [("r1", {"a", "b"}), ("r2", {"a", "b"})]

def test_explicit_summary_locator_is_grounded_and_preserves_tail_candidates():
    from types import SimpleNamespace
    from app.retrieval.service import summary_locator, promote_locator

    task = SimpleNamespace(kind="calculate", objective="Calculate change", scope="all teams",
                           evidence_requirements=[], source_ids=["request"])
    def text(value, page):
        return {"kind": "unit", "raw_text": value, "page": page, "payload": {"kind": "text", "bbox": [20, 40, 200, 60]}}

    evidence = {"request": {"kind": "unit", "raw_text": "Use the summary exhibit.", "page": None},
                "main": text("Service report | Exhibit 001", 1),
                "other": text("Service report | Exhibit 002", 2),
                "operands": text("42 visits", 1)}
    edges = [("cover", "main", "owns_text_fragment", "main"),
             ("measure", "operands", "owns_text_fragment", "operands")]
    locator = summary_locator(task, evidence, edges, {"cover", "measure", "tail"}, {"operands"})
    assert locator == {"heading_id": "main", "page": 1, "chunk_ids": ["cover", "measure"]}
    assert promote_locator(["tail", "measure", "cover"], locator) == ["measure", "cover", "tail"]
    task.kind = "verify_decision"
    assert summary_locator(task, evidence, edges, {"cover"}, set()) is None
    task.kind = "calculate"
    evidence["other"] = text("Unrelated unrelated | Exhibit 002", 2)
    assert summary_locator(task, evidence, edges, {"cover"}, set()) is None
