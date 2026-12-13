import json
import subprocess
import sys
from hashlib import sha256

import pytest

from app.core.exceptions import StorageError
from app.preprocessing.service import stage_manifest
from app.retrieval.checkpoint import read_checkpoint, write_checkpoint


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
