"""Synthetic storage, indexing, and graph checks. Each live service is opt-in."""

import asyncio
import os
from dataclasses import replace
from decimal import Decimal
from time import perf_counter
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import delete, event, select
from sqlalchemy.exc import IntegrityError

from app.core.config import load_settings
from app.core.exceptions import IndexingError, SecurityError, StorageError
from app.indexing.graph import compare_evidence_neighbors, graph_snapshot, sync_graph
from app.indexing.vector_index import index_census, index_probe, index_revision
from app.storage.document import Finding, admit_snapshot, digest, put_snapshot, readback
from app.storage.postgres import migrate, open_engine
from app.storage.schema_v1 import embeddings, jobs, records, revisions
from tests.integration.test_pdf_extraction import pre_scanned


@pytest.fixture(scope="module")
def database(pre_scanned):
    if "STEP07_TEST_PORT" not in os.environ:
        pytest.skip("requires the project PostgreSQL service")
    fixtures, identities = pre_scanned
    settings = load_settings().model_copy(update={
        name: getattr(fixtures, name) for name in (
            "data_dir", "originals_dir", "quarantine_dir", "processed_dir",
            "manifests_dir", "evidence_dir", "intake_api_key",
        )
    } | {"postgres_port": int(os.environ["STEP07_TEST_PORT"])})
    engine = open_engine(settings)
    migrate(engine)
    yield engine, settings, identities
    engine.dispose()


@pytest.fixture(scope="module")
def business(database):
    engine, settings, identities = database
    base = admit_snapshot(settings, *identities["business"], budget=64)
    amount = next(row for row in base.records if row["kind"] == "unit" and row["raw_text"] == "1,000")
    evidence = amount["payload"]["id"]
    fixture = Finding(text="The synthetic table reports 1,000.", status="reported", evidence=[evidence])
    selected = admit_snapshot(settings, *identities["business"], budget=64, findings=[fixture])
    return selected


def test_committed_provenance_idempotent_readback(database, business):
    engine, settings, identities = database
    started = perf_counter()
    result = put_snapshot(engine, business)
    elapsed = perf_counter()-started
    repeated = put_snapshot(engine, business)
    assert not repeated["created"]
    new_engine = open_engine(settings)
    try:
        reread = readback(new_engine, business)
    finally:
        new_engine.dispose()
    assert result["revision_id"] == repeated["revision_id"] == reread["revision_id"]
    assert result["chunks"] == len(business.chunks) > 0
    with engine.connect() as db:
        facts = dict(db.execute(select(records.c.raw_text, records.c.numeric_value).where(
            records.c.revision_id == result["revision_id"], records.c.kind == "reported_fact")).all())
        assert facts["1,000"] == Decimal("1000") and facts["15%"] == Decimal("15")
        assert db.execute(select(records.c.raw_text).where(records.c.revision_id == result["revision_id"],
                                                          records.c.kind == "finding")).scalar_one() == (
            "The synthetic table reports 1,000."
        )
    with pytest.raises(SecurityError):
        admit_snapshot(settings, *identities["encrypted"], budget=64)
    print("STEP07 committed", result, "seconds", round(elapsed, 3))


def test_existing_revision_uses_bounded_readback_and_rejects_changed_rows(database, business, monkeypatch):
    engine, _, _ = database
    put_snapshot(engine, business)
    monkeypatch.setattr("app.storage.document.READBACK_BATCH", 2)
    writes = []
    streamed = set()

    def inspect_statement(_conn, _cursor, statement, _parameters, context, _executemany):
        if statement.lstrip().split(maxsplit=1)[0].upper() in {"INSERT", "UPDATE", "DELETE"}:
            writes.append(True)
        if context.execution_options.get("yield_per") == 2:
            for table in ("di_record", "di_link", "di_chunk"):
                if f"FROM {table} " in statement.replace("\n", " "):
                    streamed.add(table)

    event.listen(engine, "before_cursor_execute", inspect_statement)
    try:
        assert not put_snapshot(engine, business)["created"]
        changed_record = {**business.records[-1], "raw_text": "Synthetic mismatching value"}
        with pytest.raises(StorageError, match="Committed records population differs"):
            put_snapshot(engine, replace(business, records=[*business.records[:-1], changed_record]))
        with pytest.raises(StorageError, match="Committed links population differs"):
            put_snapshot(engine, replace(business, links=business.links[:-1]))
        manifests = {**business.revision["manifests"], "findings": []}
        with pytest.raises(StorageError, match="Committed manifest differs"):
            put_snapshot(engine, replace(business, revision={**business.revision, "manifests": manifests}))
        assert not writes
        assert streamed == {"di_record", "di_link", "di_chunk"}
    finally:
        event.remove(engine, "before_cursor_execute", inspect_statement)


def test_authorized_storage_route(database):
    from app.main import create_app

    _, settings, identities = database
    run, document = identities["business"]
    url = f"/intake/{run}/attachments/{document}/storage"
    expected_chunks = len(admit_snapshot(settings, run, document, budget=64).chunks)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(settings)), base_url="http://test") as client:
            assert (await client.post(url)).status_code == 401
            headers = {"Authorization": "Bearer synthetic-intake-token"}
            first = await client.post(url, headers=headers, params={"budget": 64})
            second = await client.post(url, headers=headers, params={"budget": 64})
            assert first.status_code == second.status_code == 200
            assert first.json()["revision_id"] == second.json()["revision_id"]
            assert first.json()["chunks"] == second.json()["chunks"] == expected_chunks > 0
            assert not second.json()["created"]
            unknown = await client.post(f"{url}/{'0'*64}/vector", headers=headers)
            assert unknown.status_code == 404

    asyncio.run(check())


def test_signed_precision(database):
    engine, settings, identities = database
    snapshot = admit_snapshot(settings, *identities["raster-table"], budget=64)
    put_snapshot(engine, snapshot)
    with engine.connect() as db:
        value = db.execute(select(records.c.numeric_value).where(
            records.c.revision_id == snapshot.revision["id"], records.c.kind == "reported_fact",
            records.c.raw_text == "-24.50")).scalar_one()
        assert value == Decimal("-24.50") and value.as_tuple().exponent == -2


def test_invalid_relational_write_is_atomic(database, business):
    engine, _, _ = database
    bad_id = digest([business.revision["id"], str(uuid4())])
    broken = replace(
        business, revision=dict(business.revision, id=bad_id),
        records=[dict(item, revision_id=bad_id) for item in business.records],
        links=[dict(item, revision_id=bad_id, target_id="missing-evidence") for item in business.links],
        chunks=[dict(item, revision_id=bad_id) for item in business.chunks],
    )
    with pytest.raises(IntegrityError):
        put_snapshot(engine, broken)
    with engine.connect() as db:
        assert db.execute(select(revisions.c.id).where(revisions.c.id == bad_id)).first() is None
        assert db.execute(select(records.c.id).where(records.c.revision_id == bad_id)).first() is None


def test_failed_embedding_no_partial_vectors(database, business, monkeypatch):
    engine, settings, identities = database
    failed = Finding(text=f"Synthetic indexing failure control {uuid4()}.", status="uncertain",
                     evidence=[next(row["payload"]["id"] for row in business.records if row["kind"] == "unit")])
    snapshot = admit_snapshot(settings, *identities["business"], budget=64, findings=[failed])
    revision = put_snapshot(engine, snapshot)["revision_id"]

    def incomplete(_, rows, commit):
        from app.indexing.embedding_identity import MODEL_FINGERPRINT
        from scripts.fetch_bge_m3_tokenizer import REVISION
        commit(rows, {"model_revision": REVISION, "model_fingerprint": MODEL_FINGERPRINT, "vectors": []})

    monkeypatch.setattr("app.indexing.vector_index.stream_index_windows", incomplete)
    with pytest.raises(IndexingError, match="embedding_population_mismatch"):
        index_revision(engine, settings, revision)
    expected_chunks = len(snapshot.chunks)
    assert index_census(engine, revision) == {
        "eligible": expected_chunks, "fts": expected_chunks, "vectors": 0, "complete": False,
    }
    with engine.connect() as db:
        assert db.execute(select(jobs.c.status).where(jobs.c.revision_id == revision,
                                                     jobs.c.stage == "vector")).scalar_one() == "failed"

    calls = []

    def recover(_, rows, commit):
        from app.indexing.embedding_identity import MODEL_FINGERPRINT
        from scripts.fetch_bge_m3_tokenizer import REVISION
        calls.append([row["id"] for row in rows])
        commit(rows, {"model_revision": REVISION, "model_fingerprint": MODEL_FINGERPRINT, "duration_ms": 1,
                "vectors": [dict(id=row["id"], input_sha256=row["body_sha256"], value=[1.0, *([0.0] * 1023)]) for row in reversed(rows)]})

    monkeypatch.setattr("app.indexing.vector_index.stream_index_windows", recover)
    assert index_revision(engine, settings, revision)["complete"]
    missing = calls[0][0]
    with engine.begin() as db:
        db.execute(delete(embeddings).where(embeddings.c.revision_id == revision, embeddings.c.chunk_id == missing))
    repaired = index_revision(engine, settings, revision)
    assert repaired["complete"] and calls[1] == [missing]
    assert index_census(engine, revision)["vectors"] == expected_chunks
    assert index_revision(engine, settings, revision) == repaired
    assert len(calls) == 2



@pytest.mark.skipif(os.environ.get("STEP08_BGE") != "1", reason="requires the staged BGE-M3 weights")
def test_live_bge_fts_and_vector_readback(database, business):
    engine, settings, identities = database
    evidence = next(row["payload"]["id"] for row in business.records if row["kind"] == "unit")
    fresh = Finding(text=f"Synthetic live vector control {uuid4()}.", status="uncertain", evidence=[evidence])
    snapshot = admit_snapshot(settings, *identities["business"], budget=64, findings=[fresh])
    revision = put_snapshot(engine, snapshot)["revision_id"]
    result = index_revision(engine, settings, revision)
    expected_chunks = len(snapshot.chunks)
    assert index_census(engine, revision) == {
        "eligible": expected_chunks, "fts": expected_chunks, "vectors": expected_chunks, "complete": True,
    }
    assert index_revision(engine, settings, revision) == result
    anchor = next(row["id"] for row in business.chunks if "Revenue growth target" in row["body"])
    verified = index_probe(engine, revision, "Revenue growth target", anchor)
    assert anchor in verified["lexical_ids"] and verified["nearest_vector_id"] == anchor
    print("STEP08 vector", result, verified)


@pytest.mark.skipif(os.environ.get("STEP08_GRAPH") != "1", reason="requires the project Neo4j service")
def test_live_graph_and_relational_evidence_parity(database, business):
    engine, settings, _ = database
    revision = put_snapshot(engine, business)["revision_id"]
    result = sync_graph(engine, settings, revision)
    assert sync_graph(engine, settings, revision) == result
    expected_nodes, expected_edges = graph_snapshot(engine, revision)
    assert result == {"complete": True, "nodes": len(expected_nodes), "edges": len(expected_edges)}
    evidence = next(row["id"] for row in business.records if row["kind"] == "reported_fact")
    compared = compare_evidence_neighbors(engine, settings, revision, evidence)
    assert compared["match"] and compared["relational"]
    print("STEP08 graph", result, compared)



def test_multi_window_timeout_resume(database, business, monkeypatch):
    from app.indexing import vector_index
    from app.indexing.embedding_identity import MODEL_FINGERPRINT
    from scripts.fetch_bge_m3_tokenizer import REVISION

    engine, settings, identities = database

    finding = Finding(
        text=f"Synthetic timeout recovery {uuid4()}.",
        status="uncertain",
        evidence=[
            next(row["payload"]["id"] for row in business.records
                 if row["kind"] == "unit")
        ],
    )

    snapshot = admit_snapshot(
        settings, *identities["business"],
        budget=64, findings=[finding],
    )

    revision = put_snapshot(engine, snapshot)["revision_id"]
    expected_chunks = len(snapshot.chunks)
    assert expected_chunks > 4

    monkeypatch.setattr(vector_index, "INDEX_WINDOW_SIZE", 4)

    calls = []

    def response(rows):
        return {
            "model_revision": REVISION,
            "model_fingerprint": MODEL_FINGERPRINT,
            "vectors": [
                {
                    "id": row["id"],
                    "input_sha256": row["body_sha256"],
                    "value": [1.0] + [0.0] * 1023,
                }
                for row in rows
            ],
        }

    def interrupted(_, rows, commit):
        calls.append([row["id"] for row in rows])
        assert len(rows) == expected_chunks
        commit(rows[:4], response(rows[:4]))
        raise IndexingError("bge_m3_worker_timeout")

    monkeypatch.setattr(
        vector_index, "stream_index_windows", interrupted
    )

    with pytest.raises(IndexingError, match="bge_m3_worker_timeout"):
        index_revision(engine, settings, revision)

    assert index_census(engine, revision) == {
        "eligible": expected_chunks,
        "fts": expected_chunks,
        "vectors": 4,
        "complete": False,
    }

    with engine.connect() as db:
        state = db.execute(
            select(jobs.c.status, jobs.c.detail).where(
                jobs.c.revision_id == revision,
                jobs.c.stage == "vector",
            )
        ).one()

        assert state.status == "failed"
        assert state.detail["model_fingerprint"] == MODEL_FINGERPRINT

        preserved = set(db.execute(
            select(embeddings.c.chunk_id).where(
                embeddings.c.revision_id == revision
            )
        ).scalars())

    assert preserved == set(calls[0][:4])

    def resume(_, rows, commit):
        calls.append([row["id"] for row in rows])

        assert len(rows) == expected_chunks - len(preserved)
        assert not preserved.intersection(calls[-1])

        for start in range(0, len(rows), 4):
            window = rows[start:start + 4]
            commit(window, response(window))

    monkeypatch.setattr(
        vector_index, "stream_index_windows", resume
    )

    result = index_revision(engine, settings, revision)

    assert result["complete"]
    assert index_census(engine, revision) == {
        "eligible": expected_chunks,
        "fts": expected_chunks,
        "vectors": expected_chunks,
        "complete": True,
    }

    assert set(calls[1]) == set(calls[0][4:])
    assert index_revision(engine, settings, revision) == result
    assert len(calls) == 2

    print("MULTI_WINDOW_TIMEOUT_RESUME_PASS")
