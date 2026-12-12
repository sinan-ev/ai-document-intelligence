"""Synthetic storage, indexing, and graph checks. Each live service is opt-in."""

import asyncio
import os
from dataclasses import replace
from decimal import Decimal
from time import perf_counter
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError

from app.core.config import load_settings
from app.core.exceptions import IndexingError, SecurityError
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
    assert result["chunks"] == 9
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


def test_authorized_storage_route(database):
    from app.main import create_app

    _, settings, identities = database
    run, document = identities["business"]
    url = f"/intake/{run}/attachments/{document}/storage"

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(settings)), base_url="http://test") as client:
            assert (await client.post(url)).status_code == 401
            headers = {"Authorization": "Bearer synthetic-intake-token"}
            first = await client.post(url, headers=headers, params={"budget": 64})
            second = await client.post(url, headers=headers, params={"budget": 64})
            assert first.status_code == second.status_code == 200
            assert first.json()["revision_id"] == second.json()["revision_id"]
            assert second.json()["chunks"] == 9 and not second.json()["created"]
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

    def incomplete(*args):
        from scripts.fetch_bge_m3_tokenizer import REVISION
        return {"model_revision": REVISION, "vectors": []}

    monkeypatch.setattr("app.indexing.vector_index.embed_local", incomplete)
    with pytest.raises(IndexingError, match="embedding_population_mismatch"):
        index_revision(engine, settings, revision)
    assert index_census(engine, revision) == {"eligible": 9, "fts": 9, "vectors": 0, "complete": False}
    with engine.connect() as db:
        assert db.execute(select(jobs.c.status).where(jobs.c.revision_id == revision,
                                                     jobs.c.stage == "vector")).scalar_one() == "failed"

    calls = []

    def recover(_, rows):
        from scripts.fetch_bge_m3_tokenizer import REVISION
        calls.append([row["id"] for row in rows])
        return {"model_revision": REVISION, "duration_ms": 1,
                "vectors": [dict(id=row["id"], value=[1.0, *([0.0] * 1023)]) for row in reversed(rows)]}

    monkeypatch.setattr("app.indexing.vector_index.embed_local", recover)
    assert index_revision(engine, settings, revision)["complete"]
    missing = calls[0][0]
    with engine.begin() as db:
        db.execute(delete(embeddings).where(embeddings.c.revision_id == revision, embeddings.c.chunk_id == missing))
    repaired = index_revision(engine, settings, revision)
    assert repaired["complete"] and calls[1] == [missing]
    assert index_census(engine, revision)["vectors"] == 9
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
    assert index_census(engine, revision) == {"eligible": 9, "fts": 9, "vectors": 9, "complete": True}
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
