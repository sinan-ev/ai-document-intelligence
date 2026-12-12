"""Compare retrieval I/O on an authored PostgreSQL and Neo4j synthetic revision."""

import json
import os
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy.dialects.postgresql import insert

from app.core.config import load_settings
from app.core.exceptions import IndexingError
from app.core.performance import record, trace_attempt
from app.indexing.graph import sync_graph
from app.retrieval import checkpoint, service
from app.storage.postgres import migrate, open_engine
from app.storage.schema_v1 import blobs, chunks, embeddings, jobs, links, records, revisions


def digest(text):
    return sha256(text.encode()).hexdigest()


def fixture(engine, marker, count="48", *, missing=False):
    revision = digest(marker)
    blob = dict(sha256=revision, content=marker.encode(), size_bytes=len(marker))
    specs = [("pencils", count), ("notebooks", "16"), ("folders", "72"), ("markers", "24")]
    manifests = {"chunking": {"source_exceptions": [], "failures": []}, "reconstruction": {"unresolved": []}}
    with engine.begin() as db:
        db.execute(insert(blobs), blob)
        db.execute(insert(revisions), dict(id=revision, run_id=marker, document_id=marker, email_sha256=revision,
                                          pdf_sha256=revision, manifest_sha256=revision, manifests=manifests))
        db.execute(insert(jobs), [dict(revision_id=revision, stage=stage, status=status, detail={})
                                  for stage, status in [("vector", "complete"), ("graph", "pending")]])
        for group, (item, value) in enumerate(specs):
            unit = f"fact:{item}"
            db.execute(insert(records), dict(revision_id=revision, id=unit, kind="reported_fact", page=group+1,
                                            raw_text=value, numeric_value=int(value), payload={"kind": "value"}))
            parents, vectors, edges = [], [], []
            for n in range(48):
                key = digest(f"{item}:{n}")
                body = f"Warehouse shelf {n} stores {value} {item}."
                vector = [0.0] * 1024
                vector[group] = 1.0
                parents.append(dict(revision_id=revision, id=key, body=body, body_sha256=digest(body), tokens=10))
                vectors.append(dict(revision_id=revision, chunk_id=key, model_revision=service.EMBEDDING_REVISION,
                                    input_sha256=digest(body), value=vector))
                edges.append(dict(revision_id=revision, source_id=key, target_id=unit, kind="supported_by",
                                  evidence_id=unit))
            db.execute(insert(records), [dict(revision_id=revision, id=row["id"], kind="chunk", page=group+1,
                                             raw_text=row["body"], payload={"text": row["body"], "page": group+1,
                                             "context": ("Shelf inventory record. " * 100)}) for row in parents])
            db.execute(insert(chunks), parents)
            db.execute(insert(embeddings), vectors[1:] if missing else vectors)
            db.execute(insert(links), edges)
    return revision, manifests, specs


def baseline(path):
    module = ModuleType("baseline")
    exec(compile(subprocess.check_output(["git", "show", f"7d416ff:{path}"]), path, "exec"), module.__dict__)
    return module


def run():
    os.environ["DOCINTEL_PERFORMANCE_TRACE"] = "1"
    settings = load_settings().model_copy(update={"postgres_port": 15432})
    engine = open_engine(settings)
    migrate(engine)
    revision, manifests, specs = fixture(engine, str(uuid4()))
    sync_graph(engine, settings, revision)
    tasks = [SimpleNamespace(objective=f"Find {item}", search_terms=[item, value], periods=[],
                             evidence_requirements=[], source_ids=[f"fact:{item}"])
             for item, value in specs] * 3

    def embed(_, rows):
        return dict(model_revision=service.EMBEDDING_REVISION, duration_ms=0, peak_working_set_bytes=0,
                    vectors=[dict(id=row["id"], value=[float(i == int(row["id"]) % 4) for i in range(1024)])
                             for row in rows])

    old = baseline("app/retrieval/service.py")
    old_checkpoint = baseline("app/retrieval/checkpoint.py")
    original_graph = old.graph_edges

    def graph(*args):
        record("graph_search_queries")
        return original_graph(*args)

    old.graph_edges = graph
    outcomes = []
    for label, retrieval, storage in [("baseline", old, old_checkpoint), ("optimized", service, checkpoint)]:
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            target = root / "checkpoint"
            real_open = Path.open

            def tracked_open(path, mode="r", *args, **kwargs):
                if mode == "rb" and path.is_relative_to(target):
                    record("checkpoint_file_reads")
                    record("checkpoint_file_read_bytes", path.stat().st_size)
                return real_open(path, mode, *args, **kwargs)

            with trace_attempt(root, label), patch.object(retrieval, "embed_local", embed):
                result = retrieval.retrieve_tasks(engine, settings, revision, tasks, manifests, use_reranker=False)
                storage.write_checkpoint(target, "key", result)
                # A fresh read must verify disk contents, including every referenced part.
                with patch.object(Path, "open", tracked_open):
                    loaded = storage.read_checkpoint(target, "key", revision)
                assert loaded == json.loads(json.dumps(result))
            trace = json.loads(next((root / "performance").glob("*.json")).read_bytes())
            assert all(task["graph_status"] == "complete" for task in result["results"])
            hits = sum(result["results"][i]["evidence"] and
                       next(row for row in task["evidence"] if row["id"] == task["rrf"][0])["page"] == (i % 4)+1
                       for i, task in enumerate(result["results"]))
            assert hits == len(tasks)
            print(json.dumps(dict(mode=label, wall_ms=trace["wall_ms"], peak_mib=trace["memory"][
                "peak_sampled_tree_rss_bytes"]/2**20, top1=f"{hits}/{len(tasks)}",
                metrics={key: value["sum"] for key, value in trace["stages"]["00"]["metrics"].items()})), flush=True)
            outcomes.append(loaded)
    assert outcomes[0] == outcomes[1]
    revised, revised_manifests, _ = fixture(engine, str(uuid4()), count="49")
    sync_graph(engine, settings, revised)
    with patch.object(service, "embed_local", embed):
        for identity, manifest, expected in [(revised, revised_manifests, "49"), (revision, manifests, "48")]:
            response = service.retrieve_tasks(engine, settings, identity, tasks, manifest, use_reranker=False)
            assert response["revision_id"] == identity
            found, = [row for row in response["results"][0]["evidence"] if row["id"] == "fact:pencils"]
            assert found["numeric_value"] == expected and found["revision_id"] == identity
        incomplete, incomplete_manifests, _ = fixture(engine, str(uuid4()), missing=True)
        try:
            service.retrieve_tasks(engine, settings, incomplete, tasks, incomplete_manifests, use_reranker=False)
        except IndexingError as exc:
            assert str(exc) == "committed_vector_index_incomplete"
        else:
            raise AssertionError("Incomplete index passed the retrieval gate")
    print("Revision isolation and incomplete index refusal passed.", flush=True)
    engine.dispose()


if __name__ == "__main__":
    run()
