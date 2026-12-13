"""Bounded locator parity control on two fresh synthetic revisions."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import psutil
from sqlalchemy.dialects.postgresql import insert

from app.core.config import Settings
from app.core.performance import trace_attempt
from app.indexing.graph import sync_graph
from app.retrieval import service
from app.storage.postgres import open_engine
from app.storage.schema_v1 import blobs, chunks, embeddings, jobs, links, records, revisions
from scripts.retrieval_io_benchmark import digest


def seed(engine, marker):
    revision = digest(marker)
    specs = [("Operations | Exhibit 001", "Summary total 42 visits"),
             ("Operations | Exhibit 002", "Regional total 42 visits"),
             ("Operations | Exhibit 003", "Inspection total 18 visits"),
             ("Operations | Exhibit 004", "Maintenance log closed")]
    with engine.begin() as db:
        db.execute(insert(blobs), dict(sha256=revision, content=marker.encode(), size_bytes=len(marker)))
        db.execute(insert(revisions), dict(id=revision, run_id=marker, document_id=marker,
                                          email_sha256=revision, pdf_sha256=revision, manifest_sha256=revision,
                                          manifests={}))
        db.execute(insert(jobs), [dict(revision_id=revision, stage=stage, status=status, detail={})
                                  for stage, status in (("vector", "complete"), ("graph", "pending"))])
        db.execute(insert(records), dict(revision_id=revision, id="unit:request", kind="unit",
                                         raw_text="Calculate visits from the summary exhibit.", payload={"kind": "email"}))
        for page, (title, text) in enumerate(specs, 1):
            chunk = digest(f"{marker}:{page}")
            title_id = f"unit:title:{page}"
            value_id = f"unit:value:{page}"
            body = f"{title}\n{text}"
            vector = [0.0] * 1024
            vector[int(page == 1)] = 1.0
            db.execute(insert(records), [
                dict(revision_id=revision, id=title_id, kind="unit", page=page, raw_text=title,
                     payload={"kind": "heading", "bbox": [20, 25, 300, 48]}),
                dict(revision_id=revision, id=value_id, kind="unit", page=page, raw_text=text,
                     payload={"kind": "text", "bbox": [20, 62, 310, 80]}),
                dict(revision_id=revision, id=chunk, kind="chunk", page=page, raw_text=body,
                     payload={"text": body}),
            ])
            db.execute(insert(chunks), dict(revision_id=revision, id=chunk, body=body, body_sha256=digest(body), tokens=16))
            db.execute(insert(embeddings), dict(revision_id=revision, chunk_id=chunk, input_sha256=digest(body),
                                               value=vector, model_revision=service.EMBEDDING_REVISION))
            db.execute(insert(links), [dict(revision_id=revision, source_id=chunk, target_id=key,
                                           kind="owns_text_fragment", evidence_id=key) for key in (title_id, value_id)])
    return revision, digest(f"{marker}:1")


def run():
    os.environ["DOCINTEL_PERFORMANCE_TRACE"] = "1"
    with TemporaryDirectory() as name:
        settings = Settings(data_dir=Path(name), postgres_port=15432, groq_api_key=None)
        engine = open_engine(settings)
        task = SimpleNamespace(kind="calculate", objective="Calculate visits", search_terms=["visits", "42"],
                               scope="Operations", evidence_requirements=["cited summary totals"], periods=[],
                               source_ids=["unit:request"])
        manifests = {"chunking": {"source_exceptions": [], "failures": []}, "reconstruction": {"unresolved": []}}

        def query_vector(_, rows):
            return dict(model_revision=service.EMBEDDING_REVISION, duration_ms=0, peak_working_set_bytes=0,
                        vectors=[dict(id=r["id"], value=[1.0]+[0.0]*1023) for r in rows])

        try:
            for mode in ("cold", "warm"):
                revision, expected = seed(engine, str(uuid4()))
                sync_graph(engine, settings, revision)
                available = psutil.virtual_memory().available
                if available < 3328 * 1024**2:
                    raise RuntimeError("Insufficient RAM for bounded live reranking")
                with trace_attempt(settings.processed_dir, mode) as trace, patch.object(service, "embed_local", query_vector):
                    retrieval = service.retrieve_tasks(engine, settings, revision, [task], manifests)
                result, = retrieval["results"]
                assert retrieval["reranker_status"] == result["graph_status"] == "complete"
                assert result["reranked"][0] == expected and result["rrf"] == list(dict.fromkeys(result["rrf"]))
                assert set(result["reranked"]) == set(result["rrf"]) == set(result["reranker_scores"])
                assert {"unit:value:1", "unit:value:2"} <= set(result["exact_record_ids"])
                print(json.dumps(dict(profile=mode, available_mib=available/2**20, rank=1,
                                      candidates=len(result["rrf"]), timing_interrupted=trace["timing_interrupted"],
                                      timing=retrieval["model_timing"])), flush=True)
        finally:
            engine.dispose()


if __name__ == "__main__":
    run()
