"""Transactional BGE-M3 indexing and exact PostgreSQL readback."""

from hashlib import sha256
import json
import os
import subprocess
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from sqlalchemy import func, literal_column, select, update
from sqlalchemy.dialects.postgresql import insert

from app.core.config import PROJECT_ROOT
from app.core.exceptions import IndexingError
from app.core.performance import measured, record
from app.preprocessing.service import MAX_MANIFEST_BYTES, read_result
from app.storage.intake import intake_lock
from app.storage.schema_v1 import chunks, embeddings, jobs
from scripts.fetch_bge_m3_tokenizer import REVISION


def mark_job(engine, revision_id, stage, status, detail):
    with engine.begin() as db:
        db.execute(update(jobs).where(jobs.c.revision_id == revision_id, jobs.c.stage == stage)
                   .values(status=status, detail=detail, updated_at=func.now()))


def index_census(engine, revision_id):
    with engine.connect() as db:
        return _index_census(db, revision_id)


def _index_census(db, revision_id):
    eligible = db.execute(select(chunks.c.id, chunks.c.body_sha256, chunks.c.lexical).where(
        chunks.c.revision_id == revision_id)).all()
    actual = db.execute(select(embeddings.c.chunk_id, embeddings.c.input_sha256, embeddings.c.model_revision)
                            .where(embeddings.c.revision_id == revision_id)).all()
    expected = {(item.id, item.body_sha256, REVISION) for item in eligible}
    lexical = {item.id for item in eligible if item.lexical is not None}
    return dict(eligible=len(eligible), fts=len(lexical), vectors=len(actual),
                complete=expected == set(actual) and len(lexical) == len(eligible))


def embed_local(settings, rows):
    path = PROJECT_ROOT / ".cache/bge-m3-model" / REVISION
    if not (path / "pytorch_model.bin").is_file():
        raise IndexingError("bge_m3_weights_unavailable")
    return run_model(settings, "embedding_worker.py", dict(model=str(path), chunks=rows, batch_size=settings.embedding_batch_size), "embeddings.json")


@measured(None, "worker_wall")
def run_model(settings, worker, payload, output):
    venv = PROJECT_ROOT / ".venv-docling"
    executable = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    script = PROJECT_ROOT / "app/indexing" / worker
    request = json.dumps(payload, ensure_ascii=False).encode()
    if len(request) > MAX_MANIFEST_BYTES:
        raise IndexingError("embedding_input_exceeds_worker_limit")
    work = settings.processed_dir / "pdf-analysis"
    work.mkdir(parents=True, exist_ok=True)
    with intake_lock(work / ".worker.lock"), TemporaryDirectory(prefix=".embed-", dir=work) as name:
        stage = Path(name)
        env = {key: os.environ[key] for key in ("SystemRoot", "TEMP", "TMP") if key in os.environ}
        env.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        if os.name == "nt":
            env["USERPROFILE"] = str(stage)
        try:
            record("worker_launch_attempts")
            execution = subprocess.run([str(executable), "-I", str(script)], cwd=stage, env=env, input=request,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900, check=False)
            if execution.returncode:
                raise IndexingError("bge_m3_worker_failed")
            result = json.loads(read_result(stage / output))
            metrics = result.pop("performance", {})
            model = "embedding" if worker == "embedding_worker.py" else "reranking"
            for field in ("model_init_ms", "inference_ms", "batches", "batch_retries", "items", "unique_items", "model_initializations", "asset_verify_ms"):
                record(f"{model}_{field}", metrics.get(field))
            return result
        except subprocess.TimeoutExpired:
            raise IndexingError("bge_m3_worker_timeout") from None
        except (OSError, ValueError):
            raise IndexingError("bge_m3_worker_invalid_result") from None


def validate_vectors(result, expected, revision_id):
    if result["model_revision"] != REVISION:
        raise IndexingError("unexpected_embedding_revision")
    vectors = result["vectors"]
    ids = [row["id"] for row in vectors]
    if len(ids) != len(set(ids)) or set(ids) != expected.keys():
        raise IndexingError("embedding_population_mismatch")
    rows = []
    for row in vectors:
        values = row["value"]
        if (len(values) != 1024 or not all(type(x) in (float, int) and isfinite(x) for x in values)
                or not .95 <= sum(x*x for x in values) <= 1.05):
            raise IndexingError("invalid_bge_m3_vector")
        rows.append(dict(revision_id=revision_id, chunk_id=row["id"], model_revision=REVISION,
                         input_sha256=expected[row["id"]], value=values))
    return rows


@measured(8, "stage")
def index_revision(engine, settings, revision_id):
    error = None
    with engine.begin() as db:
        job = (jobs.c.revision_id == revision_id, jobs.c.stage == "vector")
        state = db.execute(select(jobs.c.status, jobs.c.detail).where(*job).with_for_update()).one()
        census = _index_census(db, revision_id)
        if state.status == "complete" and census["complete"]:
            record("checkpoint_hits")
            return {**state.detail, **census}
        try:
            with db.begin_nested():
                rows = [dict(row) for row in db.execute(select(
                    chunks.c.id, chunks.c.body, chunks.c.tokens, chunks.c.body_sha256,
                ).where(chunks.c.revision_id == revision_id).order_by(chunks.c.id)).mappings()]
                existing = {chunk_id: digest for chunk_id, digest in db.execute(select(
                    embeddings.c.chunk_id, embeddings.c.input_sha256,
                ).where(embeddings.c.revision_id == revision_id, embeddings.c.model_revision == REVISION))}
                if any(sha256(row["body"].encode()).hexdigest() != row["body_sha256"] for row in rows):
                    raise IndexingError("stored_chunk_digest_mismatch")
                pending = [row for row in rows if existing.get(row["id"]) != row["body_sha256"]]
                record("embedding_chunks_reused", len(rows) - len(pending))
                output = (embed_local(settings, pending) if pending else
                          dict(model_revision=REVISION, vectors=[], duration_ms=0))
                values = validate_vectors(output, {row["id"]: row["body_sha256"] for row in pending}, revision_id)
                if values:
                    statement = insert(embeddings)
                    db.execute(statement.on_conflict_do_update(
                        index_elements=[embeddings.c.revision_id, embeddings.c.chunk_id],
                        set_={key: getattr(statement.excluded, key) for key in ("value", "model_revision", "input_sha256")},
                    ), values)
                checked = _index_census(db, revision_id)
                if not checked["complete"]:
                    raise IndexingError("committed_index_population_mismatch")
                detail = {**checked, "model_revision": REVISION, "duration_ms": output["duration_ms"],
                          "peak_working_set_bytes": output.get("peak_working_set_bytes")}
        except (IndexingError, OSError, ValueError, KeyError, TypeError) as exc:
            error = str(exc) if isinstance(exc, IndexingError) else "embedding_worker_or_payload_invalid"
        except Exception:
            error = "embedding_transaction_failed"
        db.execute(update(jobs).where(*job).values(status="failed" if error else "complete",
                   detail={"error": error} if error else detail, updated_at=func.now()))
    if error:
        raise IndexingError(error)
    return detail


def index_probe(engine, revision_id, phrase, chunk_id):
    """Readback for the evaluation harness. Retrieval and fusion stay in later phases."""
    with engine.connect() as db:
        lexical = db.execute(select(chunks.c.id).where(
            chunks.c.revision_id == revision_id,
            chunks.c.lexical.op("@@")(func.plainto_tsquery(literal_column("'simple'::regconfig"), phrase)),
        ).order_by(chunks.c.id)).scalars().all()
        anchor = db.execute(select(embeddings.c.value).where(
            embeddings.c.revision_id == revision_id, embeddings.c.chunk_id == chunk_id)).scalar_one()
        nearest = db.execute(select(embeddings.c.chunk_id).where(embeddings.c.revision_id == revision_id)
                             .order_by(embeddings.c.value.cosine_distance(anchor), embeddings.c.chunk_id).limit(1)).scalar_one()
        return {"lexical_ids": list(lexical), "nearest_vector_id": nearest}
