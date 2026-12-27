"""Transactional BGE-M3 indexing and exact PostgreSQL readback."""

from hashlib import sha256
import json
import os
import subprocess
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from sqlalchemy import func, literal_column, select, update
from sqlalchemy.dialects.postgresql import insert

from app.core.compute import (
    TORCH_CPU_RELAUNCH_FIRST_STATUS, TORCH_CPU_RELAUNCH_REASONS, TORCH_GPU_MIN_HOST_BYTES, windows_commit_bytes,
)
from app.core.config import PROJECT_ROOT
from app.core.exceptions import IndexingError
from app.core.performance import measured, record
from app.core.worker_process import run_worker_process
from app.indexing.embedding_identity import GPU_MODEL_FINGERPRINT, MODEL_FINGERPRINT, fingerprint_for
from app.preprocessing.service import MAX_MANIFEST_BYTES, analysis_clock, read_result
from app.storage.intake import check_path, intake_lock
from app.storage.schema_v1 import chunks, embeddings, jobs
from scripts.fetch_bge_m3_tokenizer import REVISION


INDEX_WINDOW_SIZE = 16


def model_route(settings):
    candidate = getattr(settings, "torch_gpu_python", None)
    if getattr(settings, "compute_device", "cpu") != "cuda":
        return "cpu", None, None
    if candidate is None or not Path(candidate).is_file():
        return "cpu", "cuda_worker_unavailable", None
    import psutil
    available = psutil.virtual_memory().available
    if available < TORCH_GPU_MIN_HOST_BYTES:
        return "cpu", "host_ram_below_floor", available
    commit, limit = windows_commit_bytes()
    if commit is not None and limit - commit < TORCH_GPU_MIN_HOST_BYTES:
        return "cpu", "system_commit_below_floor", available
    return "cuda", None, available


def model_device(settings):
    return model_route(settings)[0]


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
    return run_model(settings, "embedding_worker.py", dict(model=str(path), chunks=rows,
                     batch_size=settings.embedding_batch_size), "embeddings.json")


def stream_index_windows(settings, rows, commit):
    path = PROJECT_ROOT / ".cache/bge-m3-model" / REVISION
    if not (path / "pytorch_model.bin").is_file():
        raise IndexingError("bge_m3_weights_unavailable")
    cap = settings.index_embedding_batch_size if settings.compute_device == "cpu" else 1
    payload = dict(model=str(path), chunks=rows, batch_size=cap, window_size=INDEX_WINDOW_SIZE)
    run_model(settings, "embedding_worker.py", payload, "embeddings.json", on_window=commit)


@measured(None, "worker_wall")
def run_model(settings, worker, payload, output, *, on_window=None):
    work = settings.processed_dir / "pdf-analysis"
    work.mkdir(parents=True, exist_ok=True)
    with intake_lock(work / ".worker.lock"), TemporaryDirectory(prefix=".embed-", dir=work) as name:
        device, reason, available = model_route(settings)
        commit_charge, commit_limit = windows_commit_bytes()
        venv = PROJECT_ROOT / ".venv-docling"
        cpu_executable = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        script = PROJECT_ROOT / "app/indexing" / worker
        payload = {**payload,
                   "gpu_memory_fraction": getattr(settings, "gpu_memory_fraction", 0.75)}

        def attach_route(result):
            result["requested_device"] = getattr(settings, "compute_device", "cpu")
            result["fallback_reason"] = reason or result.get("fallback_reason")
            result["launch_available_ram_bytes"] = available
            result["launch_system_commit_bytes"] = commit_charge
            result["launch_system_commit_limit_bytes"] = commit_limit
            return result

        stage = Path(name)
        env = {key: os.environ[key] for key in ("SystemRoot", "TEMP", "TMP") if key in os.environ}
        env.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        if os.name == "nt":
            env["USERPROFILE"] = str(stage)
        completed = 0
        windows = 0
        options = {}
        deadline = 900
        if on_window is not None:
            size = payload["window_size"]
            windows = (len(payload["chunks"]) + size - 1) // size
            deadline = settings.embedding_window_timeout_seconds

            def consume():
                nonlocal completed
                while completed < windows:
                    result_path = stage / f"window-{completed}.json"
                    check_path(result_path)
                    if not result_path.is_file():
                        break
                    result = attach_route(json.loads(read_result(result_path)))
                    start = completed * size
                    on_window(payload["chunks"][start:start + size], result)
                    completed += 1
                return completed

            options = dict(heartbeat=consume, total_timeout=deadline * (windows + 1), clock=analysis_clock)
        def launch(selected):
            executable = Path(settings.torch_gpu_python) if selected == "cuda" else cpu_executable
            request = json.dumps({**payload, "compute_device": selected, "allow_native_cpu_relaunch": selected == "cuda"},
                                 ensure_ascii=False).encode()
            if len(request) > MAX_MANIFEST_BYTES:
                raise IndexingError("embedding_input_exceeds_worker_limit")
            if os.name == "nt":
                env["PATH"] = os.pathsep.join((str(executable.parent), str(Path(env["SystemRoot"]) / "System32")))
            record("worker_launch_attempts")
            return run_worker_process([str(executable), "-I", str(script)], env, stage, request, deadline, **options)

        try:
            status = launch(device)
            if on_window is not None:
                consume()
            retry_index = status - TORCH_CPU_RELAUNCH_FIRST_STATUS
            if device == "cuda" and 0 <= retry_index < len(TORCH_CPU_RELAUNCH_REASONS):
                if completed or (stage / output).exists() or any(stage.glob("window-*.json")):
                    raise IndexingError("model_cpu_relaunch_after_worker_output")
                reason = TORCH_CPU_RELAUNCH_REASONS[retry_index]
                status = launch("cpu")
                if on_window is not None:
                    consume()
            if status:
                raise IndexingError("bge_m3_worker_failed")
            if on_window is not None:
                if completed != windows:
                    raise IndexingError("embedding_window_population_mismatch")
                return None
            result = attach_route(json.loads(read_result(stage / output)))
            metrics = result.pop("performance", {})
            model = "embedding" if worker == "embedding_worker.py" else "reranking"
            for field in ("model_init_ms", "inference_ms", "inference_cpu_ms", "batches", "batch_retries", "items", "unique_items", "cpu_threads", "model_initializations", "asset_verify_ms"):
                record(f"{model}_{field}", metrics.get(field))
            return result
        except subprocess.TimeoutExpired:
            if on_window is not None:
                consume()
            record("model_worker_timeouts")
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


def validate_index_window(result, window, revision_id, expected_fingerprint=MODEL_FINGERPRINT):
    if result.get("model_fingerprint") != expected_fingerprint:
        raise IndexingError("embedding_model_fingerprint_mismatch")
    expected = {row["id"]: row["body_sha256"] for row in window}
    if len(expected) != len(window):
        raise IndexingError("duplicate_embedding_input")
    values = validate_vectors(result, expected, revision_id)
    for row in result["vectors"]:
        if row.get("input_sha256") != expected[row["id"]]:
            raise IndexingError("embedding_input_digest_mismatch")
    return values


@measured(8, "stage")
def index_revision(engine, settings, revision_id):
    # Session lock survives individual commits. Use the same connection throughout.
    key = int.from_bytes(sha256(f"vector:{revision_id}".encode()).digest()[:8], "big", signed=True)
    with engine.connect() as db:
        locked = db.scalar(select(func.pg_try_advisory_lock(key)))
        try:
            db.commit()
            if not locked:
                raise IndexingError("embedding_index_busy")
            return _index_owned(db, settings, revision_id)
        finally:
            if locked:
                try:
                    db.rollback()
                    if not db.scalar(select(func.pg_advisory_unlock(key))):
                        raise IndexingError("embedding_lock_lost")
                    db.commit()
                except BaseException:
                    db.invalidate()
                    raise


def _index_owned(db, settings, revision_id):
    job = (jobs.c.revision_id == revision_id, jobs.c.stage == "vector")
    started = perf_counter()
    peak = None
    compute = {}
    fingerprint = None
    requested_fingerprint = fingerprint_for(model_device(settings))
    recompute_required = False
    try:
        with db.begin():
            state = db.execute(select(jobs.c.status, jobs.c.detail).where(*job).with_for_update()).one()
            census = _index_census(db, revision_id)
            fingerprint = state.detail.get("model_fingerprint")
            # Preserve already complete historical revisions without relabeling them.
            if state.status == "complete" and census["complete"] and fingerprint in (
                    None, MODEL_FINGERPRINT, GPU_MODEL_FINGERPRINT):
                record("checkpoint_hits")
                return {**state.detail, **census}
            rows = [dict(row) for row in db.execute(select(
                chunks.c.id, chunks.c.body, chunks.c.tokens, chunks.c.body_sha256,
            ).where(chunks.c.revision_id == revision_id).order_by(chunks.c.id)).mappings()]
            if any(sha256(row["body"].encode()).hexdigest() != row["body_sha256"] for row in rows):
                raise IndexingError("stored_chunk_digest_mismatch")
            # Do not silently relabel or delete vectors of unknown provenance.
            recompute_required = bool(state.detail.get("recompute_required"))
            if census["vectors"]:
                if fingerprint not in (MODEL_FINGERPRINT, GPU_MODEL_FINGERPRINT):
                    raise IndexingError("existing_embedding_identity_unverified")
                if fingerprint != requested_fingerprint:
                    recompute_required = True
            existing = dict(db.execute(select(embeddings.c.chunk_id, embeddings.c.input_sha256).where(
                embeddings.c.revision_id == revision_id, embeddings.c.model_revision == REVISION)).all())
            pending = rows if recompute_required else [row for row in rows
                                                       if existing.get(row["id"]) != row["body_sha256"]]
            record("embedding_chunks_reused", len(rows) - len(pending))
            db.execute(update(jobs).where(*job).values(status="pending", detail={
                "model_fingerprint": requested_fingerprint, "recompute_required": recompute_required,
                **_index_census(db, revision_id)
            }, updated_at=func.now()))
        fingerprint = requested_fingerprint
        offset = 0

        def commit(window, result):
            nonlocal offset, peak, fingerprint
            expected_window = pending[offset:offset + INDEX_WINDOW_SIZE]
            if not expected_window or window != expected_window:
                raise IndexingError("embedding_window_population_mismatch")
            actual_fingerprint = result.get("model_fingerprint")
            device = result.get("compute_device")
            if device is not None and (device not in {"cpu", "cuda"} or fingerprint_for(device) != actual_fingerprint):
                raise IndexingError("embedding_device_fingerprint_mismatch")
            with db.begin():
                if actual_fingerprint != fingerprint:
                    current = _index_census(db, revision_id)
                    if (offset == 0 and current["vectors"] == 0 and not recompute_required
                            and actual_fingerprint in (MODEL_FINGERPRINT, GPU_MODEL_FINGERPRINT)):
                        fingerprint = actual_fingerprint
                    else:
                        raise IndexingError("embedding_device_changed_after_checkpoint")
                values = validate_index_window(result, window, revision_id, fingerprint)
                statement = insert(embeddings)
                db.execute(statement.on_conflict_do_update(
                    index_elements=[embeddings.c.revision_id, embeddings.c.chunk_id],
                    set_={key: getattr(statement.excluded, key) for key in ("value", "model_revision", "input_sha256")},
                ), values)
                checked = _index_census(db, revision_id)
                db.execute(update(jobs).where(*job).values(status="pending", detail={
                    **checked, "model_fingerprint": fingerprint, "recompute_required": recompute_required,
                }, updated_at=func.now()))
            offset += len(window)
            sample = result.get("peak_working_set_bytes")
            if isinstance(sample, int):
                peak = max(peak or 0, sample)
            for field in ("requested_device", "compute_device", "fallback_reason", "launch_available_ram_bytes",
                          "launch_free_vram_bytes", "peak_reserved_vram_bytes", "peak_process_commit_bytes",
                          "launch_system_commit_bytes", "launch_system_commit_limit_bytes", "system_commit_bytes"):
                if result.get(field) is not None:
                    if field.startswith("peak_"):
                        compute[field] = max(compute.get(field, 0), result[field])
                    else:
                        compute[field] = result[field]
            for field, value in result.get("performance", {}).items():
                if isinstance(value, (int, float)):
                    record(f"embedding_{field}", value)
            record("embedding_windows_committed")
            print(f"Embedding progress: {checked['vectors']}/{checked['eligible']} committed", flush=True)

        if pending:
            try:
                stream_index_windows(settings, pending, commit)
            except IndexingError as exc:
                if str(exc) != "embedding_device_changed_after_checkpoint" or fingerprint != GPU_MODEL_FINGERPRINT:
                    raise
                # A CUDA memory fallback after earlier windows must replace every
                # vector in this revision before its CPU identity can be committed.
                cpu_settings = settings.model_copy(update={"compute_device": "cpu"})
                with db.begin():
                    db.execute(update(jobs).where(*job).values(status="pending", detail={
                        **_index_census(db, revision_id), "model_fingerprint": MODEL_FINGERPRINT,
                        "recompute_required": True,
                    }, updated_at=func.now()))
                fingerprint = MODEL_FINGERPRINT
                recompute_required = True
                pending = rows
                offset = 0
                stream_index_windows(cpu_settings, pending, commit)
                compute.update(requested_device="cuda", fallback_reason="cuda_stream_restarted_on_cpu")
        with db.begin():
            checked = _index_census(db, revision_id)
            if offset != len(pending) or not checked["complete"]:
                raise IndexingError("committed_index_population_mismatch")
            detail = {**checked, **compute, "model_revision": REVISION,
                      "duration_ms": (perf_counter() - started) * 1000, "peak_working_set_bytes": peak}
            detail["model_fingerprint"] = fingerprint
            detail["recompute_required"] = False
            db.execute(update(jobs).where(*job).values(status="complete", detail=detail, updated_at=func.now()))
        return detail
    except (Exception, KeyboardInterrupt) as exc:
        error = str(exc) if isinstance(exc, IndexingError) else (
            "embedding_interrupted" if isinstance(exc, KeyboardInterrupt) else "embedding_transaction_failed")
        # Do not reconnect and write without the original session lock.
        if not db.invalidated:
            db.rollback()
            with db.begin():
                detail = {**_index_census(db, revision_id), "error": error}
                if fingerprint is not None:
                    detail["model_fingerprint"] = fingerprint
                if recompute_required:
                    detail["recompute_required"] = True
                db.execute(update(jobs).where(*job).values(status="failed", detail=detail, updated_at=func.now()))
        if isinstance(exc, KeyboardInterrupt):
            raise
        raise IndexingError(error) from None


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
