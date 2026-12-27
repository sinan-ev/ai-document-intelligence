"""Selective PDF extraction with verified inputs and atomic local receipts."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import json
import logging
import os
from queue import Empty, Queue
import re
import unicodedata
import subprocess
from threading import Thread
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import UUID

from pydantic import ValidationError

from app.core.config import PROJECT_ROOT, Settings
from app.core.compute import GPU_WORKER_MIN_AVAILABLE_RAM
from app.core.exceptions import ExtractionError, SecurityError, StorageError
from app.core.logging import Event, Stage, log_event
from app.core.worker_process import run_worker_process as run_visual_process
from app.core.worker_process import terminate_process_tree as _terminate_process_tree
from app.core.performance import TRACE, measured, record, span
from app.core.performance import record as record_performance
from app.extraction.checkpoints import (
    CHECKPOINT_FORMAT, BatchCheckpointStore, extraction_config_fingerprint, model_fingerprint, validate_job_elements,
)
from app.extraction.image_geometry import pixel_bounds
from app.preprocessing.render_batches import PAGE_ARTIFACT, RenderStoragePause, require_disk_space
from app.preprocessing.service import (
    MAX_DERIVED_RECEIPT_BYTES, PdfAnalysisService, analysis_request, analysis_revision,
    read_checked_manifest, read_result, stage_manifest,
)
from app.schemas.extracted_pdf import Attempt, ExtractedPage, ExtractedPdf, ExtractionRegion, SourceElement
from app.schemas.intake import Integrity
from app.schemas.pdf_analysis import REGION_PADDING, AnalysisOptions, PdfAnalysis
from app.storage.intake import CHUNK_SIZE, check_path, intake_lock, open_clean_attachment_receipt, verified_artifact, write_artifact

MODELS = PROJECT_ROOT / ".cache/phase2ca"
EXTRACTION_REVISION = 18
# Revision 17 preserved the raw probe readings used by revision 18.
REVALIDATABLE_EXTRACTION_REVISION = 17
ENGINE_LOCATIONS = {
    "PyMuPDF": ("paddle", MODELS),
    "PaddleOCR": ("paddle", MODELS / "paddlex/official_models"),
    "PP-StructureV3": ("paddle", MODELS / "paddlex/official_models"),
    "Docling": ("docling", MODELS / "docling"),
    "Tesseract": ("paddle", PROJECT_ROOT / ".cache/phase2ca-corrective/distributions/tesseract"),
    "PaddleOCR-VL": ("paddle", PROJECT_ROOT / ".cache/paddle-vl-scale"),
}
BATCH_SIZE = {"Docling": 2, "PP-StructureV3": 3, "PaddleOCR-VL": 1}
VISUAL_UNAVAILABLE = {"visual_platform_unsupported", "visual_asset_missing", "visual_asset_access_denied",
                      "visual_asset_integrity_mismatch", "local_engine_or_model_unavailable"}
VISUAL_DEFERRED = {"visual_insufficient_available_ram", "visual_worker_memory_limit"}
UNKNOWN_REGION_PROBE_LIMIT = 24
SIDEWAYS_TABLE_RETRY_LIMIT = 12
MAX_EXTRACTION_RECEIPT_BYTES = MAX_DERIVED_RECEIPT_BYTES
WORKER_DIAGNOSTIC_BYTES = 8192
_ACTIVE_WORKER_SESSION: ContextVar["PersistentWorkerSession | None"] = ContextVar(
    "active_extraction_worker_session", default=None,
)
_WORKER_SETTINGS: ContextVar[Settings | None] = ContextVar("extraction_worker_settings", default=None)


def extraction_revision(settings, analysis_hash, *, version=EXTRACTION_REVISION):
    version = f"{version}-visual-2" if settings.paddle_vl_enabled else str(version)
    return sha256(f"{version}:{analysis_hash}".encode()).hexdigest()


@contextmanager
def extraction_finalization_boundary(phase: str, run_id: UUID):
    """Log only sanitized exception metadata and retain the exact failed boundary."""
    try:
        yield
    except Exception as exc:
        if re.fullmatch(r"[a-z][a-z0-9_]{1,80}", phase):
            try:
                exc.extraction_finalization_phase = phase
            except (AttributeError, TypeError):
                pass
        log_event(logging.getLogger("document_intelligence"), logging.ERROR,
                  event=Event.STAGE_FAILED, stage=Stage.EXTRACTION, run_id=run_id, error=exc)
        raise


def stage_extraction_receipt(stage: Path, data: bytes) -> None:
    stage_manifest(stage, data, max_bytes=MAX_EXTRACTION_RECEIPT_BYTES)


def read_extraction_receipt(folder: Path) -> bytes:
    return read_checked_manifest(folder, max_bytes=MAX_EXTRACTION_RECEIPT_BYTES)


def intersection(left, right):
    if left is None or right is None:
        return None
    box = (max(left[0], right[0]), max(left[1], right[1]), min(left[2], right[2]), min(left[3], right[3]))
    return box if area(box) > 0 else None


def area(box):
    return max(0, box[2]-box[0]) * max(0, box[3]-box[1]) if box is not None else 0


def subtract(box, covered):
    common = intersection(box, covered)
    if common is None:
        return [box]
    x0, y0, x1, y1 = box
    a, b, c, d = common
    return [piece for piece in ((x0,y0,x1,b), (x0,d,x1,y1), (x0,b,a,d), (c,b,x1,d)) if area(piece)]


def choose_artifact(page, *, table=False):
    suffixes = ("-upright.png", "-raw.png") if table else ("-prepared.png", "-upright.png", "-raw.png")
    for suffix in suffixes:
        match = next((a for a in page.artifacts if a.name.endswith(suffix)), None)
        if match:
            return match
    return None


def extraction_worker_runtime(settings, tool):
    worker, _ = ENGINE_LOCATIONS[tool]
    cpu_root = PROJECT_ROOT / f".venv-{worker}"
    executable = cpu_root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    device = "cpu"
    if settings is not None and settings.compute_device == "cuda":
        candidate = (settings.paddle_gpu_python if tool in {"PaddleOCR", "PP-StructureV3"} else
                     settings.torch_gpu_python if tool == "Docling" else None)
        import psutil
        if (candidate is not None and Path(candidate).is_file()
                and psutil.virtual_memory().available >= GPU_WORKER_MIN_AVAILABLE_RAM):
            executable = Path(candidate)
            device = "cuda"
        elif tool in {"PaddleOCR", "PP-StructureV3", "Docling"}:
            logging.getLogger(__name__).warning("GPU extraction unavailable; using the CPU worker")
    environment_root = executable.parent.parent if executable.parent.name.lower() in {"scripts", "bin"} else executable.parent
    return executable, environment_root, device


def worker_environment(executable: Path, *, device="cpu", gpu_memory_fraction=0.75) -> dict[str, str]:
    env = {key: os.environ[key] for key in ("SystemRoot", "TEMP", "TMP") if key in os.environ}
    env.update(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="2", HF_HUB_OFFLINE="1",
        PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True", HF_HOME=str(MODELS / "hf"),
        PADDLE_PDX_CACHE_HOME=str(MODELS / "paddlex"),
        MODELSCOPE_CACHE=str(MODELS / "modelscope"),
    )
    if device == "cuda":
        env.update(DOCINTEL_COMPUTE_DEVICE="cuda", DOCINTEL_GPU_MEMORY_FRACTION=str(gpu_memory_fraction),
                   FLAGS_fraction_of_gpu_memory_to_use=str(gpu_memory_fraction))
    if os.name == "nt":
        # Some framework imports call Path.home() even with explicit cache paths.
        profile = MODELS / "worker-profile"
        profile.mkdir(parents=True, exist_ok=True)
        env["USERPROFILE"] = str(profile)
        root = executable.parent.parent if executable.parent.name.lower() == "scripts" else executable.parent
        site = root / "Lib/site-packages"
        dll_paths = [executable.parent, Path(env["SystemRoot"]) / "System32"]
        dll_paths.extend(path for path in (site / "paddle/libs", site / "torch/lib") if path.is_dir())
        dll_paths.extend(path for path in site.glob("nvidia/*/bin") if path.is_dir())
        env["PATH"] = os.pathsep.join(map(str, dll_paths))
    return env


def sanitized_worker_diagnostic(stderr_tail):
    """Extract only exception type, known component basename, and source line."""
    text = bytes(stderr_tail[-WORKER_DIAGNOSTIC_BYTES:]).decode("utf-8", errors="replace")
    exception_type = "WorkerExitWithoutPythonException"
    for line in reversed(text.splitlines()):
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Failure|Interrupt))(?::|$)", line.strip())
        if match:
            exception_type = match.group(1).rsplit(".", 1)[-1]
            break
    site = None
    for line in reversed(text.splitlines()):
        match = re.search(r'File ".*[\\/]([A-Za-z0-9_.-]+\.py)", line (\d+)', line)
        if match:
            site = {"file": match.group(1), "line": int(match.group(2))}
            break
    return {"exception_type": exception_type, "site": site}


def run_worker_subprocess(command, *, cwd, env, payload, timeout):
    """Run isolated OCR worker while retaining only a bounded stderr tail."""
    process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.PIPE,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, bufsize=0)
    tail = bytearray()

    def drain():
        while True:
            block = process.stderr.read(1024)
            if not block:
                break
            tail.extend(block)
            if len(tail) > WORKER_DIAGNOSTIC_BYTES:
                del tail[:-WORKER_DIAGNOSTIC_BYTES]

    reader = Thread(target=drain, daemon=True, name="ocr-worker-stderr")
    reader.start()
    timed_out = False
    try:
        process.stdin.write(payload)
        process.stdin.close()
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_process_tree(process)
            returncode = process.wait(timeout=5)
    except OSError:
        _terminate_process_tree(process)
        raise
    finally:
        reader.join(timeout=2)
        process.stderr.close()
    return returncode, bytes(tail), timed_out


class PersistentWorkerSession:
    """Memory-aware persistent worker subprocess scoped sequentially to one engine."""

    def __init__(self, tool, stage, source_hash, timeout, *, min_available_bytes=None, max_worker_rss_bytes=None,
                 settings=None):
        self.tool = tool
        self.stage = stage
        self.source_hash = source_hash
        self.timeout = timeout
        self.min_available_bytes = min_available_bytes
        self.max_worker_rss_bytes = max_worker_rss_bytes
        self.worker, self.cache = ENGINE_LOCATIONS[tool]
        self.executable, self.environment_root, self.compute_device = extraction_worker_runtime(settings, tool)
        self.gpu_memory_fraction = settings.gpu_memory_fraction if settings is not None else 0.75
        self.settings = settings
        self.process = None
        self.queue = None
        self.batch_counter = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @staticmethod
    def _pump_stdout(stream, queue: Queue):
        try:
            while True:
                line = stream.readline(65536)
                queue.put(line)
                if not line:
                    break
        except (OSError, ValueError):
            queue.put(b"")

    def _spawn(self):
        command = [str(self.executable), "-I", str(Path(__file__).with_name("pdf_worker.py")), "--persistent"]
        env = worker_environment(self.executable, device=self.compute_device,
                                 gpu_memory_fraction=self.gpu_memory_fraction)
        record("worker_launch_attempts")
        record("persistent_worker_spawns")
        self.process = subprocess.Popen(
            command, cwd=self.stage, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, bufsize=0,
        )
        self.queue = Queue()
        Thread(target=self._pump_stdout, args=(self.process.stdout, self.queue), daemon=True).start()

    def close(self, *, kill: bool = False):
        process = self.process
        self.process = None
        self.queue = None
        if process is None:
            return
        try:
            if not kill and process.stdin:
                process.stdin.close()
        except OSError:
            pass
        if not kill and process.poll() is None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                kill = True
        if kill and process.poll() is None:
            _terminate_process_tree(process)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def execute(self, jobs):
        if self.process is None or self.process.poll() is not None:
            self.close(kill=True)
            self._spawn()
        self.batch_counter += 1
        output_name = f"worker-result-{self.batch_counter}.json"
        output = self.stage / output_name
        request = dict(version=1, tool=self.tool, cache=str(self.cache), jobs=jobs,
                       sha256=self.source_hash, output=output_name, compute_device=self.compute_device,
                       gpu_memory_fraction=self.gpu_memory_fraction)
        if self.min_available_bytes is not None:
            request["min_available_bytes"] = self.min_available_bytes
        if self.max_worker_rss_bytes is not None:
            request["max_worker_rss_bytes"] = self.max_worker_rss_bytes
        payload = json.dumps(request, separators=(",", ":")).encode() + b"\n"
        try:
            self.process.stdin.write(payload)
            self.process.stdin.flush()
            ack_raw = self.queue.get(timeout=self.timeout)
            if not ack_raw:
                code = self.process.poll()
                self.close(kill=True)
                raise ExtractionError("extraction_worker_failed" if code else "invalid_extraction_worker_result")
            ack = json.loads(ack_raw)
            if not ack.get("ok") or ack.get("output") != output_name:
                self.close(kill=True)
                raise ExtractionError("extraction_worker_failed")
            summary = json.loads(read_result(output))
            expected = {job["key"] for job in jobs}
            if set(summary["results"]) != expected:
                self.close(kill=True)
                raise ExtractionError("invalid_extraction_worker_coverage")
            if ack.get("recycle"):
                record("worker_memory_recycles")
                self.close()
            return summary
        except Empty:
            self.close(kill=True)
            raise ExtractionError("extraction_worker_timeout") from None
        except ExtractionError:
            raise
        except (OSError, ValueError, KeyError, TypeError, StorageError):
            self.close(kill=True)
            raise ExtractionError("invalid_extraction_worker_result") from None
        finally:
            output.unlink(missing_ok=True)


@measured(None, "worker_wall")
def run_extraction_worker(tool, stage, jobs, source_hash, timeout, *, settings=None):
    if settings is None:
        settings = _WORKER_SETTINGS.get()
    active = _ACTIVE_WORKER_SESSION.get()
    if active is not None and (active.tool, active.stage, active.source_hash) == (tool, stage, source_hash):
        return active.execute(jobs)
    worker, cache = ENGINE_LOCATIONS[tool]
    executable, _, device = extraction_worker_runtime(settings, tool)
    fraction = settings.gpu_memory_fraction if settings is not None else 0.75
    env = worker_environment(executable, device=device, gpu_memory_fraction=fraction)
    request = dict(version=1, tool=tool, cache=str(cache), jobs=jobs, sha256=source_hash,
                   compute_device=device, gpu_memory_fraction=fraction)
    output = stage / "worker-result.json"
    record("worker_launch_attempts")
    try:
        command = [str(executable), "-I", str(Path(__file__).with_name("pdf_worker.py"))]
        payload = json.dumps(request).encode()
        if tool == "PaddleOCR-VL":
            returncode = run_visual_process(command, env, stage, payload, timeout)
        else:
            returncode, stderr_tail, timed_out = run_worker_subprocess(
                command, cwd=stage, env=env, payload=payload, timeout=timeout,
            )
            if timed_out:
                logging.getLogger(__name__).warning(
                    "Extraction worker timed out tool=%s timeout_seconds=%s", tool, timeout,
                )
                raise ExtractionError("extraction_worker_timeout")
            if returncode:
                diagnostic = sanitized_worker_diagnostic(stderr_tail)
                logging.getLogger(__name__).warning(
                    "Extraction worker exited tool=%s exit_code=%d exception_type=%s site_file=%s site_line=%s",
                    tool, returncode, diagnostic["exception_type"],
                    diagnostic["site"]["file"] if diagnostic["site"] else "unknown",
                    diagnostic["site"]["line"] if diagnostic["site"] else 0,
                )
        if returncode:
            raise ExtractionError("extraction_worker_failed")
        summary = json.loads(read_result(output))
        expected = {job["key"] for job in jobs}
        if set(summary["results"]) != expected:
            raise ExtractionError("invalid_extraction_worker_coverage")
        return summary
    except subprocess.TimeoutExpired:
        raise ExtractionError("extraction_worker_timeout") from None
    except (OSError, ValueError, KeyError, TypeError, StorageError):
        raise ExtractionError("invalid_extraction_worker_result") from None
    finally:
        output.unlink(missing_ok=True)


def adaptive_batch_size(
    tool: str,
    remaining: int,
    timeout: float,
    *,
    cold: bool,
    last_per_job_ms: float | None,
    last_failed: bool,
    available_bytes: int | None,
) -> int:
    cap = BATCH_SIZE.get(tool, 12)
    if remaining <= 1 or tool == "PaddleOCR-VL" or last_failed:
        return 1
    if cold and tool == "Docling":
        return 1
    if cold and tool == "PP-StructureV3":
        return min(2, remaining)
    if available_bytes is not None and available_bytes < 1200 * 1024**2 and tool in {"Docling", "PP-StructureV3"}:
        return 1
    if last_per_job_ms is not None and last_per_job_ms > 0:
        budget_ms = max(timeout * 1000.0 * 0.60, 1.0)
        cap = min(cap, max(1, int(budget_ms // last_per_job_ms)))
    return min(cap, remaining)


def bounded_image_count(jobs, limit):
    sizes = {}
    total = 0
    for index, job in enumerate(jobs):
        image = job["artifact"]
        if image["name"] not in sizes:
            size = image["size_bytes"]
            if total + size > limit:
                if not index:
                    raise StorageError("Extraction image exceeds its staging budget")
                return index
            sizes[image["name"]] = size
            total += size
    return len(jobs)


@contextmanager
def stage_job_images(stage, analysis_dir, batch):
    images = {job["artifact"]["name"]: job["artifact"] for job in batch}
    staged = []
    try:
        for name, image in images.items():
            if not PAGE_ARTIFACT.fullmatch(name):
                raise StorageError("Invalid extraction stage image name")
            target = stage / name
            check_path(target)
            if target.exists():
                raise StorageError("Extraction stage image already exists")
            integrity = Integrity(sha256=image["sha256"], size_bytes=image["size_bytes"])
            try:
                require_disk_space(stage, integrity.size_bytes)
            except RenderStoragePause as exc:
                raise StorageError("extraction_staging_disk_headroom") from exc
            with verified_artifact(analysis_dir / name, integrity) as handle:
                staged.append(target)
                if write_artifact(target, iter(lambda: handle.read(CHUNK_SIZE), b"")) != integrity:
                    raise SecurityError("Analysis image changed while staging")
        yield
    finally:
        # These copies are private to the finished worker batch. The checked analysis
        # and any fallback or recovery inputs remain at their original paths.
        for path in staged:
            check_path(path)
            path.unlink(missing_ok=True)


def visual_result_in_scope(elements, job):
    return all(e.get("kind") == "chart_or_figure" and e.get("label") == "visual_candidate"
               and e.get("bbox") and tuple(e["bbox"]) == tuple(job["figure_bbox"])
               and tuple(e.get("attributes", {}).get("input_scope_bbox", ())) == tuple(job["bbox"])
               and e["attributes"].get("input_artifact_sha256") == job["artifact"]["sha256"]
               and not {"native_series_geometry", "native_arrow_geometry"}.intersection(e["attributes"])
               for e in elements)


def run_jobs(stage, pending, source_hash, timeout, *, checkpoint=None, phase="primary", model_fps=None,
             model_fp_components=None, stage_image=None, analysis_dir=None, image_byte_limit=None,
             visual_session=None, ocr_batch_size=1, settings=None, review_session=None):
    reports = {}
    model_fp_components = model_fp_components if model_fp_components is not None else {}
    if checkpoint is not None:
        model_fps = model_fps if model_fps is not None else {}
        for tool, group in pending.items():
            if group and tool not in model_fps:
                _, cache = ENGINE_LOCATIONS[tool]
                _, worker_root, _ = extraction_worker_runtime(settings, tool)
                components = {}
                model_fps[tool] = model_fingerprint(tool, cache, worker_root, component_hashes=components)
                model_fp_components[tool] = components
    resumed_by_tool = (
        checkpoint.load_completed(phase, pending, model_fps or {})
        if checkpoint is not None
        else {}
    )
    # Give the RAM-gated local visual backend first access to the idle host.
    # Workers remain sequential, including the separate fallback pass.
    for tool, jobs in sorted(pending.items(), key=lambda item: item[0] != "PaddleOCR-VL"):
        if not jobs:
            continue
        resumed = resumed_by_tool.get(tool, {})
        if resumed:
            reports.update(resumed)
        remaining_jobs = [job for job in jobs if job["key"] not in resumed]
        if not remaining_jobs:
            continue
        model_fp = (model_fps or {}).get(tool)
        if tool == "PaddleOCR-VL" and visual_session is not None:
            session = nullcontext(visual_session)
        elif review_session is not None:
            if (tool, stage, source_hash, timeout) != (
                review_session.tool, review_session.stage, review_session.source_hash, review_session.timeout,
            ):
                raise StorageError("Incompatible review worker session")
            session = nullcontext(review_session)
        elif settings is None:
            session = PersistentWorkerSession(tool, stage, source_hash, timeout)
        else:
            session = PersistentWorkerSession(tool, stage, source_hash, timeout, settings=settings)
        with session as worker:
            token = _ACTIVE_WORKER_SESSION.set(worker)
            settings_token = _WORKER_SETTINGS.set(settings)
            start = 0
            last_per_job_ms = None
            last_failed = False
            available_bytes = None
            isolate_until = 0
            try:
                while start < len(remaining_jobs):
                    count = adaptive_batch_size(
                        tool,
                        len(remaining_jobs) - start,
                        timeout,
                        cold=worker.process is None,
                        last_per_job_ms=last_per_job_ms,
                        last_failed=last_failed,
                        available_bytes=available_bytes,
                    )
                    if tool == "PaddleOCR":
                        count = min(count, ocr_batch_size)
                    if start < isolate_until:
                        count = 1
                    if analysis_dir is not None:
                        count = bounded_image_count(remaining_jobs[start:start+count], image_byte_limit)
                    batch = remaining_jobs[start : start + count]
                    by_key = {job["key"]: job for job in batch}
                    tracing = TRACE.get()
                    timings = []
                    if tracing is not None:
                        for job in batch:
                            timing = {"job": sha256(job["key"].encode()).hexdigest(), "tool": tool,
                                      "phase": phase, "batch_size": len(batch),
                                      "retry": start < isolate_until or phase in {"fallback", "wide"}}
                            trace_jobs = tracing.setdefault("extraction_job_timings", [])
                            if len(trace_jobs) < 10000:
                                trace_jobs.append(timing)
                            else:
                                record("extraction_job_timings_omitted")
                            timings.append(timing)
                    if stage_image is not None:
                        for job in batch:
                            stage_image(job.get("artifact"))
                    started = perf_counter()
                    try:
                        record("worker_batch_items", len(batch))
                        with (stage_job_images(stage, analysis_dir, batch) if analysis_dir is not None
                              else nullcontext()):
                            with span(None, "engine_batch"):
                                outcome = run_extraction_worker(tool, stage, batch, source_hash, timeout)
                        elapsed_ms = (perf_counter() - started) * 1000.0
                        init_ms = 0.0 if outcome.get("worker_reused") else float(outcome.get("initialization_ms") or 0.0)
                        last_per_job_ms = max(elapsed_ms - init_ms, 1.0) / len(batch)
                        available_bytes = outcome.get("available_bytes")
                        last_failed = False
                        for index, timing in enumerate(timings):
                            timing.update(
                                initialization_ms=init_ms if index == 0 else 0.0,
                                warm=bool(outcome.get("worker_reused")),
                                batch_wall_ms=elapsed_ms,
                                job_wall_ms=outcome["results"].get(batch[index]["key"], {}).get("duration_ms"),
                                inference_ms=(outcome.get("performance") or {}).get("inference_ms")
                                if len(batch) == 1 else None,
                            )
                        if TRACE.get() is not None:
                            if not outcome.get("worker_reused"):
                                record(f"{tool}_init_ms", outcome.get("initialization_ms"))
                            else:
                                record(f"{tool}_worker_reuses")
                            metrics = outcome.get("performance") or {}
                            record(f"{tool}_batch_size", len(batch))
                            for key in ("inference_ms", "inference_cpu_ms", "image_decode_ms", "image_verify_ms", "ocr_calls", "vision_calls"):
                                record(f"{tool}_{key}", metrics.get(key))
                        validated = {}
                        if set(outcome["results"]) != set(by_key):
                            raise ValueError("Worker result census mismatch")
                        for key, item in outcome["results"].items():
                            job = by_key[key]
                            attempt = Attempt(
                                tool=tool, status=item["status"], error=item.get("error"), duration_ms=item["duration_ms"],
                                peak_working_set_bytes=outcome["peak_working_set_bytes"], version=outcome["version"],
                                scope_id=key, scope_bbox=job.get("bbox"),
                                input_artifact_sha256=job.get("artifact", {}).get("sha256"),
                                diagnostic=item.get("diagnostic"),
                                compute_device=item.get("compute_device", "cpu"),
                            )
                            if (attempt.status == "failed") != bool(attempt.error):
                                raise ValueError("Worker result error differs from status")
                            if attempt.status != "failed" and not attempt.version:
                                raise ValueError("Worker result has no engine version")
                            validate_job_elements(tool, attempt.status, item["elements"])
                            elements = item["elements"]
                            if tool == "PaddleOCR-VL" and not visual_result_in_scope(elements, job):
                                attempt = attempt.model_copy(update={"status": "failed", "error": "visual_result_scope_mismatch"})
                                elements = []
                            if attempt.compute_device in {"cpu", "cuda"}:
                                record(f"{tool}_{attempt.compute_device}_jobs")
                                if attempt.peak_working_set_bytes is not None:
                                    record(f"{tool}_{attempt.compute_device}_peak_ram_bytes",
                                           attempt.peak_working_set_bytes)
                            validated[key] = attempt, elements
                        reports.update(validated)
                        if checkpoint is not None and model_fp is not None:
                            checkpoint_started = perf_counter()
                            checkpoint.save_batch(
                                phase, tool, batch, validated, model_fp=model_fp,
                                model_fp_components=model_fp_components.get(tool),
                            )
                            checkpoint_ms = (perf_counter() - checkpoint_started) * 1000
                            for job, timing in zip(batch, timings):
                                timing["checkpoint_batch_ms"] = checkpoint_ms
                                timing["checkpointed"] = validated[job["key"]][0].status in {"extracted", "blank"}
                        for job, timing in zip(batch, timings):
                            timing["status"] = validated[job["key"]][0].status
                        if tool == "PaddleOCR-VL":
                            reason = next(iter(validated.values()))[0].error
                            if reason in VISUAL_UNAVAILABLE | VISUAL_DEFERRED:
                                for job in remaining_jobs[start+len(batch):]:
                                    reports[job["key"]] = Attempt(
                                        tool=tool, status="failed", error=reason, scope_id=job["key"],
                                        scope_bbox=job["bbox"], input_artifact_sha256=job["artifact"]["sha256"],
                                        dispatched=False,
                                    ), []
                                break
                    except (ExtractionError, KeyError, TypeError, ValueError) as exc:
                        last_failed = True
                        available_bytes = None
                        error = str(exc) if isinstance(exc, ExtractionError) else "invalid_extraction_worker_result"
                        for timing in timings:
                            elapsed_ms = (perf_counter() - started) * 1000
                            timing.update(status="failed", batch_wall_ms=elapsed_ms,
                                          timeout_ms=elapsed_ms if error == "extraction_worker_timeout" else None)
                        if error == "extraction_worker_timeout" and len(batch) > 1:
                            # No worker acknowledgement means no result can be trusted.
                            # Replay this unacknowledged range as individually checkpointed jobs.
                            isolate_until = start + len(batch)
                            record("extraction_timeout_jobs_isolated", len(batch))
                            continue
                        for job in batch:
                            reports[job["key"]] = Attempt(tool=tool, status="failed", error=error,
                                                          scope_id=job["key"], scope_bbox=job.get("bbox"),
                                                          input_artifact_sha256=job.get("artifact", {}).get("sha256")), []
                    start += len(batch)
            finally:
                _WORKER_SETTINGS.reset(settings_token)
                _ACTIVE_WORKER_SESSION.reset(token)
    return reports


def region_scope(page, region):
    padding = REGION_PADDING.get(region.kind, 0)
    x0, y0, x1, y1 = region.bbox
    return intersection((x0-padding, y0-padding, x1+padding, y1+padding), page.source_box) or region.bbox


def choose_region_artifact(page, region, parent, scope):
    crop = next((item for item in page.artifacts if item.name == region.crop), None)
    if crop is None or crop.operations != [*parent.operations, "crop"]:
        return None
    e, f = crop.source_to_image[4:]
    if crop.source_to_image[:4] != parent.source_to_image[:4]:
        return None
    offsets = (parent.source_to_image[4]-e, parent.source_to_image[5]-f)
    if (any(delta < 0 or abs(delta-round(delta)) > .001 for delta in offsets)
            or round(offsets[0]) + crop.width > parent.width
            or round(offsets[1]) + crop.height > parent.height):
        return None
    x0, y0, x1, y1 = pixel_bounds(scope, parent.model_dump())
    dx, dy = map(round, offsets)
    if not (0 <= x0-dx < x1-dx <= crop.width and 0 <= y0-dy < y1-dy <= crop.height):
        return None
    return crop


def visual_scope(page, region, padding):
    """Expand context up to the nearest neighboring content without combining figures."""
    x0, y0, x1, y1 = region.bbox
    left, top, right, bottom = intersection((x0-padding, y0-padding, x1+padding, y1+padding), page.source_box)
    for neighbor in page.regions:
        if (neighbor.region_id == region.region_id or neighbor.kind == "text"
                or getattr(neighbor, "visual_classification", None) == "decorative"):
            continue
        a, b, c, d = neighbor.bbox
        if not intersection((left, top, right, bottom), neighbor.bbox):
            continue
        if c <= x0:
            left = max(left, c)
        elif a >= x1:
            right = min(right, a)
        elif d <= y0:
            top = max(top, d)
        elif b >= y1:
            bottom = min(bottom, b)
        else:
            return region.bbox
    return left, top, right, bottom


def visual_job(page, region, parent, *, region_crops):
    scope = visual_scope(page, region, REGION_PADDING["chart_or_figure"])
    crop = choose_region_artifact(page, region, parent, scope) if region_crops else None
    job = dict(key=region.region_id, region=region.region_id, page_number=page.page_number,
               bbox=scope, figure_bbox=region.bbox, artifact=(crop or parent).model_dump(mode="json"),
               visual_classification=getattr(region, "visual_classification", None))
    wider = visual_scope(page, region, 2 * REGION_PADDING["chart_or_figure"])
    if wider != scope:
        job["visual_wider_scope"] = dict(job, bbox=wider, artifact=parent.model_dump(mode="json"), visual_context_retry=True)
    return job


def classify_unknown_region(page, region, *, probe_count):
    """Route only plausible, not-yet-covered unknown regions to a bounded OCR probe."""
    if region.visual_classification == "decorative":
        return "preserved", "decorative_region"
    box = region.bbox
    if not box or area(box) <= 0 or not page.source_box:
        return "blocked", "unknown_region_geometry_unavailable"
    page_area = area(page.source_box)
    if page_area <= 0 or area(box) / page_area > .92:
        return "blocked", "unknown_region_scope_too_broad"
    native = [item for item in page.regions if item.kind == "text" and item.bbox
              and area(item.bbox) > 0 and area(intersection(item.bbox, box) or (0, 0, 0, 0))
              >= .98 * area(box)]
    if native:
        return "preserved", "unknown_region_covered_by_source_text"
    if probe_count >= UNKNOWN_REGION_PROBE_LIMIT:
        return "blocked", "unknown_region_probe_limit"
    if region.visual_classification in {"chart", "diagram"}:
        return "visual", "classified_visual_region"
    return "ocr", "unknown_region_classification_probe"


def unknown_probe_agreement(elements):
    """Mark independently agreeing OCR lines; return false on gaps or conflict."""
    paddle = [item for item in elements if item.label == "ocr_line" and ":PaddleOCR:" in item.element_id]
    tess = [item for item in elements if item.label in {"ocr_word", "ocr_line"} and ":Tesseract:" in item.element_id]
    if not paddle or not tess:
        return False
    if any(not item.raw_text or not item.raw_text.strip() or not area(item.bbox) for item in (*paddle, *tess)):
        return False

    def norm(value):
        return " ".join(value.casefold().split())

    def ordered_pair(left, right):
        if left.bbox[2] <= right.bbox[0] + 1:
            return True
        if left.label != "ocr_word" or right.label != "ocr_word":
            return False
        # Tesseract word bounds can overlap at glyph edges. Require its own line
        # and emission order to corroborate two spatially distinct word centers.
        line_key = tuple(left.attributes.get(key) for key in ("block", "paragraph", "line"))
        if (not all(isinstance(value, int) and value > 0 for value in line_key)
                or line_key != tuple(right.attributes.get(key) for key in ("block", "paragraph", "line"))):
            return False
        left_index = left.element_id.rsplit(":", 1)[1]
        right_index = right.element_id.rsplit(":", 1)[1]
        return (left_index.isdecimal() and right_index.isdecimal() and int(left_index) + 1 == int(right_index)
                and (left.bbox[0] + left.bbox[2]) / 2 < right.bbox[0]
                and left.bbox[2] < (right.bbox[0] + right.bbox[2]) / 2)

    def complete_agreement(lines, fragments):
        by_scope = defaultdict(list)
        for item in fragments:
            by_scope[item.element_id.rsplit(":", 2)[0]].append(item)
        matched = set()
        agreement = []
        for line in lines:
            candidates = [item for item in by_scope[line.element_id.rsplit(":", 2)[0]]
                          if area(intersection(line.bbox, item.bbox))
                          >= .65 * area(item.bbox)
                          and line.bbox[1] <= (item.bbox[1] + item.bbox[3]) / 2 <= line.bbox[3]]
            candidates.sort(key=lambda item: item.bbox[0])
            if (not candidates or norm(" ".join(item.raw_text for item in candidates)) != norm(line.raw_text)
                    or any(item.element_id in matched for item in candidates)
                    or not all(ordered_pair(a, b) for a, b in zip(candidates, candidates[1:]))):
                return []
            matched.update(item.element_id for item in candidates)
            agreement.append((line, candidates))
        return agreement if len(matched) == len(fragments) else []

    agreement = complete_agreement(paddle, tess)
    if not agreement and all(item.label == "ocr_line" for item in tess):
        agreement = complete_agreement(tess, paddle)
    if not agreement:
        return False
    for first, candidates in agreement:
        first.attributes["independent_ocr_match"] = candidates[0].element_id
        first.attributes["independent_ocr_readings"] = [item.element_id for item in candidates]
        first.attributes["verification_state"] = "independently_verified"
        for item in candidates:
            item.attributes["independent_ocr_match"] = first.element_id
            item.attributes["verification_state"] = "independently_verified"
            item.supporting = True
    return True


def finish_unknown_probe(record):
    attempts = defaultdict(dict)
    for attempt in record.attempts:
        attempts[attempt.scope_id][attempt.tool] = attempt
    for pair in attempts.values():
        paddle, tess = pair.get("PaddleOCR"), pair.get("Tesseract")
        if (not paddle or not tess or not paddle.scope_id or not paddle.scope_bbox
                or paddle.scope_bbox != tess.scope_bbox
                or paddle.status != tess.status or paddle.status not in {"extracted", "blank"}
                or paddle.error or tess.error or not paddle.input_artifact_sha256
                or paddle.input_artifact_sha256 != tess.input_artifact_sha256):
            break
    else:
        # Blank scopes need no text match. Every extracted scope needs readings from both tools.
        observed = defaultdict(set)
        for item in record.elements:
            if item.label in {"ocr_line", "ocr_word"}:
                scope, _, tool = item.element_id.rpartition(":")[0].rpartition(":")
                observed[scope].add(tool)
        expected = {scope: {"PaddleOCR", "Tesseract"} for scope, pair in attempts.items()
                    if pair["PaddleOCR"].status == "extracted"}
        if expected and observed == expected and unknown_probe_agreement(record.elements):
            record.status, record.reason = "extracted", "verified_unknown_region_ocr_agreement"
            return
    record.status = "failed"
    record.reason = next((attempt.error for attempt in record.attempts
                          if attempt.tool in {"PaddleOCR", "Tesseract"} and attempt.error),
                         "unknown_region_independent_conflict")
    if "independent_ocr_conflict_or_incomplete" not in record.uncertainty:
        record.uncertainty.append("independent_ocr_conflict_or_incomplete")


def plan_jobs(analysis, *, enable_visual=False, region_crops=True):
    pages = {}
    pending = defaultdict(list)
    for page in analysis.pages:
        records = {}
        pages[page.page_id] = records
        unknown_probes = 0
        if page.status != "analyzed" or page.content == "blank":
            records[page.page_id] = ExtractionRegion(
                region_id=page.page_id, bbox=page.source_box,
                status="blank" if page.status == "analyzed" else "failed",
                reason=page.error or "blank_page_observed",
            )
        if page.status == "analyzed" and page.native_characters and page.content != "blank":
            records[page.page_id] = ExtractionRegion(
                region_id=page.page_id, bbox=page.source_box, planned_tool="PyMuPDF",
                status="failed", reason="native_text_pending",
            )
            figures = [r for r in page.regions if r.kind in {"chart_or_figure", "image", "unknown"}]
            native_regions = [dict(id=r.region_id, bbox=r.bbox, kind=r.kind) for r in page.regions
                              if (page.content == "native_text" and r.kind == "table"
                                  and "intersecting_vector_grid_candidate" in r.uncertainty
                                  or r.kind == "chart_or_figure")]
            pending["PyMuPDF"].append(dict(key=page.page_id, region=page.page_id, page_number=page.page_number,
                                           figure_boxes=[r.bbox for r in figures if r.kind == "chart_or_figure"],
                                           native_regions=native_regions))
        table_scopes = {}
        for region in page.regions:
            if region.kind == "table":
                table_scopes[region.region_id] = region_scope(page, region)
        previous_images = []
        for region in page.regions:
            classification = getattr(region, "visual_classification", None)
            kind = region.kind
            unknown_route = None
            if kind == "unknown":
                unknown_route, unknown_reason = classify_unknown_region(
                    page, region, probe_count=unknown_probes,
                )
                if unknown_route == "ocr":
                    unknown_probes += 1
            record = ExtractionRegion(region_id=region.region_id, bbox=region.bbox,
                                      planned_tool=region.plan.primary, status="failed",
                                      reason="required_region_pending", uncertainty=region.uncertainty.copy())
            records[region.region_id] = record
            if page.status != "analyzed":
                record.reason = page.error or "page_inaccessible"
                continue
            if region.kind in {"image", "chart_or_figure", "unknown"}:
                source_image = next((a for a in page.artifacts if a.name == region.crop), None)
                source_image = source_image or choose_artifact(page)
                record.elements.append(SourceElement(
                    element_id=f"{region.region_id}:source", kind=region.kind, bbox=region.bbox,
                    attributes={**({"analysis_artifact": source_image.model_dump(mode="json")} if source_image else {}),
                                **({"visual_classification": classification} if classification else {})},
                    supporting=classification == "decorative",
                ))
            if classification == "decorative":
                record.status, record.reason, record.visual_outcome = "preserved", "decorative_vector_preserved", "unscheduled"
                continue
            if region.kind == "unknown":
                if unknown_route == "preserved":
                    record.status, record.reason, record.visual_outcome = "preserved", unknown_reason, "unscheduled"
                    continue
                if unknown_route == "visual":
                    if enable_visual and (parent := choose_artifact(page)):
                        record.planned_tool = "PaddleOCR-VL"
                        record.reason, record.visual_outcome = unknown_reason, None
                        pending["PaddleOCR-VL"].append(visual_job(page, region, parent, region_crops=region_crops))
                    else:
                        record.status, record.reason = "blocked", "classified_visual_extractor_unavailable"
                        record.visual_outcome = "unavailable"
                    continue
                if unknown_route != "ocr":
                    record.status, record.reason, record.visual_outcome = "blocked", unknown_reason, "unscheduled"
                    continue
                kind = "image"
                record.planned_tool = "PaddleOCR"
                record.reason = unknown_reason
            if region.plan.availability == "blocked" and region.kind != "unknown":
                record.status = "blocked"
                record.reason = "paddleocr_vl_unavailable" if region.plan.primary == "PaddleOCR-VL" else "unclassified_region"
                record.visual_outcome = "unavailable" if region.plan.primary == "PaddleOCR-VL" else "unscheduled"
                if enable_visual and region.plan.primary == "PaddleOCR-VL" and region.kind == "chart_or_figure":
                    if parent := choose_artifact(page):
                        record.reason, record.visual_outcome = "visual_inference_pending", None
                        pending["PaddleOCR-VL"].append(visual_job(page, region, parent, region_crops=region_crops))
                    else:
                        record.reason, record.visual_outcome = "required_visual_image_unavailable", "unscheduled"
                continue
            if kind == "text":
                continue
            if kind not in {"table", "image"}:
                record.status, record.reason = "blocked", "unhandled_region_plan"
                continue
            parent = choose_artifact(page)
            crop = choose_region_artifact(page, region, parent, region.bbox) if kind == "image" and parent else None
            artifact = (crop or parent) if kind == "image" else choose_artifact(page, table=True)
            artifact = artifact or parent
            if artifact is None:
                record.reason = "required_image_unavailable"
                continue
            if kind == "table":
                vector = "intersecting_vector_grid_candidate" in region.uncertainty
                simple_native_grid = (vector and page.content == "native_text" and
                                      any(r.kind == "text" and r.bbox[3] < region.bbox[1]
                                          for r in page.regions) and
                                      sum(r.kind == "table" for r in page.regions) == 1 and
                                      sum(r.kind == "text" and area(intersection(r.bbox, region.bbox)) >= .98 * area(r.bbox)
                                          for r in page.regions) == 2)
                tool = ("PP-StructureV3" if simple_native_grid else
                        "Docling" if vector and region.plan.alternative == "Docling" else region.plan.primary)
                if tool not in {"PP-StructureV3", "Docling"}:
                    record.reason = "invalid_table_plan"
                    continue
                record.reason = ("compact_native_grid_structure" if simple_native_grid else
                                 "vector_table_docling" if vector else "raster_table_structure")
                boxes = [table_scopes[region.region_id]]
            else:
                tool = "PaddleOCR"
                boxes = [region.bbox]
                for covered in chain(table_scopes.values(), previous_images):
                    boxes = [piece for box in boxes for piece in subtract(box, covered)]
                    if not boxes:
                        break
                    if len(boxes) > 48:
                        record.reason = "overlap_partition_limit"
                        boxes = None
                        break
                previous_images.append(region.bbox)
                if boxes is None:
                    continue
                if not boxes:
                    record.status, record.reason = "preserved", "covered_by_other_image_or_table_region"
                    continue
                if region.kind != "unknown":
                    record.reason = "ocr_uncovered_raster_segments"
            for index, box in enumerate(boxes, 1):
                job = dict(key=f"{region.region_id}:{index}", region=region.region_id, page_number=page.page_number,
                           bbox=box, artifact=artifact.model_dump(mode="json"))
                if region.kind == "unknown":
                    job["unknown_region_probe"] = True
                if kind == "table":
                    job["table_bbox"] = region.bbox
                    if region.rotation_degrees is not None:
                        job["orientation_correction_degrees"] = region.rotation_degrees
                    if region_crops and len(table_scopes) == 1 and box != page.source_box:
                        job["full_page"] = dict(job, bbox=page.source_box, output_scope=box)
                crop = choose_region_artifact(page, region, artifact, box) if region_crops else None
                if crop is not None:
                    if (kind == "image" and len(boxes) == 1 and not table_scopes
                            and sum(r.kind == "image" for r in page.regions) == 1):
                        job["full_page"] = dict(job, bbox=page.source_box, output_scope=box)
                    job = dict(job, artifact=crop.model_dump(mode="json"), parent_artifact=artifact.model_dump(mode="json"))
                pending[tool].append(job)
        if page.status == "analyzed" and page.content == "unknown" and page.source_box and page.ink_fraction:
            # Vector outlines may carry readable text without a native text layer or image object.
            # Keep ambiguous graphics as separate evidence and delegate only the uncovered raster text.
            key = f"{page.page_id}:vector-text"
            boxes = [page.source_box]
            reason = "vector_text_ocr_pending"
            for covered in chain(table_scopes.values(), previous_images):
                boxes = [piece for box in boxes for piece in subtract(box, covered)]
                if not boxes:
                    break
                if len(boxes) > 48:
                    reason, boxes = "vector_text_partition_limit", []
                    break
            if boxes or reason == "vector_text_partition_limit":
                artifact = choose_artifact(page)
                records[key] = ExtractionRegion(
                    region_id=key, bbox=page.source_box, planned_tool="PaddleOCR", status="failed",
                    reason=reason if artifact else "required_image_unavailable",
                )
                if artifact:
                    for index, box in enumerate(boxes, 1):
                        pending["PaddleOCR"].append(dict(key=f"{key}:{index}", region=key,
                            page_number=page.page_number, bbox=box, artifact=artifact.model_dump(mode="json")))
        if {"observation_limit_reached", "region_limit_reached"}.intersection(page.uncertainty):
            coverage_id = f"{page.page_id}:coverage"
            records[coverage_id] = ExtractionRegion(
                region_id=coverage_id, bbox=page.source_box, status="failed", reason="analysis_region_census_limited",
            )
        if not records:
            records[page.page_id] = ExtractionRegion(
                region_id=page.page_id, bbox=page.source_box, status="blocked", reason="no_usable_region_plan",
            )
    return pages, pending


def table_geometry_error(table, correction=None):
    cells = table.get("cells", [])
    if table.get("attributes", {}).get("ruled_grid_conflict"):
        return "structured_table_conflicts_with_ruled_grid"
    if not table.get("bbox") or not cells or any(not c.get("bbox") for c in cells):
        return "table_source_coordinates_incomplete"
    rows = defaultdict(list)
    for cell in cells:
        rows[cell["attributes"]["row"]].append(cell)
    directions = set()
    from math import cos, radians, sin

    angle = radians(correction or 0)
    for row in rows.values():
        ordered = sorted(row, key=lambda cell: cell["attributes"]["column"])
        centers = [((cell["bbox"][0]+cell["bbox"][2])*cos(angle)
                    + (cell["bbox"][1]+cell["bbox"][3])*sin(angle))/2 for cell in ordered]
        directions.update(1 if right > left else -1 for left, right in zip(centers, centers[1:])
                          if abs(right-left) > 2)
    if len(directions) > 1:
        return "table_column_order_conflicts_with_source"
    return None


def cardinal_table_correction(table):
    """Propose a quarter-turn only when both source axes independently agree."""
    rows, columns = defaultdict(list), defaultdict(list)
    for cell in table.cells:
        if cell.bbox and cell.attributes.get("row_span") == cell.attributes.get("column_span") == 1:
            x0, y0, x1, y1 = cell.bbox
            row, column = cell.attributes["row"], cell.attributes["column"]
            x, y = (x0+x1)/2, (y0+y1)/2
            rows[row].append((column, x, y))
            columns[column].append((row, x, y))

    def votes(groups, axis):
        changes = []
        for items in groups.values():
            ordered = sorted(items)
            for left, right in zip(ordered, ordered[1:]):
                main, cross = right[axis]-left[axis], right[3-axis]-left[3-axis]
                if abs(main) > 5 and abs(main) >= 3*abs(cross):
                    changes.append(1 if main > 0 else -1)
        if len(changes) >= 4 and abs(sum(changes)) >= .8 * len(changes):
            return 1 if sum(changes) > 0 else -1
        return None

    across, down = votes(rows, 2), votes(columns, 1)
    return across * 90 if across and down == -across else None


def _table_direction(table):
    """Only classify strong edge-label and header-band agreement."""
    import re
    cells = [(c.attributes["row"], c.attributes["column"], c.raw_text.strip())
             for c in table.cells if (c.raw_text or "").strip()]
    if not cells:
        return 0
    last = max(r for r, _, _ in cells)
    right = max(col for _, col, _ in cells)
    if last < 4 or right < 3:
        return 0
    words = [(r, col) for r, col, text in cells if re.search(r"[^\W\d_]{3}", text)]
    numbers = [(r, col) for r, col, text in cells if re.fullmatch(r"[\d,().+\-−\s]+", text)
               and any(x.isdigit() for x in text)]
    def strong(edge, top):
        labels = {r for r, col in words if col == edge}
        band = lambda r: r <= 1 if top else r >= last - 1
        return (len(labels) >= 4 and len({col for r,col in words if band(r) and col != edge}) >= 3
                and len({r for r,col in numbers if r in labels and not band(r)}) >= 3)
    return int(strong(0, True)) - int(strong(right, False))


def opposite_table_jobs(records, jobs):
    pending = {}
    missing = {}
    for tool in ("PP-StructureV3", "Docling"):
        for job in jobs.get(tool, []):
            region = job["region"]
            record = records[region]
            tables = [e for e in record.elements if e.kind == "table" and not e.supporting]
            if region in pending or not job.get("table_bbox"):
                continue
            if not tables:
                angle = job.get("orientation_correction_degrees")
                if angle in (-90, 90) and record.attempts:
                    missing.setdefault(region, dict(job, key=job["key"] + ":opposite:rotate:alternate",
                                                   artifact=job.get("parent_artifact") or job["artifact"],
                                                   full_page=None, orientation_correction_degrees=-angle))
                continue
            if len(tables) != 1:
                continue
            table = tables[0]
            angle = table.attributes.get("orientation_correction_degrees")
            if angle not in (-90, 90) or not table.element_id.startswith(job["key"] + ":"):
                continue
            if _table_direction(table) != -1:
                continue
            pending[region] = dict(job, key=job["key"] + ":opposite:rotate:alternate",
                                   artifact=job.get("parent_artifact") or job["artifact"],
                                   full_page=None, orientation_correction_degrees=-angle)
    pending.update(list(missing.items())[:SIDEWAYS_TABLE_RETRY_LIMIT])
    return {"Docling": list(pending.values())} if pending else {}


def reconcile_opposite(report, records, pending):
    for job in pending["Docling"]:
        region = records[job["region"]]
        previous = [e for e in region.elements if e.kind=="table" and not e.supporting]
        start = len(region.elements)
        materialize(report, records, {"Docling":[job]}, fallback=True)
        added = region.elements[start:]
        tables = [e for e in added if e.kind=="table" and not e.supporting]
        if (len(previous)==len(tables)==1 and _table_direction(tables[0])==1
                and area(previous[0].bbox)>0
                and area(intersection(previous[0].bbox,tables[0].bbox)) >= .8*area(previous[0].bbox)):
            previous[0].supporting=True
        elif (not previous and len(tables) == 1 and _table_direction(tables[0]) == 1
              and cardinal_table_correction(tables[0]) == job["orientation_correction_degrees"]):
            region.status, region.reason = "extracted", "rotated_table_recovered"
        else:
            for e in added:
                e.supporting=True


def rotated_table_jobs(records, pending):
    jobs = []
    for tool in ("PP-StructureV3", "Docling"):
        for job in pending.get(tool, []):
            record = records[job["region"]]
            tables = [e for e in record.elements if e.kind == "table"]
            if (not tables or any(not table.supporting for table in tables)
                    or "table_column_order_conflicts_with_source" not in record.uncertainty):
                continue
            inferred = {angle for table in tables if (angle := cardinal_table_correction(table)) is not None}
            if len(inferred) == 1:
                angle = inferred.pop()
                planned = job.get("orientation_correction_degrees")
                # Page geometry may identify an axis without the direction of reading.
                # Change a planned quarter-turn only when failed cell geometry attests
                # the opposite direction and the same orientation has not been tried.
                if planned is None or (abs(planned) == 90 and planned != angle):
                    jobs.append({**job, "key": job["key"] + ":rotate", "full_page": None,
                                 "orientation_correction_degrees": angle})
    return {"PP-StructureV3": jobs[:12]} if jobs else {}


def rotated_table_alternates(records, pending):
    """Preserve the rectification when the primary table worker fails."""
    jobs = [{**job, "key": job["key"] + ":alternate"}
            for job in pending.get("PP-StructureV3", [])
            if not any(e.kind == "table" and not e.supporting for e in records[job["region"]].elements)]
    return {"Docling": jobs} if jobs else {}


def sideways_probe_table_jobs(analysis, pages):
    """Bound a table retry to unknown regions with a strong sideways OCR pattern."""
    jobs = []
    for page in analysis.pages:
        artifact = choose_artifact(page, table=True)
        if not artifact:
            continue
        for region in pages[page.page_id].values():
            if region.reason != "unknown_region_classification_probe" or len(region.attempts) != 2:
                continue
            first, second = region.attempts
            if (first.tool != "PaddleOCR" or second.tool != "Tesseract"
                    or first.status != second.status or first.status != "extracted"
                    or first.error or second.error or not first.scope_id or first.scope_id != second.scope_id
                    or first.scope_bbox != region.bbox or second.scope_bbox != region.bbox
                    or not first.input_artifact_sha256 or first.input_artifact_sha256 != second.input_artifact_sha256):
                continue
            lines = [e for e in region.elements if e.label == "ocr_line" and e.bbox
                     and e.element_id.startswith(first.scope_id + ":PaddleOCR:")
                     and len((e.raw_text or "").strip()) >= 4]
            vertical = [e for e in lines if e.bbox[3]-e.bbox[1] > 1.35*(e.bbox[2]-e.bbox[0])]
            if len(vertical) < max(8, .8 * len(lines)) or sum(
                    sum(c.isdigit() for c in e.raw_text) >= 3 for e in vertical) < 6:
                continue
            jobs.append(dict(key=region.region_id + ":quarter-turn:rotate:alternate", region=region.region_id,
                             page_number=page.page_number, bbox=region.bbox, table_bbox=region.bbox,
                             artifact=artifact.model_dump(mode="json"), orientation_correction_degrees=-90))
            if len(jobs) == SIDEWAYS_TABLE_RETRY_LIMIT:
                return jobs
    return jobs


def reconcile_sideways_probe_tables(report, records, jobs):
    retry = []
    for job in jobs:
        region = records[job["region"]]
        start = len(region.elements)
        materialize(report, records, {"Docling": [job]}, fallback=True)
        added = region.elements[start:]
        tables = [e for e in added if e.kind == "table" and not e.supporting]
        angle = job["orientation_correction_degrees"]
        if (len(tables) == 1 and cardinal_table_correction(tables[0]) == angle
                and _table_direction(tables[0]) == 1):
            region.status, region.reason = "extracted", "rotated_table_recovered"
        else:
            for element in added:
                element.supporting = True
            if angle == -90:
                retry.append(dict(job, key=job["key"] + ":opposite:rotate:alternate",
                                  orientation_correction_degrees=90))
    return retry


def run_sideways_probe_tables(analysis, pages, stage, timeout, **worker_options):
    jobs = sideways_probe_table_jobs(analysis, pages)
    records = {job["region"]: pages[analysis.pages[job["page_number"] - 1].page_id][job["region"]] for job in jobs}
    for phase in ("quarter-turn-table", "quarter-turn-opposite"):
        if not jobs:
            break
        readings = run_jobs(stage, {"Docling": jobs}, analysis.sha256, timeout, phase=phase, **worker_options)
        jobs = reconcile_sideways_probe_tables(readings, records, jobs)


def revalidate_probe_pages(previous, analysis, stage, timeout, **worker_options):
    """Reapply the current probe gates to compatible raw readings without repeating OCR."""
    pages = {page.page_id: {region.region_id: region for region in page.regions} for page in previous.pages}
    candidates = []
    for page in previous.pages:
        for region in page.regions:
            if region.status == "failed" and region.reason == "unknown_region_independent_conflict":
                region.reason = "unknown_region_classification_probe"
                region.uncertainty = [issue for issue in region.uncertainty
                                      if issue != "independent_ocr_conflict_or_incomplete"]
                candidates.append(region)
    run_sideways_probe_tables(analysis, pages, stage, timeout, **worker_options)
    for region in candidates:
        if region.reason == "unknown_region_classification_probe":
            finish_unknown_probe(region)
    for page in previous.pages:
        if page.status == "partial" and all(region.status not in {"failed", "blocked"} for region in page.regions):
            page.status = "extracted"
    record("revalidated_extraction_probes", len(candidates))
    return previous.pages


def docling_wide_shadow_candidate(job, attempts):
    """Flag a wide retry following a same-region missing-table result, for measurement only."""
    return bool(job.get("output_scope") and any(
        attempt.tool == "Docling" and attempt.error == "structured_table_missing"
        for attempt in attempts
    ))


def materialize(report, records, pending, *, fallback=False):
    retry = defaultdict(list)
    for tool, jobs in pending.items():
        for job in jobs:
            attempt, raw_elements = report[job["key"]]
            # Avoid mutating worker or checkpoint results while assigning evidence roles.
            elements = [dict(element) for element in raw_elements]
            record = records[job["region"]]
            shadow = tool == "Docling" and TRACE.get() is not None and docling_wide_shadow_candidate(
                job, record.attempts,
            )
            if attempt.status == "extracted" and (scope := job.get("output_scope")):
                scoped = [e for e in elements if area(e.get("bbox"))
                          and area(intersection(e["bbox"], scope)) >= .8 * area(e["bbox"])]
                caption_refs = {ref for e in scoped if e["kind"] == "table"
                                for ref in e.get("attributes", {}).get("captions", [])}
                for element in elements:
                    if (element.get("label") == "caption" and element not in scoped
                            and element.get("attributes", {}).get("reference") in caption_refs):
                        scoped.append(dict(element, supporting=True))
                elements = scoped
                if not elements:
                    attempt = attempt.model_copy(update={"status": "empty"})
            if tool in {"Docling", "PP-StructureV3"} and attempt.status == "extracted":
                tables = [e for e in elements if e["kind"] == "table"]
                conflicts = [error for table in tables
                             if (error := table_geometry_error(table, job.get("orientation_correction_degrees")))]
                if (job.get("full_page") or job.get("output_scope")
                        or job["key"].endswith((":rotate", ":rotate:alternate"))) \
                        and (target := job.get("table_bbox")):
                    if any(area(intersection(table["bbox"], target)) < .6 * area(target)
                           for table in tables):
                        conflicts.append("structured_table_region_coverage_insufficient")
                    if len(tables) > 1:
                        conflicts.append("structured_table_region_ambiguous")
                if not tables or conflicts:
                    for table in tables:
                        table["supporting"] = True
                    error = conflicts[0] if conflicts else "structured_table_missing"
                    attempt = attempt.model_copy(update={"status": "failed", "error": error})
                    record.uncertainty.append(error)
            if shadow:
                # Failed table attempts can still contribute documentary observations.
                record_performance("docling_wide_shadow_attempts")
                record_performance("docling_wide_shadow_ms", attempt.duration_ms)
                record_performance("docling_wide_shadow_admitted_tables", int(attempt.status == "extracted"))
                record_performance("docling_wide_shadow_observations", len(elements))
            if tool == "PaddleOCR-VL" and attempt.status == "extracted":
                page_id = job["region"].rsplit(":", 1)[0]
                page_record = records.get(page_id)
                native = page_record.elements if page_record else []
                scoped = visual_result_in_scope(elements, job)
                candidates = [SourceElement.model_validate(dict(e, element_id="candidate")) for e in elements] if scoped else []
                for candidate in candidates:
                    corroborate_visual_text(candidate, native, page_id)
                for element, candidate in zip(elements, candidates):
                    element["attributes"] = candidate.attributes
                grounded = bool(candidates) and all(grounded_visual(e) for e in candidates)
                if not grounded:
                    error = "visual_relationships_unverified" if scoped else "visual_result_scope_mismatch"
                    attempt = attempt.model_copy(update={"status": "failed", "error": error})
                    if not scoped:
                        elements = []
                    elif job.get("visual_wider_scope"):
                        for element in elements:
                            element["label"] = "visual_region_candidate"
                            element["supporting"] = True
            if tool == "PaddleOCR-VL":
                record.visual_outcome = ("extracted" if attempt.status == "extracted" else
                                         "unavailable" if attempt.error in VISUAL_UNAVAILABLE else
                                         "deferred" if attempt.error in VISUAL_DEFERRED else "failed")
                record.reason = attempt.error or ("visual_inference_empty" if attempt.status == "empty" else "visual_inference_verified")
            if attempt.dispatched:
                signature = (attempt.tool, attempt.scope_id, attempt.scope_bbox, attempt.input_artifact_sha256)
                if not any((old.tool, old.scope_id, old.scope_bbox, old.input_artifact_sha256) == signature
                           for old in record.attempts):
                    record.attempts.append(attempt)
            known_element_ids = {element.element_id for element in record.elements}
            for index, data in enumerate(elements, 1):
                route = (":full-page" if job.get("output_scope") else
                         ":wider-context" if job.get("visual_context_retry") else "")
                eid = f'{job["key"]}:{tool}{route}:{index}'
                if eid in known_element_ids:
                    continue
                children = [dict(c, element_id=f"{eid}:cell:{i}") for i, c in enumerate(data.get("cells", []), 1)]
                if tool in {"PP-StructureV3", "Docling"} and job.get("orientation_correction_degrees") is not None:
                    data.setdefault("attributes", {}).update(
                        orientation_correction_degrees=job["orientation_correction_degrees"],
                        recovery_method="rotated_table_region_extraction",
                    )
                record.elements.append(SourceElement.model_validate(dict(data, element_id=eid, cells=children)))
                known_element_ids.add(eid)
            if attempt.status not in {"empty", "failed"}:
                if tool == "PaddleOCR" and job.get("unknown_region_probe") and not fallback:
                    retry["Tesseract"].append(job)
                continue
            full_page = job.get("full_page")
            if fallback:
                if full_page and tool in {"Docling", "PP-StructureV3", "Tesseract"}:
                    retry[tool].append(full_page)
                continue
            if tool == "PaddleOCR-VL":
                wider = job.get("visual_wider_scope")
                if wider and attempt.error in {None, "visual_relationships_unverified", "region_inference_failed"}:
                    retry[tool].append(wider)
                continue
            alternative = {"Docling": "PP-StructureV3", "PP-StructureV3": "Docling", "PaddleOCR": "Tesseract"}.get(tool)
            if alternative:
                alternate = dict(job)
                if parent := job.get("parent_artifact"):
                    alternate["artifact"] = parent
                if tool in {"Docling", "PP-StructureV3"} and full_page:
                    alternate["bbox"] = full_page["output_scope"]
                retry[alternative].append(alternate)
    return retry


def grounded_visual(candidate):
    return any(candidate.attributes.get(key) for key in (
        "verified_bar_rows", "verified_series_rows", "verified_directed_edges",
    ))


def bind_visual_geometry(attrs, native):
    lines = defaultdict(list)
    marks = defaultdict(list)
    for reading in native:
        if reading.bbox and not reading.attributes.get("hidden_layer"):
            if reading.label == "native_line":
                lines[tuple(reading.bbox)].append(reading.element_id)
            elif reading.label == "vector_bar_candidate":
                marks[tuple(reading.bbox)].append(reading.element_id)
    for kind, target, roles in [
        ("native_series_geometry", "verified_series_rows", ("label", "value", "series")),
        ("native_arrow_geometry", "verified_directed_edges", ("source", "target")),
    ]:
        attrs.pop(target, None)
        bound = []
        for proof in attrs.get(kind, []):
            anchors = {role: lines[tuple(proof[role+"_box"])] for role in roles}
            if len(roles) == 3:
                anchors["mark_source"] = marks[tuple(proof["mark_bbox"])]
            if any(len(ids) != 1 for ids in anchors.values()):
                break
            bound.append({**proof, **{role: ids[0] for role, ids in anchors.items()}})
        if bound and len(bound) == len(attrs[kind]):
            attrs[target] = bound
            attrs["relationship_coordinates"] = "verified_native_geometry"


def corroborate_visual_text(candidate, native, page_id):
    """Locate exact source text without assigning coordinates to inferred marks or edges."""
    attrs = candidate.attributes
    if scope := attrs.get("input_scope_bbox"):
        native = [reading for reading in native if area(reading.bbox)
                  and area(intersection(reading.bbox, scope)) >= .98 * area(reading.bbox)]
    chart = attrs.get("chart")
    if chart:
        labels = list(chart["columns"]) + [label for row in chart["rows"] for label in row]
    else:
        labels = [label for edge in attrs.get("directed_edges", ()) for label in edge]

    def normalized(value):
        return " ".join(unicodedata.normalize("NFC", value).casefold().split())

    index = defaultdict(list)
    for reading in native:
        if reading.raw_text and reading.bbox and not reading.attributes.get("hidden_layer"):
            index[normalized(reading.raw_text)].append(reading)
    references = {}
    for label in dict.fromkeys(labels):
        matches = index.get(normalized(label), ())
        if len(matches) == 1:
            source = matches[0]
            references[label] = {"status": "matched_native_text", "page_id": page_id,
                                 "source_element_id": source.element_id, "bbox": source.bbox}
        else:
            references[label] = {"status": "ambiguous_native_text" if matches else "native_text_not_located"}
    attrs["text_anchors"] = references
    attrs["relationship_coordinates"] = "unverified"
    for key in ("verified_bar_rows", "verified_series_rows", "verified_directed_edges"):
        attrs.pop(key, None)
    if attrs.get("native_series_geometry") or attrs.get("native_arrow_geometry"):
        bind_visual_geometry(attrs, native)
        return
    if not chart or len(chart["columns"]) != 2:
        return
    marks = [item for item in native if item.label == "vector_bar_candidate"
             and item.bbox and area(item.bbox)
             and area(intersection(item.bbox, candidate.bbox)) >= .99 * area(item.bbox)]
    if not 2 <= len(marks) == len(chart["rows"]) <= 32:
        return
    if max(mark.bbox[3] for mark in marks) - min(mark.bbox[3] for mark in marks) > 1:
        return
    rows = []
    by_id = {reading.element_id: reading for reading in native}

    def baseline(reference, default):
        reading = by_id[reference["source_element_id"]]
        spans = reading.attributes.get("spans", ())
        origins = {tuple(span["origin"])[1] for span in spans if span.get("origin")}
        return next(iter(origins)) if len(origins) == 1 else default

    for label, value in chart["rows"]:
        if not re.fullmatch(r"\d+(?:\.\d+)?", value):
            return
        x, y = references[label], references[value]
        if "bbox" not in x or "bbox" not in y:
            return
        xb, yb = x["bbox"], y["bbox"]
        label_y = baseline(x, xb[1])
        value_y = baseline(y, yb[3])
        matched = [mark for mark in marks if (b := mark.bbox)
                   and b[0] <= (xb[0]+xb[2])/2 <= b[2] and b[0] <= (yb[0]+yb[2])/2 <= b[2]
                   and xb[1] >= b[3]-1 and yb[3] <= b[1]+1
                   and 0 <= label_y-b[3] <= 40 and 0 <= b[1]-value_y <= 25]
        if len(matched) != 1:
            return
        rows.append({"label": x["source_element_id"], "value": y["source_element_id"],
                     "mark_bbox": matched[0].bbox, "mark_source": matched[0].element_id})
    if len({tuple(row["mark_bbox"]) for row in rows}) != len(marks):
        return
    heights_by_value = sorted((Decimal(value), row["mark_bbox"][3]-row["mark_bbox"][1])
                              for (_, value), row in zip(chart["rows"], rows, strict=True))
    if any((v1 == v2 and abs(h1-h2) > 1) or (v1 < v2 and h2-h1 <= 1)
           for (v1, h1), (v2, h2) in zip(heights_by_value, heights_by_value[1:])):
        return
    attrs["verified_bar_rows"] = rows
    attrs["relationship_coordinates"] = "vector_bar_and_native_labels"


def finish_pages(analysis, pages):
    finished = []
    for page in analysis.pages:
        entries = list(pages[page.page_id].values())
        tables = [e for record in entries for e in record.elements if e.kind == "table" and not e.supporting]
        readings_by_text = defaultdict(list)
        table_cells_by_text = defaultdict(list)
        for table in tables:
            for cell in table.cells:
                if cell.raw_text:
                    table_cells_by_text[" ".join(cell.raw_text.split())].append(cell)
        native = pages[page.page_id].get(page.page_id)
        text_regions = [r for r in page.regions if r.kind == "text"]
        native_snapshot = list(native.elements) if native and native.planned_tool == "PyMuPDF" else []
        if native and native.planned_tool == "PyMuPDF":
            relocated = False
            for element in native.elements.copy():
                if element.kind != "text":
                    continue
                candidates = [(area(intersection(element.bbox, region.bbox)), region) for region in text_regions]
                if candidates and max(score for score, _ in candidates) > 0:
                    _, best = max(candidates, key=lambda pair: pair[0])
                    native.elements.remove(element)
                    pages[page.page_id][best.region_id].elements.append(element)
                    relocated = True
            if (relocated and native.attempts and native.attempts[-1].status == "extracted"
                    and all(element.kind == "chart_or_figure" and element.label == "vector_bar_candidate"
                            and area(element.bbox) for element in native.elements)):
                native.status, native.reason = "preserved", "native_readings_assigned_to_regions"
        for record in entries:
            unknown_probe = record.reason == "unknown_region_classification_probe"
            reconcile_probe = unknown_probe and any(attempt.status == "extracted" for attempt in record.attempts)
            if reconcile_probe:
                finish_unknown_probe(record)
            observations = [e for e in record.elements if e.kind in {"text", "table"}]
            for element in observations:
                if element.kind != "text" or not element.raw_text or not area(element.bbox):
                    continue
                text = " ".join(element.raw_text.split())
                matching = [candidate for candidate in (
                    *readings_by_text.get(text, ()), *table_cells_by_text.get(text, ()),
                ) if candidate.bbox and
                    area(intersection(element.bbox, candidate.bbox)) / area(element.bbox) >= .5]
                if matching:
                    element.supporting = True
                    element.attributes["duplicate_of"] = matching[0].element_id
                elif element.label == "table_crop_ocr" and any(
                    area(intersection(element.bbox, table.bbox)) / area(element.bbox) >= .8 for table in tables
                ):
                    element.supporting = True
                    element.attributes["table_crop_evidence"] = True
                elif not element.supporting:
                    readings_by_text[text].append(element)
            if reconcile_probe:
                continue
            if record.attempts:
                by_scope = {(attempt.scope_id, attempt.tool if unknown_probe else None): attempt
                            for attempt in record.attempts}
                unsuccessful = [a for a in by_scope.values() if a.status not in {"extracted", "blank"}]
                if (unsuccessful and all(a.tool in {"PP-StructureV3", "Docling"} for a in unsuccessful)
                        and any(e.kind == "table" and not e.supporting and ":rotate:" in e.element_id
                                for e in record.elements)):
                    record.status, record.reason = "extracted", "rotated_table_recovered"
                elif not unsuccessful and observations:
                    record.status = "extracted"
                    if record.reason in {"native_text_pending", "required_region_pending"}:
                        record.reason = "extraction_observations_present"
                elif not unsuccessful and all(a.status == "blank" for a in by_scope.values()):
                    record.status, record.reason = "preserved", "uniform_raster_segments"
                elif record.status != "preserved":
                    record.status = "failed"
                    record.reason = next((a.error for a in unsuccessful if a.error), "required_content_unresolved")
            elif record.planned_tool == "PyMuPDF" and observations:
                record.status, record.reason = "extracted", "native_observations"
            if any(e.kind == "table" and not e.supporting and (e.bbox is None or any(c.bbox is None for c in e.cells))
                   for e in observations):
                record.status = "failed"
                record.uncertainty.append("table_source_coordinates_incomplete")
            visual = [e for e in record.elements if e.label == "visual_candidate"]
            for candidate in visual:
                corroborate_visual_text(candidate, native_snapshot, page.page_id)
            if visual and all(grounded_visual(item) for item in visual):
                record.status, record.reason = "extracted", ("grounded_vector_bar_relationships"
                                                  if all(e.attributes.get("verified_bar_rows") for e in visual)
                                                  else "verified_native_geometry")
            elif visual:
                record.status, record.reason = "blocked", "visual_candidate_needs_grounded_relationships"
            if record.visual_outcome in {"unavailable", "deferred"}:
                record.status = "blocked"
        status = (
            "failed" if page.status != "analyzed" else "blank" if page.content == "blank" else
            "partial" if any(e.status in {"failed", "blocked"} for e in entries) else "extracted"
        )
        finished.append(ExtractedPage(page_id=page.page_id, page_number=page.page_number, status=status, regions=entries))
    return finished


def resolve_native_jobs(stage, jobs, records, source_hash, timeout, *, checkpoint=None, model_fps=None,
                        model_fp_components=None, stage_source=None):
    """Run verified native readings first and keep every unproven model job."""
    native_jobs = {"PyMuPDF": jobs.pop("PyMuPDF")} if jobs.get("PyMuPDF") else {}
    if not native_jobs:
        return
    readings = run_jobs(stage, native_jobs, source_hash, timeout, checkpoint=checkpoint, phase="native",
                        model_fps=model_fps, model_fp_components=model_fp_components, stage_image=stage_source)
    materialize(readings, records, native_jobs)
    satisfied = set()
    for job in native_jobs["PyMuPDF"]:
        page = records[job["region"]]
        permitted = {r["id"]: r["kind"] for r in job["native_regions"]}
        for candidate in page.elements.copy():
            target = candidate.attributes.get("native_region_id")
            if target is None:
                continue
            page.elements.remove(candidate)
            if target not in permitted or target in satisfied or permitted[target] != candidate.kind:
                continue
            if candidate.kind == "chart_or_figure":
                corroborate_visual_text(candidate, page.elements, page.region_id)
                if not grounded_visual(candidate):
                    continue
            elif table_geometry_error(candidate.model_dump()):
                continue
            region = records[target]
            region.elements.append(candidate)
            region.attempts.append(page.attempts[-1].model_copy(update={"scope_id": target, "scope_bbox": region.bbox}))
            region.planned_tool = "PyMuPDF"
            region.status, region.reason = "extracted", "verified_native_geometry"
            if candidate.kind == "chart_or_figure":
                region.visual_outcome = "extracted"
            satisfied.add(target)
    for tool, items in jobs.items():
        jobs[tool] = [job for job in items if job["region"] not in satisfied]
        record("native_jobs_avoided", len(items)-len(jobs[tool]))


def verify_extraction_completeness(analysis, completed):
    if len(completed) != analysis.page_count or [p.page_number for p in completed] != list(range(1, analysis.page_count + 1)):
        raise StorageError("Incomplete extraction page census")
    expected, _ = plan_jobs(analysis)
    seen_ids = set()
    for source_page, page in zip(analysis.pages, completed, strict=True):
        regions = {region.region_id: region for region in page.regions}
        planned = expected[source_page.page_id]
        if (page.page_id != source_page.page_id or regions.keys() != planned.keys()
                or len(regions) != len(page.regions) or any(regions[key].bbox != planned[key].bbox for key in regions)):
            raise StorageError("Incomplete extraction region census or provenance")
        artifact_hashes = {artifact.sha256 for artifact in source_page.artifacts}
        for region in page.regions:
            if any(a.input_artifact_sha256 and a.input_artifact_sha256 not in artifact_hashes for a in region.attempts):
                raise StorageError("Extraction attempt refers to an unrelated artifact")
            for element in region.elements:
                if any(cell.cells for cell in element.cells):
                    raise StorageError("Invalid nested extraction cells")
                for item in (element, *element.cells):
                    if item.element_id in seen_ids:
                        raise StorageError("Duplicate extracted element identifier detected")
                    seen_ids.add(item.element_id)
            if (planned[region.region_id].reason == "analysis_region_census_limited" and region.status != "failed"):
                raise StorageError("Incomplete analysis marked complete")
            if region.status == "extracted" and (
                region.reason in {"native_text_pending", "required_region_pending"}
                or not any(e.kind in {"text", "table"} or grounded_visual(e) for e in region.elements)
            ):
                raise StorageError("Incomplete region marked extracted")
            if region.visual_outcome == "extracted" and (
                region.status != "extracted" or not any(grounded_visual(e) for e in region.elements)
            ):
                raise StorageError("Visual outcome lacks verified relationships")
        status = (
            "failed" if source_page.status != "analyzed" else "blank" if source_page.content == "blank" else
            "partial" if any(r.status in {"failed", "blocked"} for r in regions.values()) else "extracted"
        )
        if page.status != status:
            raise StorageError("Page status differs from region outcomes")


def select_checkpoint_execution_settings(
    settings, root, revision, identity,
):
    """Select a compatible CPU recovery context without changing global settings."""
    if settings.compute_device != "cuda":
        return settings

    meta_dir = root / f"ckpt-{revision[:16]}" / "meta"

    if not meta_dir.is_dir():
        return settings

    try:
        meta = json.loads(read_checked_manifest(meta_dir))
    except (StorageError, OSError, ValueError):
        return settings

    cpu_settings = settings.model_copy(
        update={"compute_device": "cpu"}
    )

    cpu_fp = extraction_config_fingerprint(
        cpu_settings,
        identity["run_id"],
        identity["document_id"],
        identity["pdf_sha256"],
        identity["analysis_sha256"],
        identity["revision"],
        EXTRACTION_REVISION,
    )

    expected = {
        "format": CHECKPOINT_FORMAT,
        "config_fingerprint": cpu_fp,
        "identity": identity,
    }

    if meta == expected:
        return cpu_settings

    return settings


class PdfExtractionService:
    def __init__(self, settings: Settings):
        self.settings = settings

    @staticmethod
    def read_published(directory, analysis, analysis_hash):
        with extraction_finalization_boundary("published_receipt_read", analysis.run_id):
            stored = read_extraction_receipt(directory)
        try:
            with extraction_finalization_boundary("published_receipt_schema_validation", analysis.run_id):
                result = ExtractedPdf.model_validate_json(stored)
        except ValidationError:
            raise StorageError("Invalid stored extraction receipt") from None
        if (result.run_id, result.document_id, result.sha256, result.analysis_sha256) != (
            analysis.run_id, analysis.document_id, analysis.sha256, analysis_hash,
        ):
            raise StorageError("Extraction provenance differs from its parent")
        verify_extraction_completeness(analysis, result.pages)
        return result

    def resumable_jobs(self, run_id, document_id, source_hash):
        """Count verified primary/native jobs without starting or modifying recovery."""
        settings = self.settings
        root = settings.processed_dir / "pdf-extraction" / run_id.hex
        check_path(root)
        if not any(root.glob("ckpt-*/meta")):
            return 0
        request = analysis_request(settings, run_id, document_id, source_hash, AnalysisOptions())
        analysis_dir = settings.processed_dir / "pdf-analysis" / run_id.hex / analysis_revision(request)
        try:
            raw = read_checked_manifest(analysis_dir)
        except FileNotFoundError:
            return 0
        analysis_hash = sha256(raw).hexdigest()
        revision = extraction_revision(settings, analysis_hash)
        identity = dict(run_id=str(run_id), document_id=str(document_id), pdf_sha256=source_hash,
                        analysis_sha256=analysis_hash, revision=revision)
        settings = select_checkpoint_execution_settings(
            settings, root, revision, identity,
        )
        config_fp = extraction_config_fingerprint(
            settings, run_id, document_id, source_hash, analysis_hash, revision, EXTRACTION_REVISION,
        )
        store = BatchCheckpointStore(root, revision, config_fp, identity)
        if not store.meta_dir.is_dir() or (root / revision).exists():
            return 0
        meta = json.loads(read_checked_manifest(store.meta_dir))
        if meta != {"format": CHECKPOINT_FORMAT, "config_fingerprint": config_fp, "identity": identity}:
            return 0
        analysis = PdfAnalysis.model_validate_json(raw)
        PdfAnalysisService.verify_identity(analysis, request)
        _, jobs = plan_jobs(analysis, enable_visual=settings.paddle_vl_enabled)
        fingerprints = {}
        count = 0
        for phase, pending in (("native", {"PyMuPDF": jobs.get("PyMuPDF", [])}), ("primary", jobs)):
            saved_tools = set()
            for batch in store.batches_dir.glob(f"{phase[0]}-*"):
                try:
                    payload = json.loads(read_checked_manifest(batch))
                    if isinstance(payload, dict) and isinstance(payload.get("tool"), str):
                        saved_tools.add(payload["tool"])
                except (StorageError, OSError, ValueError):
                    continue
            pending = {tool: group for tool, group in pending.items() if group and tool in saved_tools}
            for tool in pending.keys() - fingerprints.keys():
                _, cache = ENGINE_LOCATIONS[tool]
                _, worker_root, _ = extraction_worker_runtime(settings, tool)
                fingerprints[tool] = model_fingerprint(tool, cache, worker_root)
            count += sum(map(len, store.load_completed(phase, pending, fingerprints).values()))
        return count

    @measured(4, "stage")
    def extract(self, run_id: UUID, document_id: UUID, options: AnalysisOptions | None = None) -> ExtractedPdf:
        started = perf_counter()
        settings = self.settings
        analysis = PdfAnalysisService(settings).analyze(run_id, document_id, options)
        if not analysis.coverage_complete or not analysis.page_count or analysis.status == "held":
            raise SecurityError("PDF analysis has no admitted physical page census")
        identity = analysis_request(settings, run_id, document_id, analysis.sha256, analysis.options)
        analysis_dir = settings.processed_dir / "pdf-analysis" / run_id.hex / analysis_revision(identity)
        raw = read_checked_manifest(analysis_dir)
        if raw != analysis.model_dump_json().encode():
            raise StorageError("PDF analysis changed during extraction admission")
        analysis_hash = sha256(raw).hexdigest()
        root = settings.processed_dir / "pdf-extraction" / run_id.hex
        check_path(root)
        root.mkdir(parents=True, exist_ok=True)
        revision = extraction_revision(settings, analysis_hash)
        published = root / revision
        with open_clean_attachment_receipt(settings.originals_dir, run_id, document_id) as (source, receipt):
            if receipt.detected_type != "application/pdf" or receipt.integrity.sha256 != analysis.sha256:
                raise SecurityError("Analysis receipt does not identify the admitted PDF")
            with intake_lock(root / f"{revision}.lock"):
                check_path(published)
                if published.exists():
                    record("checkpoint_hits")
                    return self.read_published(published, analysis, analysis_hash)
                # Optional recovery safeguard.
                import os
                if os.environ.get("DOCINTEL_PAUSE_NEW_EXTRACTION") == "1":
                    raise StorageError(
                        "New extraction paused during controlled recovery"
                    )
                with intake_lock(settings.processed_dir / "pdf-analysis/.worker.lock"):
                    recovery_identity = {
                        "run_id": str(run_id),
                        "document_id": str(document_id),
                        "pdf_sha256": analysis.sha256,
                        "analysis_sha256": analysis_hash,
                        "revision": revision,
                    }
                    settings = select_checkpoint_execution_settings(
                        settings, root, revision, recovery_identity,
                    )
                    model_fps = {}
                    model_fp_components = {}
                    config_fp = extraction_config_fingerprint(
                        settings, run_id, document_id, analysis.sha256, analysis_hash, revision, EXTRACTION_REVISION,
                    )
                    checkpoint = BatchCheckpointStore(
                        root,
                        revision,
                        config_fp,
                        {
                            "run_id": str(run_id),
                            "document_id": str(document_id),
                            "pdf_sha256": analysis.sha256,
                            "analysis_sha256": analysis_hash,
                            "revision": revision,
                        },
                    )
                    checkpoint.execution_context = (
                        settings, EXTRACTION_REVISION
                    )
                    checkpoint.prepare()
                    with TemporaryDirectory(prefix=".pending-", dir=root) as pending_dir:
                        stage = Path(pending_dir)
                        staging = {"analysis_dir": analysis_dir, "image_byte_limit": analysis.options.max_artifact_bytes,
                                   "ocr_batch_size": settings.ocr_batch_size, "settings": settings,
                                   "model_fp_components": model_fp_components}
                        compatible = root / extraction_revision(
                            settings, analysis_hash, version=REVALIDATABLE_EXTRACTION_REVISION,
                        )
                        check_path(compatible)
                        if compatible.exists():
                            previous = self.read_published(compatible, analysis, analysis_hash)
                            with extraction_finalization_boundary("extraction_probe_revalidation", run_id):
                                completed = revalidate_probe_pages(
                                    previous, analysis, stage, settings.pdf_extraction_timeout_seconds,
                                    checkpoint=checkpoint, model_fps=model_fps, **staging,
                                )
                            return self.publish(stage, published, analysis, analysis_hash, completed, started)
                        pages, jobs = plan_jobs(analysis, enable_visual=settings.paddle_vl_enabled)
                        records = {key: value for page in pages.values() for key, value in page.items()}
                        staged_source = False

                        def stage_source(_):
                            nonlocal staged_source
                            if not staged_source:
                                if write_artifact(stage / "source.pdf", iter(lambda: source.read(CHUNK_SIZE), b"")) != receipt.integrity:
                                    raise SecurityError("PDF changed after scan verification")
                                staged_source = True

                        resolve_native_jobs(
                            stage, jobs, records, analysis.sha256, settings.pdf_extraction_timeout_seconds,
                            checkpoint=checkpoint, model_fps=model_fps,
                            model_fp_components=model_fp_components, stage_source=stage_source,
                        )
                        if visual := jobs.pop("PaddleOCR-VL", []):
                            pending_visual = {"PaddleOCR-VL": visual}
                            timeout = settings.pdf_extraction_timeout_seconds
                            with PersistentWorkerSession("PaddleOCR-VL", stage, analysis.sha256, timeout) as visual_session:
                                options = dict(checkpoint=checkpoint, model_fps=model_fps,
                                               visual_session=visual_session, **staging)
                                visual_results = run_jobs(stage, pending_visual, analysis.sha256, timeout, **options)
                                with extraction_finalization_boundary("visual_result_materialization", run_id):
                                    visual_retry = materialize(visual_results, records, pending_visual)
                                if visual_retry:
                                    retried = run_jobs(stage, visual_retry, analysis.sha256, timeout,
                                                       phase="fallback", **options)
                                    with extraction_finalization_boundary("visual_fallback_reconciliation", run_id):
                                        materialize(retried, records, visual_retry, fallback=True)

                        results = run_jobs(
                            stage, jobs, analysis.sha256, settings.pdf_extraction_timeout_seconds,
                            checkpoint=checkpoint, phase="primary", model_fps=model_fps, **staging,
                        )
                        with extraction_finalization_boundary("primary_result_materialization", run_id):
                            retry = materialize(results, records, jobs)
                        if retry:
                            record("fallback_jobs", sum(len(group) for group in retry.values()))
                            alternates = run_jobs(
                                stage, retry, analysis.sha256, settings.pdf_extraction_timeout_seconds,
                                checkpoint=checkpoint, phase="fallback", model_fps=model_fps, **staging,
                            )
                            with extraction_finalization_boundary("fallback_result_reconciliation", run_id):
                                wide = materialize(alternates, records, retry, fallback=True)
                            if wide:
                                record("full_page_fallback_jobs", sum(map(len, wide.values())))
                                wide_results = run_jobs(
                                    stage, wide, analysis.sha256, settings.pdf_extraction_timeout_seconds,
                                    checkpoint=checkpoint, phase="wide", model_fps=model_fps, **staging,
                                )
                                with extraction_finalization_boundary("wide_result_reconciliation", run_id):
                                    materialize(wide_results, records, wide, fallback=True)
                        if rotated := rotated_table_jobs(records, jobs):
                            rotated_results = run_jobs(
                                stage, rotated, analysis.sha256, settings.pdf_extraction_timeout_seconds,
                                checkpoint=checkpoint, phase="orientation", model_fps=model_fps, **staging,
                            )
                            with extraction_finalization_boundary("rotated_table_reconciliation", run_id):
                                materialize(rotated_results, records, rotated, fallback=True)
                            if alternate := rotated_table_alternates(records, rotated):
                                alternate_results = run_jobs(
                                    stage, alternate, analysis.sha256, settings.pdf_extraction_timeout_seconds,
                                    checkpoint=checkpoint, phase="orientation-alternate", model_fps=model_fps, **staging,
                                )
                                with extraction_finalization_boundary("rotated_table_alternate_reconciliation", run_id):
                                    materialize(alternate_results, records, alternate, fallback=True)
                        if opposite := opposite_table_jobs(records, jobs):
                            opposite_results = run_jobs(
                                stage, opposite, analysis.sha256, settings.pdf_extraction_timeout_seconds,
                                checkpoint=checkpoint, phase="opposite", model_fps=model_fps, **staging,
                            )
                            with extraction_finalization_boundary("rotated_table_alternate_reconciliation", run_id):
                                reconcile_opposite(opposite_results, records, opposite)
                        with extraction_finalization_boundary("rotated_table_reconciliation", run_id):
                            run_sideways_probe_tables(analysis, pages, stage, settings.pdf_extraction_timeout_seconds,
                                                      checkpoint=checkpoint, model_fps=model_fps, **staging)
                        with extraction_finalization_boundary("page_aggregation_duplicate_resolution", run_id):
                            completed = finish_pages(analysis, pages)
                        for page in completed:
                            for region in page.regions:
                                if region.visual_outcome:
                                    record(f"visual_regions_{region.visual_outcome}")
                        if staged_source:
                            (stage / "source.pdf").unlink()
                        result = self.publish(stage, published, analysis, analysis_hash, completed, started)
                        checkpoint.cleanup()
                        return result

    @staticmethod
    def publish(stage, published, analysis, analysis_hash, completed, started):
        run_id = analysis.run_id
        with extraction_finalization_boundary("completeness_validation", run_id):
            verify_extraction_completeness(analysis, completed)
        with extraction_finalization_boundary("receipt_schema_validation", run_id):
            result = ExtractedPdf(
                run_id=run_id, document_id=analysis.document_id, sha256=analysis.sha256,
                analysis_sha256=analysis_hash, page_count=analysis.page_count, pages=completed,
                duration_ms=(perf_counter()-started)*1000,
                status="extracted" if all(p.status in {"extracted", "blank"} for p in completed) else "partial",
            )
        with extraction_finalization_boundary("receipt_serialization", run_id):
            receipt_bytes = result.model_dump_json().encode()
        with extraction_finalization_boundary("manifest_size_and_storage", run_id):
            stage_extraction_receipt(stage, receipt_bytes)
        with extraction_finalization_boundary("atomic_receipt_publication", run_id):
            stage.rename(published)
        return result
