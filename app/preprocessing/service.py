"""Admit only published PDF attachments and atomically publish analysis receipts."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
import subprocess
from hashlib import sha256
from pathlib import Path
from time import monotonic
from uuid import UUID

import psutil
from pydantic import ValidationError

from app.core.config import PROJECT_ROOT, Settings
from app.core.exceptions import ExtractionError, SecurityError, StorageError
from app.core.performance import TRACE, measured, record
from app.core.worker_process import run_worker_process
from app.schemas.intake import Integrity
from app.preprocessing.render_batches import RenderStoragePause, render_stage_lock, require_disk_space
from app.schemas.pdf_analysis import CLASSIFIER_REVISION, RENDER_LAYOUT_REVISION, AnalysisOptions, PdfAnalysis
from app.storage.intake import (
    CHUNK_SIZE, check_path, intake_lock, open_clean_attachment_receipt, verified_artifact, write_artifact,
)

MAX_MANIFEST_BYTES = 32 * 1024**2
MAX_DERIVED_RECEIPT_BYTES = 256 * 1024**2


def analysis_clock():
    """Use Windows active uptime so standby does not consume the worker's budget."""
    if os.name == "nt":
        import ctypes

        ticks = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
            return ticks.value / 10_000_000
    return monotonic()


def completed_analysis_pages(stage):
    try:
        with (stage / "worker-progress").open("rb") as source:
            return int(source.read(12))
    except (FileNotFoundError, PermissionError, ValueError):
        return 0


def analysis_request(settings, run_id, document_id, source_hash, options):
    return {
        "version": 1, "run_id": str(run_id), "document_id": str(document_id),
        "sha256": source_hash, "options": options.model_dump(mode="json"),
        "max_pages": settings.max_document_pages, "region_crop_revision": RENDER_LAYOUT_REVISION,
        "classifier_revision": CLASSIFIER_REVISION,
    }


def analysis_revision(identity: dict) -> str:
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def read_checked_manifest(
    folder: Path,
    expected_sha256: str | None = None,
    *,
    max_bytes: int = MAX_MANIFEST_BYTES,
) -> bytes:
    data = read_result(folder / "manifest.json", max_bytes=max_bytes)
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise StorageError("Retrieval part identity mismatch")
    checksum = folder / "manifest.sha256"
    check_path(checksum)
    with checksum.open("rb") as handle:
        if handle.read(65) != digest.encode("ascii"):
            raise StorageError("Stored manifest digest differs")
    return data


def stage_manifest(stage: Path, data: bytes, *, max_bytes: int = MAX_MANIFEST_BYTES) -> None:
    if len(data) > max_bytes:
        raise StorageError("Manifest exceeds its limit")
    integrity = write_artifact(stage / "manifest.json", [data])
    write_artifact(stage / "manifest.sha256", [integrity.sha256.encode("ascii")])


@measured(None, "artifact_manifest_read")
def read_result(path: Path, *, max_bytes: int = MAX_MANIFEST_BYTES) -> bytes:
    check_path(path)
    with path.open("rb") as handle:
        data = handle.read(max_bytes + 1)
    record("artifact_manifest_read_bytes", len(data))
    if len(data) > max_bytes:
        raise StorageError("Analysis manifest exceeds its limit")
    return data


MIN_PARALLEL_VERIFY_BYTES = 1536 * 1024**2
MIN_PARALLEL_ARTIFACT_BYTES = 4 * 1024**2
VERIFY_WORKERS = 2


def verification_headroom():
    try:
        affinity = getattr(psutil.Process(), "cpu_affinity", None)
        return ((psutil.cpu_count(logical=False) or 1) >= VERIFY_WORKERS
                and (affinity is None or len(affinity()) >= VERIFY_WORKERS)
                and psutil.virtual_memory().available >= MIN_PARALLEL_VERIFY_BYTES)
    except (OSError, psutil.Error):
        return False


def verify_image(root, image):
    integrity = Integrity(sha256=image.sha256, size_bytes=image.size_bytes)
    with verified_artifact(root / image.name, integrity):
        pass


@measured(None, "artifact_verification")
def verify_images(root: Path, result: PdfAnalysis, *, parallel=False) -> None:
    """Verify files in manifest order. The caller must hold the worker slot to opt in."""
    images = [image for page in result.pages for image in page.artifacts]
    total = sum(image.size_bytes for image in images)
    # Legacy receipts used a document-wide cap. New receipts validate their exact batch
    # ledger when loaded, then read and hash every referenced artifact here.
    if getattr(result, "render_batches", None) is None and total > result.options.max_artifact_bytes:
        raise StorageError("Artifact budget exceeded")
    remaining = iter(images)
    if parallel and len(images) >= VERIFY_WORKERS and total >= MIN_PARALLEL_ARTIFACT_BYTES:
        with ExitStack() as stack:
            pool = None
            for offset in range(0, len(images) - 1, VERIFY_WORKERS):
                if not verification_headroom():
                    record("artifact_verify_resource_fallback")
                    break
                if pool is None:
                    pool = stack.enter_context(ThreadPoolExecutor(max_workers=VERIFY_WORKERS,
                                                                  thread_name_prefix="artifact-verify"))
                pending = [pool.submit(verify_image, root, next(remaining)) for _ in range(VERIFY_WORKERS)]
                try:
                    # Resolve in source order so concurrent failures are reported consistently.
                    for task in pending:
                        task.result()
                finally:
                    for task in pending:
                        task.cancel()
                record("artifact_verify_parallel_batches")
                # Worker threads have no trace context. These bytes were independently verified.
                record("artifact_verified_bytes", sum(image.size_bytes for image in images[offset:offset+VERIFY_WORKERS]))
    for image in remaining:
        verify_image(root, image)


@measured(3, "worker_wall")
def run_worker(stage: Path, request: dict, timeout: float) -> PdfAnalysis:
    venv = PROJECT_ROOT / ".venv-paddle"
    interpreter = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    script = Path(__file__).with_name("pdf_worker.py")
    env = {key: os.environ[key] for key in ("SystemRoot", "TEMP", "TMP") if key in os.environ}
    if TRACE.get() is not None:
        env["DOCINTEL_PERFORMANCE_TRACE"] = "1"
    record("worker_launch_attempts")
    try:
        returncode = run_worker_process(
            [str(interpreter), "-I", str(script)], env, stage, json.dumps(request).encode("ascii"), timeout,
            heartbeat=lambda: completed_analysis_pages(stage), total_timeout=max(1800, timeout),
            clock=analysis_clock,
        )
    except subprocess.TimeoutExpired:
        raise ExtractionError("pdf_worker_timeout") from None
    except OSError:
        raise ExtractionError("pdf_worker_unavailable") from None
    if returncode:
        error = {3: "pdf_analysis_disk_headroom", 4: "pdf_analysis_retained_budget_exceeded",
                 5: "pdf_analysis_manifest_budget_exceeded", 6: "pdf_analysis_checkpoint_invalid",
                 7: "pdf_analysis_stage_busy"}
        raise ExtractionError(error.get(returncode, "pdf_worker_failed"))
    try:
        result = PdfAnalysis.model_validate_json(read_result(stage / "worker.json"))
        if TRACE.get() is not None:
            for page in result.pages:
                if page.render_ms > 0:
                    record("render_ms", page.render_ms)
            metrics_path = stage / "worker-performance.json"
            try:
                metrics = json.loads(read_result(metrics_path))
                for key in ("png_write_bytes", "png_encode_ms", "png_write_ms", "png_artifacts"):
                    record(key, metrics.get(key))
            except (OSError, ValueError, StorageError, AttributeError):
                record("worker_metrics_unavailable")
            try:
                metrics_path.unlink(missing_ok=True)
            except OSError:
                record("worker_metrics_cleanup_errors")
        return result
    except (OSError, StorageError, ValidationError):
        raise ExtractionError("pdf_worker_invalid_result") from None


class PdfAnalysisService:
    def __init__(self, settings: Settings):
        self.settings = settings

    @measured(3, "stage")
    def analyze(
        self, run_id: UUID, document_id: UUID, options: AnalysisOptions | None = None,
    ) -> PdfAnalysis:
        options = options if options is not None else AnalysisOptions()
        settings = self.settings
        with open_clean_attachment_receipt(settings.originals_dir, run_id, document_id) as (source, receipt):
            if receipt.detected_type != "application/pdf":
                raise SecurityError("Attachment is not an admitted PDF")
            root = settings.processed_dir / "pdf-analysis" / run_id.hex
            check_path(root)
            root.mkdir(parents=True, exist_ok=True)
            identity = analysis_request(settings, run_id, document_id, receipt.integrity.sha256, options)
            revision = analysis_revision(identity)
            folder = root / revision
            with intake_lock(root / f"{revision}.lock"):
                check_path(folder)
                if folder.exists():
                    record("checkpoint_hits")
                    manifest = read_checked_manifest(folder)
                    try:
                        result = PdfAnalysis.model_validate_json(manifest)
                    except ValidationError:
                        raise StorageError("Stored analysis manifest is invalid") from None
                    self.verify_identity(result, identity)
                    verify_images(folder, result)
                    return result

                # This namespace is private until the final directory rename. Keep verified
                # batches there across attempts, including failures after the worker returns.
                with intake_lock(root.parent / ".worker.lock"):
                    stage = root / f".analysis-{revision}"
                    check_path(stage)
                    target = stage / "source.pdf"
                    draft = stage / "source-pending.pdf"
                    try:
                        with render_stage_lock(stage):
                            stage.mkdir(exist_ok=True)
                            check_path(target)
                            check_path(draft)
                            draft.unlink(missing_ok=True)
                            if not target.exists():
                                require_disk_space(stage, receipt.integrity.size_bytes)
                                verified = write_artifact(draft, iter(lambda: source.read(CHUNK_SIZE), b""))
                                if verified != receipt.integrity:
                                    raise SecurityError("PDF changed after scan verification")
                                draft.rename(target)
                            with verified_artifact(target, receipt.integrity):
                                pass
                            # An old heartbeat or report cannot describe the new child process.
                            worker_files = ("worker-progress", "worker.json", "worker-performance.json")
                            for name in worker_files:
                                path = stage / name
                                check_path(path)
                                path.unlink(missing_ok=True)
                        result = run_worker(stage, identity, settings.pdf_analysis_timeout_seconds)
                        with render_stage_lock(stage):
                            self.verify_identity(result, identity)
                            verify_images(stage, result, parallel=True)
                            data = result.model_dump_json().encode("utf-8")
                            require_disk_space(stage, len(data) + 64)
                            for name in (*worker_files, "manifest.json", "manifest.sha256"):
                                path = stage / name
                                check_path(path)
                                path.unlink(missing_ok=True)
                            stage_manifest(stage, data)
                            target.unlink()
                            stage.rename(folder)
                    except RenderStoragePause as exc:
                        raise ExtractionError(str(exc)) from None
                    return result

    @staticmethod
    def verify_identity(result: PdfAnalysis, identity: dict) -> None:
        if (
            str(result.run_id) != identity["run_id"] or str(result.document_id) != identity["document_id"]
            or result.sha256 != identity["sha256"] or result.options.model_dump(mode="json") != identity["options"]
            or (identity.get("region_crop_revision") == RENDER_LAYOUT_REVISION and result.render_batches is None)
        ):
            raise StorageError("Analysis source or configuration differs from its receipt")
