"""Atomic, verifiable per-batch checkpoints for resumable PDF extraction."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from app.core.exceptions import StorageError
from app.core.performance import record
from app.preprocessing.service import read_checked_manifest, stage_manifest
from app.schemas.extracted_pdf import Attempt

CHECKPOINT_FORMAT = 1
COMPLETED_STATUSES = frozenset({"extracted", "blank", "empty"})


def _encode(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def job_fingerprint(job: dict) -> str:
    artifact = job.get("artifact")
    normalized_artifact = (
        {
            "name": artifact.get("name"),
            "sha256": artifact.get("sha256"),
            "size_bytes": artifact.get("size_bytes"),
            "width": artifact.get("width"),
            "height": artifact.get("height"),
            "source_to_image": artifact.get("source_to_image"),
            "image_to_source": artifact.get("image_to_source"),
        }
        if artifact
        else None
    )
    payload = {
        "key": job["key"],
        "region": job["region"],
        "page_number": job["page_number"],
        "bbox": job.get("bbox"),
        "figure_bbox": job.get("figure_bbox"),
        "figure_boxes": job.get("figure_boxes"),
        "native_regions": job.get("native_regions"),
        "artifact": normalized_artifact,
    }
    return sha256(_encode(payload)).hexdigest()


def model_fingerprint(tool: str, cache_dir: Path) -> str:
    digest = sha256()
    digest.update(tool.encode("utf-8"))
    for code_name in ("pdf_adapters.py", "native_geometry.py", "visual_vl.py"):
        code_path = Path(__file__).with_name(code_name)
        if code_path.is_file():
            digest.update(code_name.encode("utf-8"))
            digest.update(sha256(code_path.read_bytes()).digest())
    if tool == "PaddleOCR-VL":
        # visual_vl.py bytes above already include pinned ASSETS checksums and VERSION; avoid importing cv2 in .venv.
        for rel in (
            "bin/llama-server.exe",
            "PaddleOCR-VL-1.5/PaddleOCR-VL-1.5.gguf",
            "PaddleOCR-VL-1.5-mmproj/PaddleOCR-VL-1.5-mmproj.gguf",
        ):
            asset = cache_dir / rel
            digest.update(f"{rel}:{asset.stat().st_size if asset.is_file() else 'missing'}".encode("utf-8"))
        return digest.hexdigest()
    if cache_dir.is_dir():
        markers = sorted(
            p for p in cache_dir.rglob("*")
            if p.is_file() and p.name in {
                "inference.yml", "inference.json", "inference.pdiparams",
                "config.json", "tm_config.json", "preprocessor_config.json",
                "tableformer_fast.safetensors", "model.safetensors",
                "tesseract.exe", "eng.traineddata",
            }
        )
        for item in markers:
            rel = item.relative_to(cache_dir).as_posix()
            stat = item.stat()
            digest.update(f"{rel}:{stat.st_size}".encode("utf-8"))
            if stat.st_size <= 2 * 1024 * 1024:
                digest.update(sha256(item.read_bytes()).digest())
    else:
        digest.update(b"cache-dir-absent")
    return digest.hexdigest()


def extraction_config_fingerprint(
    settings,
    run_id,
    document_id,
    pdf_sha256: str,
    analysis_sha256: str,
    revision: str,
    extraction_revision_num: int,
) -> str:
    payload = {
        "extraction_revision": extraction_revision_num,
        "run_id": str(run_id),
        "document_id": str(document_id),
        "pdf_sha256": pdf_sha256,
        "analysis_sha256": analysis_sha256,
        "revision": revision,
        "paddle_vl_enabled": bool(settings.paddle_vl_enabled),
        "compute_device": settings.compute_device,
        "ocr_batch_size": int(settings.ocr_batch_size),
        "document_workers": int(settings.document_workers),
    }
    return sha256(_encode(payload)).hexdigest()


def read_batch_checkpoint(
    batch_dir: Path,
    *,
    expected_phase: str,
    expected_config_fp: str,
    expected_model_fps: dict[str, str],
    expected_jobs_by_tool: dict[str, dict[str, dict]],
) -> tuple[str, list[tuple[str, Attempt, list]]]:
    raw = read_checked_manifest(batch_dir)
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise StorageError("Corrupted extraction batch checkpoint JSON") from exc
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise StorageError("Incompatible extraction batch checkpoint format")
    if payload.get("phase") != expected_phase:
        raise StorageError("Extraction checkpoint phase mismatch")
    if payload.get("config_fingerprint") != expected_config_fp:
        raise StorageError("Extraction checkpoint configuration mismatch")
    tool = payload.get("tool")
    if not isinstance(tool, str) or tool not in expected_jobs_by_tool:
        raise StorageError("Unexpected extraction checkpoint tool")
    if payload.get("model_fingerprint") != expected_model_fps.get(tool):
        raise StorageError("Extraction checkpoint engine or model mismatch")
    entries = payload.get("jobs")
    if not isinstance(entries, list) or not entries:
        raise StorageError("Incomplete extraction batch checkpoint")

    planned_for_tool = expected_jobs_by_tool[tool]
    recovered: list[tuple[str, Attempt, list]] = []
    seen_keys: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise StorageError("Invalid extraction checkpoint job entry")
        key = entry.get("key")
        if not isinstance(key, str) or key in seen_keys or key not in planned_for_tool:
            raise StorageError("Extraction checkpoint job mismatch or duplicate")
        seen_keys.add(key)
        planned = planned_for_tool[key]
        if entry.get("job_hash") != job_fingerprint(planned):
            raise StorageError("Stale extraction checkpoint job specification")
        expected_art_hash = (planned.get("artifact") or {}).get("sha256")
        if entry.get("artifact_sha256") != expected_art_hash:
            raise StorageError("Extraction checkpoint artifact hash mismatch")
        try:
            attempt = Attempt.model_validate(entry.get("attempt"))
        except ValidationError as exc:
            raise StorageError("Invalid extraction checkpoint attempt") from exc
        if (
            attempt.tool != tool
            or attempt.scope_id != key
            or attempt.status not in COMPLETED_STATUSES
            or attempt.error is not None
            or not attempt.version
            or attempt.input_artifact_sha256 != expected_art_hash
        ):
            raise StorageError("Extraction checkpoint attempt is incomplete or mismatched")
        elements = entry.get("elements")
        if not isinstance(elements, list) or (attempt.status == "extracted") != bool(elements):
            raise StorageError("Extraction checkpoint element coverage mismatch")
        recovered.append((key, attempt, elements))
    return tool, recovered


class BatchCheckpointStore:
    """Durable atomic checkpoint directory scoped to one extraction revision."""

    def __init__(self, root: Path, revision: str, config_fp: str, expected_meta: dict):
        self.root = root
        self.dir = root / f"ckpt-{revision[:16]}"
        self.meta_dir = self.dir / "meta"
        self.batches_dir = self.dir / "b"
        self.config_fp = config_fp
        self.expected_meta = expected_meta

    def prepare(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        for orphan in self.dir.glob(".p-*"):
            shutil.rmtree(orphan, ignore_errors=True)
        if self.batches_dir.exists():
            for orphan in self.batches_dir.glob(".p-*"):
                shutil.rmtree(orphan, ignore_errors=True)

        if self.meta_dir.exists():
            try:
                meta = json.loads(read_checked_manifest(self.meta_dir))
                if meta.get("format") != CHECKPOINT_FORMAT or meta.get("config_fingerprint") != self.config_fp or meta.get("identity") != self.expected_meta:
                    raise StorageError("Stale extraction checkpoint metadata")
            except (StorageError, ValueError, TypeError):
                record("extraction_checkpoint_rejections")
                shutil.rmtree(self.dir, ignore_errors=True)
                self.dir.mkdir(parents=True, exist_ok=True)

        self.batches_dir.mkdir(parents=True, exist_ok=True)
        if not self.meta_dir.exists():
            with TemporaryDirectory(prefix=".p-", dir=self.dir) as tmp:
                stage = Path(tmp)
                stage_manifest(
                    stage,
                    _encode({"format": CHECKPOINT_FORMAT, "config_fingerprint": self.config_fp, "identity": self.expected_meta}),
                )
                stage.rename(self.meta_dir)

    def save_batch(
        self,
        phase: str,
        tool: str,
        batch_jobs: list[dict],
        batch_reports: dict[str, tuple[Attempt, list]],
        *,
        model_fp: str,
    ) -> int:
        completed_entries = []
        for job in batch_jobs:
            key = job["key"]
            if key not in batch_reports:
                continue
            attempt, elements = batch_reports[key]
            if attempt.status not in COMPLETED_STATUSES or attempt.error is not None or not attempt.version:
                continue
            completed_entries.append(
                {
                    "key": key,
                    "job_hash": job_fingerprint(job),
                    "artifact_sha256": (job.get("artifact") or {}).get("sha256"),
                    "attempt": attempt.model_dump(mode="json"),
                    "elements": elements,
                }
            )
        if not completed_entries:
            return 0
        batch_id = sha256(_encode({"phase": phase, "tool": tool, "keys": [e["key"] for e in completed_entries]})).hexdigest()[:16]
        target = self.batches_dir / f"{phase[0]}-{batch_id}"
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        with TemporaryDirectory(prefix=".p-", dir=self.batches_dir) as tmp:
            stage = Path(tmp)
            payload = {
                "format": CHECKPOINT_FORMAT,
                "phase": phase,
                "tool": tool,
                "config_fingerprint": self.config_fp,
                "model_fingerprint": model_fp,
                "jobs": completed_entries,
            }
            stage_manifest(stage, _encode(payload))
            stage.rename(target)
        record("extraction_checkpoint_batches_saved")
        record("extraction_checkpoint_jobs_saved", len(completed_entries))
        return len(completed_entries)

    def load_completed(
        self,
        phase: str,
        pending: dict[str, list[dict]],
        model_fps: dict[str, str],
    ) -> dict[str, dict[str, tuple[Attempt, list]]]:
        if not self.batches_dir.is_dir():
            return {}
        expected_by_tool = {
            tool: {job["key"]: job for job in jobs}
            for tool, jobs in pending.items()
            if jobs
        }
        resumed: dict[str, dict[str, tuple[Attempt, list]]] = {}
        seen_global: set[tuple[str, str]] = set()
        for candidate in sorted(self.batches_dir.iterdir()):
            if not candidate.is_dir() or candidate.name.startswith(".p-"):
                continue
            if not candidate.name.startswith(f"{phase[0]}-"):
                continue
            try:
                tool, recovered = read_batch_checkpoint(
                    candidate,
                    expected_phase=phase,
                    expected_config_fp=self.config_fp,
                    expected_model_fps=model_fps,
                    expected_jobs_by_tool=expected_by_tool,
                )
                for key, _, _ in recovered:
                    if (tool, key) in seen_global:
                        raise StorageError("Duplicate extraction checkpoint across batches")
            except (StorageError, OSError, ValueError):
                record("extraction_checkpoint_rejections")
                continue
            bucket = resumed.setdefault(tool, {})
            for key, attempt, elements in recovered:
                seen_global.add((tool, key))
                bucket[key] = (attempt, elements)
        if resumed:
            record("extraction_checkpoint_jobs_resumed", sum(len(b) for b in resumed.values()))
        return resumed

    def cleanup(self) -> None:
        if self.dir.exists():
            shutil.rmtree(self.dir, ignore_errors=True)
