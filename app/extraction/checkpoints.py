"""Atomic, verifiable per-batch checkpoints for resumable PDF extraction."""

from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from pydantic import ValidationError

from app.core.exceptions import StorageError
from app.core.compute import effective_compute_device
from app.core.performance import record
from app.preprocessing.service import read_checked_manifest, stage_manifest
from app.schemas.extracted_pdf import Attempt, SourceElement
from app.storage.intake import check_path

CHECKPOINT_FORMAT = 2
COMPLETED_STATUSES = frozenset({"extracted", "blank"})


def _encode(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def job_fingerprint(job: dict) -> str:
    return sha256(_encode(job)).hexdigest()


def model_fingerprint(
    tool: str,
    cache_dir: Path,
    worker_env: Path | None = None,
    *,
    component_hashes: dict | None = None,
) -> str:
    """Hash engine code, installed package metadata and the actual model bytes."""
    digest = sha256(_encode(tool))

    details = {"source": {}, "environment": {}, "model": {}}

    def include(component, root, names):
        values = details.setdefault(component, {})
        for name in sorted(names):
            digest.update(_encode(name))
            path = root / name
            check_path(path.absolute())
            try:
                with path.open("rb") as handle:
                    file_hash = file_digest(handle, "sha256").digest()
                    digest.update(file_hash)
                    values[name] = file_hash.hex()
            except FileNotFoundError:
                digest.update(b"missing")
                values[name] = "missing"

    include("source", Path(__file__).parent, ("pdf_worker.py", "pdf_adapters.py", "image_geometry.py",
                                               "native_geometry.py", "ruled_table.py", "visual_vl.py"))
    if worker_env is not None:
        include("environment", worker_env, ("pyvenv.cfg",))
        packages = (worker_env / "Lib/site-packages" if (worker_env / "Lib").is_dir()
                    else next(iter(sorted(worker_env.glob("lib/python*/site-packages"))), worker_env))
        include("environment", packages,
                [p.relative_to(packages).as_posix() for p in packages.glob("*.dist-info/METADATA")])
        if tool == "Docling":
            include("environment", packages, (
                "rapidocr/models/PP-OCRv6_det_small.onnx",
                "rapidocr/models/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
                "rapidocr/models/PP-OCRv6_rec_small.onnx",
            ))
    if tool == "PaddleOCR-VL":
        include("model", cache_dir, [
            "bin/llama-server.exe",
            "PaddleOCR-VL-1.5/PaddleOCR-VL-1.5.gguf",
            "PaddleOCR-VL-1.5-mmproj/PaddleOCR-VL-1.5-mmproj.gguf",
            *(p.relative_to(cache_dir).as_posix() for p in (cache_dir / "bin").glob("*.dll")),
        ])
    elif tool != "PyMuPDF":
        roots = ([cache_dir / name for name in ("PP-OCRv5_mobile_det", "PP-OCRv5_mobile_rec")]
                 if tool == "PaddleOCR" else [cache_dir])
        include("model", cache_dir, [p.relative_to(cache_dir).as_posix() for root in roots for p in root.rglob("*")
                                      if p.is_file() and p.suffix.lower() in
                                      {".yml", ".yaml", ".json", ".pdiparams", ".safetensors", ".exe", ".dll", ".traineddata"}])
    if component_hashes is not None:
        component_hashes.clear()
        component_hashes.update(details)
    return digest.hexdigest()


def valid_visual_geometry(value, size, box):
    def coordinates(points):
        return all(type(point) in (int, float) and isfinite(point) for point in points)

    if not isinstance(value, (list, tuple)) or len(value) != size:
        return False
    if box:
        return coordinates(value) and value[0] <= value[2] and value[1] <= value[3]
    return all(isinstance(point, (list, tuple)) and len(point) == 2 and coordinates(point) for point in value)


def validate_job_elements(tool, status, elements):
    if not isinstance(elements, list) or (status == "extracted") != bool(elements):
        raise ValueError("Extraction element coverage mismatch")
    if status == "blank" and tool not in {"PaddleOCR", "Tesseract"}:
        raise ValueError("Unexpected blank extraction result")
    for element in elements:
        if not isinstance(element, dict):
            raise ValueError("Invalid extraction element")
        children = element.get("cells", [])
        if not isinstance(children, list) or any(not isinstance(cell, dict) or cell.get("cells") for cell in children):
            raise ValueError("Invalid extraction cells")
        parsed = SourceElement.model_validate(dict(
            element, element_id="validation", cells=[dict(cell, element_id="validation") for cell in children],
        ))
        if parsed.kind == "text" and (not parsed.raw_text or not parsed.raw_text.strip()):
            raise ValueError("Empty extraction text")
        if parsed.kind == "table":
            captions = parsed.attributes.get("captions", [])
            if not isinstance(captions, list) or any(not isinstance(ref, str) for ref in captions):
                raise ValueError("Invalid extraction table captions")
            if not children:
                raise ValueError("Empty extraction table")
            for cell in parsed.cells:
                if cell.kind != "text" or any(type(cell.attributes.get(key)) is not int or cell.attributes[key] < 0
                                              for key in ("row", "column")):
                    raise ValueError("Invalid extraction table cell")
        if parsed.label == "caption" and not isinstance(parsed.attributes.get("reference", ""), str):
            raise ValueError("Invalid extraction caption reference")
        if parsed.label == "visual_candidate":
            chart = parsed.attributes.get("chart")
            edges = parsed.attributes.get("directed_edges", [])
            if (parsed.kind != "chart_or_figure" or not parsed.bbox or not isinstance(edges, list)
                    or any(not isinstance(edge, list) or len(edge) != 2
                           or not all(isinstance(label, str) for label in edge) for edge in edges)):
                raise ValueError("Invalid extraction visual candidate")
            if any(key in parsed.attributes for key in ("verified_series_rows", "verified_directed_edges")):
                raise ValueError("Worker cannot assign verified visual relationships")
            for key, widths in {
                "native_series_geometry": {"label_box": 4, "value_box": 4, "series_box": 4,
                                           "mark_bbox": 4, "swatch_bbox": 4},
                "native_arrow_geometry": {"source_box": 4, "target_box": 4, "shaft": 2, "arrowhead": 3},
            }.items():
                if key not in parsed.attributes:
                    continue
                rows = parsed.attributes[key]
                if (tool != "PyMuPDF" or not isinstance(rows, list) or not 1 <= len(rows) <= 32
                        or any(not isinstance(row, dict) or set(row) != widths.keys()
                               or any(not valid_visual_geometry(row[field], width, field.endswith("_box") or field.endswith("_bbox"))
                                      for field, width in widths.items()) for row in rows)):
                    raise ValueError("Invalid native visual geometry")
            if chart is not None:
                columns = chart.get("columns") if isinstance(chart, dict) else None
                rows = chart.get("rows") if isinstance(chart, dict) else None
                if (not isinstance(columns, list) or len(columns) < 2
                        or not all(isinstance(label, str) for label in columns)
                        or not isinstance(rows, list) or not rows
                        or any(not isinstance(row, list) or len(row) != len(columns)
                               or not all(isinstance(cell, str) for cell in row) for row in rows)):
                    raise ValueError("Invalid extraction chart structure")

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
        "compute_device": effective_compute_device(settings),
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
    if tool not in expected_model_fps or payload.get("model_fingerprint") != expected_model_fps[tool]:
        raise StorageError("Extraction checkpoint engine or model mismatch")
    components = payload.get("model_fingerprint_components")
    if components is not None and (
        not isinstance(components, dict)
        or set(components) != {"source", "environment", "model"}
        or any(not isinstance(group, dict) or any(
            not isinstance(name, str) or not isinstance(value, str)
            or (value != "missing" and (len(value) != 64 or any(c not in "0123456789abcdef" for c in value)))
            for name, value in group.items()
        ) for group in components.values())
    ):
        raise StorageError("Invalid extraction checkpoint fingerprint diagnostics")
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
            or attempt.scope_bbox != (tuple(planned["bbox"]) if planned.get("bbox") is not None else None)
            or attempt.status not in COMPLETED_STATUSES
            or attempt.error is not None
            or not attempt.version
            or attempt.input_artifact_sha256 != expected_art_hash
        ):
            raise StorageError("Extraction checkpoint attempt is incomplete or mismatched")
        elements = entry.get("elements")
        try:
            validate_job_elements(tool, attempt.status, elements)
        except ValueError as exc:
            raise StorageError("Invalid extraction checkpoint elements") from exc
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
        check_path(self.root)
        check_path(self.dir)
        self.root.mkdir(parents=True, exist_ok=True)
        if self.dir.exists() and self.meta_dir.exists():
            try:
                meta = json.loads(read_checked_manifest(self.meta_dir))
                if (not isinstance(meta, dict) or meta.get("format") != CHECKPOINT_FORMAT
                        or meta.get("config_fingerprint") != self.config_fp or meta.get("identity") != self.expected_meta):
                    raise StorageError("Stale extraction checkpoint metadata")
            except (StorageError, OSError, ValueError):
                record("extraction_checkpoint_rejections")
                self._preserve_existing_directory()
        elif self.dir.exists() and any(self.dir.iterdir()):
            # An interrupted or incomplete directory is evidence too; never erase it
            # merely because it lacks a valid metadata receipt.
            self._preserve_existing_directory()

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

    def _preserve_existing_directory(self) -> Path:
        preserved = self.root / f".preserved-ckpt-{self.dir.name}-{uuid4().hex}"
        check_path(preserved)
        self.dir.rename(preserved)
        return preserved

    def save_batch(
        self,
        phase: str,
        tool: str,
        batch_jobs: list[dict],
        batch_reports: dict[str, tuple[Attempt, list]],
        *,
        model_fp: str,
        model_fp_components: dict | None = None,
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
        check_path(target)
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
                **({"model_fingerprint_components": model_fp_components}
                   if model_fp_components is not None else {}),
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
        duplicates: set[tuple[str, str]] = set()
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
            except (StorageError, OSError, ValueError):
                record("extraction_checkpoint_rejections")
                continue
            bucket = resumed.setdefault(tool, {})
            for key, attempt, elements in recovered:
                if (tool, key) in duplicates:
                    continue
                if key in bucket:
                    bucket.pop(key)
                    duplicates.add((tool, key))
                    record("extraction_checkpoint_rejections")
                else:
                    bucket[key] = (attempt, elements)
        compatible = self.recover_compatible_checkpoints(
            phase, pending, model_fps
        )

        for tool, entries in compatible.items():
            bucket = resumed.setdefault(tool, {})

            for key, result in entries.items():
                if (tool, key) in duplicates:
                    continue

                if key not in bucket:
                    bucket[key] = result

        resumed = {tool: bucket for tool, bucket in resumed.items() if bucket}
        if resumed:
            record("extraction_checkpoint_jobs_resumed", sum(len(b) for b in resumed.values()))
        return resumed

    def historical_config_compatible(self, identity, config):
        context = getattr(self, "execution_context", None)

        if context is None:
            return False

        settings, revision_num = context

        expected = extraction_config_fingerprint(
            settings,
            identity["run_id"],
            identity["document_id"],
            identity["pdf_sha256"],
            identity["analysis_sha256"],
            identity["revision"],
            revision_num,
        )

        return expected == config

    def recover_compatible_checkpoints(
        self, phase, pending, model_fps
    ):
        recovered = {}
        conflicts = set()

        expected = {
            tool: {job["key"]: job for job in jobs}
            for tool, jobs in pending.items()
            if jobs
        }

        candidates = sorted(
            list(self.root.glob("ckpt-*")) +
            list(self.root.glob(".preserved-ckpt-*"))
        )

        for candidate in candidates:
            if candidate == self.dir:
                continue

            try:
                check_path(candidate)

                meta = json.loads(
                    read_checked_manifest(candidate / "meta")
                )

                if meta.get("format") != CHECKPOINT_FORMAT:
                    continue

                identity = meta.get("identity", {})

                if any(
                    identity.get(key) != self.expected_meta.get(key)
                    for key in (
                        "run_id", "document_id", "pdf_sha256"
                    )
                ):
                    continue

                config = meta.get("config_fingerprint")

                if not isinstance(config, str):
                    continue

                required = (
                    "run_id", "document_id", "pdf_sha256",
                    "analysis_sha256", "revision"
                )

                if any(not identity.get(key) for key in required):
                    continue

                if config != self.config_fp:
                    if not self.historical_config_compatible(
                        identity, config
                    ):
                        continue

                for batch in sorted((candidate / "b").iterdir()):
                    if not batch.is_dir():
                        continue

                    if not batch.name.startswith(f"{phase[0]}-"):
                        continue

                    try:
                        tool, entries = read_batch_checkpoint(
                            batch,
                            expected_phase=phase,
                            expected_config_fp=config,
                            expected_model_fps=model_fps,
                            expected_jobs_by_tool=expected,
                        )
                    except (StorageError, OSError, ValueError):
                        continue

                    bucket = recovered.setdefault(tool, {})

                    for key, attempt, elements in entries:
                        marker = (tool, key)

                        if marker in conflicts:
                            continue

                        if key in bucket:
                            previous_attempt, previous_elements = bucket[key]

                            if (
                                previous_attempt.status != attempt.status
                                or previous_elements != elements
                            ):
                                bucket.pop(key)
                                conflicts.add(marker)
                        else:
                            bucket[key] = (attempt, elements)

            except (StorageError, OSError, ValueError):
                continue

        return {
            tool: entries
            for tool, entries in recovered.items()
            if entries
        }

    def cleanup(self) -> None:
        if self.dir.exists():
            shutil.rmtree(self.dir, ignore_errors=True)
