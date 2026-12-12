"""Publish reconstruction and chunk receipts from verified earlier-stage records."""

import json
import os
import subprocess
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from app.core.config import PROJECT_ROOT
from app.core.exceptions import ExtractionError, SecurityError, StorageError
from app.core.performance import measured, record
from app.extraction.service import PdfExtractionService, choose_artifact, extraction_revision, run_jobs
from app.preprocessing.service import (
    MAX_MANIFEST_BYTES, PdfAnalysisService, analysis_request, analysis_revision,
    read_checked_manifest, read_result, stage_manifest,
)
from app.reconstruction.document import reconstruct
from app.schemas.intake import IntakeManifest, Integrity
from app.schemas.prepared_document import ChunkReceipt, Reconstruction
from app.storage.intake import CHUNK_SIZE, check_path, intake_lock, verified_artifact, write_artifact
from scripts.fetch_bge_m3_tokenizer import REVISION

VERIFICATION_LIMIT = 6
RECONSTRUCTION_REVISION = 5
CHUNKING_REVISION = 2


def checked_model(folder, model):
    try:
        return model.model_validate_json(read_checked_manifest(folder))
    except ValidationError:
        raise StorageError("Stored derived receipt is invalid") from None


def publish(folder, result):
    with TemporaryDirectory(prefix=".pending-", dir=folder.parent) as temporary:
        draft = Path(temporary)
        stage_manifest(draft, result.model_dump_json().encode())
        draft.rename(folder)


def validate_coverage(result, reconstruction, budget):
    units = {u.id: u for u in reconstruction.units}
    spans = defaultdict(list)
    failed = {o.source_id for o in result.failures}
    tables = set()
    chunk_ids = set()
    if len(failed) != len(result.failures):
        raise ValueError("Repeated chunk failure")
    for chunk in result.chunks:
        if chunk.id in chunk_ids or chunk.tokens > budget:
            raise ValueError("Duplicate or oversized chunk")
        chunk_ids.add(chunk.id)
        if any(context not in units for context in chunk.context_ids):
            raise ValueError("Unknown chunk context")
        if chunk.parent_table:
            if units[chunk.parent_table].kind != "table" or chunk.parent_table not in chunk.context_ids:
                raise ValueError("Missing parent table context")
            tables.add(chunk.parent_table)
        parts = []
        refs = [frag.model_dump(mode="json") for frag in chunk.fragments]
        for fragment in chunk.fragments:
            unit = units[fragment.unit_id]
            if (unit.parent_table != chunk.parent_table or fragment.start >= fragment.end
                    or fragment.end > len(unit.text)):
                raise ValueError("Invalid chunk source extent")
            spans[unit.id].append((fragment.start, fragment.end))
            parts.append(unit.text[fragment.start:fragment.end])
        key = json.dumps([REVISION, budget, refs, chunk.text, chunk.context_ids], ensure_ascii=False)
        if "\n".join(parts) != chunk.text or sha256(key.encode()).hexdigest() != chunk.id:
            raise ValueError("Chunk text does not reconcile with its source")
    if not failed <= units.keys():
        raise ValueError("Unknown failed unit")
    for unit in units.values():
        if unit.kind == "table":
            if (unit.id in tables) == (unit.id in failed):
                raise ValueError("Missing or contradictory table coverage")
            continue
        ranges = spans[unit.id]
        if unit.id in failed:
            if ranges:
                raise ValueError("Failed unit also contributes owned chunks")
            continue
        offset = 0
        for start, end in sorted(ranges):
            if start != offset:
                raise ValueError("Chunk fragments overlap or omit source characters")
            offset = end
        if not ranges or offset != len(unit.text):
            raise ValueError("Chunk coverage is incomplete")


class PreparedDocumentService:
    def __init__(self, settings):
        self.settings = settings

    @measured(5, "stage")
    def reconstruct(self, run_id, document_id, options=None):
        settings = self.settings
        extraction = PdfExtractionService(settings).extract(run_id, document_id, options)
        analysis = PdfAnalysisService(settings).analyze(run_id, document_id, options)
        identity = analysis_request(settings, run_id, document_id, analysis.sha256, analysis.options)
        analysis_dir = settings.processed_dir / "pdf-analysis" / run_id.hex / analysis_revision(identity)
        extract_revision = extraction_revision(settings, extraction.analysis_sha256)
        extract_dir = settings.processed_dir / "pdf-extraction" / run_id.hex / extract_revision
        raw = read_checked_manifest(extract_dir)
        if raw != extraction.model_dump_json().encode():
            raise StorageError("Extraction receipt changed")
        extraction_hash = sha256(raw).hexdigest()
        original = settings.originals_dir / run_id.hex
        intake_path = original / "manifest.json"
        intake_bytes = read_result(intake_path)
        intake = IntakeManifest.model_validate_json(intake_bytes)
        if intake.run_id != run_id or intake.status != "accepted":
            raise SecurityError("Missing accepted conversation")
        with verified_artifact(original / "original.eml", intake.email):
            pass
        root = settings.processed_dir / "pdf-reconstruction" / run_id.hex
        check_path(root)
        root.mkdir(parents=True, exist_ok=True)
        revision = sha256(f"{RECONSTRUCTION_REVISION}:{extraction_hash}:{sha256(intake_bytes).hexdigest()}".encode()).hexdigest()
        published = root / revision
        with intake_lock(root / f"{revision}.lock"):
            check_path(published)
            exists = published.exists()
            if exists:
                record("checkpoint_hits")
            if exists:
                result = checked_model(published, Reconstruction)
            else:
                result = reconstruct(extraction, analysis, intake, extraction_hash)
                retries = self.recheck(result, analysis, analysis_dir, root)
                if retries:
                    result = reconstruct(extraction, analysis, intake, extraction_hash, retries)
            if (result.run_id, result.document_id, result.sha256, result.extraction_sha256, result.email_sha256) != (
                run_id, document_id, extraction.sha256, extraction_hash, intake.email.sha256,
            ):
                raise StorageError("Reconstruction source mismatch")
            expected = {item.element_id for page in extraction.pages for region in page.regions
                        for element in region.elements for item in (element, *element.cells)}
            if {item.source_id for item in result.source_outcomes} != expected:
                raise StorageError("Reconstruction omitted extracted evidence")
            if not exists:
                publish(published, result)
            return result

    def recheck(self, result, analysis, analysis_dir, root):
        work = []
        for check in result.checks:
            if check["result"] not in {"reading_conflict", "empty_cell_review"} or not check.get("bbox"):
                continue
            page = analysis.pages[check["page"]-1]
            image = choose_artifact(page, table=True)
            if image is not None:
                work.append(dict(key=check["unit_id"], bbox=check["bbox"], artifact=image.model_dump(mode="json")))
            if len(work) == VERIFICATION_LIMIT:
                break
        if not work:
            return {}
        record("selective_recheck_jobs", len(work))
        with intake_lock(self.settings.processed_dir / "pdf-analysis/.worker.lock"):
            with TemporaryDirectory(prefix=".review-", dir=root) as temporary:
                stage = Path(temporary)
                for image in {job["artifact"]["name"]: job["artifact"] for job in work}.values():
                    receipt = Integrity(sha256=image["sha256"], size_bytes=image["size_bytes"])
                    with verified_artifact(analysis_dir / image["name"], receipt) as handle:
                        if write_artifact(stage / image["name"], iter(lambda: handle.read(CHUNK_SIZE), b"")) != receipt:
                            raise SecurityError("Review image changed during staging")
                done = run_jobs(stage, {"Tesseract": work}, result.sha256, min(90, self.settings.pdf_extraction_timeout_seconds))
        return {key: {"text": " ".join(e["raw_text"] for e in readings), "readings": readings,
                      "attempt": attempt.model_dump(mode="json")}
                for key, (attempt, readings) in done.items()}

    @measured(6, "stage")
    def chunks(self, run_id, document_id, options=None, budget=512):
        if not 64 <= budget <= 8192:
            raise ValueError("Chunk budget outside BGE-M3 limits")
        reconstruction = self.reconstruct(run_id, document_id, options)
        reconstruction_hash = sha256(reconstruction.model_dump_json().encode()).hexdigest()
        root = self.settings.processed_dir / "pdf-chunks" / run_id.hex
        check_path(root)
        root.mkdir(parents=True, exist_ok=True)
        revision = sha256(f"{CHUNKING_REVISION}:{REVISION}:{budget}:{reconstruction_hash}".encode()).hexdigest()
        published = root / revision
        with intake_lock(root / f"{revision}.lock"):
            check_path(published)
            if published.exists():
                record("checkpoint_hits")
                result = checked_model(published, ChunkReceipt)
                self.verify_chunks(result, reconstruction, reconstruction_hash, budget)
                return result
            with intake_lock(self.settings.processed_dir / "pdf-analysis/.worker.lock"):
                with TemporaryDirectory(prefix=".pending-", dir=root) as temporary:
                    stage = Path(temporary)
                    data = chunk_in_worker(stage, reconstruction, reconstruction_hash, budget)
                    result = ChunkReceipt.model_validate(dict(
                        data, run_id=run_id, document_id=document_id, source_exceptions=reconstruction.unresolved,
                    ))
                    self.verify_chunks(result, reconstruction, reconstruction_hash, budget)
                    (stage / "chunks.json").unlink()
                    stage_manifest(stage, result.model_dump_json().encode())
                    stage.rename(published)
                    return result

    @staticmethod
    def verify_chunks(result, reconstruction, reconstruction_hash, budget):
        if (result.run_id, result.document_id, result.reconstruction_sha256, result.tokenizer_revision,
            result.token_budget, result.source_exceptions) != (
                reconstruction.run_id, reconstruction.document_id, reconstruction_hash, REVISION, budget,
                reconstruction.unresolved,
            ):
            raise StorageError("Chunk receipt source mismatch")
        try:
            validate_coverage(result, reconstruction, budget)
        except (ValueError, KeyError):
            raise StorageError("Chunk receipt does not reconcile") from None


@measured(6, "worker_wall")
def chunk_in_worker(stage, reconstruction, reconstruction_hash, budget):
    venv = PROJECT_ROOT / ".venv-docling"
    interpreter = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = {k: os.environ[k] for k in ("SystemRoot", "TEMP", "TMP") if k in os.environ}
    env.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    if os.name == "nt":
        env["USERPROFILE"] = str(stage)
    withheld = {o.unit_id: o.reason for o in reconstruction.unresolved if o.unit_id}
    request = json.dumps(dict(
        tokenizer_root=str(PROJECT_ROOT / ".cache/bge-m3-tokenizer" / REVISION),
        reconstruction_sha256=reconstruction_hash, token_budget=budget,
        units=[u.model_dump(mode="json", include={"id", "kind", "text", "page", "parent_table", "links"})
               for u in reconstruction.units if u.id not in withheld],
    ), ensure_ascii=False).encode()
    if len(request) > MAX_MANIFEST_BYTES:
        raise ExtractionError("chunk_input_limit")
    script = PROJECT_ROOT / "app/chunking/document_worker.py"
    record("worker_launch_attempts")
    try:
        completed = subprocess.run([str(interpreter), "-I", str(script)], input=request, cwd=stage,
                                   env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   timeout=180, check=False)
        if completed.returncode:
            raise ExtractionError("chunk_worker_failed")
        output = json.loads(read_result(stage / "chunks.json"))
        metrics = output.pop("performance", {})
        record("chunk_tokenizer_init_ms", metrics.get("tokenizer_init_ms"))
        record("chunk_partition_ms", metrics.get("partition_ms"))
        output["failures"].extend(dict(source_id=key, reason=reason) for key, reason in withheld.items())
        return output
    except subprocess.TimeoutExpired:
        raise ExtractionError("chunk_worker_timeout") from None
    except (OSError, ValueError):
        raise ExtractionError("chunk_worker_invalid_result") from None
