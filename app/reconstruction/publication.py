"""Admit compatible local receipts through the production revision namespace."""

import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from app.core.exceptions import SecurityError, StorageError
from app.extraction.checkpoints import model_fingerprint
from app.extraction.service import (
    ENGINE_LOCATIONS, PdfExtractionService, extraction_revision, extraction_worker_runtime,
    read_extraction_receipt, stage_extraction_receipt,
)
from app.preprocessing.service import (
    MAX_DERIVED_RECEIPT_BYTES, PdfAnalysisService, analysis_request, analysis_revision,
    read_checked_manifest, read_result, verify_images,
)
from app.reconstruction.service import (
    FinancialReviewCheckpoint, PreparedDocumentService, checked_model, publish,
    reconstruction_revision, save_financial_review_checkpoint, validate_reconstruction,
)
from app.schemas.intake import IntakeManifest
from app.schemas.pdf_analysis import AnalysisOptions, PdfAnalysis
from app.schemas.prepared_document import Reconstruction
from app.storage.intake import check_path, intake_lock, open_clean_attachment_receipt, verified_artifact


class SavedReviewReplay(PreparedDocumentService):
    """Use the normal job plan and admission gates with checkpoint-only dispatch."""

    def __init__(self, settings, source):
        super().__init__(settings)
        self.source = source
        self.fingerprints = {}
        self.validated = {}

    def dispatch_reviews(self, stage, pending, source_hash, timeout, *, checkpoint, phase, **options):
        saved = FinancialReviewCheckpoint(self.source, source_hash, derived_crop_keys=checkpoint.derived_crop_keys)
        for tool in pending.keys() - self.fingerprints.keys():
            _, cache = ENGINE_LOCATIONS[tool]
            _, worker, _ = extraction_worker_runtime(self.settings, tool)
            self.fingerprints[tool] = model_fingerprint(tool, cache, worker)
        groups = saved.load_completed(phase, pending, self.fingerprints)
        reports = {}
        for tool, jobs in pending.items():
            for job in jobs:
                key = job["key"]
                if key not in groups.get(tool, {}):
                    continue
                attempt, readings = groups[tool][key]
                fingerprint = saved.fingerprint(phase, tool, job, self.fingerprints[tool])
                self.validated[fingerprint] = {"attempt": attempt.model_dump(mode="json"), "readings": readings}
                reports[key] = attempt, readings
        return reports


def require_same_receipt(destination, raw, read):
    check_path(destination)
    if not destination.exists():
        return False
    if read(destination) != raw:
        raise StorageError("Canonical receipt already contains conflicting evidence")
    return True


def comparable_check(check):
    """Exclude empty worker failures, which production does not checkpoint."""
    def empty_failure(reading):
        return (reading and reading.get("attempt", {}).get("status") in {"empty", "failed"}
                and not reading.get("readings") and not reading.get("text"))

    retry = check.get("retry")
    if retry and empty_failure(retry.get("paddle_review")):
        retry = {key: value for key, value in retry.items() if key != "paddle_review"}
        check = {**check, "retry": retry}
    if empty_failure(retry) and not retry.get("paddle_review"):
        check = {**check, "retry": None}
        if check.get("verification_state") == "review_failed_or_blank":
            check["verification_state"] = "not_reviewed"
    return json.dumps(check, sort_keys=True, ensure_ascii=False, allow_nan=False)


def verify_replay(saved, result):
    differences = [field for field in Reconstruction.model_fields
                   if field not in {"duration_ms", "units", "checks"}
                   and getattr(result, field) != getattr(saved, field)]
    if len(saved.units) != len(result.units) or any(
        old.model_dump(mode="json") != new.model_dump(mode="json")
        for old, new in zip(saved.units, result.units)
    ):
        differences.append("units")
    if len(saved.checks) != len(result.checks) or any(
        comparable_check(old) != comparable_check(new) for old, new in zip(saved.checks, result.checks)
    ):
        differences.append("checks")
    if differences:
        raise StorageError(f"Saved reconstruction does not match independent replay ({', '.join(differences)})")


def publish_saved_receipts(settings, source_processed, run_id, document_id, options=None):
    """Validate the complete pair before publishing either receipt under its usual lock."""
    if os.environ.get("DOCINTEL_HISTORICAL_RECOVERY") == "1":
        raise StorageError("Publication requires normal receipt selection")
    source_processed = Path(source_processed).absolute()
    check_path(source_processed)
    options = options if options is not None else AnalysisOptions()
    run = run_id.hex
    with open_clean_attachment_receipt(settings.originals_dir, run_id, document_id) as (_, attachment):
        if attachment.detected_type != "application/pdf":
            raise SecurityError("Attachment is not an admitted PDF")
        identity = analysis_request(settings, run_id, document_id, attachment.integrity.sha256, options)
        analysis_dir = settings.processed_dir / "pdf-analysis" / run / analysis_revision(identity)
        analysis_raw = read_checked_manifest(analysis_dir)
        analysis = PdfAnalysis.model_validate_json(analysis_raw)
        PdfAnalysisService.verify_identity(analysis, identity)
        if not analysis.coverage_complete or not analysis.page_count or analysis.status == "held":
            raise SecurityError("PDF analysis has no admitted physical page census")
        verify_images(analysis_dir, analysis)

    analysis_hash = sha256(analysis_raw).hexdigest()
    extracted_key = extraction_revision(settings, analysis_hash)
    source_extraction = source_processed / "pdf-extraction" / run / extracted_key
    extraction = PdfExtractionService.read_published(source_extraction, analysis, analysis_hash)
    extraction_raw = extraction.model_dump_json().encode()
    if read_extraction_receipt(source_extraction) != extraction_raw:
        raise StorageError("Saved extraction bytes are not canonical")
    extraction_hash = sha256(extraction_raw).hexdigest()
    original = settings.originals_dir / run
    intake_raw = read_result(original / "manifest.json")
    intake = IntakeManifest.model_validate_json(intake_raw)
    if intake.run_id != run_id or intake.status != "accepted":
        raise SecurityError("Missing accepted conversation")
    with verified_artifact(original / "original.eml", intake.email):
        pass

    reconstruction_key = reconstruction_revision(extraction_hash, intake_raw)
    saved_root = source_processed / "pdf-reconstruction" / run
    saved = checked_model(saved_root / reconstruction_key, Reconstruction)
    validate_reconstruction(saved, extraction, intake, extraction_hash)

    extraction_dir = settings.processed_dir / "pdf-extraction" / run / extracted_key
    reconstruction_dir = settings.processed_dir / "pdf-reconstruction" / run / reconstruction_key
    for root in (extraction_dir.parent, reconstruction_dir.parent):
        check_path(root)
        root.mkdir(parents=True, exist_ok=True)

    saved_raw = saved.model_dump_json().encode()
    with intake_lock(extraction_dir.with_suffix(".lock")), intake_lock(reconstruction_dir.with_suffix(".lock")):
        has_extraction = require_same_receipt(extraction_dir, extraction_raw, read_extraction_receipt)
        has_reconstruction = require_same_receipt(reconstruction_dir, saved_raw, read_reconstruction_receipt)
        if has_extraction and has_reconstruction:
            return 0
        replay = SavedReviewReplay(settings, saved_root / "financial-review-checkpoints")
        with TemporaryDirectory(prefix=".receipt-replay-", dir=reconstruction_dir.parent) as staging:
            result = replay.reconstruct_with_reviews(
                extraction, analysis, intake, extraction_hash, analysis_dir, Path(staging),
            )
        validate_reconstruction(result, extraction, intake, extraction_hash)
        verify_replay(saved, result)
        admitted = {item.attempt.scope_id for item in result.reviewed_readings}
        for check in result.checks:
            if (check.get("result") == "cross_validated" or check.get("verification_state") in {
                "independent_numeric_match", "independent_label_match", "independent_monetary_match",
            }):
                scope = check["unit_id"]
                admitted.update((scope, scope + ":paddle"))
        reviews = reconstruction_dir.parent / "financial-review-checkpoints"
        imported = 0
        with intake_lock(settings.processed_dir / "pdf-analysis/.worker.lock"):
            for fingerprint, proof in replay.validated.items():
                if proof["attempt"]["scope_id"] in admitted:
                    imported += save_financial_review_checkpoint(reviews, fingerprint, proof, preserve_existing=True)
        with TemporaryDirectory(prefix=".pending-", dir=extraction_dir.parent) as staging:
            draft = Path(staging)
            if not has_extraction:
                stage_extraction_receipt(draft, extraction_raw)
            if not has_reconstruction:
                publish(reconstruction_dir, saved)
            if not has_extraction:
                draft.rename(extraction_dir)
        return imported


def read_reconstruction_receipt(folder):
    return read_checked_manifest(folder, max_bytes=MAX_DERIVED_RECEIPT_BYTES)
