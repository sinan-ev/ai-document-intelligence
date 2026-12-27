"""Publish reconstruction and chunk receipts from verified earlier-stage records."""

import json
import os
import subprocess
from collections import defaultdict
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from app.core.config import PROJECT_ROOT
from app.core.compute import windows_commit_bytes
from app.core.exceptions import ExtractionError, SecurityError, StorageError
from app.core.performance import measured, record
from app.extraction.checkpoints import validate_job_elements
from app.extraction.service import (
    PdfExtractionService, PersistentWorkerSession, choose_artifact, extraction_revision, read_extraction_receipt, run_jobs,
)
from app.preprocessing.service import (
    MAX_DERIVED_RECEIPT_BYTES, PdfAnalysisService, analysis_request, analysis_revision,
    read_checked_manifest, read_result, stage_manifest,
)
from app.reconstruction.document import audit_definition_page_numbers, occupies, reconstruct, scoped_narrative_lines
from app.schemas.extracted_pdf import Attempt
from app.schemas.intake import IntakeManifest, Integrity
from app.schemas.prepared_document import ChunkReceipt, Reconstruction
from app.storage.intake import CHUNK_SIZE, check_path, intake_lock, verified_artifact, write_artifact
from scripts.fetch_bge_m3_tokenizer import REVISION

VERIFICATION_LIMIT = 6
RECONSTRUCTION_REVISION = 42
FINANCIAL_REVIEW_LIMIT = 96
AUDIT_SOURCE_REVIEW_LIMIT = 24
CHUNKING_REVISION = 2
REVIEW_WORKER_HEADROOM = 3 * 1024**3


def can_keep_review_worker():
    import psutil

    try:
        charge, limit = windows_commit_bytes()
        return (psutil.virtual_memory().available >= REVIEW_WORKER_HEADROOM
                and (charge is None or limit - charge >= REVIEW_WORKER_HEADROOM))
    except (OSError, psutil.Error):
        return False


def group_review_renders(requests):
    """Render an identical crop once without merging independent OCR jobs."""
    unique = {}
    references = {}
    for request in requests:
        scope = request["page"], tuple(request["bbox"]), request["scale"]
        references[request["key"]] = unique.setdefault(scope, request)["key"]
    return list(unique.values()), references


def reconstruction_revision(extraction_hash, intake_bytes, *, version=None):
    review_mode = "extended" if os.environ.get("DOCINTEL_EXTENDED_FINANCIAL_REVIEW") == "1" else "standard"
    return sha256(
        f"{version or RECONSTRUCTION_REVISION}:review-v2:{review_mode}:{extraction_hash}:{sha256(intake_bytes).hexdigest()}".encode()
    ).hexdigest()


def validate_reconstruction(result, extraction, intake, extraction_hash):
    if (result.run_id, result.document_id, result.sha256, result.extraction_sha256, result.email_sha256) != (
        extraction.run_id, extraction.document_id, extraction.sha256, extraction_hash, intake.email.sha256,
    ):
        raise StorageError("Reconstruction source mismatch")
    expected = {item.element_id for page in extraction.pages for region in page.regions
                for element in region.elements for item in (element, *element.cells)}
    if {item.source_id for item in result.source_outcomes} != expected:
        raise StorageError("Reconstruction omitted extracted evidence")


def checked_model(folder, model, *, max_bytes=MAX_DERIVED_RECEIPT_BYTES):
    try:
        return model.model_validate_json(read_checked_manifest(folder, max_bytes=max_bytes))
    except ValidationError:
        raise StorageError("Stored derived receipt is invalid") from None


def publish(folder, result):
    with TemporaryDirectory(prefix=".pending-", dir=folder.parent) as temporary:
        draft = Path(temporary)
        stage_manifest(draft, result.model_dump_json().encode(), max_bytes=MAX_DERIVED_RECEIPT_BYTES)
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


def recover_historical_extraction(settings, run_id, document_id):
    from hashlib import sha256
    from app.preprocessing.service import read_checked_manifest
    from app.schemas.extracted_pdf import ExtractedPdf
    from app.schemas.pdf_analysis import PdfAnalysis
    from app.storage.intake import open_clean_attachment_receipt
    from app.extraction.service import verify_extraction_completeness

    base = settings.processed_dir
    extraction_root = base / "pdf-extraction" / run_id.hex
    analysis_root = base / "pdf-analysis" / run_id.hex

    if not extraction_root.is_dir() or not analysis_root.is_dir():
        return None

    analyses = {}

    for directory in analysis_root.iterdir():
        if not directory.is_dir() or len(directory.name) != 64:
            continue

        try:
            raw = read_checked_manifest(directory)
            analysis = PdfAnalysis.model_validate_json(raw)

            if (
                analysis.run_id == run_id
                and analysis.document_id == document_id
                and analysis.coverage_complete
                and analysis.status != "held"
            ):
                analyses[sha256(raw).hexdigest()] = (
                    analysis, directory
                )

        except Exception:
            continue

    candidates = []

    for directory in extraction_root.iterdir():
        if not directory.is_dir() or len(directory.name) != 64:
            continue

        try:
            raw = read_extraction_receipt(directory)
            result = ExtractedPdf.model_validate_json(raw)

            if result.run_id != run_id or result.document_id != document_id:
                continue

            parent = analyses.get(result.analysis_sha256)

            if parent is None:
                continue

            analysis, analysis_dir = parent

            if result.sha256 != analysis.sha256:
                continue

            with open_clean_attachment_receipt(
                settings.originals_dir, run_id, document_id
            ) as (handle, receipt):

                if receipt.detected_type != "application/pdf":
                    continue

                if receipt.integrity.sha256 != result.sha256:
                    continue

                digest = sha256()
                size = 0

                while block := handle.read(1024 * 1024):
                    digest.update(block)
                    size += len(block)

                if digest.hexdigest() != result.sha256:
                    continue

                if size != receipt.integrity.size_bytes:
                    continue

            verify_extraction_completeness(
                analysis, result.pages
            )

            unresolved = sum(
                region.status in {"failed", "blocked"}
                for page in result.pages
                for region in page.regions
            )

            candidates.append((
                unresolved,
                directory.name,
                result,
                analysis,
                analysis_dir,
                directory
            ))

        except Exception:
            continue

    if not candidates:
        return None

    selected = min(
        candidates,
        key=lambda item: (item[0], item[1])
    )

    return selected[2:]


class PreparedDocumentService:
    def __init__(self, settings):
        self.settings = settings

    @measured(5, "stage")
    def reconstruct(self, run_id, document_id, options=None):
        settings = self.settings
        recovered = None

        # Explicit recovery mode; normal requests retain current processing.
        import os
        if (
            os.environ.get("DOCINTEL_HISTORICAL_RECOVERY") == "1"
            and options is None
        ):
            recovered = recover_historical_extraction(
                settings, run_id, document_id
            )

            if recovered is None:
                raise StorageError(
                    "Historical recovery requested but no verified result exists"
                )

        if recovered is not None:
            extraction, analysis, analysis_dir, extract_dir = recovered
            record("historical_extraction_recovery")
        else:
            extraction = PdfExtractionService(settings).extract(
                run_id, document_id, options
            )
            analysis = PdfAnalysisService(settings).analyze(
                run_id, document_id, options
            )
            identity = analysis_request(
                settings, run_id, document_id,
                analysis.sha256, analysis.options
            )
            analysis_dir = (
                settings.processed_dir / "pdf-analysis" /
                run_id.hex / analysis_revision(identity)
            )
            extract_revision = extraction_revision(
                settings, extraction.analysis_sha256
            )
            extract_dir = (
                settings.processed_dir / "pdf-extraction" /
                run_id.hex / extract_revision
            )
        raw = read_extraction_receipt(extract_dir)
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
        revision = reconstruction_revision(extraction_hash, intake_bytes)
        published = root / revision
        with intake_lock(root / f"{revision}.lock"):
            check_path(published)
            exists = published.exists()
            if exists:
                record("checkpoint_hits")
            if exists:
                result = checked_model(published, Reconstruction, max_bytes=MAX_DERIVED_RECEIPT_BYTES)
            else:
                predecessor = root / reconstruction_revision(extraction_hash, intake_bytes, version=40)
                check_path(predecessor)
                if predecessor.is_dir():
                    saved = checked_model(predecessor, Reconstruction)
                    validate_reconstruction(saved, extraction, intake, extraction_hash)
                    result = self.refresh_audit_reviews(saved, extraction, analysis, analysis_dir, root)
                else:
                    result = self.reconstruct_with_reviews(
                        extraction, analysis, intake, extraction_hash, analysis_dir, root)
            validate_reconstruction(result, extraction, intake, extraction_hash)
            if not exists:
                publish(published, result)
            return result

    def refresh_audit_reviews(self, saved, extraction, analysis, analysis_dir, root):
        """Reconcile only audit lines from the compatible predecessor receipt."""
        pending_pages = {check["page"] for check in saved.checks if check.get("result") == "audit_line_review"}
        if not pending_pages:
            return saved
        definition_pages = audit_definition_page_numbers(extraction)
        established = {unit.id for unit in saved.units}
        other_checks = [check for check in saved.checks if check.get("result") != "audit_line_review"]

        def assemble(retries):
            additions = {}
            checks, reviews = [], []
            for page, source in zip(extraction.pages, analysis.pages, strict=True):
                if page.page_number in pending_pages:
                    units = additions.setdefault(page.page_number, [])
                    scoped_narrative_lines(page, source.source_box, units, checks, retries, reviews,
                                           definition_pages, established=established)
            return saved.model_copy(update={
                "units": [*saved.units, *(unit for units in additions.values() for unit in units)],
                "checks": [*other_checks, *checks],
                "reviewed_readings": [*saved.reviewed_readings, *reviews],
            })

        result = assemble({})
        retries = {}
        for _ in range(2):
            pending = [check for check in result.checks if check.get("result") == "audit_line_review"
                       and check["unit_id"] not in retries]
            if not pending:
                break
            reviewed = self.recheck(result.model_copy(update={"checks": pending}), analysis, analysis_dir, root)
            if not reviewed:
                break
            retries.update(reviewed)
            result = assemble(retries)
        return result

    def reconstruct_with_reviews(self, extraction, analysis, intake, extraction_hash, analysis_dir, root):
        result = reconstruct(extraction, analysis, intake, extraction_hash)
        retries = self.recheck(result, analysis, analysis_dir, root)
        if not retries:
            return result
        result = reconstruct(extraction, analysis, intake, extraction_hash, retries)
        missing = [check for check in result.checks if check.get("result") == "audit_line_review"
                   and check.get("alternate") and check["unit_id"] not in retries]
        if missing:
            additional = self.recheck(result.model_copy(update={"checks": missing}), analysis, analysis_dir, root)
            if additional:
                result = reconstruct(extraction, analysis, intake, extraction_hash, retries | additional)
        return result

    def dispatch_reviews(self, *args, **kwargs):
        return run_jobs(*args, **kwargs)

    def high_resolution_reviews(self, result, analysis, stage, jobs):
        from app.storage.intake import open_clean_attachment_receipt

        if not jobs:
            return []

        source_path = stage / "source.pdf"

        with open_clean_attachment_receipt(
            self.settings.originals_dir,
            result.run_id,
            result.document_id,
        ) as (handle, receipt):

            if receipt.detected_type != "application/pdf":
                raise SecurityError("Invalid review source type")

            if receipt.integrity.sha256 != result.sha256:
                raise SecurityError("Review source identity mismatch")

            copied = write_artifact(
                source_path,
                iter(lambda: handle.read(CHUNK_SIZE), b""),
            )

            if copied != receipt.integrity:
                raise SecurityError("Review source integrity mismatch")

        checks = {
            check["unit_id"]: check
            for check in result.checks
            if check.get("unit_id")
            and check.get("result") in {"financial_monetary_review", "audit_line_review"}
        }

        requests = []

        for index, job in enumerate(jobs, 1):
            check = checks[job["key"]]
            page = analysis.pages[check["page"] - 1]

            if page.rotation != 0:
                continue

            requests.append({
                "key": job["key"],
                "page": check["page"],
                "bbox": job["bbox"],
                "name": f"p{check['page']}-r{index}-crop.png",
                "scale": check.get("source_scale", 4),
            })

        if not requests:
            source_path.unlink()
            return []
        renders, references = group_review_renders(requests)
        record("source_review_renders", len(renders))
        record("source_review_duplicate_renders_avoided", len(requests) - len(renders))

        worker = """
import json
import sys
from pathlib import Path
from hashlib import sha256

sys.path.insert(0, sys.argv[1])

import pymupdf as fitz
from app.preprocessing.pdf_worker import render_review_crop

request = json.load(sys.stdin)
root = Path.cwd()
source = (root / "source.pdf").read_bytes()

if sha256(source).hexdigest() != request["sha256"]:
    raise RuntimeError("Review source hash mismatch")

output = []

with fitz.open(stream=source, filetype="pdf") as document:
    for job in request["jobs"]:
        page = document.load_page(job["page"] - 1)

        artifact = render_review_crop(
            page,
            job["bbox"],
            root,
            job["name"],
            scale=job["scale"],
        )

        output.append({
            "key": job["key"],
            "bbox": job["bbox"],
            "artifact": artifact,
        })

(root / "highres-review.json").write_text(
    json.dumps(output),
    encoding="utf-8",
)
"""

        interpreter = (
            PROJECT_ROOT / ".venv-paddle" /
            ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )

        env = {
            key: os.environ[key]
            for key in ("SystemRoot", "TEMP", "TMP")
            if key in os.environ
        }

        env.update(
            HF_HUB_OFFLINE="1",
            USERPROFILE=str(stage),
        )

        try:
            completed = subprocess.run(
                [
                    str(interpreter),
                    "-I",
                    "-c",
                    worker,
                    str(PROJECT_ROOT),
                ],
                input=json.dumps({
                    "sha256": result.sha256,
                    "jobs": renders,
                }).encode(),
                cwd=stage,
                env=env,
                timeout=90,
                check=False,
            )

            if completed.returncode != 0:
                raise ExtractionError("highres_review_worker_failed")

            output = json.loads(
                read_result(stage / "highres-review.json")
            )

            if len(output) != len(renders):
                raise StorageError("Incomplete high resolution reviews")

            for expected, actual in zip(renders, output, strict=True):
                if actual["key"] != expected["key"]:
                    raise StorageError(
                        "High resolution review key mismatch"
                    )

                if tuple(actual["bbox"]) != tuple(expected["bbox"]):
                    raise StorageError(
                        "High resolution review coordinate mismatch"
                    )

                if actual["artifact"]["name"] != expected["name"]:
                    raise StorageError(
                        "High resolution review artifact name mismatch"
                    )

                artifact = actual["artifact"]

                with verified_artifact(
                    stage / artifact["name"],
                    Integrity(
                        sha256=artifact["sha256"],
                        size_bytes=artifact["size_bytes"],
                    ),
                ):
                    pass

            print("HIGH RESOLUTION CROPS:", len(output), flush=True)
            artifacts = {item["key"]: item["artifact"] for item in output}
            return [{"key": job["key"], "bbox": job["bbox"], "artifact": artifacts[references[job["key"]]]}
                    for job in requests]

        finally:
            source_path.unlink(missing_ok=True)


    def recheck(self, result, analysis, analysis_dir, root):
        import os
        from collections import defaultdict
        from itertools import zip_longest

        extended = os.environ.get(
            "DOCINTEL_EXTENDED_FINANCIAL_REVIEW"
        ) == "1"
        rotated_table_pages = {unit.page for unit in result.units
                               if unit.kind == "table"
                               and unit.attributes.get("recovery_method") == "rotated_table_region_extraction"}
        geometry_pages = {c["page"] for c in result.checks if c.get("result") == "financial_geometry_candidate"}
        tables_by_id = {unit.id: unit for unit in result.units if unit.kind == "table"}
        units_by_id = {unit.id: unit for unit in result.units}

        work = []
        review_types = {
            "reading_conflict",
            "empty_cell_review",
            "audit_line_review",
            "financial_header_review",
            "financial_period_review",
            "financial_monetary_review",
            "rotated_cell_review",
            "rotated_context_review",
        }

        row_reviews = {"financial_numeric_review", "financial_row_label_review"}
        if extended or geometry_pages or rotated_table_pages:
            review_types.update(row_reviews)

        total_rows = {(u.parent_table, u.row) for u in result.units if u.kind == "cell"
                      and u.role == "row_header" and "total" in u.text.casefold().split()}
        summary_rows = financial_summary_rows(result, geometry_pages)

        def review_priority(check):
            kind = check["result"]
            if kind == "rotated_cell_review":
                unit = units_by_id[check["unit_id"]]
                if unit.role == "column_header":
                    return 1
                return 2 if (unit.parent_table, unit.row) in total_rows else 4
            if kind in row_reviews:
                return 3 if (check["page"], check.get("row_index")) in summary_rows else 4
            return 0

        priorities = defaultdict(lambda: defaultdict(list))
        for check in result.checks:
            if check["result"] in review_types and check.get("bbox"):
                priorities[review_priority(check)][check["page"]].append(check)
        ordered_checks = [check for priority in sorted(priorities)
                          for group in zip_longest(*priorities[priority].values())
                          for check in group if check is not None]

        scheduled = set()
        audit_jobs = 0
        for check in ordered_checks:
            if check["unit_id"] in scheduled:
                continue
            audit_source = check["result"] == "audit_line_review" and check.get("source_scale")
            if audit_source and audit_jobs >= AUDIT_SOURCE_REVIEW_LIMIT:
                continue
            if (not extended and check["result"] in row_reviews
                    and check.get("page") not in (rotated_table_pages | geometry_pages)):
                continue
            page = analysis.pages[check["page"]-1]
            image = choose_artifact(page, table=True)
            if image is not None:
                job = dict(key=check["unit_id"], bbox=check["bbox"], artifact=image.model_dump(mode="json"))
                unit = units_by_id.get(check["unit_id"])
                parent = tables_by_id.get(unit.parent_table) if unit is not None else None
                angle = (parent.attributes.get("orientation_correction_degrees") if parent is not None
                         else check.get("orientation_correction_degrees"))
                polygon = unit.attributes.get("cell_polygon") if unit is not None else None
                if polygon:
                    job["cell_polygon"] = polygon
                elif angle is not None:
                    job["orientation_correction_degrees"] = angle
                if check["result"] == "rotated_context_review":
                    job["review_upscale"] = 2
                work.append(job)
                scheduled.add(job["key"])
                audit_jobs += bool(audit_source)
        if not work:
            return {}
        # Preserve the standard prefix and existing limit for unrelated reviews.
        # Continue only for detected financial evidence. Do not relax verification.
        if not extended:
            limit = FINANCIAL_REVIEW_LIMIT if geometry_pages or rotated_table_pages else VERIFICATION_LIMIT + 24
            financial_ids = {c["unit_id"] for c in ordered_checks
                             if c["result"].startswith(("financial_", "rotated_", "audit_"))}
            work = work[:limit] + [j for j in work[limit:] if j["key"] in financial_ids]
        record("selective_recheck_jobs", len(work))
        print("REVIEW_JOBS:", len(work), flush=True)
        reviews = {}
        with ExitStack() as stack:
            worker = None
            if (len(work) > FINANCIAL_REVIEW_LIMIT
                    and getattr(self.settings, "reuse_cpu_review_worker", False)
                    and self.settings.compute_device == "cpu" and can_keep_review_worker()):
                stack.enter_context(intake_lock(self.settings.processed_dir / "pdf-analysis/.worker.lock"))
                stage = Path(stack.enter_context(TemporaryDirectory(prefix=".review-worker-", dir=root)))
                worker = stack.enter_context(PersistentWorkerSession(
                    "PaddleOCR", stage, result.sha256, min(90, self.settings.pdf_extraction_timeout_seconds),
                    max_worker_rss_bytes=2 * 1024**3, settings=self.settings,
                ))
            for batch in financial_review_batches(work, FINANCIAL_REVIEW_LIMIT):
                reviews.update(self._review_window(result, analysis, analysis_dir, root, batch,
                                                   ordered_checks, rotated_table_pages, worker))
        return reviews

    def _review_window(self, result, analysis, analysis_dir, root, work, ordered_checks, rotated_table_pages,
                       worker=None):
        lock = nullcontext() if worker else intake_lock(self.settings.processed_dir / "pdf-analysis/.worker.lock")
        with lock:
            with TemporaryDirectory(prefix=".review-", dir=root) as temporary:
                stage = Path(temporary)
                audit_source_ids = {
                    check["unit_id"] for check in ordered_checks
                    if check["result"] == "audit_line_review" and check.get("source_scale")
                }
                images = {job["artifact"]["name"]: job["artifact"] for job in work
                          if job["key"] not in audit_source_ids}
                for image in images.values():
                    receipt = Integrity(sha256=image["sha256"], size_bytes=image["size_bytes"])
                    with verified_artifact(analysis_dir / image["name"], receipt) as handle:
                        if write_artifact(stage / image["name"], iter(lambda: handle.read(CHUNK_SIZE), b"")) != receipt:
                            raise SecurityError("Review image changed during staging")
                crop_ids = audit_source_ids | {
                    check["unit_id"]
                    for check in ordered_checks
                    if check["result"] == "financial_monetary_review"
                }

                highres = self.high_resolution_reviews(
                    result,
                    analysis,
                    stage,
                    [job for job in work if job["key"] in crop_ids],
                )

                replacements = {
                    job["key"]: job["artifact"] for job in highres
                }
                audit_crops = {key: artifact for key, artifact in replacements.items() if key in audit_source_ids}
                if audit_crops:
                    crop_root = (self.settings.processed_dir / "pdf-reconstruction" / result.run_id.hex
                                 / "source-review-crops")
                    check_path(crop_root)
                    crop_root.mkdir(parents=True, exist_ok=True)
                    for artifact in audit_crops.values():
                        integrity = Integrity(sha256=artifact["sha256"], size_bytes=artifact["size_bytes"])
                        target = crop_root / (integrity.sha256 + ".png")
                        check_path(target)
                        if not target.exists():
                            with TemporaryDirectory(prefix=".crop-", dir=crop_root) as temporary_crop:
                                draft = Path(temporary_crop) / target.name
                                with verified_artifact(stage / artifact["name"], integrity) as source:
                                    if write_artifact(draft, iter(lambda: source.read(CHUNK_SIZE), b"")) != integrity:
                                        raise SecurityError("Source review crop changed during publication")
                                draft.rename(target)
                        with verified_artifact(target, integrity):
                            pass
                checkpoint = FinancialReviewCheckpoint(
                    root / "financial-review-checkpoints",
                    result.sha256,
                    derived_crop_keys=replacements,
                )

                work = [
                    {**job, "artifact": replacements[job["key"]]} if job["key"] in replacements else job
                    for job in work if job["key"] not in audit_source_ids or job["key"] in replacements
                ]
                if not work:
                    return {}

                if worker and not can_keep_review_worker():
                    worker.close()
                done = self.dispatch_reviews(
                    stage,
                    {"Tesseract": work},
                    result.sha256,
                    min(90, self.settings.pdf_extraction_timeout_seconds),
                    checkpoint=checkpoint,
                    phase="financial-review",
                    settings=self.settings,
                )
                recovery_types = {
                    "audit_line_review",
                    "financial_header_review",
                    "financial_row_label_review",
                    "financial_monetary_review",
                    "rotated_cell_review",
                    "rotated_context_review",
                }
                recovery_ids = {
                    c["unit_id"] for c in ordered_checks
                    if c["result"] in recovery_types or (
                        c["result"] == "financial_numeric_review" and c["page"] in rotated_table_pages)
                }

                recovery_work = [
                    {**job, "key": job["key"] + ":paddle"}
                    for job in work
                    if job["key"] in recovery_ids
                ]

                paddle_done = {}

                if recovery_work:
                    print(
                        "TARGETED_PADDLE_REVIEWS:",
                        len(recovery_work),
                        flush=True,
                    )

                    pooled = worker if worker and can_keep_review_worker() else None
                    staging = ({"review_session": pooled, "analysis_dir": stage, "image_byte_limit": 32 * 1024**2}
                               if pooled else {})
                    if worker and not pooled:
                        worker.close()
                    paddle_done = self.dispatch_reviews(
                        pooled.stage if pooled else stage,
                        {"PaddleOCR": recovery_work},
                        result.sha256,
                        min(
                            90,
                            self.settings.pdf_extraction_timeout_seconds,
                        ),
                        checkpoint=checkpoint,
                        phase="financial-paddle-review",
                        settings=self.settings,
                        ocr_batch_size=self.settings.ocr_batch_size,
                        **staging,
                    )

        reviews = {
            key: {
                "text": " ".join(e["raw_text"] for e in readings),
                "readings": readings,
                "attempt": attempt.model_dump(mode="json"),
            }
            for key, (attempt, readings) in done.items()
        }

        for key, (attempt, readings) in paddle_done.items():
            original_key = key.removesuffix(":paddle")

            if original_key not in reviews:
                continue

            reviews[original_key]["paddle_review"] = {
                "text": " ".join(e["raw_text"] for e in readings),
                "readings": readings,
                "attempt": attempt.model_dump(mode="json"),
            }
            if original_key in audit_crops:
                reviews[original_key]["source_crop"] = audit_crops[original_key]

        return reviews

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
                result = checked_model(published, ChunkReceipt, max_bytes=MAX_DERIVED_RECEIPT_BYTES)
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
                    stage_manifest(stage, result.model_dump_json().encode(), max_bytes=MAX_DERIVED_RECEIPT_BYTES)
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
    if len(request) > MAX_DERIVED_RECEIPT_BYTES:
        raise ExtractionError("chunk_input_limit")
    script = PROJECT_ROOT / "app/chunking/document_worker.py"
    record("worker_launch_attempts")
    try:
        completed = subprocess.run([str(interpreter), "-I", str(script)], input=request, cwd=stage,
                                   env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   timeout=180, check=False)
        if completed.returncode:
            raise ExtractionError("chunk_worker_failed")
        output = json.loads(read_result(stage / "chunks.json", max_bytes=MAX_DERIVED_RECEIPT_BYTES))
        metrics = output.pop("performance", {})
        record("chunk_tokenizer_init_ms", metrics.get("tokenizer_init_ms"))
        record("chunk_partition_ms", metrics.get("partition_ms"))
        output["failures"].extend(dict(source_id=key, reason=reason) for key, reason in withheld.items())
        return output
    except subprocess.TimeoutExpired:
        raise ExtractionError("chunk_worker_timeout") from None
    except (OSError, ValueError):
        raise ExtractionError("chunk_worker_invalid_result") from None


def financial_summary_rows(result, geometry_pages):
    """Prioritize review scopes with a summary label without admitting their readings."""
    import re
    from collections import defaultdict

    summary = re.compile(r"\b(?:total|subtotal|aggregate|net|balance)\b", re.I)
    page_text = defaultdict(list)
    for unit in result.units:
        if (unit.page in geometry_pages and unit.kind in {"text", "heading"} and unit.text.strip()
                and any(":PaddleOCR:" in source for source in unit.evidence)):
            page_text[unit.page].append(unit)

    rows = set()
    for check in result.checks:
        if check.get("result") != "financial_row_label_review":
            continue
        label = check.get("candidate_label") or check.get("raw_text")
        if not label and check.get("bbox") and check["page"] in geometry_pages:
            candidates = {" ".join(unit.text.casefold().split()) for unit in page_text[check["page"]]
                          if occupies(unit, check["bbox"])}
            if len(candidates) == 1:
                label = next(iter(candidates))
        if label and summary.search(label):
            rows.add((check["page"], check.get("row_index")))
    return rows


def financial_review_batches(jobs, batch_size=20):
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Invalid verification batch size")

    keys = [job["key"] for job in jobs]

    if len(keys) != len(set(keys)):
        raise StorageError("Duplicate financial verification jobs")

    for start in range(0, len(jobs), batch_size):
        yield jobs[start:start + batch_size]


def financial_review_fingerprint(job, pdf_sha256, engine_fingerprint):
    import json

    identity = {
        "version": 1,
        "pdf_sha256": pdf_sha256,
        "engine_fingerprint": engine_fingerprint,
        "job": job,
    }

    return sha256(
        json.dumps(
            identity,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()



def save_financial_review_checkpoint(root, fingerprint, result, *, preserve_existing=False):
    import json
    import os
    import re
    from uuid import uuid4

    if not re.fullmatch(r"[a-f0-9]{64}", fingerprint):
        raise StorageError("Invalid review fingerprint")

    root = Path(root)
    check_path(root)
    root.mkdir(parents=True, exist_ok=True)

    target = root / f"{fingerprint}.json"
    check_path(target)

    payload = {
        "version": 1,
        "fingerprint": fingerprint,
        "result": result,
    }

    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    envelope = {
        "sha256": sha256(raw).hexdigest(),
        "payload": payload,
    }

    temporary = root / f".review-{uuid4().hex}.tmp"

    with temporary.open("xb") as handle:
        handle.write(json.dumps(
            envelope,
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())

    if not preserve_existing:
        os.replace(temporary, target)
        return True
    try:
        os.link(temporary, target)
        return True
    except FileExistsError:
        return False
    finally:
        temporary.unlink()


def load_financial_review_checkpoint(root, fingerprint):
    import json
    import re

    if not re.fullmatch(r"[a-f0-9]{64}", fingerprint):
        raise StorageError("Invalid review fingerprint")

    target = Path(root) / f"{fingerprint}.json"

    check_path(target)

    if not target.exists():
        return None

    envelope = json.loads(target.read_bytes())
    payload = envelope["payload"]

    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    if sha256(raw).hexdigest() != envelope["sha256"]:
        raise StorageError("Financial checkpoint checksum mismatch")

    if payload["version"] != 1:
        raise StorageError("Unsupported checkpoint version")

    if payload["fingerprint"] != fingerprint:
        raise StorageError("Financial checkpoint identity mismatch")

    return payload["result"]



class FinancialReviewCheckpoint:
    def __init__(self, root, pdf_sha256, *, derived_crop_keys=()):
        self.root = Path(root)
        self.pdf_sha256 = pdf_sha256
        self.derived_crop_keys = frozenset(derived_crop_keys)

    def fingerprint(self, phase, tool, job, model_fp):
        if job["key"].removesuffix(":paddle") in self.derived_crop_keys:
            # The staging filename depends on batch position. Retain the exact
            # image digest, transform, scope and model in the checkpoint key.
            job = {**job, "artifact": {key: value for key, value in job["artifact"].items() if key != "name"}}
        return self._fingerprint(phase, tool, job, model_fp)

    def _fingerprint(self, phase, tool, job, model_fp):
        return financial_review_fingerprint(
            {"phase": phase, "tool": tool, "job": job},
            self.pdf_sha256,
            model_fp,
        )

    def load_completed(self, phase, pending, model_fps):
        recovered = {}

        for tool, jobs in pending.items():
            completed = {}

            for job in jobs:
                fingerprint = self.fingerprint(
                    phase, tool, job, model_fps[tool]
                )

                saved = load_financial_review_checkpoint(
                    self.root, fingerprint
                )
                if saved is None and job["key"].removesuffix(":paddle") in self.derived_crop_keys:
                    name = job["artifact"]["name"]
                    page, _, _ = name.partition("-r")
                    for index in range(1, FINANCIAL_REVIEW_LIMIT + 1):
                        legacy = {**job, "artifact": {**job["artifact"], "name": f"{page}-r{index}-crop.png"}}
                        saved = load_financial_review_checkpoint(
                            self.root, self._fingerprint(phase, tool, legacy, model_fps[tool]),
                        )
                        if saved is not None:
                            break

                if saved is None:
                    continue

                attempt = Attempt.model_validate(
                    saved["attempt"]
                )

                readings = saved["readings"]

                if (
                    attempt.tool != tool
                    or attempt.scope_id != job["key"]
                    or tuple(attempt.scope_bbox or ())
                       != tuple(job["bbox"])
                    or attempt.input_artifact_sha256
                       != job["artifact"]["sha256"]
                    or attempt.status not in {"extracted", "blank"}
                    or attempt.error
                    or not attempt.version
                ):
                    raise StorageError(
                        "Financial checkpoint provenance mismatch"
                    )

                validate_job_elements(tool, attempt.status, readings)

                completed[job["key"]] = attempt, readings

            recovered[tool] = completed

        print(
            "FINANCIAL_REVIEWS_RESUMED:",
            sum(len(group) for group in recovered.values()),
            flush=True,
        )

        return recovered

    def save_batch(self, phase, tool, batch, validated, model_fp, *, model_fp_components=None):
        # The aggregate model fingerprint already binds these components.
        # Keep the existing review checkpoint key and payload compatible.
        saved_count = 0

        for job in batch:
            attempt, readings = validated[job["key"]]

            if attempt.status not in {"extracted", "blank"}:
                continue

            fingerprint = self.fingerprint(
                phase, tool, job, model_fp
            )

            save_financial_review_checkpoint(
                self.root,
                fingerprint,
                {
                    "attempt": attempt.model_dump(mode="json"),
                    "readings": readings,
                },
            )

            saved_count += 1

        print(
            "FINANCIAL_BATCH_SAVED:",
            saved_count,
            flush=True,
        )
