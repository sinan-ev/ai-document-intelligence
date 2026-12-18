import json
from uuid import uuid4

import pytest

from app.core.exceptions import StorageError
from app.core.logging import safe_failure_diagnostic
from app.api.workflow_progress import WorkflowProgress, read_progress
from app.extraction import service
from app.extraction.checkpoints import BatchCheckpointStore, model_fingerprint
from app.extraction.service import (
    finish_pages,
    materialize,
    plan_jobs,
    read_extraction_receipt,
    stage_extraction_receipt,
    verify_extraction_completeness,
)
from app.preprocessing.service import MAX_MANIFEST_BYTES
from app.reconstruction.service import checked_model, publish
from app.schemas.extracted_pdf import Attempt, ExtractedPdf
from app.schemas.prepared_document import Reconstruction, Unit, Outcome
from app.schemas.pdf_analysis import (
    AnalysisOptions,
    Artifact,
    ExtractionPlan,
    PageAnalysis,
    PdfAnalysis,
    Region,
)


def _synthetic_analysis(page_count=1):
    run_id, document_id = uuid4(), uuid4()
    pages = []
    for index in range(page_count):
        page_id = f"{document_id.hex}:{index + 1}"
        artifact = Artifact(
            name=f"p{index + 1}-prepared.png", sha256="a" * 64, size_bytes=1000,
            width=1000, height=1000, source_to_image=(1, 0, 0, 1, 0, 0),
            image_to_source=(1, 0, 0, 1, 0, 0), operations=[],
        )
        region_count = 10 if index < 131 else 9
        columns = 5 if region_count == 10 else 3
        rows = (region_count + columns - 1) // columns
        regions = []
        for cell in range(region_count):
            col, row = cell % columns, cell // columns
            box = (col * 1000 / columns, row * 1000 / rows,
                   (col + 1) * 1000 / columns, (row + 1) * 1000 / rows)
            regions.append(Region(
                region_id=f"{page_id}:{cell + 1}", bbox=box, kind="image", inferred=False,
                uncertainty=[], plan=ExtractionPlan(
                    primary="PaddleOCR", alternative="Tesseract", reason="synthetic raster region",
                    capabilities=["text"], availability="verified_synthetic",
                ),
            ))
        pages.append(PageAnalysis(
            page_index=index, page_number=index + 1, page_id=page_id, status="analyzed",
            content="raster", source_box=(0, 0, 1000, 1000), native_characters=0,
            regions=regions, artifacts=[artifact], duration_ms=0,
        ))
    return PdfAnalysis(
        run_id=run_id, document_id=document_id, sha256="b" * 64, status="analyzed",
        page_count=page_count, coverage_complete=True, pages=pages, duration_ms=0,
        options=AnalysisOptions(),
    )


def test_scaled_finalization_and_receipt_publication(tmp_path):
    analysis = _synthetic_analysis(254)
    pages, jobs = plan_jobs(analysis)
    assert len(jobs["PaddleOCR"]) == 2417
    records = {key: value for page in pages.values() for key, value in page.items()}
    reports = {}
    for job in jobs["PaddleOCR"]:
        x0, y0, x1, y1 = job["bbox"]
        item = {"kind": "text", "raw_text": "Synthetic verified reading 123",
                "bbox": [x0 + 1, y0 + 1, x1 - 1, y0 + 8]}
        reports[job["key"]] = (
            Attempt(tool="PaddleOCR", status="extracted", scope_id=job["key"],
                    scope_bbox=job["bbox"], version="synthetic"),
            [item, {**item, "raw_text": "Additional source label 456", "bbox": [x0 + 1, y0 + 9, x1 - 1, y0 + 16]}],
        )
    assert materialize(reports, records, jobs) == {}
    completed = finish_pages(analysis, pages)
    verify_extraction_completeness(analysis, completed)
    receipt = ExtractedPdf(
        run_id=analysis.run_id, document_id=analysis.document_id, sha256=analysis.sha256,
        analysis_sha256="c" * 64, page_count=analysis.page_count, pages=completed,
        duration_ms=0, status="extracted",
    )
    stage_extraction_receipt(tmp_path, receipt.model_dump_json().encode())
    assert len(read_extraction_receipt(tmp_path)) > 0


def test_extraction_receipt_limit_is_separate_and_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "MAX_EXTRACTION_RECEIPT_BYTES", 128)
    stage_extraction_receipt(tmp_path, b"{" + b" " * 126 + b"}")
    assert len(read_extraction_receipt(tmp_path)) == 128
    with pytest.raises(StorageError, match="Manifest exceeds its limit"):
        stage_extraction_receipt(tmp_path / "oversized", b"x" * 129)
    with pytest.raises(StorageError, match="Manifest exceeds its limit"):
        from app.preprocessing.service import stage_manifest
        stage_manifest(tmp_path / "analysis", b"x" * (MAX_MANIFEST_BYTES + 1))


def test_receipt_publication_uses_atomic_directory_rename(tmp_path):
    stage = tmp_path / ".pending-receipt"
    published = tmp_path / "revision"
    stage.mkdir()
    data = b'{"status":"synthetic"}'
    stage_extraction_receipt(stage, data)
    stage.rename(published)
    assert read_extraction_receipt(published) == data
    assert not stage.exists()


def test_large_reconstruction_receipt_roundtrips_above_shared_manifest_limit(tmp_path):
    run_id, document_id = uuid4(), uuid4()
    unit_id = "synthetic-large-unit"
    result = Reconstruction(
        run_id=run_id, document_id=document_id, sha256="a" * 64,
        extraction_sha256="b" * 64, email_sha256="c" * 64,
        units=[Unit(id=unit_id, kind="text", text="x" * (MAX_MANIFEST_BYTES + 1024),
                    page=1, evidence=[unit_id])],
        source_outcomes=[Outcome(source_id=unit_id, unit_id=unit_id, reason="retained")],
        unresolved=[], checks=[], duration_ms=0,
    )
    folder = tmp_path / "revision"
    encoded = result.model_dump_json().encode()
    assert len(encoded) > MAX_MANIFEST_BYTES
    publish(folder, result)
    loaded = checked_model(folder, Reconstruction)
    assert loaded == result


def test_native_attempt_clears_pending_region_state():
    analysis = _synthetic_analysis(1)
    page = analysis.pages[0].model_copy(update={
        "content": "native_text", "native_characters": 50, "regions": [], "artifacts": [],
    })
    analysis = analysis.model_copy(update={"pages": [page]})
    pages, jobs = plan_jobs(analysis)
    native_job = jobs["PyMuPDF"][0]
    records = {key: value for page_records in pages.values() for key, value in page_records.items()}
    materialize(
        {native_job["key"]: (Attempt(tool="PyMuPDF", status="extracted", scope_id=native_job["key"],
                                      version="synthetic"),
                              [{"kind": "text", "raw_text": "Native source text", "bbox": [2, 2, 40, 10]}])},
        records, jobs,
    )
    completed = finish_pages(analysis, pages)
    verify_extraction_completeness(analysis, completed)
    assert completed[0].regions[0].reason == "extraction_observations_present"


def test_finalization_diagnostic_phase_is_sanitized(tmp_path):
    run_id = uuid4()
    with pytest.raises(StorageError) as raised:
        with service.extraction_finalization_boundary("manifest_size_and_storage", run_id):
            raise StorageError("secret document text must not be logged")
    diagnostic = safe_failure_diagnostic(raised.value)
    assert diagnostic["phase"] == "manifest_size_and_storage"
    assert diagnostic["error_type"] == "StorageError"
    assert "secret" not in str(diagnostic)
    tracker = WorkflowProgress(tmp_path, run_id, recovery=False)
    tracker.record_failure(raised.value)
    saved = read_progress(tmp_path, run_id)
    assert saved["failure_diagnostic"]["phase"] == "manifest_size_and_storage"
    assert "secret document text" not in (tmp_path / "workflow-progress" / f"{run_id.hex}.json").read_text()


def test_fingerprint_components_preserve_aggregate_identity(tmp_path):
    cache = tmp_path / "models"
    cache.mkdir()
    (cache / "model.pdiparams").write_bytes(b"synthetic model bytes")
    worker = tmp_path / "worker"
    packages = worker / "Lib" / "site-packages" / "engine-1.dist-info"
    packages.mkdir(parents=True)
    (worker / "pyvenv.cfg").write_text("home = synthetic\n")
    (packages / "METADATA").write_text("Name: synthetic-engine\nVersion: 1\n")
    details = {}
    fingerprint = model_fingerprint("PP-StructureV3", cache, worker, component_hashes=details)
    assert fingerprint == model_fingerprint("PP-StructureV3", cache, worker)
    assert set(details) == {"source", "environment", "model"}
    assert details["source"]
    assert details["environment"]
    assert details["model"]["model.pdiparams"]


def test_new_checkpoint_retains_fingerprint_components_without_changing_reuse(tmp_path):
    store = BatchCheckpointStore(tmp_path, "revision", "config", {"identity": "synthetic"})
    store.prepare()
    job = {"key": "job", "region": "region", "page_number": 1, "bbox": [0, 0, 10, 10]}
    attempt = Attempt(tool="PaddleOCR", status="extracted", scope_id="job",
                      scope_bbox=job["bbox"], version="synthetic")
    components = {"source": {"pdf_worker.py": "a" * 64}, "environment": {}, "model": {}}
    assert store.save_batch("primary", "PaddleOCR", [job],
                            {"job": (attempt, [{"kind": "text", "raw_text": "units",
                                                "bbox": [1, 1, 8, 5]}])},
                            model_fp="aggregate", model_fp_components=components) == 1
    payload = json.loads(next(store.batches_dir.iterdir()).joinpath("manifest.json").read_bytes())
    assert payload["model_fingerprint_components"] == components
    resumed = store.load_completed("primary", {"PaddleOCR": [job]}, {"PaddleOCR": "aggregate"})
    assert set(resumed["PaddleOCR"]) == {"job"}
