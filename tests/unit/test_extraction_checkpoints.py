from datetime import datetime, timezone
from email.message import EmailMessage
from email.policy import SMTP
import hashlib
import json
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter
from uuid import uuid4

import pytest
import psutil

from app.core.config import Settings
from app.core.compute import effective_compute_device
from app.core.exceptions import ExtractionError, StorageError
from app.core.performance import trace_attempt
from app.extraction import service
from app.extraction.checkpoints import (
    BatchCheckpointStore, extraction_config_fingerprint, model_fingerprint, read_batch_checkpoint,
)
from app.extraction.service import (
    EXTRACTION_REVISION, PdfExtractionService, extraction_revision, verify_extraction_completeness,
)
from app.ingestion.service import IntakeService
from app.preprocessing.service import (
    PdfAnalysisService, analysis_request, analysis_revision, read_checked_manifest, stage_manifest,
)
from app.schemas.extracted_pdf import Attempt, ExtractedPage, ExtractionRegion, SourceElement
from app.schemas.intake import ScannerIdentity, ScanResult, ScanVerdict
from app.schemas.pdf_analysis import AnalysisOptions, PageAnalysis, PdfAnalysis


class _CleanScanner:
    def scan(self, source, integrity):
        source.read()
        return ScanResult(
            verdict=ScanVerdict.CLEAN,
            scanner=ScannerIdentity(
                engine_version="1.4.7",
                database_version=28209,
                database_timestamp=datetime.now(timezone.utc),
            ),
        )


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path,
        intake_api_key="test-key",
        **overrides,
    )


def _ingest_synthetic_pdf(settings: Settings, page_count: int = 4, *, all_raster: bool = False):
    python = Path(".venv-paddle/Scripts/python.exe")
    if not python.is_file():
        pytest.skip("Requires the existing PyMuPDF worker.")
    script = f"""
import sys
import pymupdf as fitz
from tests.fixture_generators.generate_scale_benchmark import make_pdf
raw, _ = make_pdf({page_count})
if {all_raster!r}:
    with fitz.open(stream=raw, filetype="pdf") as src, fitz.open() as dst:
        for i in range(len(src)):
            pix = src[i].get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
            dst.new_page(width=612, height=792).insert_image(fitz.Rect(0, 0, 612, 792), pixmap=pix)
        raw = dst.tobytes(deflate=True, garbage=4, no_new_id=True)
sys.stdout.buffer.write(raw)
"""
    pdf_bytes = subprocess.check_output([str(python), "-B", "-c", script], timeout=60)
    msg = EmailMessage(policy=SMTP)
    msg["Subject"] = f"Checkpoint test {uuid4()}"
    msg["From"] = "sender@example.test"
    msg["To"] = "team@example.test"
    msg["Date"] = "Thu, 12 Dec 2026 10:00:00 +0000"
    msg.set_content("Review attached synthetic performance report.")
    msg.add_attachment(pdf_bytes, maintype="application", subtype="pdf", filename="report.pdf")
    scanner = None if os.environ.get("RUN_CLAMAV_RUNTIME_TESTS") == "1" else _CleanScanner()
    receipt = IntakeService(settings, scanner).ingest(BytesIO(msg.as_bytes()), "report.eml")
    assert receipt.status == "accepted", receipt
    return receipt.run_id, receipt.attachments[0].attachment_id


def _norm_pages(extracted, doc_id):
    prefix = doc_id.hex

    def clean_value(value):
        if isinstance(value, str):
            return value.replace(prefix, "DOC")
        if isinstance(value, list):
            return [clean_value(item) for item in value]
        if isinstance(value, dict):
            return {k: clean_value(v) for k, v in value.items()}
        return value

    def clean_element(el):
        d = el.model_dump(mode="json") if hasattr(el, "model_dump") else dict(el)
        d["element_id"] = clean_value(d.get("element_id"))
        attrs = dict(d.get("attributes") or {})
        attrs.pop("worker_peak_bytes", None)
        d["attributes"] = clean_value(attrs)
        if d.get("cells"):
            d["cells"] = [clean_element(c) for c in d["cells"]]
        return d

    pages = []
    for page in extracted.pages:
        regions = []
        for region in page.regions:
            elements = [clean_element(el) for el in region.elements]
            attempts = [
                {
                    "tool": a.tool,
                    "status": a.status,
                    "error": a.error,
                    "version": a.version,
                    "scope_id": clean_value(a.scope_id),
                    "scope_bbox": list(a.scope_bbox) if a.scope_bbox else None,
                    "input_artifact_sha256": a.input_artifact_sha256,
                }
                for a in region.attempts
            ]
            regions.append(
                {
                    "region_id": clean_value(region.region_id),
                    "bbox": list(region.bbox),
                    "planned_tool": region.planned_tool,
                    "status": region.status,
                    "reason": region.reason,
                    "elements": elements,
                    "attempts": attempts,
                }
            )
        pages.append({"page_number": page.page_number, "status": page.status, "regions": regions})
    return pages


def test_interrupted_extraction_resumes_only_verified_completed_jobs_and_matches_uninterrupted(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCINTEL_PERFORMANCE_TRACE", "1")
    settings_base = _make_settings(tmp_path / "base")
    run_base, doc_base = _ingest_synthetic_pdf(settings_base, page_count=4)
    uninterrupted = PdfExtractionService(settings_base).extract(run_base, doc_base)

    settings_res = _make_settings(tmp_path / "resumed")
    run_res, doc_res = _ingest_synthetic_pdf(settings_res, page_count=4)
    analysis = PdfAnalysisService(settings_res).analyze(run_res, doc_res)
    identity = analysis_request(settings_res, run_res, doc_res, analysis.sha256, analysis.options)
    analysis_dir = settings_res.processed_dir / "pdf-analysis" / run_res.hex / analysis_revision(identity)
    analysis_hash = hashlib.sha256((analysis_dir / "manifest.json").read_bytes()).hexdigest()
    revision = extraction_revision(settings_res, analysis_hash)
    published_dir = settings_res.processed_dir / "pdf-extraction" / run_res.hex / revision
    checkpoint_dir = settings_res.processed_dir / "pdf-extraction" / run_res.hex / f"ckpt-{revision[:16]}"

    actual_run = service.run_extraction_worker
    orig_materialize = service.materialize

    def fail_mid_ocr(tool, stage, jobs, source_hash, timeout):
        if tool == "PaddleOCR":
            raise ExtractionError("extraction_worker_timeout")
        return actual_run(tool, stage, jobs, source_hash, timeout)

    def interrupt_after_native(report, records, pending, *, fallback=False):
        if "PaddleOCR" in pending:
            raise StorageError("simulated mid-extraction crash")
        return orig_materialize(report, records, pending, fallback=fallback)

    monkeypatch.setattr(service, "run_extraction_worker", fail_mid_ocr)
    monkeypatch.setattr(service, "materialize", interrupt_after_native)

    with pytest.raises(StorageError, match="simulated mid-extraction crash"):
        PdfExtractionService(settings_res).extract(run_res, doc_res)

    assert not published_dir.exists()
    assert (checkpoint_dir / "meta" / "manifest.json").is_file()
    batch_dirs = list((checkpoint_dir / "b").iterdir())
    assert any(b.name.startswith("n-") for b in batch_dirs)
    # Failed PaddleOCR jobs must NOT be saved in completed checkpoints.
    assert not any(b.name.startswith("p-") for b in batch_dirs)
    assert PdfExtractionService(settings_res).resumable_jobs(run_res, doc_res, analysis.sha256) > 0
    incompatible = settings_res.model_copy(update={"ocr_batch_size": settings_res.ocr_batch_size + 1})
    assert PdfExtractionService(incompatible).resumable_jobs(run_res, doc_res, analysis.sha256) == 0
    assert list((checkpoint_dir / "b").iterdir()) == batch_dirs

    monkeypatch.setattr(service, "run_extraction_worker", actual_run)
    monkeypatch.setattr(service, "materialize", orig_materialize)
    seen_tools_run2 = []

    def track_run2(tool, stage, jobs, source_hash, timeout):
        seen_tools_run2.append((tool, len(jobs)))
        return actual_run(tool, stage, jobs, source_hash, timeout)

    monkeypatch.setattr(service, "run_extraction_worker", track_run2)
    with trace_attempt(tmp_path / "resumed", "workflow"):
        resumed = PdfExtractionService(settings_res).extract(run_res, doc_res)

    # PyMuPDF was resumed from verified native checkpoint and NOT re-executed; PaddleOCR ran cleanly.
    assert all(tool != "PyMuPDF" for tool, _ in seen_tools_run2)
    assert any(tool == "PaddleOCR" for tool, _ in seen_tools_run2)
    assert published_dir.is_dir()
    assert not checkpoint_dir.exists()
    assert _norm_pages(resumed, doc_res) == _norm_pages(uninterrupted, doc_base)
    assert resumed.status == uninterrupted.status


def test_corrupted_stale_and_incompatible_checkpoints_are_rejected(tmp_path):
    settings = _make_settings(tmp_path)
    job = {"key": "j1", "region": "r1", "page_number": 1, "bbox": [0, 0, 100, 100], "artifact": {
        "name": "p1.png", "sha256": "a" * 64, "size_bytes": 10, "width": 10, "height": 10,
        "source_to_image": [1, 0, 0, 1, 0, 0], "image_to_source": [1, 0, 0, 1, 0, 0],
    }}
    cfg_fp = extraction_config_fingerprint(settings, uuid4(), uuid4(), "b" * 64, "c" * 64, "rev1", EXTRACTION_REVISION)
    model_fps = {"PaddleOCR": "model-fp-v1"}
    store = BatchCheckpointStore(tmp_path / "ck", "rev1", cfg_fp, {"rev": "rev1"})
    store.prepare()
    attempt = Attempt(
        tool="PaddleOCR", status="extracted", duration_ms=12.0,
        version="3.4.1", scope_id="j1", scope_bbox=(0.0, 0.0, 100.0, 100.0), input_artifact_sha256="a" * 64,
    )
    elem = {"element_id": "e1", "kind": "text", "bbox": [1, 1, 5, 5], "raw_text": "hello", "attributes": {}}
    assert store.save_batch("primary", "PaddleOCR", [job], {"j1": (attempt, [elem])}, model_fp="model-fp-v1") == 1
    # Failed job is never saved as completed.
    failed_attempt = Attempt(tool="PaddleOCR", status="failed", error="boom", version="3.4.1", scope_id="j1")
    assert store.save_batch("primary", "PaddleOCR", [job], {"j1": (failed_attempt, [])}, model_fp="model-fp-v1") == 0

    batch_dir = next(store.batches_dir.iterdir())
    expected_jobs = {"PaddleOCR": {"j1": job}}
    tool, recovered = read_batch_checkpoint(
        batch_dir, expected_phase="primary", expected_config_fp=cfg_fp,
        expected_model_fps=model_fps, expected_jobs_by_tool=expected_jobs,
    )
    assert tool == "PaddleOCR" and len(recovered) == 1

    # Config change rejection
    with pytest.raises(StorageError, match="configuration mismatch"):
        read_batch_checkpoint(
            batch_dir, expected_phase="primary", expected_config_fp="different-cfg",
            expected_model_fps=model_fps, expected_jobs_by_tool=expected_jobs,
        )
    # Engine/model version change rejection
    with pytest.raises(StorageError, match="engine or model mismatch"):
        read_batch_checkpoint(
            batch_dir, expected_phase="primary", expected_config_fp=cfg_fp,
            expected_model_fps={"PaddleOCR": "model-fp-v2"}, expected_jobs_by_tool=expected_jobs,
        )
    # Stale job / artifact hash rejection
    stale_job = dict(job, artifact=dict(job["artifact"], sha256="f" * 64))
    with pytest.raises(StorageError, match="Stale extraction checkpoint"):
        read_batch_checkpoint(
            batch_dir, expected_phase="primary", expected_config_fp=cfg_fp,
            expected_model_fps=model_fps, expected_jobs_by_tool={"PaddleOCR": {"j1": stale_job}},
        )

    # Duplicate job rejection across two batches
    dup_dir = store.batches_dir / "p-duplicate"
    shutil.copytree(batch_dir, dup_dir)
    assert store.load_completed("primary", {"PaddleOCR": [job]}, model_fps) == {}
    with pytest.raises(StorageError):
        # Corrupting manifest.json fails checksum check
        manifest = batch_dir / "manifest.json"
        raw = manifest.read_bytes()
        manifest.write_bytes(raw[:-2] + b"x}")
        read_batch_checkpoint(
            batch_dir, expected_phase="primary", expected_config_fp=cfg_fp,
            expected_model_fps=model_fps, expected_jobs_by_tool=expected_jobs,
        )

    # Store-level load_completed rejects corrupted batch and deduplicates valid ones.
    loaded = store.load_completed("primary", {"PaddleOCR": [job]}, model_fps)
    assert list(loaded.get("PaddleOCR", {})) == ["j1"]

    # Incompatible configuration gets a fresh active directory while retaining the prior one.
    store2 = BatchCheckpointStore(tmp_path / "ck", "rev1", "changed-cfg", {"rev": "rev1"})
    store2.prepare()
    assert list(store2.batches_dir.iterdir()) == []
    assert list((tmp_path / "ck").glob(".preserved-ckpt-*"))


def test_prepare_preserves_checkpoint_data_when_runtime_fingerprint_changes(tmp_path):
    settings = _make_settings(tmp_path)
    root = tmp_path / "checkpoint-root"
    identity = {"run_id": "run", "document_id": "document", "revision": "revision"}
    original = BatchCheckpointStore(root, "revision", "cpu-config", identity)
    original.prepare()
    retained = original.batches_dir / "retained-evidence.bin"
    retained.write_bytes(b"authenticated checkpoint bytes")

    changed = BatchCheckpointStore(root, "revision", "cuda-config", identity)
    changed.prepare()

    preserved = list(root.glob(".preserved-ckpt-*"))
    assert len(preserved) == 1
    assert (preserved[0] / "b" / retained.name).read_bytes() == b"authenticated checkpoint bytes"
    new_meta = json.loads(read_checked_manifest(changed.meta_dir))
    assert new_meta["config_fingerprint"] == "cuda-config"


def test_configured_cuda_uses_cpu_checkpoint_identity_when_ram_guard_selects_cpu(tmp_path, monkeypatch):
    worker = tmp_path / "gpu" / "Scripts" / "python.exe"
    worker.parent.mkdir(parents=True)
    worker.write_bytes(b"synthetic executable path")
    requested = _make_settings(tmp_path / "data", compute_device="cuda", paddle_gpu_python=worker)
    cpu = requested.model_copy(update={"compute_device": "cpu"})
    args = (uuid4(), uuid4(), "a" * 64, "b" * 64, "revision", EXTRACTION_REVISION)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("Memory", (), {"available": 2 * 1024**3})())
    assert effective_compute_device(requested) == "cpu"
    assert extraction_config_fingerprint(requested, *args) == extraction_config_fingerprint(cpu, *args)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("Memory", (), {"available": 4 * 1024**3})())
    assert effective_compute_device(requested) == "cuda"
    assert extraction_config_fingerprint(requested, *args) != extraction_config_fingerprint(cpu, *args)


def test_completeness_guard_rejects_missing_pages_duplicates_and_pending_regions():
    doc = uuid4()
    pages = [
        PageAnalysis(page_index=i, page_number=i+1, page_id=f"{doc.hex}:{i+1}", status="analyzed",
                     content=content, native_characters=chars, source_box=(0, 0, 10, 10), duration_ms=0)
        for i, (content, chars) in enumerate((("native_text", 3), ("blank", 0)))
    ]
    analysis = PdfAnalysis(
        run_id=uuid4(), document_id=doc, sha256="a"*64, status="analyzed",
        page_count=2, coverage_complete=True, pages=pages, duration_ms=0, options=AnalysisOptions(),
    )
    p1 = ExtractedPage(page_id=pages[0].page_id, page_number=1, status="extracted", regions=[
        ExtractionRegion(region_id=pages[0].page_id, bbox=pages[0].source_box, status="extracted", reason="ok", elements=[
            SourceElement(element_id="dup", kind="text", raw_text="a"),
            SourceElement(element_id="dup", kind="text", raw_text="b"),
        ]),
    ])
    p2 = ExtractedPage(page_id=pages[1].page_id, page_number=2, status="blank", regions=[
        ExtractionRegion(region_id=pages[1].page_id, bbox=pages[1].source_box, status="blank", reason="ok"),
    ])
    with pytest.raises(StorageError, match="Duplicate"):
        verify_extraction_completeness(analysis, [p1, p2])
    with pytest.raises(StorageError, match="Incomplete extraction page census"):
        verify_extraction_completeness(analysis, [p2])
    with pytest.raises(StorageError, match="region census"):
        verify_extraction_completeness(analysis, [p1.model_copy(update={"regions": []}), p2])
    p1.regions[0].elements.pop()
    p1.regions[0].reason = "native_text_pending"
    with pytest.raises(StorageError, match="Incomplete region"):
        verify_extraction_completeness(analysis, [p1, p2])


def test_same_size_large_model_replacement_invalidates_fingerprint(tmp_path):
    model = tmp_path / "inference.pdiparams"
    model.write_bytes(b"a" * (3 * 1024**2))
    before = model_fingerprint("PP-StructureV3", tmp_path)
    with model.open("r+b") as handle:
        handle.write(b"b")
    assert model_fingerprint("PP-StructureV3", tmp_path) != before


def test_checksummed_but_malformed_batch_is_retried(tmp_path):
    import json

    store = BatchCheckpointStore(tmp_path, "rev", "config", {})
    store.prepare()
    job = {"key": "j", "region": "r", "page_number": 1, "bbox": [0, 0, 8, 8]}
    attempt = Attempt(tool="PaddleOCR", status="extracted", scope_id="j", scope_bbox=job["bbox"], version="v")
    elements = [{"kind": "text", "raw_text": "units", "bbox": [1, 1, 3, 3]}]
    store.save_batch("primary", "PaddleOCR", [job], {"j": (attempt, elements)}, model_fp="v")
    folder, = store.batches_dir.iterdir()
    raw = json.loads((folder / "manifest.json").read_bytes())
    raw["jobs"][0]["elements"][0]["bbox"] = [3, 3, 1, 1]
    shutil.rmtree(folder)
    folder.mkdir()
    stage_manifest(folder, json.dumps(raw).encode())
    assert store.load_completed("primary", {"PaddleOCR": [job]}, {"PaddleOCR": "v"}) == {}


def test_checkpoint_resume_saves_time_after_ocr_interruption(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCINTEL_PERFORMANCE_TRACE", "1")
    settings = _make_settings(tmp_path / "run")
    run_id, doc_id = _ingest_synthetic_pdf(settings, page_count=2, all_raster=True)

    # Baseline uninterrupted extraction timing
    settings_full = _make_settings(tmp_path / "full")
    run_full, doc_full = _ingest_synthetic_pdf(settings_full, page_count=2, all_raster=True)
    t0 = perf_counter()
    uninterrupted = PdfExtractionService(settings_full).extract(run_full, doc_full)
    uninterrupted_s = perf_counter() - t0

    # Interrupt during PP-StructureV3 (after PaddleOCR batches already committed checkpoints!)
    actual_run = service.run_extraction_worker

    def fail_on_table(tool, stage, jobs, source_hash, timeout):
        if tool == "PP-StructureV3":
            raise StorageError("simulated crash during table extraction")
        return actual_run(tool, stage, jobs, source_hash, timeout)

    monkeypatch.setattr(service, "run_extraction_worker", fail_on_table)
    with pytest.raises(StorageError, match="simulated crash during table extraction"):
        PdfExtractionService(settings).extract(run_id, doc_id)

    monkeypatch.setattr(service, "run_extraction_worker", actual_run)
    calls_on_resume = []

    def track_resume(tool, stage, jobs, source_hash, timeout):
        calls_on_resume.append((tool, len(jobs)))
        return actual_run(tool, stage, jobs, source_hash, timeout)

    monkeypatch.setattr(service, "run_extraction_worker", track_resume)
    t1 = perf_counter()
    resumed = PdfExtractionService(settings).extract(run_id, doc_id)
    resumed_s = perf_counter() - t1

    assert all(tool != "PaddleOCR" for tool, _ in calls_on_resume)
    assert _norm_pages(resumed, doc_id) == _norm_pages(uninterrupted, doc_full)
    saved_s = uninterrupted_s - resumed_s
    print(
        f"CHECKPOINT_TIMING uninterrupted={uninterrupted_s:.2f}s "
        f"resumed={resumed_s:.2f}s saved={saved_s:.2f}s calls_on_resume={calls_on_resume}"
    )
    assert saved_s > 0
