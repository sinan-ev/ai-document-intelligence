"""Scan-cleared synthetic coverage and render recovery controls."""

import json
import os
import subprocess
from hashlib import sha256
from io import BytesIO
from time import perf_counter

import pytest

from app.core.config import PROJECT_ROOT
from app.core.exceptions import ExtractionError, SecurityError
from app.extraction.service import plan_jobs
from app.ingestion.service import IntakeService
from app.preprocessing import service
from app.preprocessing.render_batches import render_stage_lock
from app.schemas.pdf_analysis import AnalysisOptions


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_CLAMAV_RUNTIME_TESTS") != "1",
    reason="requires the installed Paddle worker and project ClamAV",
)
PADDLE = PROJECT_ROOT / ".venv-paddle" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

GENERATE = r"""
import sys
import cv2
import numpy as np
import pymupdf as fitz

cv2.setNumThreads(1)

with fitz.open() as document:
    if sys.argv[2] in {"large", "batch-limit"}:
        rng = np.random.default_rng(118)
        pixels = rng.integers(0, 256, (1320, 1020, 3), dtype=np.uint8)
        ok, image = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 93])
        assert ok
        xref = None
        for _ in range(84 if sys.argv[2] == "large" else 4):
            page = document.new_page(width=612, height=792)
            xref = page.insert_image(page.rect, xref=xref) if xref else page.insert_image(
                page.rect, stream=image.tobytes())
    elif sys.argv[2] == "raster-grids":
        pixels = np.full((1320, 1020), 255, dtype=np.uint8)
        for row in range(9):
            for column in range(6):
                x, y = 5 + column * 169, 10 + row * 136
                for line in range(4):
                    cv2.line(pixels, (x, y + 37 * line), (x + 160, y + 37 * line), 0, 2)
                    cv2.line(pixels, (x + 53 * line, y), (x + 53 * line, y + 111), 0, 2)
        ok, image = cv2.imencode(".png", pixels)
        assert ok
        page = document.new_page(width=612, height=792)
        page.insert_image(page.rect, stream=image.tobytes())
    else:
        page = document.new_page()
        ok, image = cv2.imencode(".png", np.zeros((20, 20, 3), dtype=np.uint8))
        assert ok
        rect = fitz.Rect(50, 65, 90, 105)
        page.insert_image(rect, stream=image.tobytes())
        image_stream, = page.get_contents()
        document.update_stream(image_stream, document.xref_stream(image_stream) * 620)
        page = document.new_page()
        page.draw_rect(fitz.Rect(10, 10, 14, 14), color=None, fill=(.5, .5, .5))
        drawing_stream, = page.get_contents()
        document.update_stream(drawing_stream, document.xref_stream(drawing_stream) * 2105)
        page.draw_rect(fitz.Rect(250, 310, 280, 410), color=None, fill=(1, 0, 0))
        page.draw_rect(fitz.Rect(309, 350, 339, 410), color=None, fill=(0, 1, 0))
        page.draw_line((245, 410), (355, 410))
        page = document.new_page()
        shape = page.new_shape()
        for n in range(600):
            shape.insert_text((20+(n//30)*28, 30+(n%30)*25), "X", fontsize=4, rotate=90)
        shape.commit()
    document.save(sys.argv[1], deflate=True, garbage=4)
"""


def admit(settings, mail, path, kind):
    subprocess.run([str(PADDLE), "-B", "-I", "-c", GENERATE, str(path), kind], check=True, timeout=90)
    original = path.read_bytes()
    intake = IntakeService(settings).ingest(BytesIO(mail([(original, path.name)]).as_bytes()), "batch-test.eml")
    item, = intake.attachments
    assert intake.status == "accepted" and item.scan.verdict == "clean"
    assert item.integrity.sha256 == sha256(original).hexdigest()
    return intake.run_id, item.attachment_id, item.integrity.sha256


def interrupt_after(monkeypatch, pages):
    real_worker = service.run_worker_process
    interrupt = """
import sys
sys.path.insert(0, sys.argv[1])
from app.preprocessing import pdf_worker
original = pdf_worker.analyze
def interrupted(*args, page_completed, **kwargs):
    def stop(count):
        page_completed(count)
        if count == int(sys.argv[2]):
            raise SystemExit(99)
    return original(*args, page_completed=stop, **kwargs)
pdf_worker.analyze = interrupted
sys.exit(pdf_worker.main())
"""

    def fail_after_checkpoint(command, *args, **kwargs):
        return real_worker([command[0], "-B", "-I", "-c", interrupt, str(PROJECT_ROOT), str(pages)], *args, **kwargs)

    monkeypatch.setattr(service, "run_worker_process", fail_after_checkpoint)


def test_large_render_batches_resume_and_preserve_verified_artifacts(settings, mail, tmp_path, monkeypatch):
    run, document, digest = admit(settings, mail, tmp_path / "large.pdf", "large")
    options = AnalysisOptions(enhance_low_contrast=False)
    root = settings.processed_dir / "pdf-analysis" / run.hex
    with monkeypatch.context() as patch:
        interrupt_after(patch, 11)
        with pytest.raises(ExtractionError, match="^pdf_worker_failed$"):
            service.PdfAnalysisService(settings).analyze(run, document, options)
    stage, = (path for path in root.glob(".analysis-*") if path.is_dir())
    checkpoint, = stage.glob("render-batch-*.json")
    saved = json.loads(checkpoint.read_bytes())["payload"]["pages"]
    assert [row["page_number"] for row in saved] == list(range(1, 9))
    first = stage / "p1-raw.png"
    orphan = stage / "p11-raw.png"
    assert orphan.is_file()
    first_time = first.stat().st_mtime_ns

    started = perf_counter()
    result = service.PdfAnalysisService(settings).analyze(run, document, options)
    wall = perf_counter() - started
    published = root / service.analysis_revision(service.analysis_request(settings, run, document, digest, options))
    assert published.is_dir() and not stage.exists()
    assert not (published / "source.pdf").exists()
    assert result.sha256 == digest and result.status == "analyzed" and result.coverage_complete
    assert [page.page_number for page in result.pages] == list(range(1, 85))
    assert not any(page.error or not page.artifacts for page in result.pages)
    assert len(result.render_batches) > 1
    assert all(batch.size_bytes <= options.max_artifact_bytes for batch in result.render_batches)
    retained = sum(batch.size_bytes for batch in result.render_batches)
    assert retained > 256 * 1024**2
    assert sum(path.stat().st_size for path in published.glob("*.png")) == retained
    assert (published / first.name).stat().st_mtime_ns == first_time
    assert [page.duration_ms for page in result.pages[:8]] == [page["duration_ms"] for page in saved]
    assert sha256((published / orphan.name).read_bytes()).hexdigest() == result.pages[10].artifacts[0].sha256
    assert service.PdfAnalysisService(settings).analyze(run, document, options) == result
    print("synthetic large", dict(pages=result.page_count, bytes=retained, batches=len(result.render_batches),
          max_batch=max(batch.size_bytes for batch in result.render_batches),
          peak_worker_rss=result.peak_working_set_bytes, worker_ms=result.duration_ms, resume_wall_s=wall))
    (published / first.name).write_bytes(b"corrupt")
    with pytest.raises(SecurityError):
        service.PdfAnalysisService(settings).analyze(run, document, options)


def test_complete_observation_census_and_explicit_smaller_budget(settings, mail, tmp_path):
    run, document, _ = admit(settings, mail, tmp_path / "census.pdf", "census")
    analyze = service.PdfAnalysisService(settings).analyze
    restricted = analyze(run, document, AnalysisOptions(max_page_observations=512, max_page_regions=48))
    limited = analyze(run, document, AnalysisOptions(max_page_regions=48))
    complete = analyze(run, document)
    assert restricted.coverage_complete and restricted.pages[0].error == "analysis_census_budget_exceeded"
    assert restricted.pages[0].observation_counts["images"] == 620
    assert limited.pages[0].error == "analysis_census_budget_exceeded"
    assert "regions_limit_exceeded" in limited.pages[0].uncertainty
    assert complete.status == "analyzed" and complete.page_count == 3
    images, vectors, text = complete.pages
    assert images.observation_counts["images"] == 620
    assert len([region for region in images.regions if region.kind == "image"]) == 620
    assert len({region.crop for region in images.regions if region.kind == "image"}) == 1
    assert images.observation_counts["reused_crops"] == 619
    records, jobs = plan_jobs(complete)
    assert set(records[images.page_id]) == {region.region_id for region in images.regions}
    job, = jobs["PaddleOCR"]
    assert job["artifact"]["name"] == images.regions[0].crop
    assert len([record for record in records[images.page_id].values() if record.status == "preserved"]) == 619
    assert vectors.observation_counts["drawings"] == 2108
    assert any(region.kind == "chart_or_figure" and region.bbox[0] > 200 for region in vectors.regions)
    assert text.observation_counts["text_lines"] == text.observation_counts["rotated_lines"] == 600
    assert analyze(run, document, restricted.options) == restricted
    print("synthetic census", [p.observation_counts for p in complete.pages], complete.peak_working_set_bytes,
          complete.duration_ms)


def test_renders_roll_over_before_the_byte_limit_when_page_limit_is_not_reached(settings, mail, tmp_path, monkeypatch):
    run, document, digest = admit(settings, mail, tmp_path / "batch-limit.pdf", "batch-limit")
    options = AnalysisOptions(max_artifact_bytes=6 * 1024**2, enhance_low_contrast=False)
    analyze = service.PdfAnalysisService(settings).analyze
    revision = service.analysis_revision(service.analysis_request(settings, run, document, digest, options))
    root = settings.processed_dir / "pdf-analysis" / run.hex
    root.mkdir(parents=True)
    stage = root / f".analysis-{revision}"
    with render_stage_lock(stage):
        with pytest.raises(ExtractionError, match="^pdf_analysis_stage_busy$"):
            analyze(run, document, options)
        assert not stage.exists()
    with monkeypatch.context() as patch:
        interrupt_after(patch, 2)
        with pytest.raises(ExtractionError, match="^pdf_worker_failed$"):
            analyze(run, document, options)
    checkpoint, = stage.glob("render-batch-*.json")
    saved, = json.loads(checkpoint.read_bytes())["payload"]["pages"]
    assert saved["page_number"] == 1
    report = analyze(run, document, options)
    assert report.status == "analyzed" and report.page_count == 4
    assert report.pages[0].duration_ms == saved["duration_ms"]
    assert [(batch.first_page, batch.last_page) for batch in report.render_batches] == [(n, n) for n in range(1, 5)]
    assert all(3 * 1024**2 < batch.size_bytes <= options.max_artifact_bytes for batch in report.render_batches)


def test_raster_grids_after_old_contour_limit_are_preserved(settings, mail, tmp_path):
    run, document, _ = admit(settings, mail, tmp_path / "raster-grids.pdf", "raster-grids")
    report = service.PdfAnalysisService(settings).analyze(run, document)
    page, = report.pages
    assert page.status == "analyzed"
    assert page.observation_counts["raster_contours"] >= 54
    assert len([region for region in page.regions if region.kind == "table"]) == 54
