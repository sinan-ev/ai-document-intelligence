"""Exercise visual routing on scan-cleared documents with authored geometry."""

import os
import subprocess
from collections import Counter
from hashlib import sha256
from io import BytesIO
from time import perf_counter

import pytest

from app.core.exceptions import StorageError
from app.extraction import service
from app.ingestion.service import IntakeService
from app.preprocessing.service import PdfAnalysisService
from tests.integration.test_pdf_render_batches import PADDLE

pytestmark = pytest.mark.skipif(os.environ.get("RUN_CLAMAV_RUNTIME_TESTS") != "1", reason="requires local ClamAV")

GENERATE = """
import sys
import cv2
import numpy as np
import pymupdf as fitz

def chart(page, x, y):
    page.draw_line((x, y), (x+160, y))
    for offset, height in ((24, 53), (78, 81)):
        page.draw_rect((x+offset, y-height, x+offset+28, y), fill=(.2, .45, .65))

with fitz.open() as doc:
    page = doc.new_page(width=595, height=750)
    chart(page, 35, 180)
    chart(page, 220, 180)
    page.draw_rect((5, 5, 590, 9), color=None, fill=(.2, .3, .4))
    page.draw_rect((15, 7, 570, 11), color=None, fill=(.3, .4, .5))
    for y in (280, 320, 360):
        page.draw_line((35,y), (235,y))
    for x in (35,135,235):
        page.draw_line((x,280), (x,360))
    pixels = np.full((80, 125, 3), 255, dtype=np.uint8)
    cv2.putText(pixels, 'SCAN', (5,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)
    _, encoded = cv2.imencode('.png', pixels)
    page.insert_image(fitz.Rect(370, 280, 500, 370), stream=encoded.tobytes())
    for x, label in ((45, 'Review'), (174, 'Release')):
        page.draw_rect((x,540,x+89,578), fill=(.8,.85,.9))
        page.insert_text((x+6,565), label)
    page.draw_line((134,560), (174,560))
    page.draw_polyline([(167,553),(174,560),(167,567)])
    page.draw_rect((390,540,445,595), color=None, fill=(.8,.2,.2))
    page.draw_rect((420,565,485,610), color=None, fill=(.3,.2,.8))
    page = doc.new_page(width=595, height=750)
    chart(page, 40, 180)
    page.set_rotation(90)
    doc.save(sys.argv[1], deflate=True)
"""


@pytest.fixture
def visual_document(settings, mail, tmp_path):
    path = tmp_path / "visual-regions.pdf"
    subprocess.run([str(PADDLE), "-B", "-I", "-c", GENERATE, str(path)], timeout=90, check=True)
    original = path.read_bytes()
    receipt = IntakeService(settings).ingest(BytesIO(mail([(original, path.name)]).as_bytes()), "visual.eml")
    item, = receipt.attachments
    assert receipt.status == "accepted" and item.scan.verdict == "clean"
    assert item.integrity.sha256 == sha256(original).hexdigest()
    started = perf_counter()
    analysis = PdfAnalysisService(settings).analyze(receipt.run_id, item.attachment_id)
    print(f"Visual analysis {perf_counter()-started:.3f}s, peak worker bytes {analysis.peak_working_set_bytes}")
    return analysis


def test_visual_census_and_scoped_coordinates(visual_document):
    analysis = visual_document
    assert analysis.coverage_complete and analysis.status == "analyzed"
    first, rotated = analysis.pages
    assert rotated.rotation == 90
    assert Counter(r.visual_classification for r in first.regions if r.visual_classification) == {
        "chart": 2, "diagram": 1, "decorative": 1, "ambiguous": 1,
    }
    assert Counter(r.kind for r in first.regions)["table"] == 1
    assert Counter(r.kind for r in first.regions)["image"] == 1
    records, jobs = service.plan_jobs(analysis, enable_visual=True)
    assert len(jobs["PaddleOCR-VL"]) == 4
    assert jobs["PaddleOCR"] and jobs["Docling"]
    for page in analysis.pages:
        expected = {region.region_id for region in page.regions}
        if page.native_characters:
            expected.add(page.page_id)

        # The authored rotated chart page has visible vector content
        # without a native text layer. OCR recovery must remain explicit.
        if page.page_number == rotated.page_number:
            assert page.status == "analyzed"
            assert page.content == "unknown"
            assert page.ink_fraction
            assert not page.native_characters

            key = f"{page.page_id}:vector-text"
            expected.add(key)

            recovery = records[page.page_id][key]
            assert recovery.planned_tool == "PaddleOCR"
            assert recovery.reason == "vector_text_ocr_pending"
            assert recovery.bbox == page.source_box

            recovery_jobs = [
                job for job in jobs["PaddleOCR"]
                if job["region"] == key
            ]

            assert len(recovery_jobs) == 1
            assert recovery_jobs[0]["bbox"] == page.source_box
            assert recovery_jobs[0]["page_number"] == page.page_number

        assert set(records[page.page_id]) == expected
    for job in jobs["PaddleOCR-VL"]:
        artifact = job["artifact"]
        assert artifact["name"].endswith("-crop.png")
        assert service.intersection(job["bbox"], job["figure_bbox"]) == job["figure_bbox"]
        if wider := job.get("visual_wider_scope"):
            assert service.intersection(wider["bbox"], job["bbox"]) == job["bbox"]
            for other in jobs["PaddleOCR-VL"]:
                if other is not job and other["page_number"] == job["page_number"]:
                    assert not service.intersection(wider["bbox"], other["figure_bbox"])
        x, y = job["figure_bbox"][:2]
        def transform(point, matrix):
            u, v = point
            a, b, c, d, e, f = matrix
            return a*u+c*v+e, b*u+d*v+f
        assert transform(transform((x, y), artifact["source_to_image"]), artifact["image_to_source"]) == pytest.approx((x, y), abs=.005)
    assert "undo_pdf_rotation_90" in jobs["PaddleOCR-VL"][-1]["artifact"]["operations"]
    first_job, neighbor = jobs["PaddleOCR-VL"][:2]
    response = dict(kind="chart_or_figure", label="visual_candidate", bbox=first_job["figure_bbox"], attributes={
        "input_scope_bbox": first_job["bbox"], "input_artifact_sha256": first_job["artifact"]["sha256"],
    })
    assert service.visual_result_in_scope([response], first_job)
    assert not service.visual_result_in_scope([response], neighbor)
    assert not service.visual_result_in_scope([dict(response, attributes={**response["attributes"],
                                                                          "native_arrow_geometry": []})], first_job)
    disabled, _ = service.plan_jobs(analysis)
    assert all(disabled[first.page_id][r.region_id].visual_outcome == "unavailable"
               for r in first.regions if r.kind == "chart_or_figure")


def test_visual_checkpoints_and_deferral_preserve_all_regions(settings, visual_document, monkeypatch):
    settings = settings.model_copy(update={"paddle_vl_enabled": True})
    analysis = visual_document
    analyze = service.PdfExtractionService(settings).extract
    _, planned = service.plan_jobs(analysis, enable_visual=True)
    first, second, *remaining = [job["key"] for job in planned["PaddleOCR-VL"]]
    calls = []
    sessions = []
    restarting = False
    monkeypatch.setattr(service, "model_fingerprint", lambda *args: "synthetic-routing-control")

    def worker(tool, stage, jobs, source_hash, timeout):
        results = {}
        for job in jobs:
            if tool == "PaddleOCR-VL":
                sessions.append(service._ACTIVE_WORKER_SESSION.get())
                assert len(jobs) == 1
                artifact = job["artifact"]
                assert sha256((stage / artifact["name"]).read_bytes()).hexdigest() == artifact["sha256"]
                calls.append((job["key"], bool(job.get("visual_context_retry"))))
                if job["key"] == second and not restarting:
                    raise StorageError("synthetic interruption")
            error = ("visual_insufficient_available_ram" if tool == "PaddleOCR-VL" and job["key"] == second
                     else None)
            elements = []
            if tool == "PaddleOCR-VL" and job["key"] == first and not job.get("visual_context_retry"):
                elements = [dict(kind="chart_or_figure", bbox=job["figure_bbox"], label="visual_candidate",
                                 supporting=True, raw_text="Synthetic figure reading", attributes={
                                     "input_scope_bbox": job["bbox"], "input_artifact_sha256": job["artifact"]["sha256"],
                                 })]
            status = "failed" if error else "extracted" if elements else "empty"
            results[job["key"]] = dict(status=status, elements=elements, error=error, duration_ms=1)
        return dict(results=results, peak_working_set_bytes=None, version="synthetic-control")

    monkeypatch.setattr(service, "run_extraction_worker", worker)
    with pytest.raises(StorageError, match="synthetic interruption"):
        analyze(analysis.run_id, analysis.document_id)
    assert calls == [(first, False), (second, False)]
    restarting = True
    calls.clear()
    sessions.clear()
    result = analyze(analysis.run_id, analysis.document_id)
    assert calls == [(second, False), (first, True)]
    assert sessions[0] is sessions[1]
    assert result.status == "partial" and result.page_count == 2
    regions = {r.region_id: r for p in result.pages for r in p.regions}
    assert regions[first].visual_outcome == "failed" and len(regions[first].attempts) == 2
    assert all(regions[key].visual_outcome == "deferred" and regions[key].status == "blocked"
               for key in (second, *remaining))
    assert regions[second].attempts and all(not regions[key].attempts for key in remaining)
    assert sum(r.visual_outcome == "unscheduled" for r in regions.values()) == 2
    assert any(r.reason == "decorative_vector_preserved" and r.status == "preserved" for r in regions.values())
