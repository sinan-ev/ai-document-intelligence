"""Live PDF analysis checks with fixture expectations defined outside the worker."""

import asyncio
import json
import os
import subprocess
from hashlib import sha256
from io import BytesIO
from uuid import uuid4

import httpx
import pytest

from app.core.config import PROJECT_ROOT
from app.core.exceptions import ExtractionError, SecurityError
from app.ingestion.service import IntakeService
from app.main import create_app
from app.preprocessing.service import PdfAnalysisService
from app.schemas.intake import IntakeReceipt
from app.schemas.pdf_analysis import AnalysisOptions, PdfAnalysis

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_CLAMAV_RUNTIME_TESTS") != "1",
    reason="requires the installed Paddle worker and live project ClamAV",
)

# Independent design oracle, in physical page order. Never passed to analysis.
EXPECTED_CONTENT = (
    "native_text", "raster", "mixed", "native_text", "raster", "native_text",
    "native_text", "native_text", "blank", "unknown",
)


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    output = tmp_path_factory.mktemp("pdf-analysis-cases")
    subprocess.run(
        [str(PROJECT_ROOT / ".venv-paddle/Scripts/python.exe"),
         str(PROJECT_ROOT / "tests/fixture_generators/generate_pdf_analysis_cases.py"), str(output)],
        check=True, timeout=60,
    )
    return output


def admit(settings, mail, cases, name):
    data = (cases / f"{name}.pdf").read_bytes()
    receipt = IntakeService(settings).ingest(
        BytesIO(mail([(data, f"{name}.pdf")]).as_bytes()), f"{name}.eml",
    )
    item, = receipt.attachments
    assert item.integrity.sha256 == sha256(data).hexdigest()
    return receipt, item


def test_live_page_analysis_and_readback(settings, mail, cases):
    async def upload():
        packet = mail([((cases / "multipage.pdf").read_bytes(), "multipage.pdf")])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(settings)), base_url="http://test") as client:
            response = await client.post("/intake/eml", content=packet.as_bytes(), headers={
                "Authorization": "Bearer synthetic-intake-token",
                "Content-Type": "message/rfc822",
                "X-EML-Filename": "multipage.eml",
            })
            assert response.status_code == 201, response.json()
            return response.json()

    receipt = IntakeReceipt.model_validate(asyncio.run(upload()))
    item, = receipt.attachments
    assert receipt.status == "accepted"
    service = PdfAnalysisService(settings)
    root = settings.processed_dir / "pdf-analysis" / receipt.run_id.hex
    abandoned = root / ".pending-interrupted-control"
    abandoned.mkdir(parents=True)
    (abandoned / "worker.json").write_text('{"incomplete":', encoding="ascii")
    endpoint = f"/intake/{receipt.run_id}/attachments/{item.attachment_id}/pdf-analysis"

    async def request():
        app = create_app(settings)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.post(endpoint)).status_code == 401
            response = await client.post(endpoint, headers={"Authorization": "Bearer synthetic-intake-token"})
            assert response.status_code == 200, response.json()
            return response.json()

    payload = asyncio.run(request())
    report = service.analyze(receipt.run_id, item.attachment_id)
    assert report.model_dump(mode="json") == payload
    assert report.status == "analyzed" and report.coverage_complete
    assert report.page_count == 10 and report.sha256 == item.integrity.sha256
    assert tuple(p.content for p in report.pages) == EXPECTED_CONTENT
    assert [p.page_number for p in report.pages] == list(range(1, 11))
    native, scan, mixed, rotated, skew, columns, table, chart, blank, unknown = report.pages
    assert native.artifacts == blank.artifacts == []
    assert scan.raster_coverage > .98 and any(r.plan.primary == "PaddleOCR" for r in scan.regions)
    assert mixed.raster_coverage > .55 and "possible_incomplete_text_layer" in mixed.uncertainty
    assert rotated.rotation == 90 and rotated.media_box == (0, 0, 300, 360)
    assert rotated.crop_box == (12, 20, 288, 340) and rotated.source_box == (0, 0, 276, 320)
    assert rotated.pdf_to_source == (1, 0, 0, -1, -12, 340)
    raw, upright = rotated.artifacts
    assert (raw.width, raw.height, upright.width, upright.height) == (534, 460, 460, 534)
    def transform(point, matrix):
        x, y = point
        a, b, c, d, e, f = matrix
        return a*x+c*y+e, b*x+d*y+f

    assert transform((20, 30), raw.source_to_image) == pytest.approx((483.3333, 33.3333), abs=.02)
    assert transform((20, 30), upright.source_to_image) == pytest.approx((33.3333, 49.6667), abs=.02)
    assert 4 < skew.skew_degrees < 6
    prepared = next(a for a in skew.artifacts if a.name.endswith("-prepared.png"))
    assert any(op.startswith("deskew_") for op in prepared.operations)
    assert "local_contrast_enhancement" in prepared.operations
    assert columns.multi_column
    grid = next(r for r in table.regions if r.kind == "table")
    assert grid.bbox == pytest.approx((35, 90, 265, 207), abs=4)
    assert grid.crop and grid.plan.primary == "PP-StructureV3" and grid.plan.alternative == "Docling"
    visual = next(r for r in chart.regions if r.kind == "chart_or_figure")
    assert visual.plan.primary == "PaddleOCR-VL" and visual.plan.availability == "blocked"
    assert unknown.plan.availability == "blocked"
    for page in report.pages:
        for artifact in page.artifacts:
            source = (92.25, 74.125)
            assert transform(transform(source, artifact.source_to_image), artifact.image_to_source) == pytest.approx(
                source, abs=.005,
            )
    manifest, = root.glob("*/manifest.json")
    pngs = list(manifest.parent.glob("*.png"))
    print("STEP03", report.duration_ms, report.peak_working_set_bytes, manifest.stat().st_size,
          sum(p.stat().st_size for p in pngs), len(pngs),
          [(p.page_number, p.content, round(p.duration_ms, 2), round(p.render_ms, 2)) for p in report.pages])
    assert not (manifest.parent / "source.pdf").exists()
    assert abandoned.is_dir()
    assert service.analyze(receipt.run_id, item.attachment_id) == report
    pngs[0].write_bytes(b"tampered output")
    with pytest.raises(SecurityError):
        service.analyze(receipt.run_id, item.attachment_id)


def test_live_admission_rejections(settings, mail, cases):
    service = PdfAnalysisService(settings)
    with pytest.raises(SecurityError):
        service.analyze(uuid4(), uuid4())
    receipt, item = admit(settings, mail, cases, "native")
    path = settings.originals_dir / receipt.run_id.hex / f"{item.attachment_id.hex}.bin"
    source = path.read_bytes()
    path.write_bytes(b"x" + source[1:])
    with pytest.raises(SecurityError):
        service.analyze(receipt.run_id, item.attachment_id)


@pytest.mark.parametrize("name, error", [
    ("encrypted", "pdf_encryption_unsupported"), ("corrupt", "invalid_pdf_structure"),
])
def test_live_unsuitable_document(settings, mail, cases, name, error):
    receipt, item = admit(settings, mail, cases, name)
    if receipt.status == "accepted":
        result = PdfAnalysisService(settings).analyze(receipt.run_id, item.attachment_id)
        assert result.status in {"held", "failed"}
        assert result.error in {error, "pdf_has_no_accessible_pages"}
        print("STEP03 unsuitable", name, result.status, result.error, result.page_count)
    else:
        assert receipt.status in {"held", "rejected"} and receipt.reason
        with pytest.raises(SecurityError):
            PdfAnalysisService(settings).analyze(receipt.run_id, item.attachment_id)
        print("STEP03 unsuitable", name, receipt.status, receipt.reason)


def test_live_render_budget_failure(settings, mail, cases):
    receipt, item = admit(settings, mail, cases, "scan")
    report = PdfAnalysisService(settings).analyze(
        receipt.run_id, item.attachment_id, AnalysisOptions(max_pixels=10_000),
    )
    assert report.status == "partial" and report.coverage_complete
    assert report.pages[0].status == "failed" and report.pages[0].error == "render_budget_exceeded"


def test_live_worker_timeout_then_restart(settings, mail, cases):
    receipt, item = admit(settings, mail, cases, "native")
    short = settings.model_copy(update={"pdf_analysis_timeout_seconds": .001})
    with pytest.raises(ExtractionError, match="^pdf_worker_timeout$"):
        PdfAnalysisService(short).analyze(receipt.run_id, item.attachment_id)
    assert not list(settings.processed_dir.rglob("manifest.json"))
    fresh = PdfAnalysisService(settings).analyze(receipt.run_id, item.attachment_id)
    assert fresh.status == "analyzed" and fresh.page_count == 1
    assert len(list(settings.processed_dir.rglob("manifest.json"))) == 1


def test_live_admit_separate_page_fixtures(settings, mail, cases):
    names = ("native", "scan", "mixed", "rotated", "skew", "columns", "table", "chart", "blank", "unknown")
    data = [(cases / f"{name}.pdf").read_bytes() for name in names]
    receipt = IntakeService(settings).ingest(
        BytesIO(mail([(raw, f"{name}.pdf") for name, raw in zip(names, data, strict=True)]).as_bytes()),
        "individual-pages.eml",
    )
    assert receipt.status == "accepted", receipt.reason
    assert [item.integrity.sha256 for item in receipt.attachments] == [sha256(raw).hexdigest() for raw in data]
    assert all(item.scan.verdict == "clean" and item.detected_type == "application/pdf" for item in receipt.attachments)


@pytest.mark.parametrize("operation, error", [
    ("Page.get_pixmap", "render_failed"), ("Document.load_page", "page_inaccessible"),
])
def test_native_worker_fault_with_admitted_pdf(monkeypatch, settings, mail, cases, operation, error):
    receipt, item = admit(settings, mail, cases, "scan")
    assert receipt.status == "accepted"

    def failing_worker(stage, request, timeout):
        script = (
            "import sys; from unittest.mock import patch; "
            "sys.path.insert(0, sys.argv[1]); from app.preprocessing import pdf_worker; "
            f"fault = patch.object(pdf_worker.fitz.{operation.split('.')[0]}, "
            f"{operation.split('.')[1]!r}, side_effect=RuntimeError('simulated native failure')); "
            "fault.start(); sys.exit(pdf_worker.main())"
        )
        subprocess.run(
            [str(PROJECT_ROOT / ".venv-paddle/Scripts/python.exe"), "-I", "-c", script, str(PROJECT_ROOT)],
            cwd=stage, input=json.dumps(request).encode("ascii"), check=True, timeout=timeout,
        )
        return PdfAnalysis.model_validate_json((stage / "worker.json").read_bytes())

    monkeypatch.setattr("app.preprocessing.service.run_worker", failing_worker)
    result = PdfAnalysisService(settings).analyze(receipt.run_id, item.attachment_id)
    assert result.status == "partial" and result.coverage_complete and result.page_count == 1
    assert result.pages[0].status == "failed" and result.pages[0].error == error
