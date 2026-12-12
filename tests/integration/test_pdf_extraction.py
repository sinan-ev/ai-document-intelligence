"""Independent checks of live extraction from pre-scanned synthetic receipts."""

import asyncio
import json
import os
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest

from app.core.config import PROJECT_ROOT, Settings
from app.core.exceptions import ExtractionError, SecurityError, StorageError
from app.extraction import service
from app.main import create_app
from app.preprocessing.service import PdfAnalysisService, analysis_request, analysis_revision
from app.schemas.extracted_pdf import ExtractedPdf
from app.schemas.pdf_analysis import AnalysisOptions


@pytest.fixture(scope="module")
def pre_scanned():
    supplied = os.environ.get("STEP04_TEST_DATA")
    if not supplied:
        pytest.skip("requires STEP04_TEST_DATA from synthetic live ClamAV preparation")
    root = Path(supplied).resolve()
    settings = Settings(_env_file=None, data_dir=root / "data", intake_api_key="synthetic-intake-token")
    receipts = {
        name: (UUID(item["run_id"]), UUID(item["document_id"]))
        for name, item in json.loads((root / "receipts.json").read_text()).items()
    }
    return settings, receipts


def all_elements(page):
    for region in page.regions:
        for element in region.elements:
            yield element
            yield from element.cells


def normalized(text):
    return " ".join(text.split())


def test_business_reference_and_coordinates(pre_scanned):
    settings, receipts = pre_scanned
    run, attachment = receipts["business"]

    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(settings)), base_url="http://test") as client:
            url = f"/intake/{run}/attachments/{attachment}/pdf-extraction"
            assert (await client.post(url)).status_code == 401
            response = await client.post(url, headers={"Authorization": "Bearer synthetic-intake-token"})
            assert response.is_success, response.json()
            return ExtractedPdf.model_validate(response.json())

    result = asyncio.run(request())
    analysis = PdfAnalysisService(settings).analyze(run, attachment)
    ref = json.loads((PROJECT_ROOT / "tests/references/synthetic_expected.json").read_text(encoding="utf-8"))
    matched, missing = [], []
    assert result.page_count == 2
    for name, expected in ref["evidence"].items():
        fields = expected.get("text", expected.get("fields"))
        if isinstance(fields, str):
            fields = [fields]
        page_number = expected["page"]
        page = result.pages[page_number-1]
        x0, y0, x1, y1 = expected["box"]
        a, b, c, d, e, f = analysis.pages[page_number-1].pdf_to_source
        points = [(a*x+c*y+e, b*x+d*y+f) for x, y in ((x0,y0),(x0,y1),(x1,y0),(x1,y1))]
        bounds = (min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points))
        for field in fields:
            readings = [
                item for item in all_elements(page) if item.raw_text and normalized(item.raw_text) == normalized(field)
                and item.bbox and service.area(service.intersection(bounds, item.bbox)) >= .5*service.area(item.bbox)
            ]
            (matched if readings else missing).append((name, field))
    print("STEP04 business readable and located", len(matched), "missing", missing)
    assert not missing
    table, = [e for e in all_elements(result.pages[0]) if e.kind == "table" and not e.supporting]
    structured = {(c.attributes["row"], c.attributes["column"]): normalized(c.raw_text or "") for c in table.cells}
    expected_table = [
        ["Metric", "FY 2024", "FY 2025"], ["Company revenue [1]", "1,000", "1,200"],
        ["Company profit", "200", "250"], ["Revenue growth target", "N/A", "15%"],
    ]
    gaps = [(r,c,value,structured.get((r,c))) for r,row in enumerate(expected_table) for c,value in enumerate(row)
            if structured.get((r,c)) != value]
    print("STEP04 business structured", len(structured), "cell differences", gaps,
          "milliseconds", round(result.duration_ms, 2))
    assert len(structured) == 12
    assert all(
        row == 0 and observed is not None and original.replace(" ", "") == observed.replace(" ", "")
        and any(e.raw_text == original and e.label == "native_line" for e in all_elements(result.pages[0]))
        for row, _, original, observed in gaps
    )
    for key, row, col in (("revenue_2024", 1, 1), ("revenue_2025", 1, 2), ("profit_2024", 2, 1),
                          ("profit_2025", 2, 2), ("target_2024", 3, 1), ("target_2025", 3, 2)):
        cell, = [c for c in table.cells if (c.attributes["row"], c.attributes["column"]) == (row, col)]
        x0, y0, x1, y1 = ref["evidence"][key]["box"]
        cx, cy = (cell.bbox[0]+cell.bbox[2])/2, (cell.bbox[1]+cell.bbox[3])/2
        assert x0 < cx < x1 and 792-y1 < cy < 792-y0
    assert any(r.attempts and r.attempts[0].tool == "Docling" for r in result.pages[0].regions)
    assert service.PdfExtractionService(settings).extract(run, attachment) == result


def test_raster_ocr_and_blocked_visual_coverage(pre_scanned):
    settings, receipts = pre_scanned
    extractor = service.PdfExtractionService(settings)
    result = extractor.extract(*receipts["multipage"])
    assert result.page_count == 10 and result.pages[8].status == "blank"
    assert result.status == "partial"
    for page in (result.pages[1], result.pages[2], result.pages[4]):
        assert any(r.attempts and r.attempts[0].tool == "PaddleOCR" for r in page.regions)
        strings = [e.raw_text for e in all_elements(page) if e.label == "ocr_line"]
        assert sum(text == "Warehouse inventory count" for text in strings) == 6
    chart, = [r for r in result.pages[7].regions if r.planned_tool == "PaddleOCR-VL"]
    assert chart.status == "blocked" and chart.elements[0].attributes["analysis_artifact"]["sha256"]
    assert any(r.status == "blocked" for r in result.pages[9].regions)
    print("STEP04 multipage", [p.status for p in result.pages], round(result.duration_ms, 2))


def test_raster_table_and_signed_precision(pre_scanned):
    settings, receipts = pre_scanned
    result = service.PdfExtractionService(settings).extract(*receipts["raster-table"])
    matrices = [e for e in all_elements(result.pages[0]) if e.kind == "table" and not e.supporting]
    assert any(a.tool == "PP-StructureV3" for r in result.pages[0].regions for a in r.attempts)
    assert len(matrices) == 1
    table = matrices[0]
    values = [normalized(c.raw_text or "") for c in table.cells]
    assert values == ["Item", "Quantity", "Pencils", "-24.50", "Notebooks", "16"]
    assert all(c.bbox for c in table.cells)
    print("STEP04 raster table", result.status, values, round(result.duration_ms, 2))


def test_unverified_intakes_cannot_launch_extraction(pre_scanned, monkeypatch):
    settings, receipts = pre_scanned
    extractor = service.PdfExtractionService(settings)
    monkeypatch.setattr(service, "run_extraction_worker", lambda *args: pytest.fail("Unverified data reached worker"))
    with pytest.raises(SecurityError):
        extractor.extract(uuid4(), uuid4())
    with pytest.raises(SecurityError):
        extractor.extract(*receipts["encrypted"])


def test_tesseract_recovery_after_simulated_paddle_failure(pre_scanned, monkeypatch):
    settings, receipts = pre_scanned
    actual = service.run_extraction_worker

    def run(tool, *args):
        if tool == "PaddleOCR":
            raise ExtractionError("extraction_worker_timeout")
        return actual(tool, *args)

    monkeypatch.setattr(service, "run_extraction_worker", run)
    result = service.PdfExtractionService(settings).extract(*receipts["scan"])
    attempts = [(a.tool,a.status) for r in result.pages[0].regions for a in r.attempts]
    assert attempts == [("PaddleOCR", "failed"), ("Tesseract", "extracted")]
    text = [e.raw_text for e in all_elements(result.pages[0]) if e.label == "ocr_word"]
    assert text == ["Warehouse", "inventory", "count"] * 6


def test_tampered_analysis_image_rejected_before_worker(pre_scanned, monkeypatch):
    settings, receipts = pre_scanned
    run_id, document_id = receipts["scan"]
    analysis = PdfAnalysisService(settings).analyze(run_id, document_id)
    identity = analysis_request(settings, run_id, document_id, analysis.sha256, analysis.options)
    artifact = analysis.pages[0].artifacts[0].name
    path = settings.processed_dir / "pdf-analysis" / run_id.hex / analysis_revision(identity) / artifact
    original = path.read_bytes()
    monkeypatch.setattr(service, "run_extraction_worker", lambda *args: pytest.fail("Tampered image reached worker"))
    try:
        path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        with pytest.raises(SecurityError):
            service.PdfExtractionService(settings).extract(run_id, document_id)
    finally:
        path.write_bytes(original)


def test_failed_publication_restarts_without_duplicate_receipts(pre_scanned, monkeypatch):
    settings, receipts = pre_scanned
    run, document = receipts["scan"]
    options = AnalysisOptions(max_pixels=10_000)
    extractor = service.PdfExtractionService(settings)
    root = settings.processed_dir / "pdf-extraction" / run.hex
    snapshots = set(root.glob("*/manifest.json"))

    def fail_write(stage, data):
        (stage / "manifest.json").write_bytes(data[:100])
        raise StorageError("simulated publication interruption")

    # Repeated local runs may have a receipt from the previous successful exercise.
    if len(snapshots) > 0:
        options = AnalysisOptions(max_pixels=10_000, dpi=72 + len(snapshots))
    with monkeypatch.context() as scoped:
        scoped.setattr(service, "stage_manifest", fail_write)
        with pytest.raises(StorageError, match="publication interruption"):
            extractor.extract(run, document, options)
    assert set(root.glob("*/manifest.json")) == snapshots
    result = extractor.extract(run, document, options)
    assert result.status == "partial" and result.pages[0].status == "failed"
    assert len(set(root.glob("*/manifest.json")) - snapshots) == 1

def test_public_synthetic_table_and_coordinates(pre_scanned):
    """Verify the public generator's layout without reading evaluator material."""
    settings, receipts = pre_scanned
    result = service.PdfExtractionService(settings).extract(*receipts["business"])
    assert result.page_count == 2
    readings = list(all_elements(result.pages[0]))
    table, = [e for e in readings if e.kind == "table" and not e.supporting]
    expected = [
        ["Metric", "FY 2024", "FY 2025"], ["Company revenue [1]", "1,000", "1,200"],
        ["Company profit", "200", "250"], ["Revenue growth target", "N/A", "15%"],
    ]
    row_edges = [167, 200, 233, 266, 299]
    column_edges = [54, 330, 444, 558]
    positions = {(cell.attributes["row"], cell.attributes["column"]) for cell in table.cells}
    assert len(table.cells) == 12 and positions == {(r, c) for r in range(4) for c in range(3)}
    for cell in table.cells:
        row, col = cell.attributes["row"], cell.attributes["column"]
        authored = expected[row][col]
        assert normalized(cell.raw_text).replace(" ", "") == authored.replace(" ", "")
        x0, y0, x1, y1 = cell.bbox
        assert row_edges[row] < (y0+y1)/2 < row_edges[row+1]
        assert column_edges[col] < (x0+x1)/2 < column_edges[col+1]
    assert any(e.raw_text and e.raw_text.startswith("[1] Revenue excludes VAT") for e in readings)
    assert any(e.raw_text == "Packet provenance" for e in all_elements(result.pages[1]))
