"""Step 05/06 tests using the verified Step 04 synthetic receipts."""

import asyncio
import json
import os
import subprocess
from hashlib import sha256
from uuid import uuid4

import httpx
import pytest

from app.core.config import PROJECT_ROOT
from app.core.exceptions import SecurityError
from app.extraction.service import PdfExtractionService
from app.main import create_app
from app.preprocessing.service import PdfAnalysisService, analysis_request, analysis_revision
from app.reconstruction.document import reconstruct
from app.reconstruction.service import PreparedDocumentService, chunk_in_worker, validate_coverage
from app.schemas.intake import IntakeManifest
from app.schemas.prepared_document import ChunkReceipt, Reconstruction, Unit
from scripts.fetch_bge_m3_tokenizer import REVISION
from tests.integration.test_pdf_extraction import pre_scanned


def test_business_reconstruction_and_chunks(pre_scanned):
    settings, receipts = pre_scanned
    run, doc = receipts["business"]
    service = PreparedDocumentService(settings)
    report = service.reconstruct(run, doc)
    by_text = {u.text: u for u in report.units if u.kind != "email"}
    by_id = {u.id: u for u in report.units}
    reference = json.loads((PROJECT_ROOT/"tests/references/synthetic_expected.json").read_text(encoding="utf-8"))
    expected = []
    for entry in reference["evidence"].values():
        text = entry.get("text", entry.get("fields"))
        expected.extend([text] if isinstance(text, str) else text)
    for phrase in expected:
        assert phrase in by_text
    extraction = PdfExtractionService(settings).extract(run, doc)
    assert {outcome.source_id for outcome in report.source_outcomes} == {
        reading.element_id for page in extraction.pages for region in page.regions
        for item in region.elements for reading in (item, *item.cells)
    }
    assert by_text["FY 2025"].role == "column_header" and len(by_text["FY 2025"].evidence) > 1
    table, = [u for u in report.units if u.kind == "table"]
    assert isinstance(table.attributes["reading_order"], int) and table.attributes["reported_order"] is None
    note = by_text[reference["evidence"]["revenue_footnote"]["text"]]
    for key in ("revenue_2024", "revenue_2025"):
        item = reference["evidence"][key]
        unit = by_text[item["text"]]
        assert unit.parent_table == table.id and unit.bbox
        assert unit.attributes["currency"] == item["unit"]
        assert unit.attributes["periods"] == [item["period"]]
        assert [by_id[i].text for i in unit.links["row_headers"]] == [item["row"]]
        assert unit.links["footnotes"] == [note.id]
    assert by_text["15%"].attributes["unit"] == "percent"
    email = [u for u in report.units if u.kind == "email"]
    assert [u.attributes["kind"] for u in email] == ["quoted_history", "current"]
    assert email[0].attributes["relative_to_envelope"] == "earlier"
    assert all(u.attributes["mime_path"] == [1] for u in email)
    assert report.unresolved

    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(settings)),base_url="http://test") as client:
            url = f"/intake/{run}/attachments/{doc}/pdf-chunks?budget=64"
            assert (await client.post(url)).status_code == 401
            response = await client.post(url, headers={"Authorization": "Bearer synthetic-intake-token"})
            assert response.is_success, response.json()
            return ChunkReceipt.model_validate(response.json())

    prepared = asyncio.run(request())
    validate_coverage(prepared, report, 64)
    assert prepared == service.chunks(run, doc, budget=64)
    assert not prepared.failures
    assert any(c.parent_table == table.id and table.id in c.context_ids for c in prepared.chunks)
    owned_email = [f.unit_id for c in prepared.chunks for f in c.fragments if by_id[f.unit_id].kind == "email"]
    assert list(dict.fromkeys(owned_email)) == [u.id for u in email]
    altered = prepared.model_copy(deep=True)
    altered.chunks[0].fragments[0].end -= 1
    with pytest.raises(ValueError):
        validate_coverage(altered, report, 64)
    print("STEPS05/06 business", len(expected), len(report.units), len(report.source_outcomes),
          len(prepared.chunks), max(c.tokens for c in prepared.chunks), report.duration_ms, prepared.duration_ms)


def test_visual_blocks_signed_values_and_security(pre_scanned):
    settings, receipts = pre_scanned
    service = PreparedDocumentService(settings)
    mixed = service.reconstruct(*receipts["multipage"])
    assert any(o.reason == "paddleocr_vl_unavailable" for o in mixed.unresolved)
    assert any(o.reason == "unknown_region_independent_conflict" for o in mixed.unresolved)
    raster = service.reconstruct(*receipts["raster-table"])
    value, = [u for u in raster.units if u.text == "-24.50"]
    assert value.attributes["sign"] == "negative" and value.attributes["numeric_literal"] == "-24.50"
    by_id = {u.id: u for u in raster.units}
    assert [by_id[key].text for key in value.links["column_headers"]] == ["Quantity"]
    assert [by_id[key].text for key in value.links["row_headers"]] == ["Pencils"]
    with pytest.raises(SecurityError):
        service.chunks(*receipts["encrypted"])


def test_selective_native_ocr_disagreement(pre_scanned):
    settings, receipts = pre_scanned
    run, doc = receipts["business"]
    extraction = PdfExtractionService(settings).extract(run, doc).model_copy(deep=True)
    analysis = PdfAnalysisService(settings).analyze(run, doc)
    original = settings.originals_dir / run.hex
    intake = IntakeManifest.model_validate_json((original/"manifest.json").read_bytes())
    cell, = [c for r in extraction.pages[0].regions for t in r.elements if t.kind == "table" and not t.supporting
             for c in t.cells if c.raw_text == "1,000"]
    cell.raw_text = "1,900"
    initial = reconstruct(extraction, analysis, intake, "0"*64)
    conflict, = [c for c in initial.checks if c["unit_id"] == cell.element_id]
    assert conflict["result"] == "reading_conflict"
    identity = analysis_request(settings, run, doc, analysis.sha256, analysis.options)
    source = settings.processed_dir / "pdf-analysis" / run.hex / analysis_revision(identity)
    output = settings.processed_dir / "pdf-reconstruction" / run.hex
    output.mkdir(parents=True, exist_ok=True)
    retry = PreparedDocumentService(settings).recheck(initial, analysis, source, output)
    assert retry[cell.element_id]["attempt"]["tool"] == "Tesseract"
    confirmed = reconstruct(extraction, analysis, intake, "0"*64, retry)
    check, = [c for c in confirmed.checks if c["unit_id"] == cell.element_id]
    assert check["result"] == "cross_validated"
    assert next(u.text for u in confirmed.units if u.id == cell.element_id) == "1,000"
    print("STEP05 selective OCR", retry[cell.element_id]["attempt"]["duration_ms"])


@pytest.mark.skipif(not os.environ.get("STEP04_TEST_DATA"), reason="requires the installed Docling worker and tokenizer")
def test_actual_tokenizer_long_unit_and_structure(tmp_path):
    raw = ("A bounded record includes −24.50 GBP and keeps every original character.\n" * 420)
    table = Unit(id="table", kind="table", evidence=["table"])
    head = Unit(id="h", kind="cell", text="Two reporting periods", parent_table="table",
                row=0, column=0, column_span=2, role="column_header", evidence=["h"])
    cell = Unit(id="entry", kind="cell", text=raw, parent_table="table", row=1, column=1,
                links={"column_headers": ["h"]}, evidence=["entry"])
    rec = Reconstruction(run_id=uuid4(), document_id=uuid4(), sha256="0"*64, extraction_sha256="1"*64,
                         email_sha256="2"*64, units=[table, head, cell], source_outcomes=[], unresolved=[],
                         checks=[], duration_ms=0)
    digest = sha256(rec.model_dump_json().encode()).hexdigest()
    payload = chunk_in_worker(tmp_path, rec, digest, 512)
    result = ChunkReceipt.model_validate(dict(payload, run_id=rec.run_id, document_id=rec.document_id))
    validate_coverage(result, rec, 512)
    fragments = [f for chunk in result.chunks for f in chunk.fragments if f.unit_id == cell.id]
    assert len(fragments) > 10 and not result.failures
    tokenizer = PROJECT_ROOT / ".cache/bge-m3-tokenizer" / REVISION
    check = """
import json,sys
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained(sys.argv[1],local_files_only=True)
x=json.load(sys.stdin)
assert all(len(t.encode(p['text'],truncation=False,verbose=False))==p['tokens']<=512 for p in x)
"""
    subprocess.run([str(PROJECT_ROOT/".venv-docling/Scripts/python.exe"), "-I", "-c", check, str(tokenizer)],
                   input=json.dumps([c.model_dump(mode="json") for c in result.chunks]).encode(),
                   check=True, timeout=120)
    print("STEP06 stress", len(raw), len(result.chunks), max(c.tokens for c in result.chunks), result.duration_ms)
