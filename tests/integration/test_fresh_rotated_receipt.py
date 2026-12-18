"""Fresh-upload PP-StructureV3 to G4 integration on a synthetic rotated table."""

from email import policy
from email.message import EmailMessage
import math
import os

import pytest


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_ROTATED_G4_ACCEPTANCE") != "1",
    reason="requires local ClamAV and installed Paddle/Tesseract models",
)


def synthetic_pdf():
    import pymupdf as fitz

    document = fitz.open()
    page = document.new_page(width=612, height=792)
    center = fitz.Point(306, 390)
    angle = math.radians(27)
    cosine, sine = math.cos(angle), math.sin(angle)

    def point(x, y):
        return fitz.Point(center.x + cosine*x - sine*y, center.y + sine*x + cosine*y)

    xs, ys = (-220, 0, 220), (-150, -90, -30, 30, 90, 150)
    for y in ys:
        page.draw_line(point(xs[0], y), point(xs[-1], y), width=1.1)
    for x in xs:
        page.draw_line(point(x, ys[0]), point(x, ys[-1]), width=1.1)

    rows = [
        ("Metric", "Departmental Group"),
        ("Period", "2024-25"),
        ("Operating expenditure", "1,234"),
        ("Capital spending", "-25"),
        ("Other expenditure", "75"),
    ]
    # PyMuPDF's text morph uses the opposite rotation sign from the page-space grid.
    rotation = fitz.Matrix(1, 1).prerotate(-27)
    for row_index, row in enumerate(rows):
        y = ys[row_index] + 38
        for column_index, text in enumerate(row):
            x = xs[column_index] + 10
            if text:
                page.insert_text(fitz.Point(center.x + x, center.y + y), text, fontsize=10.5,
                                 morph=(center, rotation), overlay=True)
    page.insert_text((60, 90), "All amounts in GBP millions", fontsize=11)

    output = document.tobytes()
    document.close()
    return output


def synthetic_eml(pdf):
    message = EmailMessage(policy=policy.SMTP)
    message["From"] = "Synthetic Finance <finance@example.test>"
    message["To"] = "Synthetic Review <review@example.test>"
    message["Subject"] = "Rotated table review"
    message["Message-ID"] = "<rotated-table-synthetic@example.test>"
    message["Date"] = "Thu, 17 Dec 2026 10:00:00 +0000"
    message.set_content("Please summarize the financial table for its stated period and scope.")
    message.add_attachment(pdf, maintype="application", subtype="pdf", filename="rotated-review.pdf")
    return message.as_bytes()


def test_fresh_rotated_pdf_persists_verified_financial_facts_through_g4(settings):
    from fastapi.testclient import TestClient
    from app.extraction.service import PdfExtractionService
    from app.main import create_app
    from app.preprocessing.service import PdfAnalysisService
    from app.reconstruction.service import PreparedDocumentService
    from app.schemas.intake import IntakeReceipt

    with TestClient(create_app(settings)) as api:
        response = api.post("/intake/eml", content=synthetic_eml(synthetic_pdf()), headers={
            "Authorization": f"Bearer {settings.intake_api_key.get_secret_value()}",
            "Content-Type": "message/rfc822", "X-EML-Filename": "rotated-review.eml",
        })
    assert response.status_code == 201, response.text
    receipt = IntakeReceipt.model_validate(response.json())
    assert receipt.attachments, receipt.model_dump()
    attachment, = receipt.attachments
    assert attachment.scan.verdict == "clean"

    analysis = PdfAnalysisService(settings).analyze(receipt.run_id, attachment.attachment_id)
    rotated = [region for page in analysis.pages for region in page.regions
               if region.rotation_degrees and abs(region.rotation_degrees - 27) < 1]
    assert rotated

    extraction = PdfExtractionService(settings).extract(receipt.run_id, attachment.attachment_id)
    assert extraction.sha256 == attachment.integrity.sha256
    assert any(region.planned_tool == "PP-StructureV3"
               and any(element.kind == "table" and element.cells for element in region.elements)
               for page in extraction.pages for region in page.regions)

    reconstruction = PreparedDocumentService(settings).reconstruct(receipt.run_id, attachment.attachment_id)
    receipts = [check for check in reconstruction.checks
                if check.get("result") == "authenticated_financial_recovery_receipt"]
    assert receipts
    facts = [unit for unit in reconstruction.units if unit.kind == "cell" and unit.role == "value"
             and unit.attributes.get("verification_state") == "independently_verified"]
    assert facts
    assert {fact.text: fact.attributes["sign"] for fact in facts} == {
        "1,234": "unsigned", "-25": "negative", "75": "unsigned",
    }
    tables = {unit.id: unit for unit in reconstruction.units if unit.kind == "table"}
    for fact in facts:
        assert fact.parent_table in tables
        assert fact.links.get("row_headers") and fact.links.get("column_headers")
        assert fact.attributes.get("periods") and fact.attributes.get("currency") == "GBP"
        assert fact.attributes.get("reported_scale")
        assert fact.bbox and fact.evidence
    persisted = PreparedDocumentService(settings).reconstruct(receipt.run_id, attachment.attachment_id)
    assert persisted.model_dump_json() == reconstruction.model_dump_json()

    from app.generation.source_reporting import verified_rotated_literal
    from app.calculations.decimal_ops import VerificationError
    from app.storage.document import admit_snapshot

    snapshot = admit_snapshot(settings, receipt.run_id, attachment.attachment_id)
    revision = snapshot.revision["id"]
    catalog = {(revision, row["id"]): row for row in snapshot.records}
    for fact in facts:
        key = (revision, "fact:" + fact.id)
        value, attrs, context = verified_rotated_literal(key, catalog, set(), snapshot.revision)
        assert attrs["periods"] == ["2024-25"] and attrs["reported_scale"] == "millions"
        assert value.is_signed() == (fact.text == "-25")
        assert catalog[key]["payload"]["bbox"] == list(fact.bbox)
        assert all(context.values())
        if value.is_signed():
            derived = next(rid for rid in fact.evidence if rid.startswith("rotated-review:"))
            raw_key = (revision, "raw:" + derived)
            altered = {**catalog, raw_key: {**catalog[raw_key], "raw_text": fact.text.lstrip("-")}}
            with pytest.raises(VerificationError, match="rotated_table_dual_readings_unverified"):
                verified_rotated_literal(key, altered, set(), snapshot.revision)
