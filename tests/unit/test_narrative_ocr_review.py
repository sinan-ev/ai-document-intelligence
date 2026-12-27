from types import SimpleNamespace

import pytest

from app.api.evidence import reviewed_narrative_crop
from app.reconstruction.document import scoped_word_agreement, verified_dual_ocr_text


def readings(primary, independent):
    line = SimpleNamespace(element_id="scope:PaddleOCR:0", label="ocr_line",
                           raw_text=primary, bbox=(0, 0, 100, 10))
    words = [SimpleNamespace(element_id=f"scope:Tesseract:{i}", label="ocr_word",
                             raw_text=text, bbox=(i * 10, 0, i * 10 + 9, 10))
             for i, text in enumerate(independent.split())]
    return line, words


def test_narrative_dash_agreement_preserves_both_readings():
    line, words = readings("Project review – Loan investments.", "Project review — Loan investments.")
    assert not scoped_word_agreement(line, words)
    assert scoped_word_agreement(line, words, narrative=True) == [word.element_id for word in words]
    assert line.raw_text == "Project review – Loan investments."
    assert words[2].raw_text == "—"


@pytest.mark.parametrize(("primary", "independent"), [
    ("Amount −30", "Amount –30"),
    ("Years 2023 – 2024", "Years 2023 — 2024"),
    ("Identifier AX–24", "Identifier AX—24"),
    ("Identifier AX – BX", "Identifier AX — BX"),
    ("Revenue - costs", "Revenue – costs"),
    ("Schedule 2OOO applies.", "Schedule 2000 applies."),
    ("Project review – status.", "Project review —"),
])
def test_narrative_agreement_does_not_hide_material_disagreements(primary, independent):
    assert not scoped_word_agreement(*readings(primary, independent), narrative=True)


def source_crop_proof():
    box = (2, 3, 140, 17)
    check = {"result": "audit_line_review", "unit_id": "line:source-4x", "bbox": box}

    def review(tool, scope_id):
        return {"attempt": {"tool": tool, "scope_id": scope_id, "scope_bbox": box,
                            "status": "extracted", "input_artifact_sha256": "a" * 64},
                "readings": [{"bbox": box, "raw_text": "Schedule 2000 applies."}]}

    retry = review("Tesseract", check["unit_id"])
    retry["paddle_review"] = review("PaddleOCR", check["unit_id"] + ":paddle")
    return check, retry


def test_source_crop_accepts_only_independent_full_readings_of_the_same_crop():
    check, retry = source_crop_proof()
    assert verified_dual_ocr_text(check, retry) == "Schedule 2000 applies."
    retry["paddle_review"]["readings"][0]["raw_text"] = "Schedule 2OOO applies."
    assert verified_dual_ocr_text(check, retry) is None


@pytest.mark.parametrize(("field", "wrong"), [
    ("input_artifact_sha256", "b" * 64),
    ("scope_id", "other-line:paddle"),
    ("scope_bbox", (0, 0, 25, 10)),
    ("tool", "Tesseract"),
])
def test_source_crop_rejects_mismatched_provenance(field, wrong):
    check, retry = source_crop_proof()
    retry["paddle_review"]["attempt"][field] = wrong
    assert verified_dual_ocr_text(check, retry) is None


def test_preview_requires_both_complete_readings_of_the_committed_crop():
    check, proof = source_crop_proof()
    document_hash = "d" * 64
    records = []
    for side in (proof, proof["paddle_review"]):
        reading = side["readings"][0]
        records.append(SimpleNamespace(page=4, raw_text=reading["raw_text"], payload={
            "bbox": reading["bbox"], "attributes": {
                "ocr_attempt": side["attempt"], "source_pdf_sha256": document_hash,
            },
        }))
    assert reviewed_narrative_crop("Schedule 2000 applies.", check["bbox"], 4, records, document_hash) == "a" * 64
    assert reviewed_narrative_crop("Schedule 2000 applies.", check["bbox"], 4, records[:1], document_hash) is None
    assert reviewed_narrative_crop("Schedule 2OOO applies.", check["bbox"], 4, records, document_hash) is None
