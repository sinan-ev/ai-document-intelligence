import pytest
from hashlib import sha256
import json
from types import SimpleNamespace

from app.reconstruction.document import admit_authenticated_financial_artifact, admit_recovery_artifacts
from app.calculations.decimal_ops import VerificationError, read_number


def test_verified_financial_numeric_normalization_preserves_sign_and_rejects_units():
    assert read_number("(48)") == -48
    assert read_number("-1,234.5") == -1234.5
    assert read_number("\u00a31,234 million") == 1234
    with pytest.raises(VerificationError, match="unverified_numeric_literal"):
        read_number("1,234 million")
from app.schemas.prepared_document import Unit


def test_authenticated_financial_values_reuse_existing_row_and_header_readings():
    source_units = [
        Unit(id="value-source", kind="text", page=1, bbox=[40, 20, 50, 30], text="120",
             evidence=["value-reading"]),
        Unit(id="label-source", kind="text", page=1, bbox=[10, 20, 32, 30], text="Net expenditure",
             evidence=["label-reading"]),
        Unit(id="scope-source", kind="text", page=1, bbox=[15, 1, 35, 5], text="Departmental Group",
             evidence=["scope-reading"]),
        Unit(id="period-source", kind="text", page=1, bbox=[40, 1, 52, 5], text="2024-25",
             evidence=["period-reading"]),
        Unit(id="scale-source", kind="text", page=1, bbox=[1, 1, 8, 5], text="In £m",
             evidence=["scale-reading"]),
    ]
    value = {
        "id": "verified-financial-table:1:value:0:0", "kind": "cell", "page": 1,
        "bbox": [40, 20, 50, 30], "text": "120", "evidence": ["value-reading"],
        "parent_table": "verified-financial-table:1", "row": 1, "column": 1, "role": "value",
        "links": {"row_headers": ["verified-financial-table:1:row:0"],
                  "column_headers": ["verified-financial-table:1:column:0"],
                  "unit_context": ["financial-monetary:source:verified"]},
        "attributes": {"numeric_literal": "120", "sign": "unsigned", "periods": ["2024-25"],
                       "scope": "Departmental Group", "currency": "GBP", "reported_scale": "millions",
                       "verification_state": "independently_verified"},
    }
    checks = [{"result": "financial_geometry_candidate", "page": 1, "column_count": 1,
               "rows": [{"cells": [{"source_id": "value-reading", "bbox": [40, 20, 50, 30]}]}],
               "verified_column_contexts": [{"column_index": 0, "period": "2024-25",
                   "scope": "Departmental Group", "scope_raw_text": "Departmental Group", "restated": False,
                   "period_evidence_id": "period-reading", "scope_evidence_ids": ["scope-reading"],
                   "period_bbox": [40, 1, 52, 5], "scope_bboxes": [[15, 1, 35, 5]]}]}]
    monetary = [{"verification_state": "independent_monetary_match",
                 "verified_unit_id": "financial-monetary:source:verified", "page": 1,
                 "bbox": [1, 1, 8, 5], "evidence": ["scale-reading"],
                 "verified_context": {"currency": "GBP", "reported_scale": "millions"},
                 "retry": {"text": "In £m"}}]

    result = admit_authenticated_financial_artifact(source_units, [value], checks, monetary)
    added = {unit.id: unit for unit in result[len(source_units):]}

    assert added["verified-financial-table:1:row:0"].text == "Net expenditure"
    assert added["verified-financial-table:1:column:0"].attributes["scope"] == "Departmental Group"
    assert added["verified-financial-table:1:value:0:0"].links["unit_context"] == [
        "financial-monetary:source:verified"]
    assert "verified-financial-table:1" in added


def recovery_case(label="Operating cost", period="2024-25", currency="GBP", scale="millions",
                  literal="120", column=1):
    sources = [
        Unit(id="value", kind="text", page=3, bbox=[80, 20, 100, 30], text=literal,
             evidence=["ocr-t", "ocr-p"]),
        Unit(id="row", kind="text", page=3, bbox=[10, 20, 65, 30], text=label,
             evidence=["row-t", "row-p"]),
        Unit(id="period", kind="text", page=3, bbox=[80, 1, 110, 8], text=period,
             evidence=["period-reading"]),
        Unit(id="scope", kind="text", page=3, bbox=[10, 1, 60, 8], text="Consolidated",
             evidence=["scope-reading"]),
        Unit(id="unit", kind="text", page=3, bbox=[1, 35, 25, 42], text=f"In {currency} {scale}",
             evidence=["unit-reading"]),
    ]
    table = "recovered-table:3"
    value = {
        "id": f"{table}:value:1:{column}", "kind": "cell", "page": 3,
        "bbox": [80, 20, 100, 30], "text": literal, "evidence": ["ocr-t", "ocr-p"],
        "parent_table": table, "row": 2, "column": column, "role": "value",
        "links": {"row_headers": [f"{table}:row:1"],
                  "column_headers": [f"{table}:column:{column - 1}"],
                  "unit_context": [f"{table}:unit"]},
        "attributes": {"numeric_literal": literal, "sign": "unsigned", "periods": [period],
                       "currency": currency, "reported_scale": scale,
                       "verification_state": "independently_verified"},
    }
    geometry = {"result": "financial_geometry_candidate", "page": 3, "column_count": 1,
                "rows": [{"cells": [None]}, {"cells": [{"source_id": "ocr-t", "bbox": [80, 20, 100, 30]}]}],
                "verified_column_contexts": [{"column_index": 0, "period": period,
                    "scope": "Consolidated", "scope_raw_text": "Consolidated", "restated": False,
                    "period_evidence_id": "period-reading", "scope_evidence_ids": ["scope-reading"],
                    "period_bbox": [80, 1, 110, 8], "scope_bboxes": [[10, 1, 60, 8]]}]}
    monetary = [{"verification_state": "independent_monetary_match",
                 "verified_unit_id": f"{table}:unit", "page": 3, "bbox": [1, 35, 25, 42],
                 "evidence": ["unit-reading"], "verified_context": {"currency": currency,
                 "reported_scale": scale}, "retry": {"text": f"In {currency} {scale}"}}]
    readings = [{"role": "value", "page": 3, "engine": engine, "input_artifact_sha256": "a" * 64, "scope_id": "crop-3",
                 "scope_bbox": [0, 0, 120, 50], "evidence_id": evidence, "raw_text": literal,
                 "bbox": [80, 20, 100, 30]}
                for engine, evidence in (("Tesseract", "ocr-t"), ("PaddleOCR", "ocr-p"))]
    readings.extend({"role": "row_label", "page": 3, "row_index": 1, "engine": engine,
                     "input_artifact_sha256": "a" * 64, "scope_id": "crop-3",
                     "scope_bbox": [0, 0, 120, 50], "evidence_id": evidence,
                     "raw_text": label, "bbox": [10, 20, 65, 30]}
                    for engine, evidence in (("Tesseract", "row-t"), ("PaddleOCR", "row-p")))
    artifact = {"version": 1, "source_pdf_sha256": "b" * 64, "extraction_sha256": "c" * 64,
                "financial_values": [value], "checks": [geometry], "monetary_reviews": monetary,
                "independent_readings": readings}
    artifact["artifact_sha256"] = sha256(json.dumps(artifact, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    attempts = [SimpleNamespace(input_artifact_sha256="a" * 64, tool=engine, scope_id="crop-3",
                               scope_bbox=(0, 0, 120, 50), status="extracted")
                for engine in ("Tesseract", "PaddleOCR")]
    return sources, artifact, attempts


@pytest.mark.parametrize("label,period,currency,scale,literal", [
    ("Operating cost", "2023-24", "GBP", "thousands", "1,250"),
    ("Net receipts", "2025-26", "EUR", "millions", "42.7"),
    ("Capital investment", "FY 2024-25", "USD", "billions", "0.8"),
])
def test_authenticated_recovery_admits_varied_table_facts_idempotently(label, period, currency, scale, literal):
    sources, artifact, attempts = recovery_case(label, period, currency, scale, literal)
    once = admit_recovery_artifacts(sources, [artifact], source_pdf_sha256="b" * 64,
                                    extraction_sha256="c" * 64, extraction_attempts=attempts)
    twice = admit_recovery_artifacts(once, [artifact], source_pdf_sha256="b" * 64,
                                     extraction_sha256="c" * 64, extraction_attempts=attempts)
    assert len({unit.id for unit in twice}) == len(twice)
    recovered = next(unit for unit in twice if unit.id.endswith(":value:1:1"))
    assert recovered.attributes["periods"] == [period]
    assert recovered.attributes["currency"] == currency
    assert recovered.attributes["reported_scale"] == scale
    assert any(unit.text == label for unit in twice)


@pytest.mark.parametrize("mutation", ["wrong_pdf", "missing_units", "conflicting_ocr", "wrong_column", "missing_provenance"])
def test_recovery_artifact_rejects_unauthenticated_or_ambiguous_evidence(mutation):
    sources, artifact, attempts = recovery_case()
    if mutation == "wrong_pdf":
        artifact["source_pdf_sha256"] = "d" * 64
    elif mutation == "missing_units":
        artifact["monetary_reviews"] = []
    elif mutation == "conflicting_ocr":
        artifact["independent_readings"][1]["raw_text"] = "121"
    elif mutation == "wrong_column":
        artifact["financial_values"][0]["column"] = 2
    else:
        artifact["independent_readings"] = artifact["independent_readings"][:1]
    payload = {key: value for key, value in artifact.items() if key != "artifact_sha256"}
    artifact["artifact_sha256"] = sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    with pytest.raises(ValueError):
        admit_recovery_artifacts(sources, [artifact], source_pdf_sha256="b" * 64,
                                 extraction_sha256="c" * 64, extraction_attempts=attempts)


def test_recovery_artifact_rejects_ambiguous_geometry_and_tampered_digest():
    sources, artifact, attempts = recovery_case()
    artifact["checks"][0]["rows"] = []
    with pytest.raises((ValueError, KeyError, IndexError)):
        admit_recovery_artifacts(sources, [artifact], source_pdf_sha256="b" * 64,
                                 extraction_sha256="c" * 64, extraction_attempts=attempts)


def test_rotated_reconstruction_reviews_create_receipt_and_g4_structures_facts():
    from app.reconstruction.document import authenticated_rotated_table_receipts

    sources, template, _ = recovery_case()
    original_value = Unit.model_validate(template["financial_values"][0])
    original_value.evidence = ["ocr-t"]
    table = Unit(id="source-table", kind="table", page=3, bbox=[0, 0, 120, 50], evidence=[],
                 attributes={"recovery_method": "rotated_table_region_extraction",
                             "orientation_correction_degrees": 27})
    monetary_unit = Unit(id="recovered-unit", kind="text", page=3, bbox=[1, 35, 25, 42],
                         text="In GBP millions", evidence=["unit-reading"],
                         attributes={"currency": "GBP", "reported_scale": "millions",
                                     "verification_state": "independently_verified"})
    original_value.links["unit_context"] = ["recovered-unit"]
    units = [*sources, table, monetary_unit, original_value]
    geometry = template["checks"][0]
    monetary = template["monetary_reviews"][0] | {"page": 3, "result": "financial_monetary_review",
                                                   "verified_unit_id": "recovered-unit"}
    bbox = [80, 20, 100, 30]
    def retry(text, engine, scope, box):
        attempt = {"tool": engine, "status": "extracted", "scope_id": scope,
                   "scope_bbox": box, "input_artifact_sha256": "a" * 64}
        return {"text": text, "attempt": attempt,
                "readings": [{"raw_text": text, "bbox": box}]}
    numeric = {"result": "financial_numeric_review", "unit_id": original_value.id, "page": 3,
               "bbox": bbox, "raw_text": "120", "row_index": 1, "column_index": 0,
               "evidence": ["ocr-t"], "verification_state": "independent_numeric_match"}
    label = {"result": "financial_row_label_review", "unit_id": "label-check", "page": 3,
             "bbox": [10, 20, 65, 30], "row_index": 1, "verification_state": "independent_label_match"}
    t_numeric = retry("120", "Tesseract", original_value.id, bbox)
    p_numeric = retry("120", "PaddleOCR", original_value.id + ":paddle", bbox)
    t_label = retry("Operating cost", "Tesseract", label["unit_id"], [10, 20, 65, 30])
    p_label = retry("Operating cost", "PaddleOCR", label["unit_id"] + ":paddle", [10, 20, 65, 30])
    retries = {original_value.id: t_numeric | {"paddle_review": p_numeric},
               label["unit_id"]: t_label | {"paddle_review": p_label}}
    checks = [geometry, monetary, numeric, label]
    assert geometry.get("verified_column_contexts") and geometry.get("page") == 3
    assert monetary.get("verification_state") == "independent_monetary_match" and monetary.get("page") == 3
    assert any(u.kind == "table" and u.attributes.get("recovery_method") == "rotated_table_region_extraction" for u in units)
    assert len([u for u in units if u.kind == "cell" and u.role == "value"
                and u.attributes.get("verification_state") == "independently_verified"
                and u.attributes.get("numeric_literal") and u.links.get("row_headers")
                and u.links.get("column_headers") and u.links.get("unit_context")]) == 1
    receipts, review_attempts = authenticated_rotated_table_receipts(
        units, checks, retries, source_pdf_sha256="b" * 64, extraction_sha256="c" * 64)
    assert len(receipts) == 1
    admitted = admit_recovery_artifacts(units, receipts, source_pdf_sha256="b" * 64,
        extraction_sha256="c" * 64, extraction_attempts=[], review_attempts=review_attempts)
    assert any(unit.id == "recovered-table:3" for unit in admitted)
    assert any(unit.role == "column_header" for unit in admitted)
    assert any(unit.role == "row_header" for unit in admitted)
    _, artifact, attempts = recovery_case()
    artifact["financial_values"][0]["text"] = "999"
    with pytest.raises(ValueError, match="digest"):
        admit_recovery_artifacts(sources, [artifact], source_pdf_sha256="b" * 64,
                                 extraction_sha256="c" * 64, extraction_attempts=attempts)
