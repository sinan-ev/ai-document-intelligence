from unittest.mock import patch

from app.generation.source_reporting import deterministic_table_report


PERIOD = "2025"
TABLE = "table:combined"
REVISION = "revision"
PDF_SHA = "a" * 64
INPUT_SHA = "b" * 64


def fixture():
    task = {
        "kind": "retrieve",
        "objective": "Give combined total budget and non-budget expenditure for 2025: total outturn, total estimate and total saving/(excess).",
        "scope": "Separate budget and non-budget schedules",  # stale planner hint, intentionally ignored
        "periods": [PERIOD],
        "required_operations": [],
        "search_terms": ["total outturn", "total estimate", "total saving"],
    }
    sources = {}

    def add(identifier, kind, text, bbox, *, attrs=None, links=None, table=TABLE,
            evidence=None, numeric=None, role="cell", column=None):
        key = REVISION, identifier
        evidence = evidence or [identifier + ":source"]
        payload = {"id": identifier.removeprefix("unit:"), "kind": role, "bbox": bbox, "evidence": evidence,
                   "attributes": attrs or {}, "links": links or {}, "parent_table": table}
        if column is not None:
            payload["column"] = column
        sources[key] = {"revision_id": REVISION, "id": identifier, "kind": kind, "page": 7,
                        "raw_text": text, "numeric_value": numeric, "payload": payload}
        for index, raw_id in enumerate(evidence):
            tool = "Tesseract" if index == 0 else "PaddleOCR"
            # The second reading models a region-level OCR line with multiple cells.
            raw_text = text + ("|" if tool == "Tesseract" else "")
            raw_box = bbox if tool == "Tesseract" else [bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2]
            sources[REVISION, "raw:" + raw_id] = {
                "revision_id": REVISION, "id": "raw:" + raw_id, "kind": "raw_reading", "page": 7,
                "raw_text": raw_text,
                "payload": {"bbox": raw_box, "attributes": {
                    "source_pdf_sha256": PDF_SHA,
                    "ocr_attempt": {"tool": tool, "status": "extracted", "scope_id": "table:" + tool,
                                     "scope_bbox": [0, 0, 500, 500], "input_artifact_sha256": INPUT_SHA},
                }},
            }
        return identifier.removeprefix("unit:") if kind == "unit" else identifier

    row_id = add("unit:row", "unit", "Total Budget and Non-budget", [410, 60, 430, 140], role="row")
    unit_id = add("unit:unit", "unit", "Summary 2025, all figures in £000s", [0, 0, 20, 180],
                  attrs={"periods": [PERIOD], "currency": "GBP", "reported_scale": "thousands"},
                  role="caption", table=None)
    columns = [("outturn", "Total Outturn", "65", 100, 65),
               ("estimate", "Total Estimate", "104", 200, 104),
               ("saving", "Total Saving/(excess)", "39", 300, 39)]
    fact_ids, column_ids = [], []
    for index, (name, label, literal, x, numeric) in enumerate(columns):
        column_id = add(f"unit:{name}", "unit", label, [x, 10, x + 40, 50],
                        attrs={"periods": [PERIOD]}, role="column", column=index)
        fact_id = add(
            f"fact:{name}", "reported_fact", literal, [x, 100, x + 40, 120],
            attrs={"sign": "unsigned", "periods": [PERIOD], "currency": "GBP",
                   "reported_scale": "thousands", "numeric_literal": literal,
                   "verification_state": "independently_verified",
                   "relationship_verification": "authenticated_financial_artifact_and_table_geometry"},
            links={"row_headers": [row_id], "column_headers": [column_id], "unit_context": [unit_id]},
            evidence=[f"{name}:cell", f"{name}:region"], numeric=numeric, column=index,
        )
        fact_ids.append(fact_id)
        column_ids.append(column_id)
    scope = {key for key, row in sources.items() if row["kind"] in {"unit", "reported_fact"}}
    aliases = {f"E{index}": key for index, key in enumerate(sorted(scope), 1)}
    identity = {REVISION: {"pdf_sha256": PDF_SHA, "email_sha256": "c" * 64}}
    return task, sources, scope, aliases, identity, fact_ids, column_ids


def run(data):
    task, sources, scope, aliases, identity, *_ = data

    def verify(proposal, *args, **kwargs):
        return {"status": "reported", "citations": [
            {"revision_id": aliases[alias][0], "source_id": aliases[alias][1]}
            for alias in proposal.citations
        ]}

    with patch("app.generation.verdict.verify_finding", side_effect=verify):
        return deterministic_table_report("T6", task, scope, sources, {}, aliases, set(), identity,
                                          verification_scope=scope)


def test_reports_verified_combined_total_and_reconciles_saving():
    result = run(fixture())
    assert result["reasoning_method"] == "deterministic_verified_combined_table_report"
    assert "Total Budget and Non-budget" in result["answer"]
    assert "Total Outturn: 65" in result["answer"]
    assert "Total Estimate: 104" in result["answer"]
    assert "Total Saving/(excess): 39" in result["answer"]
    assert result["report_validation"]["reconciliation"]["status"] == "balanced"


def test_rejects_noncombined_row_selection():
    data = fixture()
    data[1][REVISION, "unit:row"]["raw_text"] = "Total Budget"
    assert run(data) is None


def test_reports_changed_signed_variance_for_different_source_amounts():
    data = fixture()
    for column, observed in (("outturn", "124"), ("estimate", "108"), ("saving", "(16)")):
        row = data[1][REVISION, "fact:" + column]
        row.update(raw_text=observed, numeric_value=int(observed.replace("(", "-").replace(")", "")))
        row["payload"]["attributes"].update(numeric_literal=observed,
                                               sign="negative" if observed.startswith("(") else "unsigned")
        for suffix, text in (("cell", observed + "|"), ("region", observed)):
            data[1][REVISION, f"raw:{column}:{suffix}"]["raw_text"] = text

    result = run(data)
    assert "Total Outturn: 124" in result["answer"]
    assert result["report_validation"]["reconciliation"]["value"] == "-16"


def test_rejects_swapped_column_relationships_by_geometry():
    data = fixture()
    facts = [data[1][REVISION, identifier] for identifier in data[5]]
    first, second = facts[0], facts[1]
    first["payload"]["links"]["column_headers"], second["payload"]["links"]["column_headers"] = (
        second["payload"]["links"]["column_headers"], first["payload"]["links"]["column_headers"]
    )
    assert run(data) is None


def test_rejects_missing_monetary_unit_context():
    data = fixture()
    for identifier in data[5]:
        data[1][REVISION, identifier]["payload"]["links"].pop("unit_context")
    assert run(data) is None


def test_rejects_incorrect_reporting_period():
    data = fixture()
    for identifier in data[5]:
        data[1][REVISION, identifier]["payload"]["attributes"]["periods"] = ["2024"]
    assert run(data) is None


def test_rejects_conflicting_cell_ocr_reading():
    data = fixture()
    sources = data[1]
    sources[REVISION, "raw:outturn:cell"]["raw_text"] = "66|"
    assert run(data) is None
