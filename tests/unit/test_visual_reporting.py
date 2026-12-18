from copy import deepcopy
from unittest.mock import patch
from decimal import Decimal
import pytest

from app.calculations.decimal_ops import VerificationError
from app.generation.source_reporting import deterministic_visual_report, verified_literal


def fixture():
    task = {"kind": "retrieve", "objective": "Extract revenue growth and operating margin for 2025 from the at-a-glance visual.",
            "scope": "Use the visual", "periods": ["2025"], "required_operations": [],
            "search_terms": ["revenue growth", "operating margin", "2025", "at-a-glance visual"]}
    sources = {}
    def row(identifier, kind, literal, attrs, links, raw_count=1):
        key = "rev", identifier
        raw_ids = [identifier + ":" + str(i) for i in range(raw_count)]
        sources[key] = {"id": identifier, "kind": kind, "page": 8, "raw_text": literal,
                        "numeric_value": literal.rstrip("%") if kind == "reported_fact" else None,
                        "payload": {"id": identifier.split(":", 1)[1], "kind": "heading" if kind == "unit" else "cell",
                                    "bbox": [10, 20, 100, 40], "evidence": raw_ids, "attributes": attrs, "links": links}}
        for raw_id in raw_ids:
            sources["rev", "raw:" + raw_id] = {"kind": "raw_reading", "page": 8, "raw_text": literal}
    row("unit:title", "unit", "At a glance", {}, {})
    row("unit:growth", "unit", "Revenue growth in 2025", {}, {})
    row("unit:margin", "unit", "Operating margin", {}, {})
    for label, literal, periods in (("growth", "9%", ["2025"]), ("margin", "12%", [])):
        row("fact:" + label, "reported_fact", literal,
            {"verification_state": "independent_ocr_match",
             "relationship_verification": "same_figure_geometry_and_cross_engine_value",
             "sign": "unsigned", "unit": "percent", "numeric_literal": literal, "periods": periods},
            {"row_headers": [label], "chart_category": [label]}, raw_count=2)
    scope = {key for key, row in sources.items() if row["kind"] in {"unit", "reported_fact"}}
    aliases = {f"E{i}": key for i, key in enumerate(sorted(scope), 1)}
    return task, sources, scope, aliases


def run(task, sources, scope, aliases):
    def verifier(proposal, *args, **kwargs):
        return {"status": "reported", "citations": [
            {"revision_id": aliases[alias][0], "source_id": aliases[alias][1]} for alias in proposal.citations]}
    with patch("app.generation.verdict.verify_finding", side_effect=verifier) as verify:
        result = deterministic_visual_report("T1", task, scope, sources, {}, aliases, set(), {},
                                             verification_scope=scope)
    return result, verify


def test_visual_reporting_preserves_literal_unknown_period_and_labels():
    result, verify = run(*fixture())
    assert result["reasoning_method"] == "deterministic_verified_visual_report"
    assert "Revenue growth in 2025: 9%" in result["answer"]
    assert "Operating margin: 12%" in result["answer"]
    assert "does not explicitly state its period" in result["answer"]
    verify.assert_called_once()


def test_visual_reporting_rejects_ambiguous_or_missing_metric():
    task, sources, scope, aliases = fixture()
    sources["rev", "unit:growth"]["raw_text"] = "Revenue per capita growth in 2025"
    result, verify = run(task, sources, scope, aliases)
    assert result is None
    verify.assert_not_called()


def test_visual_reporting_rejects_value_conflict_or_missing_independent_provenance():
    task, sources, scope, aliases = fixture()
    sources["rev", "fact:growth"]["numeric_value"] = "8"
    with pytest.raises(VerificationError, match="operand_sign_or_value_mismatch"):
        verified_literal(("rev", "fact:growth"), sources, set(), visual=True)
    task, sources, scope, aliases = fixture()
    del sources["rev", "raw:fact:growth:1"]
    result, verify = run(task, sources, scope, aliases)
    assert result is None
    verify.assert_not_called()
