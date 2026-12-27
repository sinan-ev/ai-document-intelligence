from copy import deepcopy
from decimal import Decimal
from unittest.mock import patch
import pytest

from app.calculations.decimal_ops import Operand, VerificationError
from app.generation.rounding_reasoning import (
    deterministic_rounding_comparison, verified_rounding,
)
from app.generation.source_reporting import verified_literal


def test_rounding_comparison_normalizes_without_replacing_source_precision():
    display, factor, quantum, expected = verified_rounding(
        Decimal("12.3"), Decimal("12267"), "billions", "millions")
    assert display == Decimal("12300")
    assert factor == 1000
    assert quantum == Decimal("0.1")
    assert expected == Decimal("12.3")


def test_rounding_comparison_rejects_unexplained_discrepancy():
    with pytest.raises(VerificationError, match="figure_not_consistent_with_rounding"):
        verified_rounding(Decimal("12.4"), Decimal("12267"), "billions", "millions")
    with pytest.raises(VerificationError, match="rounding_scale_or_precision_unverified"):
        verified_rounding(Decimal("12.3"), Decimal("12267"), "millions", "billions")


@pytest.mark.parametrize("change", [None, "conflicting_value", "split_digits", "different_scope", "different_artifact"])
def test_comparative_figure_rechecks_same_crop_word_fragments(change):
    from app.reconstruction.document import comparative_chart_facts
    from app.schemas.extracted_pdf import Attempt, ExtractionRegion, SourceElement
    from app.schemas.prepared_document import Outcome, Unit

    crop = (0, 0, 200, 100)
    scope = "page:region:1"
    def reading(engine, index, text, box):
        label = "ocr_line" if engine == "PaddleOCR" else "ocr_word"
        return SourceElement(element_id=f"{scope}:{engine}:{index}", kind="text", label=label,
                             raw_text=text, bbox=box)

    caption = "Figure 8: Example Group Assets as at 31 March 2026 (\u00a3bn)"
    lines = [reading("PaddleOCR", index, text, box) for index, (text, box) in enumerate([
        (caption, (0, 0, 180, 10)), ("2025-26", (70, 30, 110, 40)),
        ("\u00a312.3bn", (65, 42, 115, 52)), ("(2024-25\u00a313.4bn)", (63, 55, 118, 65)),
    ], 1)]
    words = [reading("Tesseract", index, text, box) for index, (text, box) in enumerate([
        (caption, (0, 1, 178, 9)), ("2025-26", (71, 31, 109, 39)),
        ("\u00a312.3bn", (66, 43, 114, 51)), ("(2024-25", (64, 56, 87, 64)),
        ("\u00a313.4bn)", (89, 56, 117, 64)),
    ], 1)]
    attempts = [Attempt(tool=engine, status="extracted", scope_id=scope, scope_bbox=crop,
                        input_artifact_sha256="a" * 64) for engine in ("PaddleOCR", "Tesseract")]
    if change == "conflicting_value":
        words[-1].raw_text = "\u00a313.9bn)"
    if change == "split_digits":
        words[-1].raw_text = "\u00a313."
        words[-1].bbox = (89, 56, 102, 64)
        words.append(reading("Tesseract", 6, "4bn)", (104, 56, 117, 64)))
    if change == "different_scope":
        words[-1].element_id = "page:other:1:Tesseract:5"
    if change == "different_artifact":
        attempts[-1].input_artifact_sha256 = "b" * 64
    region = ExtractionRegion(region_id="page:region", bbox=crop, status="failed", reason="ocr_conflict",
                              elements=lines + words, attempts=attempts)
    heading = Unit(id="caption", kind="text", page=4, bbox=lines[0].bbox, text=caption,
                   evidence=[lines[0].element_id])
    units = [heading]
    outcomes = {lines[0].element_id: Outcome(source_id=lines[0].element_id, unit_id=heading.id, reason="retained")}
    comparative_chart_facts(region.elements, units, 4, outcomes, [region])
    facts = [unit for unit in units if unit.attributes.get("comparative_figure_pair")]
    if change:
        assert not facts
        return
    assert len(facts) == 2
    old = next(fact for fact in facts if fact.attributes["source_literal_with_period"])
    sources = {("r", "unit:" + unit.id): {"kind": "unit", "raw_text": unit.text, "page": 4,
                                          "payload": unit.model_dump()} for unit in units}
    sources.update({("r", "raw:" + element.element_id): {"kind": "raw_reading", "raw_text": element.raw_text,
                                                       "page": 4, "payload": element.model_dump()}
                    for element in region.elements})
    key = ("r", "fact:old")
    sources[key] = {"kind": "reported_fact", "page": 4, "numeric_value": "13.4", "raw_text": old.text,
                    "payload": old.model_dump()}
    assert verified_literal(key, sources, set(), visual=True)[0] == Decimal("13.4")
    words[-1].bbox = (120, 56, 145, 64)
    sources["r", "raw:" + words[-1].element_id]["payload"] = words[-1].model_dump()
    with pytest.raises(VerificationError, match="independent_readings_unverified"):
        verified_literal(key, sources, set(), visual=True)


def fixture():
    rev = "fixture"
    task = {
        "kind": "compound",
        "objective": "Compare Group total assets shown in Figure 5 with exact statement amounts in 2025-26 and 2024-25; explain rounding differences.",
        "scope": "Use the figure and the statement",
        "periods": ["2025-26", "2024-25"],
        "required_operations": [{"operation": k, "periods": ["2025-26", "2024-25"]}
                                for k in ("retrieve", "compare")],
        "search_terms": ["Figure 5", "total assets", "rounded"],
    }
    sources, exacts = {}, {}
    def record(identifier, kind, text, page, attrs=None, links=None, raw_count=1, parent=None):
        key = rev, identifier
        raw_ids = [identifier + ":" + str(i) for i in range(raw_count)]
        sources[key] = {"revision_id": rev, "id": identifier, "kind": kind, "page": page,
                        "raw_text": text, "numeric_value": None,
                        "payload": {"id": identifier.split(":", 1)[1],
                                    "kind": "cell" if kind == "reported_fact" else "text",
                                    "bbox": [10, 20, 30, 40], "evidence": raw_ids,
                                    "attributes": attrs or {}, "links": links or {},
                                    "parent_table": parent}}
        for raw in raw_ids:
            sources[rev, "raw:" + raw] = {"kind": "raw_reading", "page": page, "raw_text": text}
        return key

    cap = record("unit:caption", "unit", "Figure 5: Example Group Assets as at 31 March 2026 (£bn)", 11)
    label = record("unit:label", "unit", "Example Assets", 11)
    metric = record("unit:metric", "unit", "Total assets", 29)
    unit = record("unit:unit", "unit", "In £m", 29)
    for suffix, period, asof, displayed, ledger in [
            ("new", "2025-26", "31 March 2026", "£12.3bn", "12,267"),
            ("old", "2024-25", "31 March 2025", "£13.4bn", "13,433")]:
        column = record("unit:period:" + suffix, "unit", period, 11)
        tablecol = record("unit:tablecol:" + suffix, "unit", "Departmental Group " + asof, 29)
        g = record("fact:graphic:" + suffix, "reported_fact", displayed, 11, {
            "verification_state": "independent_ocr_match",
            "relationship_verification": "same_figure_geometry_and_cross_engine_value",
            "unit": "currency", "sign": "unsigned", "numeric_literal": displayed,
            "currency": "GBP", "reported_scale": "billions", "periods": [period],
        }, {"row_headers": ["label"], "chart_category": ["label"], "unit_context": ["caption"],
            "column_headers": ["period:" + suffix], "chart_period_context": ["period:" + suffix]}, raw_count=2)
        sources[g]["numeric_value"] = displayed[1:-2]
        t = record("fact:table:" + suffix, "reported_fact", ledger, 29, {
            "verification_state": "independently_verified", "scope": "Departmental Group",
            "sign": "unsigned", "periods": [asof], "currency": "GBP", "reported_scale": "millions",
            "numeric_literal": ledger,
        }, {"row_headers": ["metric"], "column_headers": ["tablecol:" + suffix], "unit_context": ["unit"]},
        parent="statement")
        value = Decimal(ledger.replace(",", ""))
        sources[t]["numeric_value"] = str(value)
        exacts[t] = (Operand(value, (t,), (asof,), rev + ":departmental group", "Total assets",
                             "currency", "GBP", "millions"), [metric, unit, tablecol])
    eligible = {key for key, row in sources.items() if row["kind"] in {"unit", "reported_fact"}}
    aliases = {f"E{i}": key for i, key in enumerate(sorted(eligible), 1)}
    identities = {rev: {"pdf_sha256": "a" * 64, "email_sha256": "b" * 64}}
    return task, sources, eligible, aliases, identities, exacts


def run(task, sources, eligible, aliases, identities, exacts, blocked=None):
    with patch("app.generation.verdict.source_operand", side_effect=lambda key, *args: exacts[key]):
        return deterministic_rounding_comparison("T1", task, eligible, sources, {}, aliases,
                                                blocked or set(), identities, verification_scope=eligible)


def test_rounding_comparison_commits_only_full_two_period_verified_population():
    result = run(*fixture())
    assert result["status"] == "calculated"
    assert result["reasoning_method"] == "deterministic_verified_rounding_comparison"
    margins = [Decimal(item["value"]) for item in result["calculations"] if item["operation"] == "difference"]
    assert margins == [Decimal("33"), Decimal("-33")]
    for item in result["calculations"]:
        assert item["inputs"][0]["source_scale"] == "billions"
        assert item["inputs"][0]["scale"] == "millions"
        assert item["inputs"][0]["source_is_rounded_display"]
    assert all(check["rounding_consistent"] for check in result["rounding_checks"])
    assert len(result["citations"]) >= 4


def test_rounding_comparison_refuses_missing_ledger_or_conflicting_figures():
    task, sources, eligible, aliases, identities, exacts = fixture()
    eligible.remove(("fixture", "fact:table:old"))
    assert run(task, sources, eligible, aliases, identities, exacts) is None
    task, sources, eligible, aliases, identities, exacts = fixture()
    duplicate = ("fixture", "fact:duplicate")
    sources[duplicate] = deepcopy(sources["fixture", "fact:graphic:new"])
    sources[duplicate]["id"] = duplicate[1]
    eligible.add(duplicate)
    assert run(task, sources, eligible, aliases, identities, exacts) is None


def test_rounding_comparison_refuses_wrong_figure_currency_or_blocked_sources():
    task, sources, eligible, aliases, identities, exacts = fixture()
    sources["fixture", "unit:caption"]["raw_text"] = "Figure 9: Example Group Assets as at 31 March 2026 (£bn)"
    assert run(task, sources, eligible, aliases, identities, exacts) is None
    task, sources, eligible, aliases, identities, exacts = fixture()
    assert run(task, sources, eligible, aliases, identities, exacts,
               blocked={("fixture", "fact:graphic:new")}) is None


def comparative_punctuation_fixture(*, negative=False, conflicting=False, provenance=True):
    task, sources, eligible, aliases, identities, exacts = fixture()
    key = "fixture", "fact:graphic:old"
    fact = sources[key]
    literal = "(£13.4bn)" if negative else "£13.4bn"
    value = Decimal("-13.4" if negative else "13.4")
    fact["raw_text"] = literal
    fact["numeric_value"] = str(value)
    fact["payload"]["attributes"].update(numeric_literal=literal,
                                               sign="negative" if negative else "unsigned")
    fact_box = fact["payload"]["bbox"]
    for index, raw_id in enumerate(fact["payload"]["evidence"]):
        source = sources["fixture", "raw:" + raw_id]
        source["raw_text"] = literal + ")"
        source["payload"] = {
            "bbox": [fact_box[0] + 1, fact_box[1] + 1, fact_box[2] - 1, fact_box[3] - 1],
            "attributes": {
                "source_pdf_sha256": "f" * 64 if provenance else None,
                "ocr_attempt": {"tool": ("Tesseract", "PaddleOCR")[index],
                                "input_artifact_sha256": "a" * 64} if provenance else {},
            },
        }
    if conflicting:
        sources["fixture", "raw:" + fact["payload"]["evidence"][1]]["raw_text"] = "£13.5bn)"
    wrapper_text = "(2024-25 ( £13.4bn))" if negative else "(2024-25 £13.4bn)"
    sources["fixture", "raw:period-value-expression"] = {
        "revision_id": "fixture", "id": "raw:period-value-expression", "kind": "raw_reading",
        "page": 11, "raw_text": wrapper_text, "numeric_value": None,
        "payload": {"id": "period-value-expression", "kind": "text", "bbox": [9, 19, 31, 41],
                    "evidence": [], "attributes": {}, "links": {}},
    }
    return task, sources, eligible, aliases, identities, exacts, key


def test_rounding_accepts_outer_comparative_punctuation_with_verified_period_and_geometry():
    task, sources, eligible, aliases, identities, exacts, key = comparative_punctuation_fixture()
    value, attrs, _ = verified_literal(key, sources, set(), visual=True)
    assert value == Decimal("13.4") and attrs["sign"] == "unsigned"
    result = run(task, sources, eligible, aliases, identities, exacts)
    assert result["status"] == "calculated"
    assert [Decimal(item["value"]) for item in result["calculations"]
            if item["operation"] == "difference"] == [Decimal("33"), Decimal("-33")]


def test_outer_punctuation_correction_preserves_negative_financial_sign():
    _, sources, _, _, _, _, key = comparative_punctuation_fixture(negative=True)
    value, attrs, _ = verified_literal(key, sources, set(), visual=True)
    assert value == Decimal("-13.4") and attrs["sign"] == "negative"


def test_outer_punctuation_correction_rejects_conflict_or_missing_source_provenance():
    _, sources, _, _, _, _, key = comparative_punctuation_fixture(conflicting=True)
    with pytest.raises(VerificationError, match="literal_report_independent_readings_conflict"):
        verified_literal(key, sources, set(), visual=True)
    _, sources, _, _, _, _, key = comparative_punctuation_fixture(provenance=False)
    with pytest.raises(VerificationError, match="literal_report_independent_readings_unverified"):
        verified_literal(key, sources, set(), visual=True)
    _, sources, _, _, _, _, key = comparative_punctuation_fixture()
    sources.pop(("fixture", "raw:period-value-expression"))
    with pytest.raises(VerificationError, match="literal_report_independent_readings_unverified"):
        verified_literal(key, sources, set(), visual=True)
