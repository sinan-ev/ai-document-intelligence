"""Checks for temporal intent and documentary compound evidence verification."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import json

import pytest

from app.calculations.decimal_ops import VerificationError
from app.generation.verdict import compound_outputs
from app.planning.service import normalize_plan_operations, validate_planned_operations, PlanningError
from app.planning.temporal_operations import normalize_temporal_change_operations
from app.generation.compound_narrative import verify_restatement_notes


def plan():
    return {"tasks": [{
        "kind": "compound",
        "objective": "Report operating expenses and calculate absolute and percent change.",
        "calculation_intent": "absolute_change = later - earlier",
        "periods": ["2024", "2025"],
        "required_operations": [
            {"operation": "retrieve", "periods": ["2024", "2025"]},
            {"operation": "difference", "periods": ["2024", "2025"]},
            {"operation": "percent_change", "periods": ["2024", "2025"]},
        ],
    }]}


def test_temporal_compound_planner_normalizes_only_explicit_two_period_change():
    original = plan()
    audit = {}
    corrected = json.loads(normalize_plan_operations(json.dumps(original), audit))
    expected = deepcopy(original)
    expected["tasks"][0]["required_operations"][1]["operation"] = "absolute_change"
    assert corrected == expected
    assert audit["operation_normalizations"][0]["action"] == "normalized_temporal_absolute_change"
    assert normalize_temporal_change_operations(corrected) == []


def test_temporal_compound_validator_rejects_unrepaired_absolute_and_percent_change():
    data = plan()
    raw = data["tasks"][0]
    def model():
        return SimpleNamespace(objective=raw["objective"], kind=raw["kind"],
                               required_operations=[SimpleNamespace(**op) for op in raw["required_operations"]])
    with pytest.raises(PlanningError, match="required_absolute_change_not_planned"):
        validate_planned_operations(model())
    normalize_temporal_change_operations(data)
    validate_planned_operations(model())


@pytest.mark.parametrize("objective,intent,periods", [
    ("Compare operating expenses with the target.", "difference", ["2024", "2025"]),
    ("Report absolute and percentage change; compare against the budget.", "absolute_change", ["2024", "2025"]),
    ("Report absolute change.", "difference", ["2024", "2025"]),
    ("Report absolute change.", "absolute_change", ["2025"]),
])
def test_temporal_compound_planner_leaves_ambiguous_operations_alone(objective, intent, periods):
    data = plan()
    data["tasks"][0].update(objective=objective, calculation_intent=intent, periods=periods)
    before = deepcopy(data)
    assert normalize_temporal_change_operations(data) == []
    assert data == before


def notes_fixture():
    revision = "revision"
    task = {"kind": "compound", "objective": "Report expenses and explain the restatement footnote.",
            "periods": ["2024", "2025"], "scope": "Group", "evidence_requirements": []}
    sources, anchors = {}, {}
    for index, period in enumerate(task["periods"]):
        identifier = "fact:" + period
        key = revision, identifier
        sources[key] = {
            "id": identifier, "kind": "reported_fact", "page": 8, "raw_text": str(100 + index),
            "payload": {"attributes": {"verification_state": "independently_verified", "periods": [period]}},
        }
        anchors[key] = SimpleNamespace(periods=(period,), metric="expenses", currency="GBP", unit="number",
                                       scale="millions")
    for name, y, text in (
        ("note_a", 700, "12 Prior periods have been restated to correct"),
        ("note_b", 712, "the inputs for valuation."),
        ("unrelated", 745, "Other accounting activity."),
    ):
        key = revision, "unit:" + name
        sources[key] = {
            "id": key[1], "kind": "unit", "page": 8, "raw_text": text,
            "payload": {"id": name, "kind": "footer", "bbox": [10, y, 200, y + 8],
                        "evidence": [name], "attributes": {}},
        }
        raw = revision, "raw:" + name
        sources[raw] = {"id": raw[1], "kind": "raw_reading", "page": 8, "raw_text": text, "payload": {}}
    scope = {key for key, row in sources.items() if row["kind"] in {"unit", "reported_fact"}}
    notes = {(revision, "unit:note_a"), (revision, "unit:note_b")}
    return task, sources, anchors, scope, notes


def test_temporal_compound_accepts_complete_source_backed_narrative_and_numeric_coverage():
    task, sources, anchors, scope, notes = notes_fixture()
    reported = set(anchors) | notes
    required = {("retrieve", frozenset(task["periods"]))}
    remaining = required.copy()
    with patch("app.generation.verdict.verify_follow_up_quotes", return_value=(anchors.copy(), set())) as verify:
        output = compound_outputs(SimpleNamespace(conclusions=[]), task, reported, {}, required, remaining,
                                  reported.copy(), sources, {}, set(), verification_scope=scope)
    assert verify.call_args.args[1] == set(anchors)
    assert not remaining
    assert "12 Prior periods have been restated to correct" in output["answer"]
    assert "the inputs for valuation." in output["answer"]
    assert "(2024)" in output["answer"] and "(2025)" in output["answer"]


@pytest.mark.parametrize("change", ["missing_line", "missing_note", "extra_line", "missing_raw", "blocked", "wrong_page"])
def test_temporal_compound_rejects_incomplete_unrelated_or_unverified_narrative(change):
    task, sources, anchors, scope, notes = notes_fixture()
    reported = set(anchors) | notes
    blocked = set()
    if change == "missing_line":
        reported.remove(("revision", "unit:note_b"))
    elif change == "missing_note":
        reported = set(anchors)
    elif change == "extra_line":
        reported.add(("revision", "unit:unrelated"))
    elif change == "missing_raw":
        del sources["revision", "raw:note_b"]
    elif change == "blocked":
        blocked.add(("revision", "note_b"))
    else:
        sources["revision", "unit:note_a"]["page"] = 9
        sources["revision", "unit:note_b"]["page"] = 9
    with pytest.raises(VerificationError, match="compound_restatement_passage_missing_or_unverified"):
        verify_restatement_notes(task, reported, anchors, sources, blocked, scope)
