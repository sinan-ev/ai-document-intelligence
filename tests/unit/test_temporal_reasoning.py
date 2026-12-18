"""The autonomous time-series path cannot select ambiguous or unadmitted facts."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from app.generation.temporal_reasoning import deterministic_temporal_change


def fixture():
    revision = "rev"
    task = {
        "kind": "compound",
        "objective": "Report Group operating expenses and compute absolute and percentage change; explain the restatement footnote.",
        "scope": "Departmental Group", "periods": ["2024-25", "2023-24"],
        "required_operations": [
            {"operation": operation, "periods": ["2024-25", "2023-24"]}
            for operation in ("retrieve", "absolute_change", "percent_change")
        ],
        "search_terms": ["operating expenses", "restatement footnote"],
        "evidence_requirements": ["Group operating expenses", "restatement footnote"],
    }
    sources, operands = {}, {}
    row_id = (revision, "unit:row")
    sources[row_id] = {"kind": "unit", "raw_text": "Operating expenses"}
    for suffix, period, value in (("old", "2023-24", 100), ("new", "2024-25", 110)):
        key = (revision, "fact:" + suffix)
        sources[key] = {
            "kind": "reported_fact",
            "payload": {"attributes": {"verification_state": "independently_verified",
                                       "periods": [period], "scope": "Departmental Group"},
                        "links": {"row_headers": ["row"]}},
        }
        operands[key] = SimpleNamespace(
            value=value, periods=(period,), metric="Operating expenses",
            scope=revision + ":departmental group", dimensions=lambda: ("GBP", "millions"))
    note = (revision, "unit:note")
    sources[note] = {"kind": "unit", "raw_text": "Restatement note"}
    aliases = {f"E{i}": key for i, key in enumerate(sources, 1)}
    docs = [{"revision_id": revision, "results": [{"narrative_context_ids": [note[1]]}]}]
    return task, sources, operands, note, aliases, docs


def execute(task, sources, operands, aliases, docs, allowed=None):
    if allowed is None:
        allowed = set(sources)
    with patch("app.generation.verdict.source_operand",
               side_effect=lambda key, *args: (operands[key], set())), patch(
               "app.generation.verdict.verify_finding",
               return_value={"status": "calculated", "citations": [], "calculations": []}) as verify:
        result = deterministic_temporal_change(
            "T1", task, allowed, sources, {}, aliases, set(), {}, docs,
            verification_scope=set(sources),
        )
    return result, verify


def test_temporal_reasoning_uses_chronological_sources_and_ordinary_verifier():
    task, sources, operands, note, aliases, docs = fixture()
    result, verify = execute(task, sources, operands, aliases, docs)
    assert result["reasoning_method"] == "deterministic_verified_temporal_change"
    proposal = verify.call_args.args[0]
    assert [step.operation for step in proposal.calculations] == ["absolute_change", "percent_change"]
    for step in proposal.calculations:
        assert [aliases[alias][1] for alias in step.operands] == ["fact:old", "fact:new"]
    assert note in {aliases[alias] for alias in proposal.citations}


def test_temporal_reasoning_declines_ambiguous_population_even_outside_prompt():
    task, sources, operands, note, aliases, docs = fixture()
    duplicate = ("rev", "fact:another")
    sources[duplicate] = deepcopy(sources["rev", "fact:old"])
    operands[duplicate] = operands["rev", "fact:old"]
    result, verify = execute(task, sources, operands, aliases, docs, allowed=set(aliases.values()))
    assert result is None
    verify.assert_not_called()


def test_temporal_reasoning_declines_missing_note_and_extra_requirement():
    task, sources, operands, note, aliases, docs = fixture()
    result, verify = execute(task, sources, operands, aliases, docs,
                             allowed=set(sources) - {note})
    assert result is None
    verify.assert_not_called()
    task["evidence_requirements"].append("Explain the auditor's conclusion.")
    result, verify = execute(task, sources, operands, aliases, docs)
    assert result is None
    verify.assert_not_called()
