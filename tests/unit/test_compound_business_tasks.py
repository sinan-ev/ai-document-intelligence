import copy
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.calculations.decimal_ops import VerificationError
from app.generation import follow_up, verdict
from app.planning import service as planning


BEFORE, AFTER = "FY 2024", "FY 2025"
REVISION = "synthetic"
OBJECTIVE = (
    "Report assets, liabilities, adjustments and net assets, calculate absolute and percentage change in assets, "
    "compare net assets against the target, and reconcile the closing net assets."
)
EQUATION = "Net assets = Assets - Liabilities + Adjustments"
IDENTITY = {REVISION: {"pdf_sha256": "a" * 64}}


def task_fields(**updates):
    fields = {
        "kind": "compound", "objective": OBJECTIVE, "source_ids": ["M1"], "deadline": None,
        "scope": "entire company", "periods": [BEFORE, AFTER], "evidence_requirements": ["Statement and equation"],
        "search_terms": ["assets", "liabilities", "adjustments", "net assets target"],
        "calculation_intent": "Use source operands in their stated periods and apply the statement equation.",
        "required_operations": [
            {"operation": name, "periods": periods}
            for name, periods in [
                ("retrieve", [BEFORE, AFTER]), ("absolute_change", [BEFORE, AFTER]),
                ("percent_change", [BEFORE, AFTER]), ("compare", [AFTER]),
                ("reconcile", [AFTER]), ("conclude", [AFTER]),
            ]
        ],
    }
    return fields | updates


@pytest.fixture
def evidence():
    def row(identifier, label, *, value=None, attrs=None, links=None, page=2):
        prefix = "fact" if value is not None else "unit"
        return {"id": f"{prefix}:{identifier}", "revision_id": REVISION, "page": page, "raw_text": label,
                "numeric_value": value, "kind": "reported_fact" if value is not None else "unit",
                "payload": {"id": identifier, "kind": "cell" if value is not None else "text",
                            "bbox": [2, 3, 4, 5], "links": links or {}, "attributes": attrs or {}}}

    def fact(identifier, literal, metric, period, value=None):
        return row(identifier, literal, value=value or literal.replace(",", ""),
                   attrs={"numeric_literal": literal, "sign": "negative" if literal.startswith("(") else "unsigned",
                          "periods": [period], "unit": "currency", "currency": "GBP", "reported_scale": "millions"},
                   links={"row_headers": [metric], "column_headers": ["2024" if period == BEFORE else "2025"],
                          "unit_context": ["unit-label"], "footnotes": ["footnote"]})

    return [
        row("scope", "Scope: entire company"), row("2024", BEFORE), row("2025", AFTER),
        row("assets", "Assets"), row("liabilities", "Liabilities"), row("adjustments", "Adjustments"),
        row("net", "Net assets"), row("target", "Net assets target"), row("unit-label", "GBP millions"),
        row("footnote", "Signs are shown as reported."), row("equation", EQUATION),
        fact("opening", "800", "assets", BEFORE), fact("closing", "1,000", "assets", AFTER),
        fact("debt", "275", "liabilities", AFTER), fact("adjusted", "(25)", "adjustments", AFTER, "-25"),
        fact("total", "700", "net", AFTER), fact("benchmark", "680", "target", AFTER),
    ]


def submitted(references):
    def operation(key, name, ids):
        return {"key": key, "operation": name, "operands": [references[item] for item in ids]}
    return {
        "task": "T1", "mode": "compound",
        "citations": [references[f"fact:{item}"] for item in ("opening", "closing", "debt", "adjusted", "total")],
        "calculations": [
            operation("R1", "absolute_change", ["fact:opening", "fact:closing"]),
            operation("R2", "percent_change", ["fact:opening", "fact:closing"]),
            operation("R3", "compare", ["fact:total", "fact:benchmark"]),
            {**operation("R4", "reconcile", ["fact:closing", "fact:debt", "fact:adjusted", "fact:total"]),
             "basis": references["unit:equation"]},
        ],
        "conclusions": ["R3", "R4"],
    }


def verify(rows, edit=None, **task_updates):
    document = {"revision_id": REVISION, "results": [{"evidence": rows}]}
    sources, scopes, eligible, aliases = verdict.evidence_catalog([document])
    proposal = submitted({key[1]: alias for alias, key in aliases.items()})
    if edit:
        edit(proposal)
    task = planning.BusinessTask(**task_fields(**task_updates)).model_dump()
    return verdict.verify_finding(verdict.ProposedFinding.model_validate(proposal), task, eligible["T1"],
                                  sources, scopes, aliases, set(), IDENTITY)


def test_compound_reasoning_reports_calculates_compares_reconciles_and_concludes(monkeypatch, evidence):
    task = planning.BusinessTask(**task_fields())
    results = {"evidence": evidence, "rrf": ["statement"], "links": [
        ("statement", "unit:" + row["payload"]["id"], "owns_text_fragment", row["id"]) for row in evidence
    ]}
    document = {"revision_id": REVISION, "results": [results], "reconstruction_unresolved": []}

    def propose(settings, revision, stage, request, accept, **kwargs):
        payload = json.loads(request["messages"][-1]["content"])
        assert payload["tasks"]["T1"]["required_operations"] == task.model_dump()["required_operations"]
        assert "Use citations for the original reported values" in request["messages"][0]["content"]
        _, _, _, aliases = verdict.evidence_catalog([document])
        allowed = {item["id"] for item in payload["evidence"] if "T1" in item["allowed_tasks"]}
        refs = {key[1]: alias for alias, key in aliases.items() if alias in allowed}
        return accept(json.dumps({"findings": [submitted(refs)]}), {})

    monkeypatch.setattr(verdict, "structured_call", propose)
    (result,), _ = verdict.reason(SimpleNamespace(), {"tasks": [task.model_dump()]}, [document], IDENTITY)
    assert result["status"] == "calculated"
    assert "Assets (FY 2024) · 800 GBP millions" in result["answer"]
    calculations = {item["operation"]: item for item in result["calculations"]}
    assert calculations["absolute_change"]["value"] == "200"
    assert calculations["percent_change"]["value"] == "25"
    assert calculations["difference"]["value"] == "20"
    confirmed = calculations["reconcile"]
    assert confirmed["value"] == "0"
    assert confirmed["reconciliation"]["calculated_total"] == confirmed["reconciliation"]["reported_total"] == "700"
    assert confirmed["reconciliation"]["component_directions"] == ["add", "subtract", "add"]
    assert confirmed["inputs"][2]["literal"] == "(25)" and confirmed["inputs"][2]["sign"] == "negative"
    assert {item["outcome"] for item in result["conclusions"]} == {"above", "balanced"}
    assert {"unit:equation", "unit:footnote", "unit:2024", "fact:closing"} <= {
        cite["source_id"] for cite in result["citations"]
    }


def test_reconciliation_returns_a_discrepancy_without_claiming_balance(evidence):
    control = next(row for row in evidence if row["id"] == "fact:total")
    control.update(raw_text="705", numeric_value="705")
    control["payload"]["attributes"]["numeric_literal"] = "705"
    result = verify(evidence)
    item = next(item for item in result["calculations"] if item["operation"] == "reconcile")
    assert item["value"] == "-5" and item["reconciliation"]["status"] == "difference_detected"
    assert result["conclusions"][-1]["outcome"] == "difference_detected"


@pytest.mark.parametrize(("identifier", "update", "error"), [
    ("fact:debt", {"currency": "USD"}, "incompatible_scope_unit_currency_or_period"),
    ("fact:debt", {"reported_scale": "thousands"}, "incompatible_scope_unit_currency_or_period"),
    ("fact:debt", {"periods": [BEFORE]}, "incompatible_comparison_periods"),
    ("fact:adjusted", {"sign": "unsigned"}, "operand_sign_or_value_mismatch"),
    ("fact:opening", {"numeric_literal": "0"}, "nonpositive_baseline_requires_policy"),
])
def test_incompatible_operands_and_invalid_denominator_fail_closed(evidence, identifier, update, error):
    changed = next(row for row in evidence if row["id"] == identifier)
    changed["payload"]["attributes"].update(update)
    if identifier == "fact:opening":
        changed.update(raw_text="0", numeric_value="0")
    with pytest.raises(VerificationError, match=error):
        verify(evidence)


@pytest.mark.parametrize(("edit", "error"), [
    (lambda proposal: proposal.update(conclusions=["R99"]), "unsupported_compound_conclusion"),
    (lambda proposal: proposal.update(decision="approved"), "invalid_compound_finding"),
    (lambda proposal: proposal["calculations"].pop(1), "required_compound_operations_missing_percent_change"),
    (lambda proposal: proposal["calculations"][2].update(operation="ratio"), "unplanned_compound_operation"),
    (lambda proposal: proposal["calculations"][-1].pop("basis"), "reconciliation_basis_unverified"),
    (lambda proposal: proposal["calculations"][-1]["operands"].reverse(), "reconciliation_basis_unverified"),
])
def test_required_operations_and_supported_conclusions_cannot_be_bypassed(evidence, edit, error):
    with pytest.raises(VerificationError, match=error):
        verify(evidence, edit=edit)


def test_off_page_formula_does_not_establish_the_controls_basis(evidence):
    basis = next(row for row in evidence if row["id"] == "unit:equation")
    basis["page"] = 3
    with pytest.raises(VerificationError, match="reconciliation_basis_unverified"):
        verify(evidence)


def test_compound_arithmetic_cannot_establish_formal_approval(evidence):
    with pytest.raises(VerificationError, match="invalid_compound_finding"):
        verify(evidence, objective=OBJECTIVE + " Verify whether the proposal was approved.")


def test_missing_evidence_can_abstain_and_legacy_task_cannot_silently_quote(evidence):
    assert verify(evidence, edit=lambda proposal: (
        proposal.update(mode="abstain", citations=[], calculations=[], conclusions=[])
    ))["status"] == "abstained"
    with pytest.raises(VerificationError, match="compound_finding_mode_required"):
        verify(evidence, edit=lambda proposal: (
            proposal.update(mode="quote", calculations=[], conclusions=[])
        ))


def test_new_planner_requires_typed_operations_but_legacy_shape_remains_readable(monkeypatch):
    legacy = task_fields(kind="retrieve", calculation_intent=None)
    legacy.pop("required_operations")
    stored = planning.BusinessTask.model_validate(legacy)
    assert stored.model_dump() == legacy
    with pytest.raises(planning.PlanningError, match="required_reconciliation_not_planned"):
        planning.validate_planned_operations(stored)
    misclassified = planning.BusinessTask(**task_fields(
        kind="calculate", required_operations=[],
        objective="For both periods, report inventory balances and calculate absolute change.",
    ))
    with pytest.raises(planning.PlanningError, match="compound_retrieval_not_planned"):
        planning.validate_planned_operations(misclassified)
    invalid = task_fields(required_operations=[{"operation": "retrieve", "periods": [AFTER]}])
    with pytest.raises(ValidationError, match="compound_task_operations_invalid"):
        planning.BusinessTask.model_validate(invalid)

    message = {"source_id": "unit:synthetic-email", "text": f"{OBJECTIVE} {BEFORE} and {AFTER}"}
    monkeypatch.setattr(planning, "committed_conversation", lambda *args: {"segments": [copy.deepcopy(message)]})
    monkeypatch.setattr(planning, "commit_plan", lambda engine, data: data)

    def accept_plan(fields):
        prompt_plan = {"objective": OBJECTIVE, "requests": [{"source_id": "M1", "request": OBJECTIVE,
                                                            "status": "applicable"}],
                       "tasks": [fields], "unresolved": []}
        def call(settings, revision, stage, request, accept):
            return accept(json.dumps(prompt_plan), {})
        monkeypatch.setattr(planning, "structured_call", call)
        return planning.plan_revision(None, None, REVISION, cloud_authorized=True)

    with pytest.raises(planning.PlanningError, match="required_reconciliation_not_planned"):
        accept_plan(legacy)
    result = accept_plan(task_fields())["plan"]["tasks"][0]
    assert result["source_ids"] == ["unit:synthetic-email"]
    assert result["required_operations"] == task_fields()["required_operations"]


def test_follow_up_planner_uses_the_same_operation_contract(monkeypatch):
    def propose(fields):
        fields = {key: value for key, value in fields.items() if key not in {"deadline", "source_ids"}}
        def call(settings, revision, stage, request, accept):
            return accept(json.dumps({"tasks": [fields], "unresolved": []}), {})
        monkeypatch.setattr(follow_up, "structured_call", call)
        (plan, _audit) = follow_up.plan_follow_up(None, REVISION, f"{OBJECTIVE} {BEFORE} and {AFTER}", [])
        return plan.tasks[0]

    result = propose(task_fields())
    assert result.kind == "compound"
    assert {item.operation for item in result.required_operations} >= {"retrieve", "reconcile", "conclude"}
    with pytest.raises(planning.PlanningError, match="required_reconciliation_not_planned"):
        propose(task_fields(kind="retrieve", calculation_intent=None, required_operations=[]))
