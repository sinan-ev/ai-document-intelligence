import copy
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.calculations.decimal_ops import VerificationError
from app.generation import follow_up, verdict, workflow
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
    assert result["status"] == "calculated", result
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


@pytest.fixture
def balance_rows(evidence):
    rows = {row["id"]: row for row in evidence if row["id"] != "unit:equation"}
    for identifier, label in (("assets", "Total assets"), ("liabilities", "Total current liabilities"),
                              ("adjustments", "Total non-current liabilities")):
        header = rows["unit:" + identifier]
        header["raw_text"] = label
    for name in ("fact:closing", "fact:debt", "fact:adjusted", "fact:total"):
        row = rows[name]
        payload = row["payload"]
        payload.update(role="value", parent_table="statement-p2")
        header = rows["unit:" + payload["links"]["row_headers"][0]]
        header["payload"].update(kind="cell", role="row_header", parent_table="statement-p2")
    non_current = rows["fact:adjusted"]
    non_current.update(raw_text="25", numeric_value="25")
    non_current["payload"]["attributes"].update(numeric_literal="25", sign="unsigned")
    return rows


def verify_balance(rows, components=("closing", "debt", "adjusted"), control="total", basis=None):
    document = {"revision_id": REVISION, "results": [{"evidence": list(rows.values())}]}
    sources, scopes, eligible, aliases = verdict.evidence_catalog([document])
    refs = {key[1]: alias for alias, key in aliases.items()}
    operands = [refs["fact:" + name] for name in (*components, control)]
    task = planning.BusinessTask(**task_fields(
        objective="Report total assets, liabilities and net assets and reconcile the reported balance.",
        periods=[AFTER], required_operations=[{"operation": name, "periods": [AFTER]}
                                              for name in ("retrieve", "reconcile", "conclude")],
    )).model_dump()
    proposal = verdict.ProposedFinding.model_validate({
        "task": "T1", "mode": "compound", "citations": operands,
        "calculations": [{"key": "R1", "operation": "reconcile", "operands": operands, "basis": basis}],
        "conclusions": ["R1"],
    })
    return verdict.verify_finding(proposal, task, eligible["T1"], sources, scopes, aliases, set(), IDENTITY)


def test_registered_relationship_does_not_require_a_printed_equation(balance_rows):
    result = verify_balance(balance_rows)
    item, = result["calculations"]
    assert item["value"] == "0" and item["reconciliation"]["calculated_total"] == "700"
    assert item["reconciliation"]["component_directions"] == ["add", "subtract", "subtract"]
    receipt = item["reconciliation"]["basis"]
    assert receipt["relationship"] == "net_assets"
    assert receipt["operand_roles"] == ["assets", "current_liabilities", "non_current_liabilities", "net_assets"]
    assert {entry["source_id"] for entry in receipt["evidence"]} == {
        "unit:assets", "unit:liabilities", "unit:adjustments", "unit:net",
    }
    assert result["conclusions"][0]["outcome"] == "balanced"


def test_deterministic_reconciliation_finds_control_in_dated_group_request(balance_rows):
    balance_rows.pop("unit:scope")
    balance_rows["unit:2025"]["payload"]["attributes"].update(
        scope="Reporting Group", verification_state="independently_verified")
    document = {"revision_id": REVISION, "results": [{"evidence": list(balance_rows.values())}]}
    sources, scopes, eligible, aliases = verdict.evidence_catalog([document])
    task = planning.BusinessTask(**task_fields(
        objective="Reconcile Reporting Group total assets less liabilities as of FY 2025.",
        search_terms=["assets less liabilities FY 2025"], periods=[AFTER],
        required_operations=[{"operation": name, "periods": [AFTER]} for name in ("retrieve", "reconcile")],
    )).model_dump()

    result = verdict.deterministic_reconciliation(
        "T1", task, eligible["T1"], sources, scopes, aliases, set(), IDENTITY,
        verification_scope=eligible["T1"],
    )

    assert result["status"] == "calculated"
    assert result["calculations"][0]["value"] == "0"


def test_cross_page_roles_need_a_common_verified_statement(balance_rows):
    for name in ("fact:debt", "fact:adjusted", "unit:liabilities", "unit:adjustments"):
        row = balance_rows[name]
        row["page"] = 3
        row["payload"]["parent_table"] = "statement-p3"
    for page, name, text in ((3, "scope-p3", "Scope: entire company"),
                             (2, "statement-p2", "Consolidated statement of financial position"),
                             (3, "statement-p3", "Consolidated statement of financial position (continued)")):
        row = copy.deepcopy(balance_rows["unit:scope"])
        row["id"], row["raw_text"], row["page"] = "unit:" + name, text, page
        row["payload"]["id"] = name
        balance_rows[row["id"]] = row
    result = verify_balance(balance_rows)
    item = result["calculations"][0]
    assert item["value"] == "0"
    assert {(cite["source_id"], cite["page"]) for cite in result["citations"]} >= {
        ("unit:statement-p2", 2), ("unit:statement-p3", 3), ("fact:debt", 3),
    }
    balance_rows["unit:statement-p3"]["raw_text"] = "Group balance sheet (continued)"
    with pytest.raises(VerificationError, match="reconciliation_statement_unverified"):
        verify_balance(balance_rows)


def test_signed_liabilities_retain_literal_sign_provenance(balance_rows):
    for name, literal, value in (("fact:debt", "(275)", "-275"), ("fact:adjusted", "(25)", "-25")):
        row = balance_rows[name]
        row.update(raw_text=literal, numeric_value=value)
        row["payload"]["attributes"].update(numeric_literal=literal, sign="negative")
    item = verify_balance(balance_rows)["calculations"][0]
    assert item["reconciliation"]["basis"]["liability_presentation"] == "signed_deductions"
    balance_rows["unit:footnote"]["raw_text"] = "Current liabilities are shown as deductions."
    with pytest.raises(VerificationError, match="reconciliation_sign_unverified"):
        balance_rows["unit:footnote"]["raw_text"] = "Liabilities are shown as positive amounts."
        verify_balance(balance_rows)
    balance_rows["unit:footnote"]["raw_text"] = "Liabilities are shown as deductions."
    item = verify_balance(balance_rows)["calculations"][0]
    assert item["value"] == "0"
    assert item["reconciliation"]["component_directions"] == ["add", "add", "add"]
    assert item["reconciliation"]["basis"]["liability_presentation"] == "signed_deductions"
    balance_rows["fact:debt"].update(raw_text="275", numeric_value="275")
    balance_rows["fact:debt"]["payload"]["attributes"].update(numeric_literal="275", sign="unsigned")
    with pytest.raises(VerificationError, match="reconciliation_sign_unverified"):
        verify_balance(balance_rows)


@pytest.mark.parametrize(("edits", "reason"), [
    ({"currency": "USD"}, "incompatible_scope_unit_currency_or_period"),
    ({"reported_scale": "thousands"}, "incompatible_scope_unit_currency_or_period"),
    ({"periods": [BEFORE]}, "incompatible_comparison_periods"),
])
def test_registered_relationship_still_requires_compatible_operands(balance_rows, edits, reason):
    balance_rows["fact:debt"]["payload"]["attributes"].update(edits)
    with pytest.raises(VerificationError, match=reason):
        verify_balance(balance_rows)


def test_registered_relationship_rejects_incomplete_or_overlapping_roles(balance_rows):
    with pytest.raises(VerificationError, match="reconciliation_relationship_unverified"):
        verify_balance(balance_rows, ("closing", "debt"))
    liability = copy.deepcopy(balance_rows["fact:debt"])
    liability.update(id="fact:liabilities", raw_text="300", numeric_value="300")
    liability["payload"]["id"] = "liabilities"
    liability["payload"]["attributes"]["numeric_literal"] = "300"
    liability["payload"]["links"]["row_headers"] = ["total-liabilities"]
    header = copy.deepcopy(balance_rows["unit:liabilities"])
    header.update(id="unit:total-liabilities", raw_text="Total liabilities")
    header["payload"]["id"] = "total-liabilities"
    balance_rows[header["id"]] = header
    balance_rows[liability["id"]] = liability
    assert verify_balance(balance_rows, ("closing", "liabilities"))["calculations"][0]["value"] == "0"
    with pytest.raises(VerificationError, match="reconciliation_relationship_unverified"):
        verify_balance(balance_rows, ("closing", "debt", "adjusted", "liabilities"))
    assert verify_balance(balance_rows, ("debt", "adjusted"), "liabilities")["calculations"][0]["value"] == "0"
    liability.update(raw_text="301", numeric_value="301")
    liability["payload"]["attributes"]["numeric_literal"] = "301"
    with pytest.raises(VerificationError, match="conflicting_reconciliation_role"):
        verify_balance(balance_rows)
    with pytest.raises(VerificationError, match="conflicting_reconciliation_role"):
        verify_balance(balance_rows, ("closing", "liabilities"))
    assert verify_balance(balance_rows, ("debt", "adjusted"), "liabilities")["calculations"][0]["value"] == "-1"


def test_omitting_a_conflicting_printed_equation_cannot_bypass_it(balance_rows):
    row = copy.deepcopy(balance_rows["unit:scope"])
    row.update(id="unit:printed-equation", raw_text="Net assets = Total assets + Total current liabilities")
    balance_rows[row["id"]] = row
    with pytest.raises(VerificationError, match="reconciliation_basis_unverified"):
        verify_balance(balance_rows)


def test_matching_arithmetic_cannot_promote_an_unverified_subtotal(balance_rows):
    balance_rows["unit:liabilities"]["raw_text"] = "Trade and other payables"
    with pytest.raises(VerificationError, match="reconciliation_basis_unverified"):
        verify_balance(balance_rows)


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
        def call(settings, revision, stage, request, accept, *, attempts=None):
            return accept(json.dumps(prompt_plan), {})
        monkeypatch.setattr(planning, "structured_call", call)
        return planning.plan_revision(None, None, REVISION, cloud_authorized=True)

    with pytest.raises(ValidationError):
        accept_plan(legacy)

    def draft(fields):
        fields = copy.deepcopy(fields)
        fields.pop("kind")
        fields["formal_decision"] = False
        fields["operations"] = fields.pop("required_operations", [])
        fields["source_requests"] = [OBJECTIVE]
        return fields

    invalid_draft = draft(task_fields(
        kind="retrieve",
        calculation_intent=None,
        required_operations=[]
    ))

    with pytest.raises(planning.PlanningError):
        accept_plan(invalid_draft)

    result = accept_plan(draft(task_fields()))["plan"]["tasks"][0]
    assert result["source_ids"] == ["unit:synthetic-email"]
    assert result["required_operations"] == task_fields()["required_operations"]


@pytest.mark.parametrize(("fields", "reusable"), [
    ({"kind": "calculate", "required_operations": [],
      "objective": "Report inventory balances and calculate absolute change."}, False),
    ({"kind": "retrieve", "calculation_intent": None, "required_operations": [],
      "objective": "Reconcile the reported net assets."}, False),
    ({}, True),
])
def test_workflow_only_reuses_current_plans_for_new_reasoning(monkeypatch, fields, reusable):
    task = task_fields(**fields)
    saved = {"plan": {"objective": task["objective"], "tasks": [task], "requests": [], "unresolved": []}}
    from contextlib import nullcontext

    engine = SimpleNamespace(connect=lambda: nullcontext(SimpleNamespace(scalar=lambda _: "saved-plan")))
    monkeypatch.setattr(workflow, "read_plan", lambda *args: saved)
    assert workflow.existing_plan(engine, REVISION) is saved
    assert workflow.existing_plan(engine, REVISION, require_current_operations=True) is (saved if reusable else None)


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
