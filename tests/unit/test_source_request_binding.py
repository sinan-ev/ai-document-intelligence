import json

import pytest

from app.planning.service import (
    BusinessTask,
    PlanningError,
    compile_business_plan,
)


QUESTION = "Who maintains the equipment?"
OTHER = "Who manages the inventory?"


def fixture():
    return {
        "objective": "Review operational responsibilities.",
        "requests": [
            {
                "source_id": "M1",
                "request": QUESTION,
                "status": "applicable",
            },
            {
                "source_id": "M2",
                "request": OTHER,
                "status": "applicable",
            },
        ],
        "tasks": [{
            "objective": "Identify the equipment maintainer.",
            "source_ids": ["M1"],
            "source_requests": [QUESTION],
            "scope": "Operational records",
            "deadline": None,
            "evidence_requirements": ["Responsibility record"],
            "search_terms": ["equipment", "maintenance"],
            "periods": [],
            "calculation_intent": None,
            "formal_decision": False,
            "operations": [
                {"operation": "retrieve", "periods": []}
            ],
        }],
        "unresolved": [],
    }


def compile_plan(data, sources=None):
    if sources is None:
        sources = {"M1": QUESTION, "M2": OTHER}

    return compile_business_plan(
        json.dumps(data), {}, sources
    )


def test_valid_original_request_binding():
    result = compile_plan(fixture())

    assert result.tasks[0].source_requests == [QUESTION]


def test_legacy_binding_remains_optional():
    data = fixture()
    del data["tasks"][0]["source_requests"]

    result = compile_plan(data)

    assert "source_requests" not in (
        result.tasks[0].model_dump()
    )


def test_invented_request_rejected():
    data = fixture()
    data["tasks"][0]["source_requests"] = [
        "Who owns the company?"
    ]

    with pytest.raises(
        PlanningError,
        match="compiler_invalid_request_binding",
    ):
        compile_plan(data)


def test_unrelated_source_request_rejected():
    data = fixture()
    data["tasks"][0]["source_requests"] = [OTHER]

    with pytest.raises(
        PlanningError,
        match="compiler_invalid_request_binding",
    ):
        compile_plan(data)


@pytest.mark.parametrize(
    "status",
    ["superseded", "uncertain", "informational"],
)
def test_nonapplicable_request_rejected(status):
    data = fixture()
    data["requests"][0]["status"] = status

    with pytest.raises(
        PlanningError,
        match="compiler_invalid_request_binding",
    ):
        compile_plan(data)


def test_duplicate_binding_rejected():
    data = fixture()
    data["tasks"][0]["source_requests"] = [
        QUESTION, QUESTION
    ]

    with pytest.raises(
        PlanningError,
        match="compiler_invalid_request_binding",
    ):
        compile_plan(data)


def test_missing_original_text_rejected():
    data = fixture()

    with pytest.raises(
        PlanningError,
        match="compiler_invalid_request_binding",
    ):
        compile_plan(
            data,
            {"M1": "Unrelated information.", "M2": OTHER},
        )


def test_blank_binding_rejected():
    data = fixture()
    data["tasks"][0]["source_requests"] = [" "]

    with pytest.raises(
        PlanningError,
        match="compiler_invalid_request_binding",
    ):
        compile_plan(data)


def test_binding_serialization_roundtrip():
    task = compile_plan(fixture()).tasks[0]
    serialized = task.model_dump()

    restored = BusinessTask.model_validate(serialized)

    assert restored.model_dump() == serialized
    assert restored.source_requests == [QUESTION]


from copy import deepcopy

from app.planning.service import (
    validate_source_request_coverage,
    BusinessPlanDraft,
)


def complete_plan():
    data = fixture()

    second = deepcopy(data["tasks"][0])
    second.update(
        objective="Identify the inventory manager.",
        source_ids=["M2"],
        source_requests=[OTHER],
        search_terms=["inventory"],
    )

    data["tasks"].append(second)

    return compile_plan(data)


def validate_coverage(plan, sources=None):
    if sources is None:
        sources = {"M1": QUESTION, "M2": OTHER}

    return validate_source_request_coverage(
        plan, sources
    )


def test_complete_request_coverage():
    plan = complete_plan()

    assert validate_coverage(plan) is plan


def test_reordered_tasks_preserve_coverage():
    plan = complete_plan()
    plan.tasks.reverse()

    assert validate_coverage(plan) is plan


def test_missing_task_binding_rejected():
    plan = complete_plan()
    plan.tasks[0].source_requests = []

    with pytest.raises(
        PlanningError,
        match="fresh_task_request_binding_required",
    ):
        validate_coverage(plan)


def test_uncovered_applicable_request_rejected():
    plan = complete_plan()
    plan.tasks.pop()

    with pytest.raises(
        PlanningError,
        match="applicable_request_coverage_incomplete",
    ):
        validate_coverage(plan)


def test_ungrounded_applicable_request_rejected():
    plan = complete_plan()

    with pytest.raises(
        PlanningError,
        match="applicable_request_not_grounded",
    ):
        validate_coverage(
            plan,
            {"M1": "Unrelated text.", "M2": OTHER},
        )


def test_duplicate_applicable_request_rejected():
    plan = complete_plan()
    plan.requests.append(
        plan.requests[0].model_copy(deep=True)
    )

    with pytest.raises(
        PlanningError,
        match="duplicate_applicable_request",
    ):
        validate_coverage(plan)


def test_conflicting_dispositions_rejected():
    plan = complete_plan()

    conflicting = plan.requests[0].model_copy(
        update={"status": "superseded"}
    )

    plan.requests.append(conflicting)

    with pytest.raises(
        PlanningError,
        match="conflicting_request_dispositions",
    ):
        validate_coverage(plan)


def test_unbound_task_source_rejected():
    plan = complete_plan()
    plan.tasks[0].source_ids.append("M2")

    with pytest.raises(
        PlanningError,
        match="unbound_task_source",
    ):
        validate_coverage(plan)


def test_wrong_request_association_rejected():
    plan = complete_plan()
    plan.tasks[0].source_requests = [OTHER]

    with pytest.raises(
        PlanningError,
        match="ambiguous_or_invalid_request_binding",
    ):
        validate_coverage(plan)


def test_multiple_tasks_can_share_original_request():
    plan = complete_plan()

    plan.tasks.append(
        plan.tasks[0].model_copy(deep=True)
    )

    assert validate_coverage(plan) is plan


def test_multiple_questions_in_same_email_segment():
    plan = complete_plan()

    plan.requests[1].source_id = "M1"
    plan.tasks[1].source_ids = ["M1"]

    assert validate_coverage(
        plan,
        {"M1": QUESTION + "\n" + OTHER},
    ) is plan


def test_ambiguous_identical_request_sources_rejected():
    plan = complete_plan()

    plan.requests[1].request = QUESTION
    plan.tasks[0].source_ids = ["M1", "M2"]

    with pytest.raises(
        PlanningError,
        match="ambiguous_or_invalid_request_binding",
    ):
        validate_coverage(
            plan,
            {"M1": QUESTION, "M2": QUESTION},
        )


def test_request_binding_schema_available():
    schema = BusinessPlanDraft.model_json_schema()

    task_schema = schema["$defs"]["BusinessTaskDraft"]

    assert "source_requests" in task_schema["properties"]


@pytest.mark.parametrize(
    "question",
    [
        "Does the committee record establish approval of the pilot?",
        "3. Does the committee record establish approval of the pilot?",
        "Does the board record confirm authorization of the project?",
        "Does the meeting record establish formal approval of the proposal?",
        "Does the panel record show rejection of the application?",
    ],
)
def test_original_approval_intent_preserved(question):
    data = fixture()

    data["requests"][0]["request"] = question

    data["tasks"][0].update(
        objective="Review the supplied records.",
        source_requests=[question],
        formal_decision=False,
    )

    plan = compile_plan(
        data,
        {"M1": question, "M2": OTHER},
    )

    task = plan.tasks[0]

    assert task.kind == "verify_decision"
    assert task.source_requests == [question]
    assert task.calculation_intent is None
    assert not task.required_operations


def test_approval_intent_survives_planner_paraphrase():
    question = (
        "Does the committee record establish "
        "approval of the pilot?"
    )

    data = fixture()
    data["requests"][0]["request"] = question

    data["tasks"][0].update(
        objective=(
            "Determine whether the committee record "
            "constitutes formal approval of the Library pilot."
        ),
        source_requests=[question],
        formal_decision=False,
    )

    plan = compile_plan(
        data,
        {"M1": question, "M2": OTHER},
    )

    assert plan.tasks[0].kind == "verify_decision"


def test_ordinary_retrieval_remains_retrieval():
    plan = compile_plan(fixture())

    assert plan.tasks[0].kind == "retrieve"


def test_decision_and_calculation_require_separation():
    question = (
        "Does the board record establish approval "
        "of the project? Calculate the project cost."
    )

    data = fixture()
    data["requests"][0]["request"] = question

    data["tasks"][0].update(
        objective="Review the project records.",
        source_requests=[question],
        formal_decision=False,
    )

    with pytest.raises(
        PlanningError,
        match="compiler_decision_requires_separation",
    ):
        compile_plan(
            data,
            {"M1": question, "M2": OTHER},
        )


def monthly_change_fixture():
    question = (
        "How did orders change from March to April? "
        "Give both counts, the difference and "
        "the percentage relative to March."
    )

    data = fixture()
    data["requests"][0]["request"] = question

    data["tasks"][0].update(
        objective="Analyze monthly order metrics.",
        source_requests=[question],
        scope="Monthly orders",
        periods=["April", "March"],
        calculation_intent="Calculate difference and percentage change.",
        formal_decision=False,
        operations=[
            {
                "operation": "retrieve",
                "periods": ["March", "April"],
            },
            {
                "operation": "difference",
                "periods": ["April", "March"],
            },
            {
                "operation": "percent_change",
                "periods": ["April", "March"],
            },
        ],
    )

    return data, {"M1": question, "M2": OTHER}


def test_grounded_monthly_compiler_normalizes_operations():
    data, sources = monthly_change_fixture()
    plan = compile_plan(data, sources)
    task = plan.tasks[0]

    assert task.kind == "compound"
    assert task.periods == ["March", "April"]

    assert {
        op.operation for op in task.required_operations
    } == {
        "retrieve",
        "absolute_change",
        "percent_change",
    }

    assert all(
        op.periods == ["March", "April"]
        for op in task.required_operations
    )

    assert task.source_requests == [sources["M1"]]


def test_grounded_monthly_compiler_preserves_correct_operations():
    data, sources = monthly_change_fixture()
    task = data["tasks"][0]

    task["periods"] = ["March", "April"]
    task["operations"][1]["operation"] = "absolute_change"

    for operation in task["operations"]:
        operation["periods"] = ["March", "April"]

    plan = compile_plan(data, sources)

    assert [
        op.model_dump()
        for op in plan.tasks[0].required_operations
    ] == task["operations"]


@pytest.mark.parametrize(
    "change",
    [
        "missing_retrieve",
        "missing_difference",
        "missing_percentage",
        "extra_mean",
        "wrong_operation",
        "incomplete_periods",
    ],
)
def test_grounded_monthly_compiler_rejects_incomplete_plan(change):
    data, sources = monthly_change_fixture()
    operations = data["tasks"][0]["operations"]

    if change == "missing_retrieve":
        operations.pop(0)
    elif change == "missing_difference":
        operations.pop(1)
    elif change == "missing_percentage":
        operations.pop(2)
    elif change == "extra_mean":
        operations.append({
            "operation": "mean",
            "periods": ["March", "April"],
        })
    elif change == "wrong_operation":
        operations[1]["operation"] = "ratio"
    elif change == "incomplete_periods":
        operations[1]["periods"] = ["March"]

    with pytest.raises(
        PlanningError,
        match="compiler_grounded_temporal_operations_mismatch",
    ):
        compile_plan(data, sources)


@pytest.mark.parametrize("incorrect_intent", [
    "Subtract April from March and divide by April.",
    "Calculate March minus April.",
    "Use April as the percentage baseline.",
    "Calculate the average of both counts.",
    "Add both monthly counts.",
    "",
    None,
])
def test_grounded_monthly_intent_corrected(incorrect_intent):
    data, sources = monthly_change_fixture()

    data["tasks"][0]["calculation_intent"] = incorrect_intent

    audit = {}

    plan = compile_business_plan(
        json.dumps(data), audit, sources
    )

    task = plan.tasks[0]
    intent = task.calculation_intent

    assert task.kind == "compound"
    assert task.periods == ["March", "April"]

    assert "April count minus March count" in intent
    assert "divided by March count" in intent
    assert sources["M1"] in intent
    assert "baseline is zero" in intent

    assert all(
        op.periods == ["March", "April"]
        for op in task.required_operations
    )

    entry = audit["calculation_intent_normalizations"][0]

    assert entry["original_intent"] == incorrect_intent
    assert entry["normalized_intent"] == intent


def test_grounded_monthly_intent_uses_dynamic_periods():
    data, sources = monthly_change_fixture()

    question = (
        "How did deliveries change from September to November? "
        "Give both counts, the difference and "
        "the percentage relative to September."
    )

    sources["M1"] = question
    data["requests"][0]["request"] = question

    task = data["tasks"][0]

    task.update(
        objective="Analyze delivery metrics.",
        source_requests=[question],
        scope="Monthly deliveries",
        periods=["November", "September"],
        calculation_intent="Divide by November.",
    )

    for operation in task["operations"]:
        operation["periods"] = ["November", "September"]

    plan = compile_plan(data, sources)
    result = plan.tasks[0]

    assert result.periods == ["September", "November"]

    assert (
        "November count minus September count"
        in result.calculation_intent
    )

    assert (
        "divided by September count"
        in result.calculation_intent
    )

    assert question in result.calculation_intent


def test_grounded_monthly_intent_idempotent():
    data, sources = monthly_change_fixture()

    first = compile_plan(data, sources)

    intent = first.tasks[0].calculation_intent

    data["tasks"][0]["calculation_intent"] = intent

    audit = {}

    second = compile_business_plan(
        json.dumps(data), audit, sources
    )

    assert second.tasks[0].calculation_intent == intent

    assert not audit.get(
        "calculation_intent_normalizations"
    )


def test_unrelated_retrieval_intent_unchanged():
    data = fixture()
    audit = {}

    plan = compile_business_plan(
        json.dumps(data),
        audit,
        {"M1": QUESTION, "M2": OTHER},
    )

    assert plan.tasks[0].kind == "retrieve"
    assert plan.tasks[0].calculation_intent is None

    assert not audit.get(
        "calculation_intent_normalizations"
    )
