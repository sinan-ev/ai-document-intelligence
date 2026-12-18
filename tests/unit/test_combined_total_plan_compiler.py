import json

from app.planning.service import compile_business_plan


def draft(objective):
    source_id = "email-source"
    return {
        "objective": "Fulfil the email request.",
        "requests": [{"source_id": source_id, "request": objective, "status": "applicable"}],
        "tasks": [{
            "objective": objective,
            "source_ids": [source_id],
            "scope": "Separate category schedules",
            "deadline": None,
            "evidence_requirements": ["Reported values"],
            "search_terms": [objective],
            "periods": ["2024-25"],
            "calculation_intent": None,
            "formal_decision": False,
            "operations": [{"operation": "retrieve", "periods": ["2024-25"]}],
        }],
        "unresolved": [],
    }


def compile(objective):
    return compile_business_plan(json.dumps(draft(objective)), {}, {"email-source": objective}).tasks[0]


def test_explicit_combined_category_total_requires_one_table_row():
    task = compile("Give combined total budget and non-budget expenditure for 2024-25.")
    assert task.scope == task.objective
    assert any("One combined total row" in item for item in task.evidence_requirements)


def test_distinct_metric_totals_do_not_become_combined_category_scope():
    task = compile("Give total assets and total liabilities for 2024-25.")
    assert task.scope == "Separate category schedules"
    assert all("One combined total row" not in item for item in task.evidence_requirements)
