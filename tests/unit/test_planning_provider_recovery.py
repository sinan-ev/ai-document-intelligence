import json
from types import SimpleNamespace

import httpx
import pytest

from app.planning import service


REQUEST = ("Report enrollment in 2022 and 2023. Calculate the absolute and percentage change "
           "using the earlier year as denominator.")
PERIODS = ["2022", "2023"]


def draft(*names, request=REQUEST):
    return {
        "objective": "Review enrollment.",
        "requests": [{"source_id": "M1", "request": request, "status": "applicable"}],
        "tasks": [{
            "objective": "Report enrollment and calculate the changes.",
            "source_ids": ["M1"], "source_requests": [request], "scope": "Enrollment",
            "deadline": None, "evidence_requirements": ["Both verified annual counts"],
            "search_terms": ["enrollment"], "periods": PERIODS,
            "calculation_intent": "Verify the baseline and the later value.",
            "formal_decision": False,
            "operations": [{"operation": name, "periods": PERIODS} for name in names],
        }],
        "unresolved": [],
    }


@pytest.mark.parametrize("names", [
    ("retrieve", "difference", "percent_change"),
    ("retrieve", "percent_change"),
])
def test_source_bound_absolute_change_survives_paraphrased_objective(names):
    audit = {}
    task, = service.compile_business_plan(json.dumps(draft(*names)), audit, {"M1": REQUEST}).tasks
    assert task.source_requests == [REQUEST]
    assert {item.operation for item in task.required_operations} == {"retrieve", "absolute_change", "percent_change"}
    assert all(item.periods == PERIODS for item in task.required_operations)
    assert audit["operation_normalizations"][0]["action"] == "compiled_grounded_absolute_change"


@pytest.mark.parametrize("source_request,names", [
    (REQUEST + " Compare the later count against the target.", ("retrieve", "difference", "percent_change")),
    ("Calculate absolute change in enrollment and percentage change in fees from 2022 to 2023.",
     ("retrieve", "percent_change")),
])
def test_absolute_change_repair_does_not_reassign_ambiguous_operations(source_request, names):
    with pytest.raises(service.PlanningError, match="required_absolute_change_not_planned"):
        service.compile_business_plan(json.dumps(draft(*names, request=source_request)), {}, {"M1": source_request})


def test_bound_absolute_change_cannot_be_reduced_to_retrieval():
    data = draft("retrieve")
    data["tasks"][0].update(objective="Report enrollment.", calculation_intent=None)
    with pytest.raises(service.PlanningError, match="required_absolute_change_not_planned"):
        service.compile_business_plan(json.dumps(data), {}, {"M1": REQUEST})


@pytest.fixture
def provider(monkeypatch):
    replies, calls, waits = [], [], []
    for key, value in (("_groq_next_request_at", 0.0), ("_groq_remaining_tokens", None),
                       ("_groq_token_limit", None), ("_groq_retry_at", 0.0)):
        monkeypatch.setattr(service, key, value)
    monkeypatch.setattr(service, "dotenv_values", lambda *a, **k: {"GROQ_API_KEY": "mock"})
    monkeypatch.setattr("app.planning.budget.request_tokens", lambda request: 2600)
    monkeypatch.setattr(service, "monotonic", lambda: sum(waits))
    monkeypatch.setattr(service, "sleep", waits.append)

    def post(url, **kwargs):
        calls.append(kwargs["json"]["messages"][0]["content"])
        status, headers, payload = replies.pop(0)
        return httpx.Response(status, headers=headers, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setattr(service.httpx, "post", post)
    return SimpleNamespace(replies=replies, calls=calls, waits=waits, groq_timeout_seconds=1)


def response(data):
    return {"model": service.MODEL, "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}],
            "usage": {"prompt_tokens": 3000, "completion_tokens": 3001, "total_tokens": 6001}}


def test_correction_waits_for_budget_and_retries_provider_429(provider, monkeypatch):
    headers = {"x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "5860"}
    provider.replies.extend([
        (200, {**headers, "x-ratelimit-reset-tokens": "23s980ms"},
         response(draft("retrieve", "sum", "percent_change"))),
        (429, {**headers, "Retry-After": "2"}, {"error": {"code": "rate_limit_exceeded"}}),
        (200, {}, response(draft("retrieve", "percent_change"))),
    ])
    monkeypatch.setattr(service, "committed_conversation",
                        lambda *_: {"segments": [{"source_id": "committed-email", "text": REQUEST}]})
    monkeypatch.setattr(service, "commit_plan", lambda _, plan: plan)
    result = service.plan_revision(None, provider, "revision", cloud_authorized=True)
    task, = result["plan"]["tasks"]
    assert task["source_ids"] == ["committed-email"] and task["source_requests"] == [REQUEST]
    assert {item["operation"] for item in task["required_operations"]} == {
        "retrieve", "absolute_change", "percent_change",
    }
    assert provider.waits == pytest.approx([23.98, 2])
    assert "required_absolute_change_not_planned" in provider.calls[1]
    assert provider.calls[1] == provider.calls[2]
    assert result["audit"]["reserved_tokens"] == 6696
    assert result["audit"]["rate_limit_retries"] == [{"http_status": 429, "wait_seconds": 2}]


def test_retry_cap_and_provider_quota_are_enforced(provider):
    headers = {"x-ratelimit-remaining-tokens": "0", "x-ratelimit-reset-tokens": "2s"}
    provider.replies.extend([(429, headers, {})] * 3)
    request = {"messages": [{"content": "example"}], "max_completion_tokens": 4096}
    audit = {}
    assert service.scheduled_groq_request(provider, "mock", request, audit).status_code == 429
    assert len(provider.calls) == 3
    assert provider.waits == [2, 2]
    assert len(audit["rate_limit_retries"]) == 2
    provider.replies.append((429, {"x-ratelimit-limit-tokens": "6000", "Retry-After": "2"}, {}))
    assert service.scheduled_groq_request(provider, "mock", request, {}).status_code == 429
    with pytest.raises(service.PlanningError, match="groq_request_exceeds_provider_token_budget"):
        service.scheduled_groq_request(provider, "mock", request, {})
    assert len(provider.calls) == 4


BALANCE = "From the register, report the assets, debt and net balance for 2023. Reconcile the net figure arithmetically."
CONTACT = "Who maintains the register?"
EARLIER = "Use the preliminary register."


def mixed_draft(*operations):
    data = draft(*operations, request=BALANCE)
    balance, = data["tasks"]
    balance.update(objective="Report the balance and reconcile it arithmetically.", source_ids=["M3"],
                   periods=["2023"])
    balance["operations"] = [{"operation": name, "periods": ["2023"]} for name in operations]
    contact = {**balance, "objective": CONTACT, "source_requests": [CONTACT], "periods": [],
               "calculation_intent": None, "operations": [{"operation": "retrieve", "periods": []}]}
    data["tasks"].append(contact)
    data["requests"] = [
        {"source_id": "M3", "request": CONTACT, "status": "applicable"},
        {"source_id": "M3", "request": BALANCE, "status": "applicable"},
    ]
    return data


@pytest.fixture
def mixed_provider(provider, monkeypatch):
    def conversation(*_):
        return {"segments": [
            {"source_id": "earliest", "text": EARLIER, "metadata": {"kind": "quoted_history"}},
            {"source_id": "earlier", "text": "The attachment is incomplete.", "metadata": {"kind": "forwarded_history"}},
            {"source_id": "current", "text": f"Q1. {BALANCE}\nQ2. {CONTACT}", "metadata": {"kind": "current"}},
        ]}
    monkeypatch.setattr(service, "committed_conversation", conversation)
    monkeypatch.setattr(service, "commit_plan", lambda _, plan: plan)
    return provider


@pytest.mark.parametrize("surrogate", ["difference", "sum", "compare", "retrieve"])
def test_combined_coverage_binding_and_reconciliation_are_normalized(mixed_provider, surrogate):
    data = mixed_draft(surrogate)
    data["requests"] = []
    data["tasks"][0].update(source_ids=["M2"], source_requests=["Q1. " + BALANCE.split(". ", 1)[0] + "."])
    data["tasks"][1]["source_requests"] = []
    mixed_provider.replies.append((200, {}, response(data)))
    saved = service.plan_revision(None, mixed_provider, "revision", cloud_authorized=True)
    tasks = saved["plan"]["tasks"]
    assert {item["operation"] for item in tasks[0]["required_operations"]} == {"retrieve", "reconcile"}
    assert [task["source_requests"] for task in tasks] == [[BALANCE], [CONTACT]]
    assert all(task["source_ids"] == ["current"] for task in tasks)
    assert {(item["source_id"], item["status"]) for item in saved["plan"]["requests"]} == {
        ("earliest", "uncertain"), ("earlier", "uncertain"), ("current", "applicable"),
    }
    assert len(mixed_provider.calls) == 1


def test_correction_retains_valid_task_and_grounded_quote_disposition(mixed_provider):
    rejected = mixed_draft("retrieve", "sum", "difference")
    rejected["requests"].append({"source_id": "M1", "request": EARLIER, "status": "superseded"})
    corrected = mixed_draft("retrieve", "reconcile")
    corrected["tasks"].pop()
    corrected["requests"].pop(0)
    mixed_provider.replies.extend([(200, {}, response(rejected)), (200, {}, response(corrected))])
    saved = service.plan_revision(None, mixed_provider, "revision", cloud_authorized=True)
    assert "required_reconciliation_not_planned" in mixed_provider.calls[1]
    assert [item["source_requests"] for item in saved["plan"]["tasks"]] == [[BALANCE], [CONTACT]]
    assert saved["audit"]["retained_correction_tasks"] == 1
    assert any(item["source_id"] == "earliest" and item["status"] == "superseded"
               for item in saved["plan"]["requests"])


def test_unrelated_paraphrase_stays_invalid(mixed_provider):
    data = mixed_draft("reconcile")
    data["tasks"][0]["source_requests"] = ["Determine the latest sales forecast."]
    mixed_provider.replies.extend([(200, {}, response(data))] * 3)
    with pytest.raises(service.PlanningError, match="compiler_invalid_request_binding"):
        service.plan_revision(None, mixed_provider, "revision", cloud_authorized=True)
    assert len(mixed_provider.calls) == 3


def test_missing_current_question_is_not_silently_dropped(mixed_provider):
    data = mixed_draft("reconcile")
    data["tasks"].pop()
    data["requests"].pop(0)
    mixed_provider.replies.extend([(200, {}, response(data))] * 3)
    with pytest.raises(service.PlanningError, match="applicable_request_coverage_incomplete"):
        service.plan_revision(None, mixed_provider, "revision", cloud_authorized=True)


def test_reconciliation_prohibition_does_not_generate_an_operation():
    quote = "Report the net balance for 2023. Do not reconcile the total arithmetically."
    data = draft("retrieve", request=quote)
    data["tasks"][0].update(objective="Report the net balance.", calculation_intent=None,
                           periods=["2023"], operations=[{"operation": "retrieve", "periods": ["2023"]}])
    plan = service.compile_business_plan(json.dumps(data), {}, {"M1": quote})
    assert plan.tasks[0].kind == "retrieve"
    assert plan.tasks[0].required_operations == []


def test_identical_request_in_two_sources_requires_a_source_identity(provider, monkeypatch):
    data = draft("retrieve", request=CONTACT)
    data["tasks"][0].update(source_ids=[], objective=CONTACT, calculation_intent=None, periods=[],
                           operations=[{"operation": "retrieve", "periods": []}])
    data["requests"].append({"source_id": "M2", "request": CONTACT, "status": "applicable"})
    monkeypatch.setattr(service, "committed_conversation", lambda *_: {
        "segments": [{"source_id": label, "text": CONTACT} for label in ("first", "second")],
    })
    provider.replies.extend([(200, {}, response(data))] * 3)
    with pytest.raises(service.PlanningError, match="compiler_invalid_source"):
        service.plan_revision(None, provider, "revision", cloud_authorized=True)


def test_extra_ungrounded_disposition_retries_with_private_location_and_keeps_valid_tasks(mixed_provider, caplog):
    rejected = mixed_draft("difference")
    unsupported = "Private synthetic paraphrase absent from the original."
    rejected["requests"].insert(0, {"source_id": "M3", "request": unsupported, "status": "applicable"})
    corrected = mixed_draft("reconcile")
    corrected["tasks"].clear()
    corrected["requests"].clear()
    mixed_provider.replies.extend([(200, {}, response(rejected)), (200, {}, response(corrected))])
    saved = service.plan_revision(None, mixed_provider, "revision", cloud_authorized=True)
    assert len(mixed_provider.calls) == 2
    assert saved["audit"]["retained_correction_tasks"] == 2
    assert unsupported not in caplog.text
    assert "applicable_request_not_grounded" in mixed_provider.calls[1]
    assert unsupported not in mixed_provider.calls[1]
    first = next(record.ai_call for record in caplog.records if hasattr(record, "ai_call"))
    assert first["request_grounding_failure"] == {
        "disposition_index": 1, "source_alias": "M3", "verbatim_match_count": 0,
    }


def test_request_references_are_resolved_before_operations_and_persistence(mixed_provider):
    data = mixed_draft("difference")
    for index, task in enumerate(data["tasks"], 1):
        task["source_requests"] = [f"m3:q{index}"]
    data["tasks"][0]["source_ids"] = []
    data["requests"] = [{"source_id": "M3", "request": f"M3:Q{index}", "status": "applicable"}
                        for index in (1, 2)]
    mixed_provider.replies.append((200, {}, response(data)))
    saved = service.plan_revision(None, mixed_provider, "revision", cloud_authorized=True)
    assert [task["source_requests"] for task in saved["plan"]["tasks"]] == [[BALANCE], [CONTACT]]
    assert {op["operation"] for op in saved["plan"]["tasks"][0]["required_operations"]} == {"retrieve", "reconcile"}


@pytest.mark.parametrize("reference", ["M1:Q1", "M3:Q1 Invent a new task.", "M3:Q77"])
def test_unsupported_or_augmented_request_reference_is_rejected(mixed_provider, reference):
    data = mixed_draft("reconcile")
    data["requests"][0]["request"] = reference
    mixed_provider.replies.extend([(200, {}, response(data))] * 3)
    with pytest.raises(service.PlanningError, match="applicable_request_not_grounded"):
        service.plan_revision(None, mixed_provider, "revision", cloud_authorized=True)


def test_persistence_failure_does_not_trigger_draft_correction(mixed_provider, monkeypatch):
    mixed_provider.replies.append((200, {}, response(mixed_draft("reconcile"))))

    def fail(*args):
        raise service.PlanningError("compiler_plan_persistence_failed")

    monkeypatch.setattr(service, "commit_plan", fail)
    with pytest.raises(service.PlanningError, match="compiler_plan_persistence_failed"):
        service.plan_revision(None, mixed_provider, "revision", cloud_authorized=True)
    assert len(mixed_provider.calls) == 1
