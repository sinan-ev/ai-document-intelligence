import json

from app.generation.verdict import ReasoningBatch
from scripts.offline_scale_benchmark import offline_proposals


def test_offline_proposals_use_supplied_ids_and_abstain_when_evidence_is_missing():
    tasks = {"T1": {"kind": "calculate"}, "T2": {"kind": "compare"}, "T3": {"kind": "verify_decision"}}
    evidence = [
        {"id": "E1", "page": 1, "allowed_tasks": ["T1", "T2"], "numeric": "120",
         "headers": ["Service visits", "FY 2024"], "text": "120", "attributes": {}},
        {"id": "E2", "page": 1, "allowed_tasks": ["T1", "T2"], "numeric": "147",
         "headers": ["Service visits", "FY 2025"], "text": "147", "attributes": {}},
    ]
    audits = []
    request = {"messages": [{"content": json.dumps({"tasks": tasks, "evidence": evidence})}]}
    result = offline_proposals(None, "r", None, request, lambda value, _: ReasoningBatch.model_validate_json(value),
                               attempts=audits)
    assert [x.mode for x in result.findings] == ["calculate", "abstain", "abstain"]
    assert {tuple(item.operands) for item in result.findings[0].calculations} == {("E1", "E2")}
    assert audits == [{"outcome": "complete", "provider": "offline_control"}]

def test_offline_retrieval_score_preserves_page_scope_and_rank():
    from scripts.performance_benchmark import benchmark_retrieval_quality

    chunks = {"chunks": [
        {"id": "wrong", "text": "48 visits", "fragments": [{"unit_id": "other"}]},
        {"id": "right", "text": "48 visits", "fragments": [{"unit_id": "summary"}]},
    ]}
    units = {"other": {"page": 2}, "summary": {"page": 1}}
    result = benchmark_retrieval_quality([{"rrf": ["right", "wrong"], "reranked": ["wrong", "right"]}],
                                         chunks, units, 1, [["48"]])
    assert result == [{"relevant_chunks": 1, "hits_at_16": 1, "first_rank": 2, "recall_at_16": 1}]

def test_summary_replay_requires_email_scope_and_keeps_full_retrieval(monkeypatch):
    import pytest
    from scripts.offline_scale_benchmark import verify_summary_control

    plan = {"requests": [{"request": "Use figures on the summary exhibit.", "status": "applicable"}],
            "tasks": [{"kind": "calculate"}, {"kind": "compare"}, {"kind": "verify_decision"}]}
    heading = {"page": 1, "kind": "unit", "raw_text": "Municipal water service | Exhibit 001"}
    different = {"page": 2, "kind": "reported_fact", "raw_text": "99"}
    found = {"results": [{"evidence": [heading, different]} for _ in range(3)]}

    def verify(_settings, restricted_plan, docs, identities):
        assert len(restricted_plan["tasks"]) == 2 and identities == {"doc": {"id": "doc"}}
        assert [part["evidence"] for part in docs[0]["results"]] == [[heading], [heading]]
        return [], []

    monkeypatch.setattr("app.generation.verdict.reason", verify)
    assert verify_summary_control(None, plan, found, {"id": "doc"}) == ([], [])
    assert found["results"][0]["evidence"] == [heading, different]
    plan["requests"][0]["request"] = "Use all exhibits."
    with pytest.raises(ValueError, match="does not authorize"):
        verify_summary_control(None, plan, found, {"id": "doc"})

def test_anchored_retrieval_control_cites_summary_locator_only_for_scoped_calculations(monkeypatch):
    from scripts.offline_scale_benchmark import control_plan

    monkeypatch.setattr("scripts.offline_scale_benchmark.committed_conversation", lambda *_: {"segments": [
        {"source_id": "unit:current", "text": "Use figures on the summary exhibit. Calculate change and "
                                             "determine whether an authorized decision approved weekend service expansion."},
        {"source_id": "unit:prior", "text": "Review only the north district."},
    ]})
    original = control_plan(None, "doc")
    replay = control_plan(None, "doc", anchored=True)
    assert "Exhibit 001" not in original.tasks[0].search_terms
    assert all("Exhibit 001" in task.search_terms for task in replay.tasks[:2])
    assert replay.tasks[2] == original.tasks[2]
    assert replay.requests == original.requests
