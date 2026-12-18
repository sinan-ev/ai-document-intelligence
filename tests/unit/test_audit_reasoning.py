from unittest.mock import patch
from copy import deepcopy

from app.generation.audit_reasoning import deterministic_audit_narrative


def fixture():
    task = {
        "kind": "retrieve", "periods": [],
        "objective": "Give the financial statements opinion and new key audit matters compared with the prior year; distinguish an audit risk from a misstatement.",
        "scope": "Audit report",
        "evidence_requirements": ["Auditor's opinion", "Key audit matters", "Audit risk versus misstatement"],
    }
    sources = {}
    ids = []
    for i, (page, y, text) in enumerate([
        (2, 30, "In our opinion, the financial statements:"),
        (2, 45, "give a true and fair view."),
        (3, 30, "Key audit matters are those matters"),
        (3, 45, "including assessed risks of material misstatement."),
        (4, 30, "The following additions to the risks identified were made"),
        (4, 45, "compared to the prior year:"),
        (4, 60, "valuations; and"),
        (4, 75, "recoverability."),
    ]):
        uid = "unit:" + str(i)
        rid = "raw:" + str(i)
        ids.append(uid)
        sources["rev", uid] = {
            "id": uid, "page": page, "raw_text": text, "kind": "unit",
            "payload": {"id": str(i), "kind": "text", "bbox": [0, y, 200, y+10],
                        "evidence": [str(i)], "attributes": {}},
        }
        sources["rev", rid] = {"id": rid, "kind": "raw_reading", "page": page, "raw_text": text}
    aliases = {f"E{i}": ("rev", uid) for i, uid in enumerate(ids, 1)}
    docs = [{"revision_id": "rev", "results": [{"narrative_context_ids": ids}]}]
    allowed = set(aliases.values())
    answer = {"status": "reported", "answer": "literal passage",
              "citations": [{"revision_id": revision, "source_id": uid} for revision, uid in allowed]}
    return task, sources, aliases, docs, allowed, answer


def run(task, sources, aliases, docs, allowed, answer):
    with patch("app.generation.verdict.verify_finding", return_value=deepcopy(answer)) as verify:
        result = deterministic_audit_narrative("T1", task, allowed, sources, {}, aliases, set(), {}, docs,
                                               verification_scope=set(aliases.values()))
    return result, verify


def test_audit_reasoning_verifies_all_passages_and_distinguishes_risk():
    result, verify = run(*fixture())
    assert result["reasoning_method"] == "deterministic_verified_audit_narrative"
    assert "valuations; and recoverability." in result["answer"]
    assert "does not by itself establish" in result["answer"]
    assert len(verify.call_args.args[0].citations) == 8


def test_audit_reasoning_rejects_incomplete_or_unadmitted_passage():
    task, sources, aliases, docs, allowed, answer = fixture()
    allowed.remove(("rev", "unit:7"))
    result, verify = run(task, sources, aliases, docs, allowed, answer)
    assert result is None
    verify.assert_not_called()
    task, sources, aliases, docs, allowed, answer = fixture()
    docs[0]["results"][0]["narrative_context_ids"].pop()
    result, verify = run(task, sources, aliases, docs, allowed, answer)
    assert result is None
    verify.assert_not_called()


def test_audit_reasoning_rejects_missing_raw_provenance_or_partial_verifier_result():
    task, sources, aliases, docs, allowed, answer = fixture()
    del sources["rev", "raw:3"]
    result, verify = run(task, sources, aliases, docs, allowed, answer)
    assert result is None
    verify.assert_not_called()
    task, sources, aliases, docs, allowed, answer = fixture()
    answer["citations"].pop()
    result, verify = run(task, sources, aliases, docs, allowed, answer)
    assert result is None
    verify.assert_called_once()
