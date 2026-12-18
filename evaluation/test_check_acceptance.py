from copy import deepcopy
from hashlib import sha256

import pytest

from evaluation.check_acceptance import BROWSER_STEPS, EXPORTS, READBACK_POPULATIONS, check_acceptance, verify_export_files


def synthetic_ledgers():
    value = {"currency": "GBP", "unit": "currency", "scale": "million", "period": "FY 2025",
             "scope": "synthetic group"}
    asset = {**value, "field_id": "asset", "literal": "120", "value": "120", "sign": "unsigned",
             "direction": "add"}
    liability = {**value, "field_id": "liability", "literal": "(30)", "value": "-30", "sign": "negative",
                 "direction": "add"}
    control = {**value, "field_id": "reported", "literal": "88", "value": "88", "sign": "unsigned"}
    frozen = {
        "requests": [{"id": f"r{i}", "source_field_id": f"email-{i}", "classification": status}
                     for i, status in enumerate(("applicable", "superseded", "uncertain"))],
        "questions": [{"id": "q0", "request_id": "r0", "disposition": "answer",
                       "claims": [{"id": "residual", "correct": True}]}],
        "reconciliations": [{"id": "reconcile", "components": [asset, liability], "control": control,
                             "tolerance": "0.01", "reported_total": "88", "calculated_total": "90",
                             "residual": "2", "conclusion": "discrepancy"}],
        "verdict": {"outcome": "unreconciled", "claims": [{"id": "net-assets", "correct": True}]},
        "browser_citations": [
            {"id": "citation", "question_id": "q0", "attachment_sha256": "a" * 64, "page": 2,
             "highlight": "exact", "bbox": ["1", "2", "3", "4"]},
            {"id": "unavailable", "question_id": "q0", "attachment_sha256": "a" * 64, "page": 3,
             "highlight": "unavailable", "bbox": None},
        ],
        "coordinate_tolerance": "0.05",
    }
    observed = deepcopy({key: frozen[key] for key in ("requests", "questions", "reconciliations", "verdict")})
    observed["questions"][0].update(finding_id="finding-7", shown=True)
    observed["unsupported_claims"] = []
    observed["browser"] = {
        "checks": dict.fromkeys(BROWSER_STEPS, True),
        "artifacts": dict.fromkeys(BROWSER_STEPS, "synthetic-session"),
        "citations": [{**item, "artifact": "synthetic-capture"} for item in frozen["browser_citations"]],
    }
    observed["exports"] = dict.fromkeys(EXPORTS, {"path": "synthetic.json", "sha256": "d" * 64})
    ids = {field: [f"{field}-1"] for field in READBACK_POPULATIONS}
    observed["readback"] = {
        "revision_id": "synthetic-revision", "persisted_revision_id": "synthetic-revision",
        "initial_verdict_sha256": "b" * 64, "persisted_verdict_sha256": "b" * 64,
        "retrieval_after_restart": True, "expected_ids": ids, "persisted_ids": deepcopy(ids),
        "chunk_body_sha256": {"chunks-1": "c" * 64}, "persisted_chunk_body_sha256": {"chunks-1": "c" * 64},
    }
    return frozen, observed


def test_generic_acceptance_with_one_question_and_decimal_tolerance():
    frozen, observed = synthetic_ledgers()
    observed["browser"]["citations"][0]["bbox"] = ["1.02", "2", "3", "4"]
    assert check_acceptance(frozen, observed) == {"passed": True, "failure_count": 0, "failures": []}


def test_export_hashes_are_verified_within_the_artifact_root(tmp_path):
    artifact = tmp_path / "synthetic.json"
    payload = b'{"synthetic":true}'
    artifact.write_bytes(payload)
    entry = {"path": artifact.name, "sha256": sha256(payload).hexdigest()}
    assert verify_export_files(tmp_path.resolve(), {"plan": entry, "retrieval": dict(entry)}) == []
    artifact.write_bytes(b"changed")
    assert verify_export_files(tmp_path.resolve(), {"plan": entry}) == ["exports:plan:unverified_file"]
    assert verify_export_files(tmp_path.resolve(), {"plan": {**entry, "path": "../outside.json"}}) == [
        "exports:plan:unverified_file",
    ]


@pytest.mark.parametrize(("path", "replacement", "failure"), [
    (("requests", 1, "classification"), "applicable", "request:r1:classification_mismatch"),
    (("requests", 2, "classification"), "superseded", "request:r2:classification_mismatch"),
    (("questions",), [], "question:q0:population_mismatch"),
    (("questions", 0, "request_id"), "r1", "question:q0:request_id_mismatch"),
    (("questions", 0, "shown"), False, "question:q0:not_shown_in_browser"),
    (("questions", 0, "claims"), [], "claim:q0:residual:population_mismatch"),
    (("reconciliations", 0, "components", 1, "sign"), "unsigned", "reconciliation:reconcile:mismatch"),
    (("reconciliations", 0, "components", 1, "direction"), "subtract", "reconciliation:reconcile:mismatch"),
    (("reconciliations", 0, "control", "field_id"), "wrong-control", "reconciliation:reconcile:mismatch"),
    (("reconciliations", 0, "residual"), "0", "reconciliation:reconcile:mismatch"),
    (("reconciliations", 0, "conclusion"), "balanced", "reconciliation:reconcile:mismatch"),
    (("verdict", "outcome"), "reconciled", "verdict:outcome_mismatch"),
    (("verdict", "claims"), [{"id": "extra", "correct": True}], "verdict_claim:extra:population_mismatch"),
    (("unsupported_claims",), ["extra"], "unsupported_claims_present"),
    (("browser", "checks", "manual_eml_upload"), False, "browser:manual_eml_upload:missing_or_failed"),
    (("browser", "checks", "answer_highlighting"), False, "browser:answer_highlighting:missing_or_failed"),
    (("browser", "citations", 0, "page"), 4, "browser_citation:citation:page_mismatch"),
    (("browser", "citations", 0, "bbox"), ["1.1", "2", "3", "4"], "browser_citation:citation:coordinate_mismatch"),
    (("browser", "citations", 1, "bbox"), ["1", "2", "3", "4"], "browser_citation:unavailable:coordinate_mismatch"),
    (("exports", "retrieval"), None, "exports:retrieval:missing"),
    (("readback", "persisted_ids", "vectors"), ["other-id"], "readback:vectors:population_mismatch"),
    (("readback", "persisted_chunk_body_sha256"), {}, "readback:chunk_body_mismatch"),
    (("readback", "retrieval_after_restart"), False, "readback:restart_retrieval_missing_or_failed"),
])
def test_acceptance_detects_individual_gaps(path, replacement, failure):
    frozen, observed = synthetic_ledgers()
    target = observed
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = replacement
    result = check_acceptance(frozen, observed)
    assert not result["passed"]
    assert failure in result["failures"]
