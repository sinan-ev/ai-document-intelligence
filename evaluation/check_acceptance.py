"""Evaluator-only acceptance checks for independently matched observation ledgers."""

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation, localcontext
from hashlib import file_digest
import json
from pathlib import Path


BROWSER_STEPS = frozenset({
    "manual_eml_upload", "automatic_processing", "automatic_verdict", "numbered_question_answer_cards",
    "question_highlighting", "answer_highlighting", "verification_statuses", "clickable_citations",
})
EXPORTS = frozenset({
    "intake", "original_hashes", "scan", "analysis", "extraction", "reconstruction", "chunking",
    "storage_census", "vector_lexical_census", "graph_census", "plan", "retrieval", "initial_verdict",
    "persisted_verdict", "restart_retrieval",
})
READBACK_POPULATIONS = frozenset({"records", "links", "chunks", "vectors", "lexical", "graph_nodes", "graph_edges"})


def population(expected, observed, key, label, errors):
    required = Counter(row[key] for row in expected)
    actual = Counter(row[key] for row in observed)
    for identifier in sorted(required.keys() | actual.keys()):
        if required[identifier] != 1 or actual[identifier] != 1:
            errors.append(f"{label}:{identifier}:population_mismatch")
    return {row[key]: row for row in expected}, {row[key]: row for row in observed}


def verify_matches(expected, observed, key, fields, label, errors):
    required, actual = population(expected, observed, key, label, errors)
    for identifier in required.keys() & actual.keys():
        for field in fields:
            if field not in actual[identifier] or required[identifier][field] != actual[identifier][field]:
                errors.append(f"{label}:{identifier}:{field}_mismatch")
    return required, actual


def decimal(value):
    if not isinstance(value, str):
        raise ValueError("Use Decimal strings in evaluation ledgers")
    parsed = Decimal(value)
    if not parsed.is_finite():
        raise ValueError("Non-finite evaluation number")
    return parsed


def check_reconciliation(expected, observed):
    """Check source identities, signs, dimensions, and independently frozen results."""
    fields = ("field_id", "literal", "sign", "currency", "unit", "scale", "period", "scope")
    components = observed["components"]
    reference_components = expected["components"]
    if not components or len(components) != len(reference_components):
        return False
    for target, component in zip(reference_components, components, strict=True):
        if (any(target[field] != component[field] for field in (*fields, "direction"))
                or decimal(target["value"]).as_tuple() != decimal(component["value"]).as_tuple()
                or component["direction"] not in {"add", "subtract"}):
            return False
    target, control = expected["control"], observed["control"]
    if (any(target[field] != control[field] for field in fields)
            or decimal(target["value"]).as_tuple() != decimal(control["value"]).as_tuple()):
        return False
    with localcontext() as context:
        context.prec = 96
        total = sum((decimal(item["value"]) * (1 if item["direction"] == "add" else -1)
                     for item in components), Decimal("0"))
        reported = decimal(control["value"])
        tolerance = decimal(expected["tolerance"])
        results = {"calculated_total": total, "reported_total": reported, "residual": total - reported}
        return (tolerance >= 0 and observed["conclusion"] == expected["conclusion"]
                and all(abs(decimal(expected[name]) - value) <= tolerance
                        and abs(decimal(observed[name]) - value) <= tolerance for name, value in results.items()))


def check_acceptance(frozen, observed):
    """Compare a frozen protocol with private reviewer observations, never app data as truth."""
    errors = []
    requests, _ = verify_matches(frozen["requests"], observed["requests"], "id",
                                 ("classification", "source_field_id"), "request", errors)
    questions, answers = verify_matches(frozen["questions"], observed["questions"], "id",
                                        ("request_id", "disposition"), "question", errors)
    finding_ids = [answer.get("finding_id") for answer in observed["questions"]]
    if None in finding_ids or "" in finding_ids or len(set(finding_ids)) != len(finding_ids):
        errors.append("question:missing_or_reused_finding_id")
    for identifier, question in questions.items():
        if requests.get(question["request_id"], {}).get("classification") != "applicable":
            errors.append(f"question:{identifier}:reference_request_not_applicable")
        if identifier in answers:
            if answers[identifier].get("shown") is not True:
                errors.append(f"question:{identifier}:not_shown_in_browser")
            verify_matches(question["claims"], answers[identifier]["claims"], "id",
                           ("correct",), f"claim:{identifier}", errors)
    referenced = {question["request_id"] for question in questions.values()}
    if referenced != {key for key, row in requests.items() if row["classification"] == "applicable"}:
        errors.append("reference:applicable_request_coverage_mismatch")
    if any(row["classification"] not in {"applicable", "superseded", "uncertain"} for row in requests.values()):
        errors.append("reference:unknown_request_classification")

    expected, actual = population(frozen["reconciliations"], observed["reconciliations"], "id",
                                  "reconciliation", errors)
    for identifier in expected.keys() & actual.keys():
        try:
            matched = check_reconciliation(expected[identifier], actual[identifier])
        except (KeyError, TypeError, ValueError, InvalidOperation):
            matched = False
        if not matched:
            errors.append(f"reconciliation:{identifier}:mismatch")
    if frozen["verdict"]["outcome"] != observed["verdict"]["outcome"]:
        errors.append("verdict:outcome_mismatch")
    verify_matches(frozen["verdict"]["claims"], observed["verdict"]["claims"], "id",
                   ("correct",), "verdict_claim", errors)
    if observed["unsupported_claims"] != []:
        errors.append("unsupported_claims_present")

    browser = observed["browser"]
    for check in sorted(BROWSER_STEPS):
        if browser["checks"].get(check) is not True or not browser["artifacts"].get(check):
            errors.append(f"browser:{check}:missing_or_failed")
    expected, actual = verify_matches(frozen["browser_citations"], browser["citations"], "id",
                                      ("question_id", "attachment_sha256", "page", "highlight"),
                                      "browser_citation", errors)
    tolerance = decimal(frozen["coordinate_tolerance"])
    for identifier in expected.keys() & actual.keys():
        target, preview = expected[identifier], actual[identifier]
        if not preview.get("artifact"):
            errors.append(f"browser_citation:{identifier}:missing_artifact")
        expected_box, actual_box = target["bbox"], preview.get("bbox")
        if target["highlight"] == "exact":
            valid = (tolerance >= 0 and expected_box and actual_box and len(expected_box) == len(actual_box) == 4
                     and all(abs(decimal(left) - decimal(right)) <= tolerance
                             for left, right in zip(expected_box, actual_box, strict=True)))
        else:
            valid = target["highlight"] == "unavailable" and expected_box is None and actual_box is None
        if not valid:
            errors.append(f"browser_citation:{identifier}:coordinate_mismatch")

    exports = observed["exports"]
    for item in sorted(EXPORTS):
        if not exports.get(item):
            errors.append(f"exports:{item}:missing")
    readback = observed["readback"]
    if not readback.get("revision_id") or readback["revision_id"] != readback.get("persisted_revision_id"):
        errors.append("readback:revision_mismatch")
    if not readback.get("initial_verdict_sha256") or (
            readback["initial_verdict_sha256"] != readback.get("persisted_verdict_sha256")):
        errors.append("readback:verdict_mismatch")
    if readback.get("retrieval_after_restart") is not True:
        errors.append("readback:restart_retrieval_missing_or_failed")
    for item in sorted(READBACK_POPULATIONS):
        before = readback["expected_ids"].get(item)
        after = readback["persisted_ids"].get(item)
        if before is None or after is None or Counter(before) != Counter(after) or len(set(after)) != len(after):
            errors.append(f"readback:{item}:population_mismatch")
    chunks = readback["expected_ids"].get("chunks", [])
    body_hashes = readback.get("chunk_body_sha256", {})
    if set(body_hashes) != set(chunks) or body_hashes != readback.get("persisted_chunk_body_sha256"):
        errors.append("readback:chunk_body_mismatch")
    return {"passed": not errors, "failure_count": len(errors), "failures": sorted(errors)}


def verify_export_files(root, exports):
    errors = []
    checked = {}
    for name in sorted(EXPORTS):
        entry = exports.get(name)
        if not entry:
            continue  # The acceptance check already reports missing entries.
        try:
            relative = Path(entry["path"])
            path = (root / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(root):
                raise ValueError("Export outside evaluator artifact root")
            if path not in checked:
                with path.open("rb") as handle:
                    checked[path] = file_digest(handle, "sha256").hexdigest()
            if checked[path] != entry["sha256"]:
                raise ValueError("Export digest differs")
        except (KeyError, OSError, TypeError, ValueError):
            errors.append(f"exports:{name}:unverified_file")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_protocol", type=Path)
    parser.add_argument("reviewer_observations", type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    args = parser.parse_args()
    try:
        observed = json.loads(args.reviewer_observations.read_bytes())
        result = check_acceptance(json.loads(args.frozen_protocol.read_bytes()), observed)
        result["failures"].extend(verify_export_files(args.artifact_root.resolve(), observed["exports"]))
        result["failures"].sort()
        result.update(passed=not result["failures"], failure_count=len(result["failures"]))
    except (OSError, KeyError, TypeError, ValueError, InvalidOperation):
        parser.error("Invalid or incomplete private evaluation ledger")
    # Keep the result private. Only the numeric counts and release decision may leave evaluator custody.
    print(json.dumps(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
