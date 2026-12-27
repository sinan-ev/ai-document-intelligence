"""Complete, source-backed audit passages for a narrowly scoped retrieval task."""
import re

from app.generation.request_checks import audit_locator

from app.calculations.decimal_ops import VerificationError
from app.retrieval.narrative_supplement import narrative_requirements, request_text


def deterministic_audit_narrative(task_id, task, allowed, sources, scopes, aliases,
                                  blocked, identities, documents, *, verification_scope,
                                  strict_quotes=False):
    """Use a complete validated audit passage receipt, not a generated opinion."""
    restatement, audit = narrative_requirements(task)
    request = request_text(task)
    if (task.get("kind") != "retrieve" or task.get("periods")
            or task.get("required_operations") or restatement or not audit
            or not re.search(r"\b(?:prior|previous)\s+(?:year|period)\b", request)
            or "risk" not in request or "misstatement" not in request):
        return None
    for requirement in task.get("evidence_requirements", []):
        text = requirement.casefold()
        if not (audit_locator(requirement) or "opinion" in text or "audit matter" in text
                or "risk" in text and "misstatement" in text):
            return None

    def unavailable(reason):
        print("DETERMINISTIC_AUDIT_UNAVAILABLE:", reason, flush=True)
        return None

    from app.generation.verdict import ProposedFinding, verify_finding
    index = int(task_id[1:]) - 1
    receipts = []
    for document in documents:
        if index >= len(document["results"]):
            return unavailable("task_population_mismatch")
        item = document["results"][index]
        ids = item.get("narrative_context_ids", [])
        if ids:
            if item.get("narrative_supplement_issues"):
                return unavailable("unresolved_passage")
            receipts.append([(document["revision_id"], identifier) for identifier in ids])
    if len(receipts) != 1:
        return unavailable("audit_passage_population_not_unique")
    keys = receipts[0]
    if not 3 <= len(keys) <= 24 or len(set(keys)) != len(keys):
        return unavailable("audit_passage_population_invalid")
    by_key = {key: alias for alias, key in aliases.items()}
    rows = []
    for key in keys:
        if (key not in allowed or key not in verification_scope
                or key not in sources or key not in by_key):
            return unavailable("audit_line_not_admitted")
        row = sources[key]
        payload = row["payload"]
        raw = payload.get("evidence", [])
        box = payload.get("bbox")
        if (row["kind"] != "unit" or payload.get("kind") not in {"text", "heading", "footnote", "footer"}
                or payload.get("attributes", {}).get("numeric_literal")
                or not isinstance(row.get("page"), int) or not row.get("raw_text")
                or not box or len(box) != 4 or not raw
                or key in blocked or (key[0], payload["id"]) in blocked
                or any((key[0], "raw:" + rid) not in sources
                       or (key[0], rid) in blocked or (key[0], "raw:" + rid) in blocked
                       for rid in raw)):
            return unavailable("audit_line_provenance_unverified")
        rows.append(row)

    # The admitted passage receipt already requires a unique financial-statement
    # opinion heading in the original catalog. Confirm the three complete
    # passages, their original within-page sequence and source geometry again.
    patterns = [
        r"^In (?:my|our) opinion[, ]+(?:the )?financial statements\s*:",
        r"^Key audit matters are (?:those )?matters\b",
        r"\b(?:additions|added|new)\b.*\b(?:risks?|key audit matters)\b"
        r"|\b(?:risks?|key audit matters)\b.*\b(?:additions|added|new)\b",
    ]
    scoped = any(row["payload"].get("attributes", {}).get("audit_passage") for row in rows)
    if scoped:
        passages, offset = [], 0
        for kind in ("opinion", "definition", "qualification", "additions"):
            passage = [row for row in rows if row["payload"].get("attributes", {}).get("audit_passage") == kind]
            attrs = [row["payload"]["attributes"] for row in passage]
            if (not passage or rows[offset:offset+len(passage)] != passage
                    or len({a.get("audit_anchor") for a in attrs}) != 1
                    or any(a.get("verification_state") != "independently_verified" or not a.get("scoped_ocr_line")
                           or a.get("audit_index") != index or a.get("audit_size") != len(passage)
                           for index, a in enumerate(attrs))):
                return unavailable("independent_audit_passage_incomplete")
            passages.append(passage)
            offset += len(passage)
        if offset != len(rows) or any(not re.search(pattern, p[0]["raw_text"].strip(), re.I)
                                      for pattern, p in zip(patterns, (passages[0], passages[1], passages[-1]))):
            return unavailable("audit_section_anchor_ambiguous")
        pages = [passage[0]["page"] for passage in passages]
        if pages != sorted(pages) or pages[-1] - pages[1] > 2:
            return unavailable("audit_section_order_invalid")
        if not re.search(r"\b(?:do|does) not provide a separate opinion on these matters\b",
                         " ".join(row["raw_text"] for row in passages[2]), re.I):
            return unavailable("audit_qualification_unverified")
    else:
        starts = []
        for pattern in patterns:
            matches = [i for i, row in enumerate(rows)
                       if re.search(pattern, row["raw_text"].strip(), re.I)]
            if len(matches) != 1:
                return unavailable("audit_section_anchor_ambiguous")
            starts.append(matches[0])
        if starts[0] != 0 or starts != sorted(set(starts)):
            return unavailable("audit_section_order_invalid")
        passages = [rows[start:end] for start, end in zip(starts, [*starts[1:], len(rows)])]
    for passage in passages:
        if (not passage or len(passage) > 10
                or len({row["page"] for row in passage}) != 1
                or not passage[-1]["raw_text"].strip().endswith(".")
                or any(row["raw_text"].strip().endswith(".") for row in passage[:-1])):
            return unavailable("audit_passage_incomplete")
        ys = [row["payload"]["bbox"][1] for row in passage]
        if any(not 0 <= b - a <= 32 for a, b in zip(ys, ys[1:])):
            return unavailable("audit_passage_geometry_unverified")
    definition = " ".join(row["raw_text"] for row in passages[1])
    additions = " ".join(row["raw_text"] for row in passages[-1])
    if (not re.search(r"\bassessed risks of material misstatement\b", definition, re.I)
            or not re.search(r"\b(?:prior|previous)\s+(?:year|period)\b", additions, re.I)):
        return unavailable("audit_definition_or_comparison_unverified")

    proposal = ProposedFinding(task=task_id, mode="quote", citations=[by_key[key] for key in keys])
    try:
        finding = verify_finding(
            proposal, task, allowed, sources, scopes, aliases, blocked, identities,
            verification_scope=verification_scope, strict_quotes=strict_quotes,
        )
    except VerificationError as error:
        return unavailable(str(error))
    citations = {(item["revision_id"], item["source_id"]) for item in finding.get("citations", [])}
    if finding.get("status") != "reported" or not set(keys) <= citations:
        return unavailable("ordinary_verifier_did_not_accept_complete_passage")
    # Preserve verbatim source text. The final distinction is limited to the
    # meaning of an assessed risk, not a claim about the audit's actual results.
    text = [" ".join(row["raw_text"] for row in passage) for passage in passages]
    # Use the explicit opinion clause when the paragraph also lists applicable
    # legislation or other statutory duties. All lines remain available as citations.
    if not scoped and (assurance := re.search(r"\bgive a true and fair view\b[^;]+(?=;)", text[0], re.I)):
        text[0] = text[0].split(":", 1)[0] + ": " + assurance[0].rstrip() + "."
    finding["answer"] = "\n\n".join(text) + (
        "\n\nThe quoted definition identifies assessed audit risks. Identifying a risk "
        "does not by itself establish that a misstatement occurred.")
    finding["reasoning_method"] = "deterministic_verified_audit_narrative"
    print("DETERMINISTIC_AUDIT_VERIFIED:", task_id, flush=True)
    return finding
