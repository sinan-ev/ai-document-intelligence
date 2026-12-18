"""Verify literal restatement explanations alongside verified periodic operands."""
from app.calculations.decimal_ops import VerificationError
from app.retrieval.narrative_supplement import (
    enrich_narrative_evidence, narrative_requirements,
)


def verify_restatement_notes(task, reported, anchored, sources, blocked, verification_scope):
    """Verify a complete note on the same page as a verified comparative fact.

    This does not accept arbitrary text as a period-bearing fact. The original
    numeric checks run first, and the full source-backed, unique passage is
    required as literal documentary evidence.
    """
    restatement, audit = narrative_requirements(task)
    if not restatement or audit:
        raise VerificationError("compound_reported_evidence_unverified")
    if not anchored or len({period for operand in anchored.values()
                            if operand is not None for period in operand.periods}) < 2:
        raise VerificationError("compound_restatement_comparative_context_missing")
    scope = verification_scope
    candidates = {}
    for key, operand in anchored.items():
        row = sources[key]
        attrs = row["payload"].get("attributes", {})
        if (operand is not None and row["kind"] == "reported_fact"
                and attrs.get("verification_state") == "independently_verified"
                and attrs.get("periods") and isinstance(row["page"], int)):
            candidates.setdefault(key[0], []).append(key)
    selected = []
    for revision, facts in candidates.items():
        pages = {sources[key]["page"] for key in facts}
        catalog = {}
        for key in scope:
            if key[0] != revision or key not in sources:
                continue
            row = sources[key]
            if (row["kind"] != "unit" or row["page"] not in pages
                    or row["payload"].get("kind") not in {"text", "footnote", "footer", "heading"}):
                continue
            if key in blocked or (revision, row["payload"]["id"]) in blocked:
                continue
            catalog[key[1]] = row
            for raw_id in row["payload"].get("evidence", []):
                raw = (revision, "raw:" + raw_id)
                if raw in sources and raw not in blocked and (revision, raw_id) not in blocked:
                    catalog[raw[1]] = sources[raw]
        for key in facts:
            catalog[key[1]] = sources[key]
        # Re-evaluate the original passage geometry and raw provenance using
        # task-scoped sources. No AI-provided or reconstructed prose is used.
        result = {"results": [{"evidence": [], "links": [],
                               "supplemental_record_ids": [key[1] for key in facts]}]}
        enrich_narrative_evidence(result, [task], catalog, [])
        ids = result["results"][0].get("narrative_context_ids", [])
        if ids:
            selected.append({(revision, identifier) for identifier in ids})
    narrative = reported - set(anchored)
    if len(selected) != 1 or not narrative or narrative != selected[0]:
        raise VerificationError("compound_restatement_passage_missing_or_unverified")
    return {key: None for key in narrative}
