"""Execute uniquely identified, explicitly planned temporal compound operations."""
import re

from app.generation.request_checks import statement_locator

from app.calculations.decimal_ops import VerificationError, period_key, period_bounds
from app.retrieval.narrative_supplement import narrative_requirements


def normalize(value):
    return " ".join(re.findall(r"\w+", (value or "").casefold()))


def deterministic_temporal_change(task_id, task, allowed, sources, scopes, aliases,
                                  blocked, identities, documents, *, verification_scope,
                                  strict_quotes=False):
    """Propose only a unique exact-metric, two-period change and a complete note.

    The ordinary finding verifier is the final authority. Ambiguity, missing
    source context or additional operations leave the task to normal reasoning.
    No source ID, page, value, period, or assessment question is embedded here.
    """
    restatement, audit = narrative_requirements(task)
    periods = task.get("periods", [])
    required = task.get("required_operations", [])
    names = {"retrieve", "absolute_change", "percent_change"}
    if (task.get("kind") != "compound" or not restatement or audit
            or len(periods) != 2 or len(set(periods)) != 2
            or len(required) != 3 or {op["operation"] for op in required} != names
            or any(set(op["periods"] or periods) != set(periods) for op in required)):
        return None

    def unavailable(reason):
        print("DETERMINISTIC_TEMPORAL_UNAVAILABLE:", reason, flush=True)
        return None

    # Import lazily to avoid importing the verdict module before it is initialized.
    from app.generation.verdict import ProposedFinding, source_operand, verify_finding

    objective = normalize(task["objective"])
    request = normalize(task["objective"] + " " + task.get("scope", ""))
    asks_group = " group " in f" {request} "
    asks_core = " core " in f" {request} "
    if asks_group and asks_core:
        return unavailable("ambiguous_scope")
    if any(period_key(period) is None for period in periods):
        return unavailable("period_order_unverified")
    order = sorted(periods, key=period_key)
    if period_key(order[0]) >= period_key(order[1]):
        return unavailable("period_order_unverified")

    candidates = {period: [] for period in periods}
    for key in sorted(verification_scope):
        row = sources.get(key, {})
        if row.get("kind") != "reported_fact":
            continue
        payload = row.get("payload", {})
        attrs = payload.get("attributes", {})
        if attrs.get("verification_state") != "independently_verified":
            continue
        observed = attrs.get("periods", [])
        if len(observed) != 1:
            continue
        bound = period_bounds(observed[0])
        matching_periods = [period for period in periods if period == observed[0]
                            or (bound is not None and bound == period_bounds(period))]
        if len(matching_periods) != 1:
            continue
        headings = {
            normalize(sources.get((key[0], "unit:" + ref), {}).get("raw_text"))
            for ref in payload.get("links", {}).get("row_headers", [])
        }
        matched = {heading for heading in headings if heading and f" {heading} " in f" {objective} "}
        if not matched:
            continue
        # Explicit group/core scope is source-derived, never inferred from value.
        declared = normalize(attrs.get("scope"))
        if asks_group and declared and " group " not in f" {declared} ":
            continue
        if asks_core and declared and " core " not in f" {declared} ":
            continue
        try:
            operand, _ = source_operand(key, sources, scopes, blocked)
        except VerificationError:
            return unavailable("matching_fact_unverified")
        actual_scope = normalize(operand.scope.split(":", 1)[-1])
        if asks_group and " group " not in f" {actual_scope} ":
            continue
        if asks_core and " core " not in f" {actual_scope} ":
            continue
        if normalize(operand.metric) not in matched:
            continue
        if tuple(operand.periods) != tuple(observed):
            return unavailable("operand_period_conflict")
        candidates[matching_periods[0]].append((key, operand))

    if any(len(rows) != 1 for rows in candidates.values()):
        return unavailable("metric_period_population_not_unique")
    pairs = [candidates[period][0] for period in order]
    (prior, old), (current, new) = pairs
    if (prior[0] != current[0] or old.scope != new.scope
            or normalize(old.metric) != normalize(new.metric)
            or old.dimensions() != new.dimensions()):
        return unavailable("incompatible_operands")
    # Do not silently ignore a distinct non-numeric evidence requirement.
    metric = normalize(old.metric)
    for requirement in task.get("evidence_requirements", []):
        text = normalize(requirement)
        if not ("restat" in text or "footnote" in text or metric in text
                or statement_locator(requirement, task.get("scope"), metric)):
            return unavailable("additional_evidence_requirement")

    index = int(task_id[1:]) - 1
    notes = []
    for document in documents:
        if document["revision_id"] == prior[0]:
            if index >= len(document["results"]):
                return unavailable("task_population_mismatch")
            notes.extend((prior[0], identifier) for identifier in
                         document["results"][index].get("narrative_context_ids", []))
    note_keys = list(dict.fromkeys(notes))
    if not note_keys:
        return unavailable("restatement_note_missing")
    selected = [prior, current, *note_keys]
    by_key = {key: alias for alias, key in aliases.items()}
    if any(key not in allowed or key not in by_key for key in selected):
        return unavailable("required_bundle_not_admitted")
    before, after = by_key[prior], by_key[current]
    proposal = ProposedFinding(
        task=task_id, mode="compound",
        citations=[by_key[key] for key in selected],
        calculations=[
            {"key": "R1", "operation": "absolute_change", "operands": [before, after]},
            {"key": "R2", "operation": "percent_change", "operands": [before, after]},
        ],
    )
    try:
        finding = verify_finding(
            proposal, task, allowed, sources, scopes, aliases, blocked, identities,
            verification_scope=verification_scope, strict_quotes=strict_quotes,
        )
    except VerificationError as error:
        return unavailable(str(error))
    if finding.get("status") != "calculated":
        return unavailable("finding_not_calculated")
    finding["reasoning_method"] = "deterministic_verified_temporal_change"
    print("DETERMINISTIC_TEMPORAL_VERIFIED:", task_id, flush=True)
    return finding
