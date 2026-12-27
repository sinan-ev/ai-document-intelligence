"""Attach bounded visual source context from the same immutable revision."""
import re
from collections import defaultdict


def normalize(value):
    return " ".join(re.findall(r"\w+", (value or "").casefold()))


VISUAL_TITLE = r"(?:the )?at[ -]a[ -]glance(?: visual| chart| figure)?"
VISUAL_COMMAND = r"(?:identify|extract|report|list|provide|give|state)"
METRIC_LABEL = re.compile(r"[\w]+(?:[ -][\w]+)*", re.UNICODE)


def requested_visual_metrics(request, period):
    """Accept a complete explicit metric list, with a single common period."""
    from app.calculations.decimal_ops import period_bounds
    from app.planning.source_bindings import normalize_source_text

    text = normalize_source_text(request)
    lead, _, qualifiers = text.partition(".")
    match = re.fullmatch(rf"from {VISUAL_TITLE},\s*{VISUAL_COMMAND}\s+(.+?)\s*\??", lead)
    if not match:
        match = re.fullmatch(rf"{VISUAL_COMMAND}\s+(.+?)\s+from {VISUAL_TITLE}\s*\??", lead)
    if not match:
        return []
    # Recognize follow-up instructions about units and a separate comparison
    # label. Other scope modifiers require the ordinary verification path.
    if qualifiers.strip() and not re.fullmatch(
        r"\s*(?:(?:preserve|include|retain|show) (?:the )?units(?:[.,]?\s+and\s+|\.\s*|$))?"
        r"(?:(?:distinguish (?:them|these metrics) from|exclude|do not include) [\w -]+[.?!]?)?\s*",
        qualifiers,
    ):
        return []
    population = re.fullmatch(r"(.+?)\s+(?:for|in)\s+((?:fy\s*)?\d{4}(?:\s*[-/]\s*(?:\d{4}|\d{2}))?)", match[1])
    if not population:
        return []
    try:
        bounds = period_bounds(re.sub(r"^fy\s*", "", population[2], flags=re.I))
        planned = period_bounds(re.sub(r"^fy\s*", "", period.strip(), flags=re.I))
    except ValueError:
        return []
    if not bounds or bounds[0] > bounds[1] or bounds != planned:
        return []
    labels = re.split(r",\s*(?:and\s+)?|\s+and\s+", population[1])
    terms = [normalize(label.strip(" \"“”")) for label in labels]
    if (not 0 < len(terms) <= 12 or len(set(terms)) != len(terms)
            or any(not METRIC_LABEL.fullmatch(label.strip(" \"“”")) for label in labels)
            or any(not any(char.isalpha() for char in term) or re.search(
                r"\b(?:and|or|versus|vs|excluding|except|without|compared|against|from|for|in|not|only)\b", term
            ) for term in terms)):
        return []
    if qualifiers:
        excluded = re.search(r"(?:\bfrom|\bexclude|\bdo not include) ([\w -]+)", qualifiers)
        if excluded and normalize(excluded[1]) in terms:
            return []
    return terms


def visual_terms(spec):
    objective = normalize(spec.get("objective"))
    if (spec.get("kind") != "retrieve" or spec.get("required_operations")
            or len(spec.get("periods", [])) != 1 or "at a glance" not in objective):
        return []
    if spec.get("bound_source_request"):
        return requested_visual_metrics(spec["bound_source_request"], spec["periods"][0])
    if spec.get("source_requests"):
        return []
    terms = []
    for phrase in spec.get("search_terms", []):
        term = normalize(phrase)
        term = re.sub(r"^(?:the )?at a glance(?: visual| chart| figure)?\s+", "", term)
        for period in spec["periods"]:
            term = re.sub(rf"\s+(?:(?:for|in)\s+)?{re.escape(normalize(period))}$", "", term)
        if (any(char.isalpha() for char in term) and f" {term} " in f" {objective} "
                and not re.search(r"\b(?:at a glance|visual|chart|figure)\b", term)):
            terms.append(term)
    terms = list(dict.fromkeys(terms))
    return terms if 0 < len(terms) <= 12 else []


def literal_label(row, catalog):
    payload = row.get("payload", {})
    attrs = payload.get("attributes", {})
    headers = payload.get("links", {}).get("row_headers", [])
    if len(headers) != 1:
        return ""
    label = normalize(catalog.get("unit:" + headers[0], {}).get("raw_text"))
    periods = attrs.get("periods", [])
    if len(periods) == 1:
        suffix = " in " + normalize(periods[0])
        if label.endswith(suffix):
            label = label[:-len(suffix)]
    return label


def enrich_visual_evidence(result, tasks, catalog, edges):
    """Preserve candidates, including duplicates, for ordinary source verification.

    The heading may have no high-ranked chunk even when the metric cards do.
    Inspect only the verified catalog of the current document, bind candidates
    to pages carrying the requested visual title, and include original raw
    records and linked unit context. This does not assign periods, change
    numeric literals, author citations, mark protected IDs or relax verification.
    """
    if not any(visual_terms(spec) for spec in tasks):
        return result

    headings = defaultdict(list)
    for identifier, row in catalog.items():
        payload = row.get("payload", {})
        raw_ids = payload.get("evidence", [])
        box = payload.get("bbox")
        if (row.get("kind") != "unit"
                or payload.get("kind") not in {"heading", "text"}
                or not isinstance(row.get("page"), int)
                or not re.search(r"\bat a glance\b$", normalize(row.get("raw_text")))
                or not box or len(box) != 4 or not raw_ids):
            continue
        readings = [catalog.get("raw:" + rid) for rid in raw_ids]
        if (not all(raw is not None and raw.get("page") == row["page"] for raw in readings)
                or not any(normalize(raw.get("raw_text")) == normalize(row.get("raw_text"))
                           for raw in readings)):
            continue
        headings[row["page"]].append(identifier)

    for spec, item in zip(tasks, result["results"], strict=True):
        terms = set(visual_terms(spec))
        if not terms:
            continue
        matches = defaultdict(list)
        for identifier, row in catalog.items():
            attrs = row.get("payload", {}).get("attributes", {})
            if (row.get("kind") != "reported_fact" or row.get("page") not in headings
                    or attrs.get("verification_state") != "independent_ocr_match"
                    or attrs.get("relationship_verification") != "same_figure_geometry_and_cross_engine_value"
                    or literal_label(row, catalog) not in terms):
                continue
            matches[row["page"]].append(identifier)
        roots = [
            identifier
            for page, ids in matches.items()
            for identifier in [*headings[page], *ids]
        ]
        # Do not pick arbitrary records from an ambiguous population.
        if not roots or len(roots) > 48:
            continue
        additions = set()

        def include(identifier):
            if identifier in additions or identifier not in catalog:
                return
            additions.add(identifier)
            row = catalog[identifier]
            if row.get("kind") not in {"unit", "reported_fact"}:
                return
            payload = row["payload"]
            if row["kind"] == "reported_fact":
                include("unit:" + payload["id"])
            for relation in ("row_headers", "column_headers", "unit_context",
                             "footnotes", "chart_category", "chart_axis", "chart_period_context"):
                for target in payload.get("links", {}).get(relation, []):
                    include("unit:" + target)
            for raw_id in payload.get("evidence", []):
                include("raw:" + raw_id)

        for identifier in roots:
            include(identifier)
        if len(additions) > 256:
            continue

        visible = {row["id"]: row for row in item["evidence"]}
        # Preserve existing records/ranking; add identical committed source rows only.
        for identifier in sorted(additions):
            visible.setdefault(identifier, catalog[identifier])
        item["evidence"] = list(visible.values())
        relevant = [
            tuple(edge) for edge in edges
            if (edge[0] in additions or edge[1] in additions)
            and all(key in visible for key in (edge[0], edge[1], edge[3]))
        ]
        item["links"] = [list(edge) for edge in dict.fromkeys([
            *(tuple(edge) for edge in item["links"]), *relevant,
        ])]
        item["supplemental_record_ids"] = sorted(
            set(item.get("supplemental_record_ids", [])) | additions
        )
    return result
