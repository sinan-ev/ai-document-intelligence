"""Verify explicit figure-to-statement rounding comparisons from immutable sources.

Ordinary arithmetic operands retain their original validation. Only after
source-bound figure identity, entity, metric, period and monetary scales are
established does this path normalize values for the ordinary Decimal comparator.
"""
import re
from decimal import Decimal, ROUND_HALF_UP, localcontext

from app.calculations.decimal_ops import Operand, VerificationError, calculate, period_bounds
from app.generation.source_reporting import normalize, row_provenance, verified_literal
from app.storage.document import digest

SCALES = {"thousands": 3, "millions": 6, "billions": 9}
MONEY_SYMBOLS = {"£": "GBP", "€": "EUR", "US$": "USD", "GBP": "GBP", "EUR": "EUR", "USD": "USD"}
SCALE_NAMES = {"k": "thousands", "m": "millions", "bn": "billions",
               "thousand": "thousands", "million": "millions", "billion": "billions",
               "thousands": "thousands", "millions": "millions", "billions": "billions"}


def requested_comparison(task):
    periods = task.get("periods", [])
    objective = normalize(task.get("objective"))
    required = task.get("required_operations") or []
    figure = re.findall(r"\bfigure\s+(\d+)\b", objective)
    if (task.get("kind") != "compound" or len(periods) != 2 or len(set(periods)) != 2
            or len(required) != 2 or {op["operation"] for op in required} != {"retrieve", "compare"}
            or any(set(op["periods"] or periods) != set(periods) for op in required)
            or len(figure) != 1 or "rounding" not in objective
            or "group" not in objective.split() or "exact" not in objective.split()
            or "statement" not in objective.split()
            or not re.search(r"\bcompar(?:e|ison)\b", objective)):
        return None
    metrics = {normalize(term) for term in task.get("search_terms", [])
               if normalize(term).startswith("total ")
               and f" {normalize(term)} " in f" {objective} "}
    if not metrics:
        metric = re.search(r"\bgroup (total [a-z][a-z ]{1,70}?) (?:shown |reported |displayed )?in figure\b", objective)
        if metric:
            metrics = {metric[1]}
    if len(metrics) != 1:
        return None
    metric = next(iter(metrics))
    # Require the scope, not just a shared metric word.
    if f" group {metric} " not in f" {objective} ":
        return None
    return figure[0], metric, periods


def caption_context(text, figure, metric):
    match = re.fullmatch(
        r"\s*figure\s+" + re.escape(figure) +
        r"\s*:\s*(?P<entity>.+?)\s+group\s+(?P<metric>.+?)\s+as\s+at\s+"
        r"(?P<date>\d{1,2}\s+[A-Za-z]+\s+\d{4})\s*"
        r"\(\s*(?P<currency>£|€|US\$|GBP|EUR|USD)\s*"
        r"(?P<scale>bn|m|k|billions?|millions?|thousands?)\s*\)\s*",
        text or "", flags=re.I,
    )
    if not match or normalize(match["metric"]).removeprefix("total ") != metric.removeprefix("total "):
        return None
    entity = normalize(match["entity"])
    bounds = period_bounds(match["date"])
    if not entity or not bounds or bounds[0] != bounds[1]:
        return None
    return {
        "entity": entity, "metric": normalize(match["metric"]),
        "date": bounds[0],
        "currency": MONEY_SYMBOLS[match["currency"].upper()],
        "scale": SCALE_NAMES[match["scale"].casefold()],
    }


def verified_rounding(graphic, exact, graphic_scale, exact_scale):
    """Preserve the source display quantum; never infer ledger precision from it."""
    if (graphic_scale not in SCALES or exact_scale not in SCALES
            or SCALES[graphic_scale] <= SCALES[exact_scale]
            or not graphic.is_finite() or not exact.is_finite()
            or max(len(graphic.as_tuple().digits), len(exact.as_tuple().digits)) > 78
            or min(graphic.as_tuple().exponent, exact.as_tuple().exponent) < -12
            or max(abs(graphic.adjusted()), abs(exact.adjusted())) > 78
            or graphic.as_tuple().exponent > 0):
        raise VerificationError("rounding_scale_or_precision_unverified")
    with localcontext() as ctx:
        ctx.prec = 96
        factor = Decimal(10) ** (SCALES[graphic_scale] - SCALES[exact_scale])
        quantum = Decimal(1).scaleb(graphic.as_tuple().exponent)
        expected = (exact / factor).quantize(quantum, rounding=ROUND_HALF_UP)
        normalized = graphic * factor
        if expected != graphic:
            raise VerificationError("figure_not_consistent_with_rounding")
        return normalized.normalize(), factor, quantum, expected


def deterministic_rounding_comparison(task_id, task, allowed, sources, scopes, aliases,
                                      blocked, identities, *, verification_scope,
                                      strict_quotes=False):
    request = requested_comparison(task)
    if not request or strict_quotes:
        return None
    figure, metric, periods = request

    def unavailable(reason):
        print("DETERMINISTIC_ROUNDING_UNAVAILABLE:", reason, flush=True)
        return None

    from app.generation.verdict import source_operand, citation, with_comparison_margins

    try:
        bounds = {period: period_bounds(period) for period in periods}
    except ValueError:
        return unavailable("invalid_requested_period")
    if (any(not value or value[0] >= value[1] for value in bounds.values())
            or len({value[1] for value in bounds.values()}) != 2):
        return unavailable("two_distinct_fiscal_periods_required")
    ends = {value[1]: period for period, value in bounds.items()}
    latest_end = max(ends)
    exact_rows, visual_rows = {period: [] for period in periods}, {period: [] for period in periods}
    for key in sorted(verification_scope):
        row = sources.get(key, {})
        if row.get("kind") != "reported_fact":
            continue
        payload = row["payload"]
        attrs = payload.get("attributes", {})
        observed = attrs.get("periods", [])
        if len(observed) != 1:
            continue
        try:
            actual = period_bounds(observed[0])
        except ValueError:
            continue
        if not actual:
            continue
        headers = payload.get("links", {}).get("row_headers", [])
        if len(headers) != 1:
            continue
        label = normalize(sources.get((key[0], "unit:" + headers[0]), {}).get("raw_text"))
        if (attrs.get("verification_state") == "independently_verified" and label == metric
                and "group" in normalize(attrs.get("scope")).split()
                and actual[0] == actual[1] and actual[1] in ends):
            try:
                operand, context = source_operand(key, sources, scopes, blocked)
            except VerificationError as error:
                return unavailable(str(error))
            if (normalize(operand.metric) != metric or operand.unit != "currency"
                    or normalize(operand.scope.split(":", 1)[-1]) != normalize(attrs.get("scope"))
                    or tuple(operand.periods) != tuple(observed)
                    or not row_provenance(key, row, sources, blocked)
                    or not payload.get("parent_table")):
                return unavailable("exact_statement_context_unverified")
            exact_rows[ends[actual[1]]].append((key, operand, list(context)))
            continue

        if (attrs.get("verification_state") != "independent_ocr_match"
                or attrs.get("relationship_verification") != "same_figure_geometry_and_cross_engine_value"):
            continue
        period = next((name for name, bound in bounds.items() if actual == bound), None)
        if period is None:
            continue
        caption_refs = payload.get("links", {}).get("unit_context", [])
        if len(caption_refs) != 1:
            continue
        anchor = (key[0], "unit:" + caption_refs[0])
        anchor_row = sources.get(anchor, {})
        try:
            caption = caption_context(anchor_row.get("raw_text"), figure, metric)
        except ValueError:
            return unavailable("figure_caption_period_invalid")
        if not caption:
            continue
        if label not in {
                caption["entity"] + " " + caption["metric"],
                caption["entity"] + " group " + caption["metric"], normalize(anchor_row.get("raw_text"))}:
            continue
        if caption["date"] != latest_end:
            return unavailable("figure_caption_period_unverified")
        try:
            value, attrs, context = verified_literal(key, sources, blocked, visual=True)
        except VerificationError as error:
            return unavailable(str(error))
        if (attrs.get("unit") != "currency" or attrs.get("currency") != caption["currency"]
                or attrs.get("reported_scale") != caption["scale"]
                or len(context["column_headers"]) != 1
                or context["chart_period_context"] != context["column_headers"]
                or (normalize(sources[context["column_headers"][0]]["raw_text"]) != normalize(observed[0])
                    and sources[context["column_headers"][0]]["payload"].get("attributes", {}).get("periods")
                    != observed)):
            return unavailable("figure_period_or_unit_unverified")
        visual_rows[period].append((key, value, attrs, context, anchor, caption))

    if any(len(rows) != 1 for rows in [*exact_rows.values(), *visual_rows.values()]):
        return unavailable("rounding_population_not_unique_or_complete")
    exacts = [exact_rows[period][0] for period in periods]
    visuals = [visual_rows[period][0] for period in periods]
    all_keys = [item[0] for item in [*exacts, *visuals]]
    if (len(set(all_keys)) != 4 or len({key[0] for key in all_keys}) != 1
            or len({sources[key]["payload"]["parent_table"] for key, _, _ in exacts}) != 1
            or len({key[0] + ":" + str(sources[key]["page"]) for key, _, _ in exacts}) != 1
            or len({item[4] for item in visuals}) != 1
            or len({operand.scope for _, operand, _ in exacts}) != 1
            or len({operand.dimensions() for _, operand, _ in exacts}) != 1):
        return unavailable("rounding_periods_do_not_share_verified_sources")
    # Same-document group comparison only. No cross-entity or currency conversion.
    cited, lines, calculations, proofs = set(), [], [], []
    for period, (table_key, exact, table_context), (chart_key, graphic, attrs, links, anchor, cap) in zip(
            periods, exacts, visuals, strict=True):
        if (exact.currency != attrs["currency"] or exact.currency != cap["currency"]
                or chart_key[0] != table_key[0]
                or normalize(exact.scope.split(":", 1)[-1]) not in {
                    "group", "departmental group", "consolidated group", cap["entity"] + " group"}):
            return unavailable("rounding_currency_scope_or_revision_mismatch")
        pair_context = set(table_context) | {table_key, chart_key, anchor}
        pair_context.update(key for refs in links.values() for key in refs)
        # Every citation stays task-local, coordinate-bearing and unblocked.
        if any(key not in verification_scope or key not in sources
               or key in blocked or (key[0], sources[key]["payload"].get("id")) in blocked
               or not sources[key].get("page") or not sources[key]["payload"].get("bbox")
               for key in pair_context):
            return unavailable("rounding_context_not_task_eligible")
        cited.update(pair_context)
        try:
            displayed, factor, quantum, expected = verified_rounding(
                graphic, exact.value, attrs["reported_scale"], exact.scale)
        except VerificationError as error:
            return unavailable(str(error))
        # Compare the displayed approximation, expressed in ledger units, NOT
        # an invented exact value for the chart. The original source amount and
        # unit are retained alongside the normalized arithmetic value.
        operands = [
            Operand(displayed, (chart_key,), (period,), exact.scope, exact.metric,
                    exact.unit, exact.currency, exact.scale),
            Operand(exact.value, (table_key,), (period,), exact.scope, exact.metric,
                    exact.unit, exact.currency, exact.scale),
        ]
        inputs = []
        for key, operand, original, original_scale, original_period, conversion in (
            (chart_key, operands[0], graphic, attrs["reported_scale"], attrs["periods"], factor),
            (table_key, operands[1], exact.value, exact.scale, exact.periods, Decimal(1)),
        ):
            inputs.append({
                "source_id": key[1], "revision_id": key[0],
                "literal": sources[key]["raw_text"], "value": format(operand.value, "f"),
                "periods": [period], "unit": operand.unit, "currency": operand.currency,
                "scale": operand.scale, "sign": sources[key]["payload"]["attributes"]["sign"],
                "precision_decimal_places": max(0, -operand.value.as_tuple().exponent),
                "metric": operand.metric, "scope": operand.scope.split(":", 1)[1],
                "source_value": format(original, "f"), "source_scale": original_scale,
                "source_periods": list(original_period),
                "source_precision_decimal_places": max(0, -original.as_tuple().exponent),
                "scale_conversion_factor": format(conversion, "f"),
                "source_is_rounded_display": key == chart_key,
            })
        try:
            comparison, rounded = calculate("compare", operands)
            margin, _ = calculate("difference", operands)
        except VerificationError as error:
            return unavailable(str(error))
        proof = {
            "period": period, "chart_source_id": chart_key[1], "statement_source_id": table_key[1],
            "caption_source_id": anchor[1], "revision_id": chart_key[0],
            "figure": figure, "graphic_value": format(graphic, "f"),
            "graphic_scale": attrs["reported_scale"], "exact_value": format(exact.value, "f"),
            "exact_scale": exact.scale, "currency": exact.currency,
            "display_increment": format(quantum, "f"),
            "display_increment_in_statement_units": format(quantum * factor, "f"),
            "scale_conversion_factor": format(factor, "f"),
            "statement_rounded_to_display": format(expected, "f"),
            "difference_in_statement_units": format(margin.value, "f"),
            "rounding_consistent": True,
        }
        item = {
            "operation": "compare", "inputs": inputs, "value": format(comparison.value, "f"),
            "periods": list(comparison.periods), "currency": comparison.currency,
            "unit": comparison.unit, "scale": comparison.scale,
            "scope": comparison.scope.split(":", 1)[1], "metric": comparison.metric,
            "rounded": rounded,
            "precision_decimal_places": max(0, -comparison.value.as_tuple().exponent),
            "rounding_check": proof,
        }
        item["id"] = digest(item)
        item["comparison"] = "above" if comparison.value > 0 else "below" if comparison.value < 0 else "equal"
        calculations.append(item)
        proofs.append(proof)
        lines.append(
            f"{period}: Figure {figure} shows {sources[chart_key]['raw_text']} "
            f"(PDF page {sources[chart_key]['page']}); exact statement: "
            f"{sources[table_key]['raw_text']} {exact.currency} {exact.scale} "
            f"as at {exact.periods[0]} (PDF page {sources[table_key]['page']}). "
            f"Displayed figure minus exact statement: {format(margin.value, 'f')} "
            f"{exact.currency} {exact.scale}. Rounding the exact amount to the figure's "
            f"{format(quantum, 'f')} {attrs['reported_scale']} display increment "
            f"gives {expected}, consistent with rounding, not a different exact ledger amount."
        )

    if len(cited) > 24:
        return unavailable("rounding_citation_population_limit")
    try:
        calculations = with_comparison_margins(calculations)
        citations = [citation(sources[key], identities[key[0]]) for key in sorted(cited)]
    except VerificationError as error:
        return unavailable(str(error))
    if (len(calculations) != 4 or sum(calc["operation"] == "difference" for calc in calculations) != 2):
        return unavailable("rounding_comparison_margin_incomplete")
    finding = {
        "status": "calculated", "reason": None, "calculations": calculations,
        "citations": citations, "answer": "\n\n".join(lines),
        "reasoning_method": "deterministic_verified_rounding_comparison",
        "rounding_checks": proofs,
    }
    print("DETERMINISTIC_ROUNDING_VERIFIED:", task_id, flush=True)
    return finding
