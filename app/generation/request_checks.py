"""Narrow planner wording variants. Financial evidence verification stays downstream."""
import re
from collections import defaultdict

from app.calculations.decimal_ops import period_bounds
from app.planning.source_bindings import normalize_source_text


PERIOD_LITERAL = re.compile(
    r"(?<![\w\d])(?:\d{4}\s*[-/\u2010-\u2015]\s*(?:\d{4}|\d{2})|\d{1,2}\s+[A-Za-z]+\s+\d{4})(?![\w\d])"
)


def explicit_periods(text):
    periods = {}
    for match in PERIOD_LITERAL.finditer(text):
        value = match.group()
        try:
            bounds = period_bounds(value)
        except ValueError:
            continue
        if bounds and bounds[0] <= bounds[1]:
            periods.setdefault(bounds, value)
    return list(periods.values())


def bound_request(task, requests):
    quotes = task.get("source_requests") or []
    if len(quotes) != 1:
        return None
    matches = [item for item in requests if item.get("status") == "applicable"
               and item.get("source_id") in task.get("source_ids", ())
               and normalize_source_text(item.get("request", "")) == normalize_source_text(quotes[0])]
    return matches[0] if len(matches) == 1 else None


def verification_tasks(plan):
    """Recover verifier inputs from exact request bindings on the committed plan."""
    from app.generation.rounding_reasoning import requested_comparison

    requests = plan.get("requests") or []
    by_source = defaultdict(list)
    for item in requests:
        if item.get("status") == "applicable":
            by_source[item["source_id"]].append(item["request"])
    output = []
    for task in plan["tasks"]:
        item = bound_request(task, requests)
        if item is None:
            output.append(task)
            continue
        quote = item["request"]
        spec = {**task, "objective": quote, "evidence_requirements": [quote]}
        spec["bound_source_request"] = quote
        spec["evidence_requirements"].extend(req for req in task.get("evidence_requirements", ())
                                             if "one combined total row" in req.casefold())
        if not spec.get("periods"):
            spec["periods"] = explicit_periods(quote)
        if spec["kind"] == "retrieve" and not spec.get("required_operations"):
            periods = spec["periods"]
            if not periods and re.search(r"\bboth (?:reporting |financial |fiscal )?years\b", quote, re.I):
                fiscal = [value for value in explicit_periods(" ".join(by_source[item["source_id"]]))
                          if period_bounds(value)[0] < period_bounds(value)[1]]
                if len(fiscal) == 2:
                    periods = fiscal
            comparison = {**spec, "kind": "compound", "periods": periods, "required_operations": [
                {"operation": operation, "periods": periods} for operation in ("retrieve", "compare")
            ]}
            if requested_comparison(comparison):
                spec = comparison
        output.append(spec)
    return output


def words(value):
    return " ".join(re.findall(r"\w+", (value or "").casefold()))


def statement_locator(requirement, scope, metric):
    match = re.fullmatch(
        r"pdf pages? (?:with|containing) (?:the )?((?:consolidated )?statement of [a-z ]+)",
        words(requirement))
    if not match:
        return False
    title = match[1]
    if not set(title.split()).intersection(set(words(metric).split()) - {"of", "the", "and", "total", "net"}):
        return False
    return bool(re.search(r"\bfrom (?:the )?" + re.escape(title) + r"\s*[,.:;]", scope or "", re.I))


def audit_locator(requirement):
    return words(requirement) in {"auditor s report pages in the pdf", "auditor report pages in the pdf"}


def explicit_total_columns(task, requests, groups):
    """Recover an explicit total-column list from one applicable same-source request."""
    if len(task.get("periods", [])) != 1 or len(task.get("source_ids", [])) != 1:
        return []
    period = words(task["periods"][0])
    if not period:
        return []
    prefix = "total " + " and ".join(groups)
    bound = bound_request(task, requests)
    matches = []
    for item in requests or ():
        if item.get("status") != "applicable" or item.get("source_id") != task["source_ids"][0]:
            continue
        if bound is not None and item != bound:
            continue
        left, sep, right = item.get("request", "").partition(":")
        if not sep or not words(left).removesuffix(" expenditure").endswith(" " + prefix):
            continue
        matches.append(right)
    if len(matches) != 1:
        return []
    parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", matches[0].split(".", 1)[0], flags=re.I)
    if len(parts) < 2 or not words(parts[-1]).endswith(" for " + period):
        return []
    labels = [words(part) for part in parts]
    labels[-1] = labels[-1].removesuffix(" for " + period)
    hints = {words(term).removesuffix(" " + period) for term in task.get("search_terms", [])}
    if len(set(labels)) != len(labels) or any(not label.startswith("total ") or (bound is None and label not in hints)
                                             for label in labels):
        return []
    return labels
