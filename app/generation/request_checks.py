"""Narrow planner wording variants. Financial evidence verification stays downstream."""
import re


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
    matches = []
    for item in requests or ():
        if item.get("status") != "applicable" or item.get("source_id") != task["source_ids"][0]:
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
    if len(set(labels)) != len(labels) or any(not label.startswith("total ") or label not in hints
                                             for label in labels):
        return []
    return labels
