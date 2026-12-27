"""Display projections for immutable verdicts."""

from collections import defaultdict
from decimal import Decimal, InvalidOperation
import re


CURRENCY = {"GBP": "£", "EUR": "€", "USD": "US$"}
SCALE = dict(k="thousand", m="million", bn="billion", thousand="thousand", thousands="thousand",
             million="million", millions="million", billion="billion", billions="billion")


def financial_value(item):
    raw = item.get("value")
    if raw is None:
        return ""
    try:
        number = Decimal(str(raw).replace(",", ""))
        if not number.is_finite():
            raise InvalidOperation
    except InvalidOperation:
        return " ".join(dict.fromkeys(str(item[key]) for key in ("value", "currency", "unit", "scale")
                                      if item.get(key) not in (None, "")))
    unit = item.get("unit")
    sign = "−" if number < 0 else ""
    magnitude = number.copy_abs()
    if unit in {"percent", "percentage_points"}:
        shown = f"{magnitude:,.2f}".rstrip("0").rstrip(".")
        suffix = "%" if unit == "percent" else " pp"
        # A rounded zero must not conceal a nonzero result.
        if number and shown == "0":
            return f"Between −0.01{suffix} and 0{suffix}" if sign else f"Less than 0.01{suffix}"
        return f"{sign}{shown}{suffix}"
    currency = item.get("currency")
    prefix = CURRENCY.get(currency, f"{currency} " if currency else "")
    scale = item.get("scale")
    suffix = SCALE.get(scale, scale) if scale else None
    if not suffix and not currency and unit not in {None, "number", "currency"}:
        suffix = unit
    return f"{sign}{prefix}{magnitude:,f}" + (f" {suffix}" if suffix else "")


ANNOTATED_AMOUNT = re.compile(
    r"(?<![\w.,])(?P<sign>[+\-−]?)(?:(?P<symbol>£|€|US\$)\s*)?"
    r"(?P<value>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?:(?P<percent>%)|(?:(?P<code>GBP|EUR|USD)(?:\s+(?P<scale>thousands?|millions?|billions?))?"
    r"|(?(symbol)(?P<short>bn|[mk])?|(?!))))(?=[\s.,;:!?)\]]|$)"
)


def format_answer(answer):
    def format_match(match):
        currency = match["code"] or next((code for code, symbol in CURRENCY.items() if symbol == match["symbol"]), None)
        sign = "-" if match["sign"] in {"-", "−"} else ""
        formatted = financial_value({"value": sign + match["value"], "currency": currency,
                                     "unit": "percent" if match["percent"] else None,
                                     "scale": match["scale"] or match["short"]})
        return ("+" if match["sign"] == "+" else "") + formatted
    formatted = ANNOTATED_AMOUNT.sub(format_match, answer)
    # Group plain integers only inside a displayed arithmetic expression.
    return re.sub(r"(?<![\w,.])\d[\d,]*(?:\s+[+−-]\s+\d[\d,]*)+\s*=\s*\d[\d,]*(?![\w,]|\.\d)",
                  lambda match: re.sub(r"\b\d{4,}\b", lambda digits: f"{int(digits.group()):,}",
                                       match.group()), formatted)


def comparison_label(calculation):
    return {"above": "First amount is higher", "below": "First amount is lower",
            "equal": "Amounts are equal"}.get(calculation.get("comparison"), "Amounts compared")


VERIFIED = {"reported", "calculated", "documented_decision"}


def consolidated_conclusion(findings):
    verified = [item for item in findings if item["status"] in VERIFIED]
    if not verified:
        return ""
    statements = [f"{len(verified)} of {len(findings)} findings are supported by verified evidence."]
    reconciliations = [step["reconciliation"] for item in verified for step in item.get("calculations", ())
                       if step.get("reconciliation")]
    balanced = sum(step.get("status") == "balanced" for step in reconciliations)
    if reconciliations:
        statements.append(f"{balanced} of {len(reconciliations)} verified reconciliations match their reported totals.")
    if any(item.get("approval", {}).get("status") == "not_established" for item in verified):
        statements.append("Verified evidence leaves formal approval unestablished.")
    return " ".join(statements)


def limitation_groups(items):
    groups = defaultdict(list)
    for item in items:
        reason = item.get("reason", "")
        if "context" in reason or "rerank" in reason or "graph" in reason:
            category = "Retrieval and reasoning"
        elif "conflict" in reason:
            category = "Conflicting source readings"
        elif "limit" in reason or "broad" in reason:
            category = "Extraction coverage limits"
        elif "table" in reason or "unresolved" in reason:
            category = "Unresolved document content"
        else:
            category = "Other limitations"
        groups[category].append(item)
    return groups
