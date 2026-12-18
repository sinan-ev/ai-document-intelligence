
"""Strict parsing of explicitly denominated monetary literals."""

import re
from decimal import Decimal


MONETARY = re.compile(
    r"(?P<sign>[+\-\u2212])?"
    r"(?P<currency>[\u00a3$\u20ac])\s*"
    r"(?P<number>(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
    r"(?:\.[0-9]+)?)"
    r"\s*(?P<scale>bn|mn|m|billion|million)",
    re.IGNORECASE,
)

CURRENCIES = {
    "\u00a3": "GBP",
    "\u20ac": "EUR",
}

SCALES = {
    "bn": "billions",
    "billion": "billions",
    "m": "millions",
    "mn": "millions",
    "million": "millions",
}


def parse_monetary(literal):
    raw = literal.strip()

    if len(raw) > 78:
        return None

    negative = raw.startswith("(") and raw.endswith(")")

    if negative:
        raw = raw[1:-1].strip()

    match = MONETARY.fullmatch(raw)

    if not match:
        return None

    sign = match.group("sign")

    if negative and sign:
        return None

    number = Decimal(match.group("number").replace(",", ""))

    if negative or sign in ("-", "\u2212"):
        number = -number
        sign_name = "negative"
    elif sign == "+":
        sign_name = "positive"
    else:
        sign_name = "unsigned"

    return {
        "value": number,
        "numeric_literal": literal.strip(),
        "sign": sign_name,
        "unit": "currency",
        "currency": CURRENCIES.get(match.group("currency")),
        "reported_scale": SCALES[match.group("scale").lower()],
    }
