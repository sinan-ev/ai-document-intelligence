"""Allowlisted arithmetic over independently checked evidence operands."""

import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, Inexact, localcontext
from typing import Literal
from app.core.performance import measured

Operation = Literal["sum", "mean", "difference", "absolute_change", "percent_change",
                    "ratio", "share_percent", "compare", "percentage_point_difference", "reconcile"]


class VerificationError(ValueError):
    pass


NUMBER = re.compile(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")


def read_number(literal):
    from app.calculations.monetary import parse_monetary

    monetary = parse_monetary(literal)
    if monetary is not None:
        return monetary["value"]

    raw = literal.strip().replace("−", "-").removesuffix("%")
    if raw.startswith("(") and raw.endswith(")"):
        raw = "-" + raw[1:-1]
    if len(raw) > 78 or NUMBER.fullmatch(raw) is None:
        raise VerificationError("unverified_numeric_literal")
    return Decimal(raw.replace(",", ""))


@dataclass(frozen=True)
class Operand:
    value: Decimal
    ids: tuple[str, ...]
    periods: tuple[str, ...]
    scope: str
    metric: str
    unit: str
    currency: str | None
    scale: str | None

    def dimensions(self):
        return self.unit, self.currency, self.scale


def metric_terms(metric):
    qualifiers = {"growth", "change", "rate", "target", "benchmark", "actual", "budget", "forecast", "vs"}
    return set(re.findall(r"[^\W\d_]+", metric.casefold())) - qualifiers


def comparison_metric_terms(metric):
    label = re.sub(r"\s*\([^()]+\)\s*$", "", metric)
    return {word.removesuffix("s") if len(word) > 3 and not word.endswith(("ss", "us", "is")) else word
            for word in metric_terms(label)}


def period_key(period):
    years = re.findall(r"(?<!\d)[12]\d{3}(?!\d)", period)
    return int(years[0]) if len(years) == 1 else None


def period_bounds(period):
    value = re.sub(r"[\u2010-\u2015\u2212]", "-", str(period).strip())
    fiscal = re.fullmatch(r"(\d{4})\s*[-/]\s*(\d{2}|\d{4})", value)
    if fiscal:
        start = int(fiscal[1])
        end = int(fiscal[2])
        if end < 100:
            end += (start // 100) * 100
            if end < start:
                end += 100
        return date(start, 4, 1), date(end, 3, 31)
    for pattern in ("%d %B %Y", "%d %b %Y", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            exact = datetime.strptime(value, pattern).date()
            return exact, exact
        except ValueError:
            pass
    if re.fullmatch(r"\d{4}", value):
        year = int(value)
        return date(year, 1, 1), date(year, 12, 31)
    return None


def periods_compatible(requested, actual):
    left, right = str(requested).casefold().strip(), str(actual).casefold().strip()
    if left == right:
        return True
    a, b = period_bounds(left), period_bounds(right)
    return bool(a and b and max(a[0], b[0]) <= min(a[1], b[1]))


def periods_covered(requested, actual):
    return all(any(periods_compatible(wanted, observed) for observed in actual) for wanted in requested)


def require_compatible_operands(operands):
    first = operands[0]
    if (not first.scope or not first.metric or not first.unit
            or any(o.scope != first.scope or o.dimensions() != first.dimensions()
                   or not o.metric or not o.periods for o in operands)):
        raise VerificationError("incompatible_scope_unit_currency_or_period")


MONTHS = "january february march april may june july august september october november december".split()


@measured(11, "decimal_calculation")
def reconcile(operands: list[Operand], equation: str | None = None, *, directions: tuple[int, ...] = ()):
    """Check a control total against components using verified directions."""
    if not 3 <= len(operands) <= 32:
        raise VerificationError("reconciliation_arity")
    require_compatible_operands(operands)
    control = operands[-1]
    if any(item.periods != control.periods for item in operands):
        raise VerificationError("incompatible_comparison_periods")
    ids = [key for item in operands for key in item.ids]
    if len(ids) != len(set(ids)):
        raise VerificationError("duplicate_reconciliation_operand")
    if equation is not None:
        if directions:
            raise VerificationError("reconciliation_basis_unverified")
        directions = equation_directions(operands, equation)
    if len(directions) != len(operands) - 1 or any(type(sign) is not int or sign not in {-1, 1} for sign in directions):
        raise VerificationError("reconciliation_basis_unverified")
    with localcontext() as ctx:
        ctx.prec = 160
        total = sum((operand.value * sign for operand, sign in zip(operands[:-1], directions, strict=True)), Decimal(0))
        residual = total - control.value
        if ctx.flags[Inexact]:
            raise VerificationError("reconciliation_precision_unverified")
    return Operand(residual, tuple(ids), control.periods, control.scope, control.metric,
                   control.unit, control.currency, control.scale), total, directions


def equation_directions(operands, equation):
    labels = [" ".join(item.metric.casefold().split()) for item in operands]
    if len(set(labels)) != len(labels) or any("=" in label for label in labels) or len(equation) > 1200:
        raise VerificationError("reconciliation_basis_unverified")
    expression = " ".join(equation.replace("\u2212", "-").casefold().split())
    pattern = re.escape(labels[-1]) + r"\s*(?:=| equals )\s*"
    pattern += r"([+-])?\s*" + re.escape(labels[0])
    for label in labels[1:-1]:
        pattern += r"\s*([+-])\s*" + re.escape(label)
    match = re.fullmatch(pattern + r"\.?", expression)
    if not match:
        raise VerificationError("reconciliation_basis_unverified")
    return tuple(-1 if sign == "-" else 1 for sign in match.groups())


@measured(11, "decimal_calculation")
def calculate(operation: Operation, operands: list[Operand], *, annual=False, monthly_counts=False):
    if not 2 <= len(operands) <= 32 or (operation not in {"sum", "mean"} and len(operands) != 2):
        raise VerificationError("operation_arity")
    require_compatible_operands(operands)
    first, last = operands[0], operands[-1]
    same_metric = all(o.metric.casefold() == first.metric.casefold() for o in operands)
    equivalent_periods = all(o.periods[-1] == first.periods[-1] for o in operands)
    if operation in {"percent_change", "absolute_change"}:
        before = period_key(first.periods[-1])
        after = period_key(last.periods[-1])
        if monthly_counts:
            if annual or first.dimensions() != ("count", None, None) or any(
                    len(o.periods) != 1 or o.periods[0].lower() not in MONTHS for o in operands):
                raise VerificationError("incompatible_time_series")
            before, after = (MONTHS.index(o.periods[0].lower()) for o in operands)
        if (not same_metric or before is None or after is None or after <= before
                or (annual and after != before + 1)):
            raise VerificationError("incompatible_time_series")
    elif not equivalent_periods:
        raise VerificationError("incompatible_comparison_periods")
    if operation in {"difference", "compare", "percentage_point_difference"}:
        left, right = comparison_metric_terms(first.metric), comparison_metric_terms(last.metric)
        if not (same_metric or (left and right and (left <= right or right <= left))):
            raise VerificationError("incompatible_comparison_metrics")
    if operation in {"sum", "mean"} and (
            not same_metric or len({key for o in operands for key in o.ids}) != sum(len(o.ids) for o in operands)):
        raise VerificationError("duplicate_or_incompatible_aggregation")
    if operation == "percentage_point_difference" and first.unit != "percent":
        raise VerificationError("percentage_points_require_percentages")
    if operation in {"ratio", "share_percent"} and last.value == 0:
        raise VerificationError("zero_denominator")
    if operation == "percent_change" and first.value <= 0:
        raise VerificationError("nonpositive_baseline_requires_policy")

    unit, currency, scale = first.dimensions()
    periods = tuple(dict.fromkeys(period for operand in operands for period in operand.periods))
    with localcontext() as ctx:
        ctx.prec = 96
        if operation in {"sum", "mean"}:
            result = sum((o.value for o in operands), Decimal(0))
            if operation == "mean":
                result /= Decimal(len(operands))
        elif operation == "absolute_change":
            result = last.value - first.value
        elif operation in {"difference", "percentage_point_difference"}:
            result = first.value - last.value
            if first.unit == "percent":
                unit = "percentage points"
        elif operation == "percent_change":
            result = (last.value - first.value) * 100 / first.value
            unit, currency, scale = "percent", None, None
        elif operation in {"ratio", "share_percent"}:
            result = first.value / last.value * (100 if operation == "share_percent" else 1)
            unit, currency, scale = ("percent" if operation == "share_percent" else "ratio"), None, None
        elif operation == "compare":
            result = Decimal((first.value > last.value) - (first.value < last.value))
            unit, currency, scale = "ordering", None, None
        else:
            raise VerificationError("operation_not_allowlisted")
        rounded = bool(ctx.flags[Inexact])
    ids = tuple(dict.fromkeys(key for o in operands for key in o.ids))
    return Operand(result, ids, periods, first.scope, first.metric, unit, currency, scale), rounded
