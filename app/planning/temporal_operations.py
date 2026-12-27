"""Conservative normalization of explicitly requested time-series changes."""
import re

ABSOLUTE_CHANGE_REQUEST = re.compile(
    r"\babsolute(?:\s+(?:and|&|/)\s+(?:percent(?:age)?|relative))?\s+change\b",
    re.I,
)
PERCENTAGE_CHANGE_REQUEST = re.compile(
    r"\b(?:percent(?:age)?|relative)(?:\s+(?:and|&|/)\s+absolute)?\s+change\b", re.I,
)
PAIRED_CHANGE_REQUEST = re.compile(
    r"\b(?:absolute(?:\s+change)?\s*(?:and|&|/)\s*(?:the\s+)?(?:percent(?:age)?|relative)"
    r"|(?:percent(?:age)?|relative)(?:\s+change)?\s*(?:and|&|/)\s*(?:the\s+)?absolute)\s+change\b", re.I,
)


def compile_absolute_change(requests, periods, operations):
    """Recover an explicit absolute change for a single grounded comparison window."""
    if len(requests) != 1 or not ABSOLUTE_CHANGE_REQUEST.search(requests[0]):
        return operations
    request = requests[0]
    names = {item["operation"] for item in operations}
    if ("absolute_change" in names
            or names - {"retrieve", "conclude", "difference", "percent_change"}
            or re.search(r"\bdifference\b|\bcompare\b[^.?!]{0,100}\b(?:against|with|to)\b"
                         r"[^.?!]{0,80}\b(?:target|benchmark|budget|forecast|goal)\b", request, re.I)):
        return operations
    temporal = [item for item in operations if item["operation"] in {"difference", "percent_change"}]
    if not temporal or any(set(item["periods"] or periods) != set(periods) for item in temporal):
        return operations
    differences = [item for item in temporal if item["operation"] == "difference"]
    percentages = [item for item in temporal if item["operation"] == "percent_change"]
    paired = len(percentages) == 1 and PAIRED_CHANGE_REQUEST.search(request)
    if len(periods) != 2 and (periods or not paired or not re.search(
            r"\b(?:prior|previous|earlier|baseline)\b", request, re.I)):
        return operations
    if len(differences) == 1:
        return [{**item, "operation": "absolute_change"} if item is differences[0] else item
                for item in operations]
    if not differences and paired:
        return [*operations, {**percentages[0], "operation": "absolute_change"}]
    return operations


def normalize_temporal_change_operations(plan):
    """Correct an unambiguous mislabeled operation without changing operands or periods."""
    changes = []
    if not isinstance(plan, dict) or not isinstance(plan.get("tasks"), list):
        return changes
    for index, task in enumerate(plan["tasks"]):
        if not isinstance(task, dict) or task.get("kind") != "compound":
            continue
        objective = task.get("objective")
        intent = task.get("calculation_intent")
        periods = task.get("periods")
        ops = task.get("required_operations")
        if not (isinstance(objective, str) and ABSOLUTE_CHANGE_REQUEST.search(objective)
                and isinstance(intent, str) and re.search(r"\babsolute[_\s]+change\b", intent, re.I)
                and isinstance(periods, list) and len(periods) == 2
                and all(isinstance(p, str) and p.strip() for p in periods)
                and len(set(periods)) == 2
                and isinstance(ops, list)
                and all(isinstance(op, dict) for op in ops)):
            continue
        # Do not reinterpret a planned difference used for a separate benchmark comparison.
        if re.search(
            r"\bcompare\b[^.?!]{0,100}\b(?:against|with|to)\b[^.?!]{0,80}"
            r"\b(?:target|benchmark|budget|forecast|goal)\b", objective, re.I
        ):
            continue
        differences = [op for op in ops if op.get("operation") == "difference"]
        if len(differences) != 1 or any(op.get("operation") == "absolute_change" for op in ops):
            continue
        operation = differences[0]
        op_periods = operation.get("periods")
        if not (set(operation) == {"operation", "periods"}
                and isinstance(op_periods, list)
                and all(isinstance(p, str) and p.strip() for p in op_periods)
                and (not op_periods or len(op_periods) == 2 and set(op_periods) == set(periods))):
            continue
        operation["operation"] = "absolute_change"
        changes.append({"task_index": index, "action": "normalized_temporal_absolute_change",
                        "from": "difference", "to": "absolute_change"})
    return changes


MONTH_NAMES = (
    "january february march april may june july august "
    "september october november december"
).split()

MONTH_PATTERN = "(?:" + "|".join(MONTH_NAMES) + ")"


def grounded_monthly_change_periods(requests):
    """Recognize explicit monthly change direction from one original request."""

    if not isinstance(requests, list) or len(requests) != 1:
        return None

    if not isinstance(requests[0], str):
        return None

    question = " ".join(requests[0].casefold().split())

    # Remove only an initial question number.
    question = re.sub(r"^\d+[.)]\s+", "", question)

    # Require the complete supported request structure.
    # Additional qualifications must not be silently discarded.
    pattern = (
        r"how did [a-z]+(?: [a-z]+){0,3} change from "
        rf"(?P<before>{MONTH_PATTERN}) to "
        rf"(?P<after>{MONTH_PATTERN})[?]\s*"
        r"(?:give|report|provide) both (?:raw )?counts, "
        r"(?:the )?(?:absolute )?difference,? and "
        r"(?:the )?percent(?:age)?(?: change)? "
        rf"relative to (?P<baseline>{MONTH_PATTERN})[.]?"
    )

    match = re.fullmatch(pattern, question)

    if not match:
        return None

    before = match["before"]
    after = match["after"]
    baseline = match["baseline"]

    if baseline != before:
        return None

    if MONTH_NAMES.index(after) <= MONTH_NAMES.index(before):
        return None

    return [before, after]


def normalize_grounded_monthly_operations(
    requests, periods, operations
):
    """Normalize only explicitly grounded two-month change operations."""

    direction = grounded_monthly_change_periods(requests)

    if direction is None:
        return None

    if len(periods) != 2:
        return None

    period_map = {
        period.casefold().strip(): period
        for period in periods
    }

    if set(period_map) != set(direction):
        return None

    if len(operations) != 3:
        return None

    names = {op["operation"] for op in operations}

    if names not in (
        {"retrieve", "difference", "percent_change"},
        {"retrieve", "absolute_change", "percent_change"},
    ):
        return None

    for operation in operations:
        values = operation.get("periods", [])

        if len(values) != 2:
            return None

        if {
            value.casefold().strip()
            for value in values
        } != set(direction):
            return None

    ordered = [period_map[month] for month in direction]

    normalized = [
        {
            "operation": (
                "absolute_change"
                if op["operation"] == "difference"
                else op["operation"]
            ),
            "periods": ordered.copy(),
        }
        for op in operations
    ]

    return ordered, normalized
