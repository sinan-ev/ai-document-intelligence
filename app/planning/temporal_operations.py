"""Conservative normalization of explicitly requested time-series changes."""
import re

ABSOLUTE_CHANGE_REQUEST = re.compile(
    r"\babsolute(?:\s+(?:and|&|/)\s+(?:percent(?:age)?|relative))?\s+change\b",
    re.I,
)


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
