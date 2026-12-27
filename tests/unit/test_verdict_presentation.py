from copy import deepcopy

from frontend.verdict_presentation import (
    comparison_label, consolidated_conclusion, financial_value, format_answer, limitation_groups,
)


def test_display_format_preserves_exact_values_and_reported_scale():
    item = {"value": "-4.9733385355702952269", "unit": "percent"}
    before = deepcopy(item)
    assert financial_value(item) == "−4.97%"
    assert item == before
    assert financial_value({"value": "-0.00012", "unit": "percent"}) == "Between −0.01% and 0%"
    assert financial_value({"value": "-104467840", "currency": "GBP", "scale": "thousands"}) == "−£104,467,840 thousand"
    assert format_answer("2024-25: £65bn; -1,912 GBP millions; 4.9733%, page 109.") == (
        "2024-25: £65 billion; −£1,912 million; 4.97%, page 109."
    )
    assert format_answer("9999 + 2346 = 12345") == "9,999 + 2,346 = 12,345"
    assert format_answer("9999 + 2346 = 12345.67") == "9999 + 2346 = 12345.67"


def test_conclusion_uses_only_verified_results_and_limitations_remain_grouped():
    verified = {"status": "calculated", "calculations": [{"reconciliation": {"status": "balanced"}}]}
    unresolved = {"status": "abstained", "approval": {"status": "not_established"}}
    assert consolidated_conclusion([verified, unresolved]) == (
        "1 of 2 findings are supported by verified evidence. "
        "1 of 1 verified reconciliations match their reported totals."
    )
    assert comparison_label({"value": "1", "unit": "ordering", "comparison": "above"}) == "First amount is higher"
    items = [{"reason": "unknown_region_independent_conflict"}, {"reason": "reasoning_context_bounded", "task": "T2"}]
    assert limitation_groups(items) == {
        "Conflicting source readings": [items[0]], "Retrieval and reasoning": [items[1]],
    }
