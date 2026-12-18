from decimal import Decimal

from app.generation.verdict import source_operand


def row(identifier, kind, text, payload, *, number=None, page=143):
    return {"revision_id": "revision", "id": identifier, "kind": kind, "raw_text": text,
            "numeric_value": number, "page": page, "payload": payload}


def test_financial_operand_uses_independently_verified_column_scope():
    key = ("revision", "fact:value")
    sources = {
        key: row("fact:value", "reported_fact", "36,533", {
            "id": "value", "kind": "cell", "attributes": {"numeric_literal": "36,533", "sign": "unsigned",
                "periods": ["2024-25"], "currency": "GBP", "reported_scale": "millions"},
            "links": {"row_headers": ["metric"], "column_headers": ["column"],
                      "unit_context": ["scale"]}}, number=Decimal("36533")),
        ("revision", "unit:metric"): row("unit:metric", "unit", "Total net expenditure after tax", {
            "kind": "cell", "attributes": {}, "links": {}}),
        ("revision", "unit:column"): row("unit:column", "unit", "Departmental Group 2024-25", {
            "kind": "cell", "attributes": {"scope": "Departmental Group",
                "verification_state": "independently_verified"}, "links": {}}),
        ("revision", "unit:scale"): row("unit:scale", "unit", "GBP millions", {
            "kind": "text", "attributes": {"currency": "GBP", "reported_scale": "millions"},
            "links": {}}),
    }

    operand, context = source_operand(key, sources, {}, set())

    assert operand.value == Decimal("36533")
    assert operand.scope == "revision:departmental group"
    assert operand.metric == "Total net expenditure after tax"
    assert set(context) == {("revision", "unit:metric"), ("revision", "unit:column"),
                           ("revision", "unit:scale")}
