from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from app.api import evidence
from frontend.streamlit_app import calculation_sources


@pytest.mark.parametrize(("kind", "payload", "readings", "expected"), [
    ("unit", {"kind": "text", "bbox": [1, 2, 11, 12], "evidence": ["a"]},
     [(1, "Original text", [1, 2, 11, 12], False)], "source_box"),
    ("unit", {"kind": "text", "bbox": [1, 2, 11, 12], "evidence": ["a"]},
     [(1, "Different text", [1, 2, 11, 12], False)], "unavailable"),
    ("unit", {"kind": "text", "bbox": [1, 2, 11, 12], "evidence": ["a"]},
     [(2, "Original text", [1, 2, 11, 12], False)], "unavailable"),
    ("unit", {"kind": "text", "bbox": [1, 2, 11, 12], "evidence": ["a"]},
     [(1, "Original text", [1, 2, 11, 12], True)], "unavailable"),
    ("unit", {"kind": "text", "bbox": [1, 2, 101, 12], "evidence": ["a"]},
     [(1, "Original text", [1, 2, 101, 12], False)], "unavailable"),
    ("raw_reading", {"kind": "chart_or_figure", "bbox": [1, 2, 11, 12], "supporting": True,
                     "attributes": {"coordinate_precision": "figure_scope_only"}}, [], "region_only"),
])
def test_rejects_unverified_highlighting_and_preserves_figure_scope(monkeypatch, kind, payload, readings, expected):
    row = SimpleNamespace(id="source", kind=kind, raw_text="Original text", payload=payload)
    responses = [SimpleNamespace(id="raw:a", page=page, raw_text=text, payload={"bbox": box, "supporting": support})
                 for page, text, box, support in readings]
    monkeypatch.setattr(evidence, "evidence_record", lambda *_: row)
    db = SimpleNamespace(execute=lambda _: responses)
    engine = SimpleNamespace(connect=lambda: nullcontext(db))
    result = evidence.source_details(engine, "revision", "source", 1, [0, 0, 100, 100], "hash")
    assert result["highlight_scope"] == expected
    assert result["quote"] == "Original text"


def test_calculation_evidence_follows_derived_operands_to_original_cells():
    growth = {"id": "growth", "inputs": [{"revision_id": "r", "source_id": "before"},
                                         {"revision_id": "r", "source_id": "after"}]}
    comparison = {"id": "comparison", "inputs": [{"calculation_id": "growth"},
                                                  {"revision_id": "r", "source_id": "target"}]}
    assert calculation_sources([growth, comparison], comparison) == {
        ("r", "before"), ("r", "after"), ("r", "target"),
    }


@pytest.mark.parametrize(("native_hidden", "table_page", "table_column", "table_box", "expected"), [
    (False, 1, 2, [11, 12, 29, 21], True),
    (True, 1, 2, [11, 12, 29, 21], False),
    (False, 2, 2, [11, 12, 29, 21], False),
    (False, 1, 1, [11, 12, 29, 21], False),
    (False, 1, 2, [30, 12, 39, 21], False),
])
def test_header_preview_requires_corroborated_native_text(native_hidden, table_page, table_column, table_box, expected):
    cell = {"row": 0, "column": 2, "bbox": [8, 8, 45, 27]}
    native_box = [11, 12, 30, 21]
    native = SimpleNamespace(page=1, raw_text="FY 2025", payload={
        "bbox": native_box, "attributes": {"hidden_layer": native_hidden,
                                           "spans": [{"bbox": native_box, "text": "FY 2025"}]},
    })
    table = SimpleNamespace(page=table_page, raw_text="FY 2025", payload={
        "bbox": table_box, "attributes": {"column_header": True, "row": 0, "column": table_column},
    })
    assert (evidence.corroborated_header_span("FY 2025", cell, 1, [native, table]) is native) is expected
