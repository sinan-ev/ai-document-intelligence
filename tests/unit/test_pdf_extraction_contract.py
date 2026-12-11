import subprocess

import pytest

from app.core.exceptions import ExtractionError
from app.extraction.service import area, intersection, run_extraction_worker, subtract, table_geometry_error


def test_raster_partition_preserves_uncovered_area_without_overlap():
    original = (0, 0, 100, 80)
    table = (20, 20, 80, 55)
    slices = subtract(original, table)
    assert sum(map(area, slices)) + area(table) == area(original)
    assert all(intersection(chunk, table) is None for chunk in slices)
    assert all(intersection(left, right) is None for i, left in enumerate(slices) for right in slices[i+1:])


def test_extraction_worker_timeout_is_sanitized(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "test-secret")

    def fail(command, **options):
        assert "GROQ_API_KEY" not in options["env"]
        assert options["cwd"] == tmp_path
        assert options["timeout"] == 1
        raise subprocess.TimeoutExpired(command, 1, stderr=b"private material")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(ExtractionError, match="^extraction_worker_timeout$"):
        run_extraction_worker("PyMuPDF", tmp_path, [], "0"*64, 1)


def test_reported_columns_must_agree_with_cell_positions():
    table = {"bbox": (0,0,30,20), "cells": [
        {"bbox": (0,0,10,10), "attributes": {"row": 0, "column": 0}},
        {"bbox": (10,0,20,10), "attributes": {"row": 0, "column": 1}},
        {"bbox": (10,10,20,20), "attributes": {"row": 1, "column": 0}},
        {"bbox": (0,10,10,20), "attributes": {"row": 1, "column": 1}},
    ]}
    assert table_geometry_error(table) == "table_column_order_conflicts_with_source"
    table["cells"][-2]["attributes"]["column"] = 1
    table["cells"][-1]["attributes"]["column"] = 0
    assert table_geometry_error(table) is None
