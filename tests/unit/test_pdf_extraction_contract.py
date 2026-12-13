import subprocess

import pytest

from app.schemas.extracted_pdf import Attempt, ExtractionRegion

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

def test_visual_crop_failure_retries_wider_context_with_same_source_scope():
    from app.extraction.service import materialize

    figure = (20, 20, 120, 120)
    record = ExtractionRegion(region_id="p:1", bbox=figure, status="blocked", reason="unverified")
    artifact = {"sha256": "a"*64}
    wider = dict(key="p:1", region="p:1", bbox=(0, 0, 145, 145), figure_bbox=figure, artifact=artifact)
    cropped = dict(wider, bbox=(10, 10, 130, 130), visual_wider_scope=wider)
    attempt = Attempt(tool="PaddleOCR-VL", status="extracted", scope_id="p:1", scope_bbox=cropped["bbox"])
    unverified_chart = {"kind": "chart_or_figure", "label": "visual_candidate", "bbox": figure,
                        "raw_text": "North 7", "supporting": True, "attributes": {
                            "input_scope_bbox": cropped["bbox"], "input_artifact_sha256": artifact["sha256"],
                        }}
    retry = materialize({"p:1": (attempt, [unverified_chart])}, {"p:1": record}, {"PaddleOCR-VL": [cropped]})
    assert retry["PaddleOCR-VL"][0]["bbox"] == wider["bbox"]
    assert retry["PaddleOCR-VL"][0]["figure_bbox"] == figure
    assert record.attempts[0].error == "visual_relationships_unverified"
    assert record.elements[0].supporting and record.elements[0].label == "visual_region_candidate"


def test_region_artifact_requires_same_pixel_grid_and_full_scope():
    from types import SimpleNamespace

    from app.extraction.service import choose_region_artifact
    from app.schemas.pdf_analysis import Artifact

    page_image = Artifact(
        name="p1-upright.png", width=300, height=400, size_bytes=20, sha256="a"*64,
        source_to_image=(2, 0, 0, 2, -1, -1), image_to_source=(.5, 0, 0, .5, .5, .5),
        operations=["render", "undo_pdf_rotation_90"],
    )
    cropped = Artifact(
        name="p1-r1-crop.png", width=120, height=160, size_bytes=10, sha256="b"*64,
        source_to_image=(2, 0, 0, 2, -19, -39), image_to_source=(.5, 0, 0, .5, 9.5, 19.5),
        operations=[*page_image.operations, "crop"],
    )
    page = SimpleNamespace(artifacts=[page_image, cropped])
    region = SimpleNamespace(crop=cropped.name)
    assert choose_region_artifact(page, region, page_image, (10, 20, 68, 98)) == cropped
    assert choose_region_artifact(page, region, page_image, (9, 20, 78, 98)) is None
    prepared = page_image.model_copy(update={"operations": ["deskew"]})
    assert choose_region_artifact(page, region, prepared, (10, 20, 68, 98)) is None

def test_table_recovery_attributes_only_the_target_area_and_preserves_cells():
    from app.extraction.service import materialize

    scope = (10, 10, 90, 70)
    full_page = dict(key="p:1:1", region="p:1", bbox=(0, 0, 400, 400), output_scope=scope, table_bbox=scope)
    cropped = dict(key="p:1:1", region="p:1", bbox=scope, full_page=full_page)
    record = ExtractionRegion(region_id="p:1", bbox=scope, status="failed", reason="raster_table_structure")
    records = {"p:1": record}
    empty = Attempt(tool="PP-StructureV3", status="empty", scope_id=cropped["key"])
    retry = materialize({cropped["key"]: (empty, [])}, records, {"PP-StructureV3": [cropped]})
    alternate = empty.model_copy(update={"tool": "Docling"})
    wide = materialize({cropped["key"]: (alternate, [])}, records, retry, fallback=True)
    assert wide == {"Docling": [full_page]}
    table = {
        "kind": "table", "bbox": scope, "attributes": {"captions": ["caption-1"]}, "cells": [
            {"kind": "text", "bbox": (10, 10, 90, 39), "raw_text": "Monthly totals",
             "attributes": {"row": 0, "column": 0, "column_span": 2, "column_header": True}},
            {"kind": "text", "bbox": (10, 40, 50, 70), "raw_text": "April",
             "attributes": {"row": 1, "column": 0}},
            {"kind": "text", "bbox": (51, 40, 90, 70), "raw_text": "-24.50",
             "attributes": {"row": 1, "column": 1}},
        ],
    }
    outside = {"kind": "text", "raw_text": "Other caption", "bbox": (200, 100, 300, 120)}
    caption = {"kind": "text", "label": "caption", "raw_text": "Monthly totals in units",
               "attributes": {"reference": "caption-1"}, "bbox": (10, 0, 90, 9)}
    success = alternate.model_copy(update={"status": "extracted", "scope_bbox": full_page["bbox"]})
    assert not materialize({cropped["key"]: (success, [outside, table, caption])}, records, wide, fallback=True)
    recovered, context = record.elements
    assert context.raw_text == caption["raw_text"] and context.supporting
    assert recovered.attributes["captions"] == ["caption-1"]
    assert recovered.bbox == scope
    assert recovered.cells[0].attributes == {"row": 0, "column": 0, "column_span": 2, "column_header": True}
    assert recovered.cells[2].raw_text == "-24.50"
    assert record.attempts[-1].scope_bbox == (0, 0, 400, 400)
