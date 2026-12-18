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


def test_vector_only_page_schedules_bounded_ocr_probes_and_preserves_ambiguous_graphics():
    from types import SimpleNamespace

    from app.extraction.service import plan_jobs
    from app.schemas.pdf_analysis import Artifact, PageAnalysis

    bounds = (0, 0, 100, 80)
    matrix = (1, 0, 0, 1, 0, 0)
    page = PageAnalysis(page_index=0, page_number=1, page_id="p:1", status="analyzed", content="unknown",
                        source_box=bounds, ink_fraction=.08, duration_ms=1, artifacts=[Artifact(
                            name="p1-raw.png", sha256="a"*64, size_bytes=100, width=100, height=80,
                            source_to_image=matrix, image_to_source=matrix, operations=["render"],
                        )], regions=[dict(region_id="p:1:1", bbox=(10, 10, 90, 60), kind="unknown", inferred=True,
                                          visual_classification="ambiguous", uncertainty=[], plan=dict(
                                              primary=None, reason="unclassified graphics", capabilities=[],
                                              availability="blocked"))])
    pages, jobs = plan_jobs(SimpleNamespace(pages=[page]))
    assert any(job["region"] == "p:1:vector-text" and job["bbox"] != bounds for job in jobs["PaddleOCR"])
    assert any(job["region"] == "p:1:1" and job["bbox"] == (10, 10, 90, 60) for job in jobs["PaddleOCR"])
    graphic = pages[page.page_id]["p:1:1"]
    assert graphic.status == "failed" and graphic.reason == "unknown_region_classification_probe"
    assert graphic.elements[0].bbox == (10, 10, 90, 60)


def test_unknown_region_classifier_preserves_decorative_and_already_covered_regions():
    from types import SimpleNamespace

    from app.extraction.service import classify_unknown_region

    page = SimpleNamespace(source_box=(0, 0, 100, 100), regions=[])
    unknown = SimpleNamespace(bbox=(10, 10, 40, 40), visual_classification="decorative")
    assert classify_unknown_region(page, unknown, probe_count=0) == ("preserved", "decorative_region")
    page.regions = [SimpleNamespace(kind="text", bbox=(10, 10, 40, 40))]
    unknown.visual_classification = "ambiguous"
    assert classify_unknown_region(page, unknown, probe_count=0) == (
        "preserved", "unknown_region_covered_by_source_text")


def test_unknown_region_classifier_blocks_ambiguous_unbounded_or_over_budget_regions():
    from types import SimpleNamespace

    from app.extraction.service import UNKNOWN_REGION_PROBE_LIMIT, classify_unknown_region

    page = SimpleNamespace(source_box=(0, 0, 100, 100), regions=[])
    wide = SimpleNamespace(bbox=(1, 1, 99, 99), visual_classification="ambiguous")
    assert classify_unknown_region(page, wide, probe_count=0)[0] == "blocked"
    small = SimpleNamespace(bbox=(10, 10, 30, 30), visual_classification="ambiguous")
    assert classify_unknown_region(page, small, probe_count=UNKNOWN_REGION_PROBE_LIMIT)[0] == "blocked"


def test_unknown_region_probe_without_authenticated_image_stays_unresolved():
    from types import SimpleNamespace
    from app.extraction.service import plan_jobs
    from app.schemas.pdf_analysis import PageAnalysis

    page = PageAnalysis(page_index=0, page_number=1, page_id="p:1", status="analyzed", content="native_text",
                        native_characters=80, source_box=(0, 0, 100, 100), duration_ms=1,
                        regions=[dict(region_id="p:1:r1", bbox=(10, 10, 40, 40), kind="unknown", inferred=True,
                            visual_classification="ambiguous", uncertainty=[],
                            plan=dict(primary=None, reason="ambiguous", capabilities=["region_review"],
                                      availability="blocked"))])
    pages, jobs = plan_jobs(SimpleNamespace(pages=[page]))
    record = pages[page.page_id]["p:1:r1"]
    assert not jobs.get("PaddleOCR")
    assert record.status == "failed" and record.reason == "required_image_unavailable"


def test_unknown_region_ocr_probe_gets_one_independent_retry_and_requires_agreement():
    from app.extraction.service import materialize, unknown_probe_agreement

    scope = (10, 10, 60, 30)
    job = {"key": "p:1:unknown:1", "region": "p:1:unknown", "bbox": scope,
           "artifact": {"sha256": "a" * 64}, "unknown_region_probe": True}
    record = ExtractionRegion(region_id="p:1:unknown", bbox=scope, status="failed",
                              reason="unknown_region_classification_probe")
    paddle = Attempt(tool="PaddleOCR", status="extracted", scope_id=job["key"], scope_bbox=scope,
                     input_artifact_sha256="a" * 64, version="synthetic")
    line = {"kind": "text", "label": "ocr_line", "bbox": scope, "raw_text": "Total expenditure"}
    retry = materialize({job["key"]: (paddle, [line])}, {record.region_id: record},
                        {"PaddleOCR": [job]})
    assert [item["key"] for item in retry["Tesseract"]] == [job["key"]]
    tesseract = Attempt(tool="Tesseract", status="extracted", scope_id=job["key"], scope_bbox=scope,
                        input_artifact_sha256="a" * 64, version="synthetic")
    materialize({job["key"]: (tesseract, [line])}, {record.region_id: record},
                retry, fallback=True)
    materialize({job["key"]: (tesseract, [line])}, {record.region_id: record},
                retry, fallback=True)
    assert len(record.attempts) == 2 and len(record.elements) == 2
    assert unknown_probe_agreement(record.elements)

    conflict = line | {"raw_text": "Total revenue"}
    record.elements.append(type(record.elements[-1]).model_validate(
        dict(conflict, element_id="p:1:unknown:1:Tesseract:conflict")))
    assert not unknown_probe_agreement(record.elements)


def test_rotated_ruled_grid_is_dynamically_classified_with_orientation():
    import math
    import pymupdf as fitz

    from app.preprocessing.visual_geometry import rotated_grid_angle

    angle = math.radians(27)
    cosine, sine = math.cos(angle), math.sin(angle)
    center_x, center_y = 150, 100
    drawings = []
    def drawing(first, second):
        rect = fitz.Rect(min(first.x, second.x), min(first.y, second.y),
                         max(first.x, second.x), max(first.y, second.y))
        return {"rect": rect, "items": [("l", first, second)], "fill": None, "color": (0, 0, 0)}
    for y in (-35, -10, 15, 40):
        first = fitz.Point(center_x-cosine*60-sine*y, center_y-sine*60+cosine*y)
        second = fitz.Point(center_x+cosine*60-sine*y, center_y+sine*60+cosine*y)
        drawings.append(drawing(first, second))
    for x in (-60, -30, 0, 30, 60):
        first = fitz.Point(center_x+cosine*x+sine*35, center_y+sine*x-cosine*35)
        second = fitz.Point(center_x+cosine*x-sine*40, center_y+sine*x+cosine*40)
        drawings.append(drawing(first, second))
    detected = rotated_grid_angle(fitz.Rect(66, 29, 232, 175), drawings)
    assert detected is not None
    assert abs(detected - 27) < 1


def test_detected_rotated_table_routes_to_structured_extractor_with_correction():
    from types import SimpleNamespace

    from app.extraction.service import plan_jobs
    from app.schemas.pdf_analysis import Artifact, PageAnalysis

    bounds, matrix = (0, 0, 100, 100), (1, 0, 0, 1, 0, 0)
    region = dict(region_id="p:1:r1", bbox=(20, 20, 80, 80), kind="table", inferred=True,
                  uncertainty=["rotated_vector_grid_candidate"], rotation_degrees=27.0,
                  plan=dict(primary="PP-StructureV3", alternative="Docling", reason="rotated table",
                            capabilities=["table_structure"], availability="verified_synthetic"))
    page = PageAnalysis(page_index=0, page_number=1, page_id="p:1", status="analyzed", content="native_text",
                        native_characters=40, source_box=bounds, duration_ms=1,
                        artifacts=[Artifact(name="p1-raw.png", sha256="a"*64, size_bytes=100,
                            width=100, height=100, source_to_image=matrix, image_to_source=matrix,
                            operations=["render"])], regions=[region])
    _, jobs = plan_jobs(SimpleNamespace(pages=[page]))
    job, = jobs["PP-StructureV3"]
    assert job["table_bbox"] == region["bbox"]
    assert job["orientation_correction_degrees"] == 27.0


def test_extraction_worker_timeout_is_sanitized(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "test-secret")

    def fail(command, **options):
        assert "GROQ_API_KEY" not in options["env"]
        assert options["cwd"] == tmp_path
        assert options["timeout"] == 1
        return -1, b"private material", True

    monkeypatch.setattr("app.extraction.service.run_worker_subprocess", fail)
    with pytest.raises(ExtractionError, match="^extraction_worker_timeout$"):
        run_extraction_worker("PyMuPDF", tmp_path, [], "0"*64, 1)


def test_cardinal_table_retry_requires_agreement_of_both_axes():
    from app.extraction.service import cardinal_table_correction, rotated_table_alternates, rotated_table_jobs
    from app.schemas.extracted_pdf import SourceElement

    cells = []
    for row in range(4):
        for column in range(3):
            x, y = 12 * row, 120 - 24 * column
            cells.append(SourceElement(element_id=f"{row}:{column}", kind="text", bbox=(x, y, x+8, y+18),
                                       attributes={"row": row, "column": column, "row_span": 1, "column_span": 1}))
    table = SourceElement(element_id="table", kind="table", cells=cells, supporting=True)
    assert cardinal_table_correction(table) == -90
    record = ExtractionRegion(region_id="region", status="failed", reason="raster_table_structure", elements=[table],
                              uncertainty=["table_column_order_conflicts_with_source"])
    records = {"region": record}
    planned = {"region": "region", "key": "job", "orientation_correction_degrees": 90,
               "artifact": {"sha256": "a" * 64}, "bbox": (0, 0, 100, 200)}
    recovery = rotated_table_jobs(records, {"PP-StructureV3": [planned]})
    retry, = recovery["PP-StructureV3"]
    assert retry["orientation_correction_degrees"] == -90
    assert not rotated_table_jobs(records, recovery)
    alternate, = rotated_table_alternates(records, recovery)["Docling"]
    assert alternate == {**retry, "key": retry["key"] + ":alternate"}
    record.elements = [table.model_copy(update={"supporting": False})]
    assert not rotated_table_alternates(records, recovery)
    for cell in cells:
        cell.attributes["row"] = 3-cell.attributes["row"]
    assert cardinal_table_correction(table) is None


def test_unknown_probe_recognizes_segmentation_but_does_not_admit_disagreement():
    from app.extraction.service import unknown_probe_agreement
    from app.schemas.extracted_pdf import SourceElement

    def line(engine, index, text, box):
        return SourceElement(element_id=f"region:{engine}:{index}", kind="text", label="ocr_line",
                             raw_text=text, bbox=box)

    reads = [line("PaddleOCR", 1, "Cash balance", (0, 0, 80, 12)),
             line("Tesseract", 1, "Cash", (0, 1, 30, 11)),
             line("Tesseract", 2, "balance", (35, 1, 80, 11))]
    assert unknown_probe_agreement(reads)
    conflicting = [item.model_copy(deep=True, update={"attributes": {}, "supporting": False}) for item in reads]
    conflicting[2].raw_text = "variance"
    assert not unknown_probe_agreement(conflicting)
    assert all(not item.attributes and not item.supporting for item in conflicting)
    reverse = [line("Tesseract", 1, "Cash balance", (0, 0, 80, 12)),
               line("PaddleOCR", 1, "Cash", (0, 1, 30, 11)),
               line("PaddleOCR", 2, "balance", (35, 1, 80, 11))]
    assert unknown_probe_agreement(reverse)
    assert not reverse[0].supporting and all(item.supporting for item in reverse[1:])


def test_worker_failure_diagnostic_is_bounded_and_omits_exception_text():
    from app.extraction.service import WORKER_DIAGNOSTIC_BYTES, sanitized_worker_diagnostic

    tail = (b"noise: secret=never-log\n  File \"C:\\private\\pdf_worker.py\", line 91, in run\n"
            b"PPStructureError: document text and credentials are private\n")
    result = sanitized_worker_diagnostic(tail[-WORKER_DIAGNOSTIC_BYTES:])
    assert result == {"exception_type": "PPStructureError", "site": {"file": "pdf_worker.py", "line": 91}}
    assert "private" not in repr(result) and "secret" not in repr(result)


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


def test_rotated_grid_geometry_contract_in_isolated_extraction_environment():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    interpreter = root / ".venv-paddle" / "Scripts" / "python.exe"
    script = root / "tests" / "worker" / "rotated_geometry_contract.py"
    assert interpreter.is_file() and script.is_file()
    subprocess.run([str(interpreter), "-I", str(script), str(root)], check=True, timeout=35,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)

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
