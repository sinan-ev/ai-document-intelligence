"""Regression tests for extraction region coverage and visual_outcome handling."""

from app.extraction.coverage import is_region_unresolved, summarize_extraction_coverage
from app.schemas.extracted_pdf import ExtractedPage, ExtractedPdf, ExtractionRegion


def _region_dict(region_id: str, **kwargs) -> dict:
    return ExtractionRegion(region_id=region_id, **kwargs).model_dump(mode="json")


def test_missing_visual_outcome_for_nonvisual_vs_visual_regions():
    """Omitted visual_outcome must not crash, and visual regions lacking it stay unresolved."""
    nonvisual_extracted = _region_dict(
        "doc:1:1",
        planned_tool="PaddleOCR",
        status="extracted",
        reason="vector_text_ocr_pending",
        bbox=(0.0, 0.0, 100.0, 20.0),
    )
    visual_missing_outcome = _region_dict(
        "doc:1:2",
        planned_tool="PaddleOCR-VL",
        status="extracted",
        reason="visual_inference_pending",
        bbox=(0.0, 25.0, 100.0, 80.0),
    )
    assert "visual_outcome" not in nonvisual_extracted
    assert "visual_outcome" not in visual_missing_outcome

    summary = summarize_extraction_coverage(
        [{"page_number": 1, "status": "partial", "regions": [nonvisual_extracted, visual_missing_outcome]}]
    )
    assert summary["pages"] == {"partial": 1}
    assert summary["visual_outcomes"] == {}
    assert [r["region_id"] for r in summary["unresolved_regions"]] == ["doc:1:2"]
    assert summary["unresolved_regions"][0]["visual_outcome"] is None


def test_explicit_null_visual_outcome():
    """Explicit null visual_outcome is handled safely for non-visual and visual regions."""
    nonvisual_null = {
        "region_id": "doc:1:1",
        "bbox": [0.0, 0.0, 50.0, 20.0],
        "planned_tool": "Docling",
        "status": "extracted",
        "reason": "vector_table_docling",
        "visual_outcome": None,
    }
    visual_null = {
        "region_id": "doc:1:2",
        "bbox": [0.0, 25.0, 80.0, 90.0],
        "planned_tool": "PaddleOCR-VL",
        "status": "extracted",
        "reason": "visual_inference_pending",
        "visual_outcome": None,
    }

    assert is_region_unresolved(nonvisual_null) is False
    assert is_region_unresolved(visual_null) is True
    summary = summarize_extraction_coverage(
        [{"page_number": 1, "status": "extracted", "regions": [nonvisual_null, visual_null]}]
    )
    assert [r["region_id"] for r in summary["unresolved_regions"]] == ["doc:1:2"]


def test_successfully_extracted_regions_are_not_marked_unresolved():
    """Extracted native and verified visual regions are counted cleanly with zero unresolved items."""
    page = ExtractedPage(
        page_id="a" * 32 + ":1",
        page_number=1,
        status="extracted",
        regions=[
            ExtractionRegion(
                region_id="doc:1:1",
                planned_tool="PyMuPDF",
                status="extracted",
                reason="verified_native_geometry",
            ),
            ExtractionRegion(
                region_id="doc:1:2",
                planned_tool="PaddleOCR-VL",
                status="extracted",
                reason="visual_inference_verified",
                visual_outcome="extracted",
            ),
        ],
    ).model_dump(mode="json")

    summary = summarize_extraction_coverage([page])
    assert summary["pages"] == {"extracted": 1}
    assert summary["visual_outcomes"] == {"extracted": 1}
    assert summary["unresolved_regions"] == []


def test_failed_blocked_and_unclassified_regions_are_preserved():
    """Failed, blocked, unclassified, unavailable, and deferred regions remain reported."""
    regions = [
        _region_dict(
            "doc:2:1",
            status="blocked",
            reason="unclassified_region",
            visual_outcome="unscheduled",
        ),
        _region_dict(
            "doc:2:2",
            planned_tool="PP-StructureV3",
            status="failed",
            reason="structured_table_missing",
        ),
        _region_dict(
            "doc:2:3",
            planned_tool="PaddleOCR-VL",
            status="blocked",
            reason="visual_insufficient_available_ram",
            visual_outcome="deferred",
        ),
        _region_dict(
            "doc:2:4",
            planned_tool="PaddleOCR",
            status="failed",
            reason="required_content_unresolved",
        ),
    ]
    summary = summarize_extraction_coverage(
        [{"page_number": 2, "status": "partial", "regions": regions}]
    )
    assert summary["pages"] == {"partial": 1}
    assert summary["visual_outcomes"] == {"unscheduled": 1, "deferred": 1}
    assert [r["region_id"] for r in summary["unresolved_regions"]] == [
        "doc:2:1",
        "doc:2:2",
        "doc:2:3",
        "doc:2:4",
    ]
    assert [r["reason"] for r in summary["unresolved_regions"]] == [
        "unclassified_region",
        "structured_table_missing",
        "visual_insufficient_available_ram",
        "required_content_unresolved",
    ]
