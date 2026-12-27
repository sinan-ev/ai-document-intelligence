import importlib.util

import pytest


def test_rotated_currency_review_reorders_tokens_but_requires_exact_currency_glyph():
    from app.reconstruction.document import verified_dual_ocr_text

    bbox = [20, 10, 32, 90]
    check = {"unit_id": "caption", "bbox": bbox, "result": "rotated_context_review",
             "orientation_correction_degrees": -90}
    tesseract = [{"bbox": [21, 61, 31, 88], "raw_text": "Figures in"},
                 {"bbox": [21, 12, 31, 50], "raw_text": "\u00a3000\u2019s"}]
    paddle = [dict(tesseract[1], raw_text="\u00a3000's"), tesseract[0]]
    attempt = {"scope_bbox": bbox, "input_artifact_sha256": "a" * 64, "status": "extracted"}
    retry = {"attempt": {**attempt, "tool": "Tesseract", "scope_id": "caption"}, "readings": tesseract,
             "paddle_review": {"attempt": {**attempt, "tool": "PaddleOCR", "scope_id": "caption:paddle"},
                               "readings": paddle}}

    assert verified_dual_ocr_text(check, retry) == "Figures in \u00a3000's"
    paddle[0]["raw_text"] = "E000's"
    assert verified_dual_ocr_text(check, retry) is None


def test_old_rotated_candidate_cannot_be_used_as_an_operand():
    from app.calculations.decimal_ops import VerificationError
    from app.generation.verdict import source_operand

    key = ("revision", "fact:amount")
    sources = {
        key: {"kind": "reported_fact", "payload": {"parent_table": "rotated", "attributes": {}}},
        ("revision", "unit:rotated"): {
            "payload": {"attributes": {"recovery_method": "rotated_table_region_extraction"}},
        },
    }

    with pytest.raises(VerificationError, match="rotated_table_operand_unverified"):
        source_operand(key, sources, {}, set())


def test_mixed_period_heading_needs_unique_pixel_boundary():
    if importlib.util.find_spec("cv2") is None:
        pytest.skip("requires the extraction worker's OpenCV environment")
    import numpy as np
    from app.extraction.ruled_table import split_mixed_period_headers

    image = np.full((90, 165, 3), 255, np.uint8)
    image[15:28, 11:103] = 0
    image[12:31, 117:153] = 0
    cells = [dict(row=0, column=2, row_span=1, column_span=3, bbox=(10, 5, 157, 40),
                  text="Prior year outturn and saving/(excess)"),
             *[dict(row=1, column=index, row_span=1, column_span=1, bbox=box, text="Total")
               for index, box in enumerate([(20, 42, 55, 52), (68, 42, 103, 52), (123, 42, 150, 52)], 2)]]

    left, right = split_mixed_period_headers(image, cells)[0]
    assert left[:2] == (2, 2) and right[:2] == (4, 1)
    assert left[2][2] == right[2][0]
    image[15:28, 103:117] = 0
    assert not split_mixed_period_headers(image, cells)


def test_caption_period_never_overrides_prior_or_comparative_columns():
    from app.reconstruction.document import rotated_caption_period

    caption = "Summary table, 2031-32, all figures in GBP millions"
    assert rotated_caption_period(caption, ["Estimate", "Total"]) == "2031-32"
    assert rotated_caption_period(caption, ["Prior year outturn", "Total"]) is None
    assert rotated_caption_period(caption, ["Unknown", "Total"]) is None


@pytest.mark.parametrize("edges, values", [((44, 85, 127), ("-72", "991", "3,120")),
                                           ((51, 104, 161), ("(46)", "84", "5,720"))])
@pytest.mark.parametrize("assigned", [0, 1, 2])
def test_merged_values_require_recurring_alignment_and_real_pixel_gutters(edges, values, assigned):
    if importlib.util.find_spec("cv2") is None:
        pytest.skip("requires the extraction worker's OpenCV environment")
    import numpy as np
    from app.extraction.ruled_table import split_merged_numeric_boxes

    def cell(row, col, text, box):
        return dict(row=row, column=col, row_span=1, column_span=1, text=text, bbox=box)

    image = np.full((80, 180, 3), 255, np.uint8)
    rows = [cell(r, c, str(11 + r + c), (edge - 16, r * 12, edge, r * 12 + 10))
            for r in range(3) for c, edge in enumerate(edges)]
    for edge in edges:
        image[52:61, edge - 16:edge - 2] = 0
    merged = cell(4, assigned, " ".join(values), (edges[0] - 17, 49, edges[-1], 65))

    split = split_merged_numeric_boxes(image, [*rows, merged])[len(rows)]
    assert [(column, text) for column, text, _ in split] == list(enumerate(values))
    assert all(a[2][2] == b[2][0] for a, b in zip(split, split[1:]))
    assert not split_merged_numeric_boxes(image, [*rows[:6], merged])
    assert not split_merged_numeric_boxes(image, [*rows, merged, cell(4, 1, "10", (70, 50, 85, 64))])
    image[52:61, edges[0] - 12:edges[0] + 18] = 0
    assert not split_merged_numeric_boxes(image, [*rows, merged])
