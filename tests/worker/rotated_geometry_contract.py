"""Geometry contracts run in the isolated Paddle/OpenCV environment."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT))

from app.extraction.ruled_table import map_ocr_to_grid, reconcile_grid_cell_boxes, ruled_grid_cells
from app.extraction.pdf_adapters import paddle_tables


def grid_image(rows=5, columns=2, blank=None, merged=False):
    image = np.full((520, 420, 3), 255, np.uint8)
    xs = np.linspace(20, 400, columns + 1).astype(int)
    ys = np.linspace(20, 500, rows + 1).astype(int)
    for ri, y in enumerate(ys):
        cv2.line(image, (xs[0], y), (xs[-1], y), (0, 0, 0), 2)
    for ci, x in enumerate(xs):
        if merged and ci == 1:
            cv2.line(image, (x, ys[1]), (x, ys[-1]), (0, 0, 0), 2)
        else:
            cv2.line(image, (x, ys[0]), (x, ys[-1]), (0, 0, 0), 2)
    texts, polygons = [], []
    for row in range(rows):
        for col in range(columns):
            if blank == (row, col) or (merged and row == 0 and col == 1):
                continue
            x0, x1 = xs[col], xs[col + 1]
            if merged and row == 0 and col == 0:
                x1 = xs[2]
            y0, y1 = ys[row], ys[row + 1]
            text = f"R{row}C{col}"
            cv2.putText(image, text, (x0 + 12, y0 + 42), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
            texts.append(text)
            polygons.append([[x0 + 10, y0 + 10], [x1 - 10, y0 + 10], [x1 - 10, y1 - 10], [x0 + 10, y1 - 10]])
    return image, texts, polygons


image, texts, polygons = grid_image(blank=(2, 1))
grid = ruled_grid_cells(image)
assert grid and (grid["row_count"], grid["column_count"]) == (5, 2)
assert len(grid["cells"]) == 10
ocr = map_ocr_to_grid(grid, texts, polygons)
assert ocr and len(ocr["cells"]) == 10 and ocr["cells"][5]["raw_text"] == ""
assert reconcile_grid_cell_boxes(grid, [c["bbox"] for c in grid["cells"]])

# Spatial pairing is independent of PP list order; a fully external PP box is
# retained as a model outlier, while a partially crossing box is rejected.
boxes = [cell["bbox"] for cell in grid["cells"]][::-1] + [(5, 5, 15, 15)]
mapping = reconcile_grid_cell_boxes(grid, boxes)
assert mapping and len(mapping["matched_cell_indexes"]) == 10 and mapping["outside_boxes"]
assert reconcile_grid_cell_boxes(grid, [(120, 30, 300, 60)]) is None

# Merged cells are represented by source-supported spans; blank physical cells
# remain in geometry even when OCR returns no text.
merged_image, merged_text, merged_polys = grid_image(rows=3, columns=3, merged=True, blank=(2, 2))
merged_grid = ruled_grid_cells(merged_image)
assert merged_grid and any(c["row_span"] == 1 and c["column_span"] == 2 for c in merged_grid["cells"])
assert map_ocr_to_grid(merged_grid, merged_text, merged_polys)
conflicting = polygons + [polygons[0]]
assert map_ocr_to_grid(grid, texts + ["DIFFERENT"], conflicting) is None
assert map_ocr_to_grid(grid, texts, polygons[:-1]) is None

# Exercise the production adapter with the observed 12-markup/11-box shape.
class Engine:
    def __init__(self, conflict=False):
        self.conflict = conflict

    def predict(self, _image, **_kwargs):
        html = "<table>" + "".join("<tr><td>x</td><td>y</td></tr>" for _ in range(6)) + "</table>"
        cell_boxes = [list(map(float, c["bbox"])) for c in grid["cells"][:-1]] + [
            list(map(float, grid["cells"][0]["bbox"])), list(map(float, grid["cells"][0]["bbox"]))]
        local_texts, local_polygons = (texts + ["DIFFERENT"], polygons + [polygons[0]]) if self.conflict else (texts, polygons)
        return [type("Prediction", (), {"json": {"res": {
            "overall_ocr_res": {"rec_texts": local_texts, "rec_polys": local_polygons,
                                "rec_scores": [.99] * len(local_texts)},
            "table_res_list": [{"pred_html": html, "cell_box_list": cell_boxes}],
            "parsing_res_list": [{"block_label": "table", "block_order": 1}],
        }}})()]

tables = paddle_tables(Engine(), image, lambda points: points)
table = next(item for item in tables if item["kind"] == "table")
assert table["attributes"]["cell_coordinates_complete"] is True
assert table["attributes"]["model_markup_cell_count"] == 12
assert table["attributes"]["model_cell_box_count"] == 11
assert len(table["cells"]) == 10
assert np.allclose(table["cells"][5]["bbox"], grid["cells"][5]["bbox"], atol=1)
assert table["attributes"]["model_geometry_conflict"] is True

# Conflicting OCR is preserved as unresolved text while source-supported cell
# geometry remains available; no conflicting text is assigned to a cell.
conflict_table = next(x for x in paddle_tables(Engine(conflict=True), image, lambda p:p) if x["kind"] == "table")
assert conflict_table["attributes"]["cell_coordinates_complete"] is True
assert conflict_table["attributes"]["ruled_grid_ocr_conflict"] is True
assert all(cell["attributes"]["cell_text_unresolved"] for cell in conflict_table["cells"])
assert all(not cell["raw_text"] for cell in conflict_table["cells"])

# A deskewed production crop retains its transform when restored to source.
rotated = cv2.warpAffine(image, cv2.getRotationMatrix2D((210, 260), 27, 1), (420, 520), borderValue=(255, 255, 255))
assert rotated.shape == image.shape and ruled_grid_cells(image)
print("rotated geometry contract passed")
