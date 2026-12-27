"""Recover a rectangular ruled grid from pixels, independently of model spans."""

import re
from collections import Counter, defaultdict
from statistics import median

import cv2
import numpy as np

from app.extraction.image_geometry import bounding_box


NUMBER = re.compile(r"[+\-\u2212]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\)")


def split_merged_numeric_boxes(image, cells):
    """Split multi-number observations only at image gutters supported by other rows.

    A split creates cell candidates. Each rotated cell still requires independent
    OCR on its own source polygon before its value can be admitted.
    """
    right_edges = defaultdict(dict)
    occupied = defaultdict(Counter)
    for cell in cells:
        row, col, box = cell["row"], cell["column"], cell["bbox"]
        for covered in range(row, row + cell["row_span"]):
            occupied[covered].update(range(col, col + cell["column_span"]))
        text = cell["text"].strip()
        if (box and cell["row_span"] == cell["column_span"] == 1
                and (NUMBER.fullmatch(text) or text in {"-", "\u2013", "\u2014", "\u2212"})):
            right_edges[col][row] = box[2]
    stable = {col: median(edges.values()) for col, edges in right_edges.items()
              if len(edges) >= 3 and max(edges.values()) - min(edges.values()) <= 12}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    recovered = {}
    height, width = gray.shape
    for index, cell in enumerate(cells):
        row, assigned, box = cell["row"], cell["column"], cell["bbox"]
        parts = cell["text"].split()
        if (box is None or not 2 <= len(parts) <= 8 or cell["row_span"] != 1
                or cell["column_span"] != 1 or not all(NUMBER.fullmatch(part) for part in parts)):
            continue
        x0, y0, x1, y1 = map(round, box)
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            continue
        # A collapsed observation can be assigned to any one of the columns it covers.
        # Rebind only when recurring right edges and unoccupied slots imply one span.
        spans = []
        for first in range(max(0, assigned - len(parts) + 1), assigned + 1):
            columns = range(first, first + len(parts))
            if (any(col not in stable or occupied[row][col] > int(col == assigned) for col in columns)
                    or abs(x1 - stable[columns[-1]]) > 12
                    or (first - 1 in stable and x0 < stable[first - 1] - 3)):
                continue
            spans.append(columns)
        if len(spans) != 1:
            continue
        columns, = spans
        _, ink = cv2.threshold(gray[y0:y1, x0:x1], 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        blank = ~np.any(ink, axis=0)
        cuts = [x0]
        for col in columns[:-1]:
            edge, following = stable[col], stable[col + 1]
            spread = following - edge
            if spread < 12:
                break
            low = max(cuts[-1] + 4, round(edge - min(10, spread * .15)))
            high = min(x1 - 4, round(edge + min(14, spread * .22)))
            runs = [position for position in range(low, high + 1)
                    if np.all(blank[position - x0 - 1:position - x0 + 2])]
            if not runs:
                break
            cuts.append(min(runs, key=lambda position: abs(position - edge)))
        if len(cuts) != len(parts):
            continue
        cuts.append(x1)
        if any(not np.any(ink[:, left-x0:right-x0]) for left, right in zip(cuts, cuts[1:])):
            continue
        recovered[index] = [(col, text, (left, y0, right, y1))
                            for col, text, left, right in zip(columns, parts, cuts[:-1], cuts[1:], strict=True)]
    return recovered


def split_mixed_period_headers(image, cells):
    """Separate a combined comparison/prior header only where its ink proves a gutter."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    splits = {}
    for index, cell in enumerate(cells):
        text, box = cell["text"].casefold(), cell["bbox"]
        if (not box or cell["column_span"] < 2 or "prior year" not in text
                or not re.search(r"\b(?:saving|variance|excess)\b", text)):
            continue
        start, end = cell["column"], cell["column"] + cell["column_span"]
        x0, y0, x1, y1 = map(round, box)
        if not (0 <= x0 < x1 <= gray.shape[1] and 0 <= y0 < y1 <= gray.shape[0]):
            continue
        _, ink = cv2.threshold(gray[y0:y1, x0:x1], 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        blank = ~np.any(ink, axis=0)
        candidates = []
        for boundary in range(start + 1, end):
            left = [e["bbox"][2] for e in cells if e["bbox"] and e["column"] == boundary - 1
                    and e["column_span"] == 1 and e["row"] == cell["row"] + cell["row_span"]]
            right = [e["bbox"][0] for e in cells if e["bbox"] and e["column"] == boundary
                     and e["column_span"] == 1 and e["row"] == cell["row"] + cell["row_span"]]
            if len(left) != 1 or len(right) != 1:
                continue
            lo, hi = max(x0 + 12, round(left[0]) - 5), min(x1 - 12, round(right[0]) + 2)
            clear = [x for x in range(lo, hi+1) if np.all(blank[x-x0-1:x-x0+2])
                     and np.any(ink[:, :x-x0]) and np.any(ink[:, x-x0:])]
            if clear:
                candidates.append((boundary, clear[len(clear)//2]))
        if len(candidates) == 1:
            boundary, cut = candidates[0]
            splits[index] = [(start, boundary-start, (x0, y0, cut, y1)),
                             (boundary, end-boundary, (cut, y0, x1, y1))]
    return splits


def line_centers(projection, minimum):
    indexes = np.flatnonzero(projection >= minimum)
    return [int((group[0]+group[-1])//2) for group in np.split(indexes, np.where(np.diff(indexes) > 1)[0]+1)
            if group.size]


def ruled_grid_cells(image):
    """Return source-independent cell geometry only when pixels prove one ruled grid.

    Blank cells are retained. Spans are inferred only where an internal rule is
    absent across the complete shared edge; partially missing rules are ambiguous.
    """
    if image is None or not getattr(image, "size", 0):
        return None
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, width//9)), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(12, height//9), 1), np.uint8))
    contours, _ = cv2.findContours(cv2.bitwise_or(horizontal, vertical), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 48 or h < 36:
            continue
        xs = line_centers(np.count_nonzero(vertical[y:y+h, x:x+w], axis=0), int(h*.2))
        ys = line_centers(np.count_nonzero(horizontal[y:y+h, x:x+w], axis=1), int(w*.2))
        if len(xs) >= 3 and len(ys) >= 3:
            candidates.append(([i+x for i in xs], [i+y for i in ys]))
    if len(candidates) != 1:
        return None
    xs, ys = candidates[0]
    nr, nc = len(ys)-1, len(xs)-1
    if nr*nc > 4096 or min(np.diff(xs)) < 8 or min(np.diff(ys)) < 8:
        return None

    def coverage(mask, edge, start, end):
        strip = mask[start+2:end-2, max(0, edge-2):edge+3]
        return float(np.mean(np.any(strip, axis=1)))

    # Require intact outer borders before using missing interior rules as evidence.
    if (any(coverage(vertical, x, ys[0], ys[-1]) < .85 for x in (xs[0], xs[-1]))
            or any(coverage(horizontal.T, y, xs[0], xs[-1]) < .85 for y in (ys[0], ys[-1]))):
        return None
    components = {(row, col): {(row, col)} for row in range(nr) for col in range(nc)}

    def join(left, right, fraction):
        if .1 < fraction < .85:
            return False
        if fraction <= .1:
            merged = components[left] | components[right]
            for tile in merged:
                components[tile] = merged
        return True

    for row, (top, bottom) in enumerate(zip(ys, ys[1:])):
        for col, (left, right) in enumerate(zip(xs, xs[1:])):
            if col and not join((row, col-1), (row, col), coverage(vertical, left, top, bottom)):
                return []
            if row and not join((row-1, col), (row, col), coverage(horizontal.T, top, left, right)):
                return []

    cells = []
    for group in {frozenset(group) for group in components.values()}:
        top, left = min(r for r, _ in group), min(c for _, c in group)
        bottom, right = max(r for r, _ in group)+1, max(c for _, c in group)+1
        if len(group) != (bottom-top)*(right-left):
            return []
        cells.append((top, left, bottom-top, right-left, (xs[left], ys[top], xs[right], ys[bottom])))
    return {"row_count": nr, "column_count": nc,
            "cells": [dict(row=row, column=col, row_span=rs, column_span=cs, bbox=box)
                      for row, col, rs, cs, box in sorted(cells, key=lambda item: (item[0], item[1]))]}


def map_ocr_to_grid(grid, texts, polygons):
    """Assign OCR polygons to ruled cells by containment; return None on ambiguity."""
    if grid is None or len(texts) != len(polygons):
        return None
    cells = [dict(cell, raw_text="", _readings=[]) for cell in grid["cells"]]
    extents = (min(cell["bbox"][0] for cell in cells), min(cell["bbox"][1] for cell in cells),
               max(cell["bbox"][2] for cell in cells), max(cell["bbox"][3] for cell in cells))
    outside = []
    accepted_readings = []
    for index, (text, polygon) in enumerate(zip(texts, polygons, strict=True)):
        if not str(text or "").strip() or not polygon:
            return None
        box = bounding_box(polygon)
        if not box or box[2] <= box[0] or box[3] <= box[1]:
            return None
        box_area = (box[2]-box[0])*(box[3]-box[1])
        # Overlapping OCR boxes with different text are conflicting readings,
        # even if their centers happen to fall in the same physical cell.
        for old_box, old_text in accepted_readings:
            overlap = max(0, min(box[2], old_box[2])-max(box[0], old_box[0])) * \
                      max(0, min(box[3], old_box[3])-max(box[1], old_box[1]))
            old_area = (old_box[2]-old_box[0])*(old_box[3]-old_box[1])
            if overlap / max(1, min(box_area, old_area)) >= .5 and str(text).strip() != old_text:
                return None
        accepted_readings.append((box, str(text).strip()))
        overlaps = []
        matches = []
        for cell_index, cell in enumerate(cells):
            x0,y0,x1,y1 = cell["bbox"]
            intersection = max(0,min(box[2],x1)-max(box[0],x0))*max(0,min(box[3],y1)-max(box[1],y0))
            fraction = intersection/box_area
            if fraction > .08:
                overlaps.append(cell_index)
            if fraction >= .80 and x0-1 <= (box[0]+box[2])/2 <= x1+1 and y0-1 <= (box[1]+box[3])/2 <= y1+1:
                matches.append(cell_index)
        if len(matches) == 1:
            cells[matches[0]]["_readings"].append((box[1],box[0],str(text).strip()))
        elif overlaps:
            return None
        elif box[2] <= extents[0] or box[0] >= extents[2] or box[3] <= extents[1] or box[1] >= extents[3]:
            outside.append(index)
        else:
            return None
    for cell in cells:
        readings = sorted(cell.pop("_readings"))
        cell["reading_count"] = len(readings)
        cell["raw_text"] = " ".join(text for _,_,text in readings)
    return {"cells": cells, "outside_reading_indexes": outside}


def reconcile_grid_cell_boxes(grid, boxes):
    """Spatially bind PP boxes to grid cells; allow only boxes wholly outside the grid."""
    if grid is None:
        return None
    cells = grid["cells"]
    extents = (min(c["bbox"][0] for c in cells), min(c["bbox"][1] for c in cells),
               max(c["bbox"][2] for c in cells), max(c["bbox"][3] for c in cells))
    matched = set()
    outside = []
    for box in boxes:
        if len(box) != 4:
            return None
        x0,y0,x1,y1 = map(float,box)
        if x1 <= x0 or y1 <= y0:
            return None
        area=(x1-x0)*(y1-y0)
        candidates=[]
        overlaps=[]
        for index,cell in enumerate(cells):
            a,b,c,d=cell["bbox"]
            inter=max(0,min(x1,c)-max(x0,a))*max(0,min(y1,d)-max(y0,b))
            fraction=inter/area
            if fraction>.08:
                overlaps.append(index)
            if fraction>=.80 and a-2<=(x0+x1)/2<=c+2 and b-2<=(y0+y1)/2<=d+2:
                candidates.append(index)
        if len(candidates)==1 and candidates[0] not in matched:
            matched.add(candidates[0])
        elif not overlaps and (x1<=extents[0] or x0>=extents[2] or y1<=extents[1] or y0>=extents[3]):
            outside.append(tuple(round(v,2) for v in (x0,y0,x1,y1)))
        else:
            return None
    return {"matched_cell_indexes": sorted(matched), "outside_boxes": outside}


def ruled_cells(image, text_boxes):
    """Map every OCR box to a unique ruled cell; reject blanks or ambiguity."""
    if not text_boxes or any(box is None for box in text_boxes):
        return None
    grid = ruled_grid_cells(image)
    if grid is None or grid == []:
        return grid
    cells = [(item["row"], item["column"], item["row_span"], item["column_span"], item["bbox"])
             for item in grid["cells"]]
    assignments = []
    for box in text_boxes:
        a, b, c, d = box
        matches = [(row, col, rs, cs, bounds) for row, col, rs, cs, bounds in cells
                   if bounds[0]-2 <= a < c <= bounds[2]+2 and bounds[1]-2 <= b < d <= bounds[3]+2]
        if len(matches) != 1 or matches[0] in assignments:
            return []
        assignments.append(matches[0])
    return assignments if len(assignments) == len(cells) else []
