"""Recover a rectangular ruled grid from pixels, independently of model spans."""

import cv2
import numpy as np


def line_centers(projection, minimum):
    indexes = np.flatnonzero(projection >= minimum)
    return [int((group[0]+group[-1])//2) for group in np.split(indexes, np.where(np.diff(indexes) > 1)[0]+1)
            if group.size]


def ruled_cells(image, text_boxes):
    """Return one cell per input OCR box, an empty list for a conflicting grid, or None."""
    if not text_boxes or any(box is None for box in text_boxes):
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
        if w < 48 or h < 36 or not all(x-2 <= a < c <= x+w+2 and y-2 <= b < d <= y+h+2
                                      for a, b, c, d in text_boxes):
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
    assignments = []
    for box in text_boxes:
        a, b, c, d = box
        matches = [(row, col, rs, cs, bounds) for row, col, rs, cs, bounds in cells
                   if bounds[0]-2 <= a < c <= bounds[2]+2 and bounds[1]-2 <= b < d <= bounds[3]+2]
        if len(matches) != 1 or matches[0] in assignments:
            return []
        assignments.append(matches[0])
    return assignments if len(assignments) == len(cells) else []
