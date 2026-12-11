"""Render one original page and optionally mark an exact source box."""

from hashlib import sha256
import json
from math import isfinite, sqrt
import sys

import fitz


def render(data, page_number, box):
    with fitz.open(stream=data, filetype="pdf") as document:
        page = document[page_number - 1]
        bounds = page.rect
        scale = min(2, 1400 / max(bounds.width, bounds.height), sqrt(1_500_000 / bounds.get_area()))
        matrix = fitz.Matrix(scale, scale)
        pixmap = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB, alpha=False)
        if box is not None:
            if len(box) != 4 or not all(isfinite(value) for value in box):
                raise ValueError("Invalid source box")
            rotated = fitz.Rect(box) * page.rotation_matrix
            if rotated.is_empty or not bounds.contains(rotated):
                raise ValueError("Source box is outside the page")
            mark = (rotated * matrix).irect & pixmap.irect
            x0, y0, x1, y1 = mark
            for rect in ((x0, y0, x1, min(y0+2, y1)), (x0, max(y1-2, y0), x1, y1),
                         (x0, y0, min(x0+2, x1), y1), (max(x1-2, x0), y0, x1, y1)):
                pixmap.set_rect(rect, (217, 47, 36))
        return pixmap.tobytes("png")


if __name__ == "__main__":
    fingerprint, number, box, limit = sys.argv[1:]
    data = sys.stdin.buffer.read(int(limit) + 1)
    if len(data) > int(limit) or sha256(data).hexdigest() != fingerprint or int(number) < 1:
        raise SystemExit(1)
    sys.stdout.buffer.write(render(data, int(number), json.loads(box)))
