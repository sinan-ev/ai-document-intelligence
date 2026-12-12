"""Coordinate transforms shared by crop preparation, routing and image readers."""

from math import ceil, floor


def bounding_box(points):
    xs, ys = zip(*points, strict=True)
    return [min(xs), min(ys), max(xs), max(ys)]


def rectangle(box):
    x0, y0, x1, y1 = box
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def transformed(points, mapping):
    a, b, c, d, e, f = mapping
    return [(a*x+c*y+e, b*x+d*y+f) for x, y in points]


def pixel_bounds(scope, artifact):
    xmin, ymin, xmax, ymax = bounding_box(transformed(rectangle(scope), artifact["source_to_image"]))
    return (max(0, floor(xmin)), max(0, floor(ymin)),
            min(artifact["width"], ceil(xmax)), min(artifact["height"], ceil(ymax)))
