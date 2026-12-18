"""Geometry-only classification helpers for ambiguous vector regions."""

from math import atan2, cos, degrees, radians, sin

import pymupdf as fitz


def rotated_grid_angle(box, drawings):
    """Find intersecting, near-orthogonal ruled families at an arbitrary angle."""
    segments = []
    for drawing in drawings:
        for item in drawing.get("items", ()):
            if item[0] == "l":
                a, b = item[1:]
                dx, dy = b.x-a.x, b.y-a.y
                length = (dx*dx+dy*dy)**.5
                if length >= max(8, box.width*.08, box.height*.08):
                    segments.append((a, b, (degrees(atan2(dy, dx))+180) % 180))
            elif item[0] == "re" and drawing.get("color") is not None:
                rect = fitz.Rect(item[1])
                segments.extend((a, b, (degrees(atan2(b.y-a.y, b.x-a.x))+180) % 180)
                                for a, b in ((rect.tl, rect.tr), (rect.tr, rect.br),
                                             (rect.br, rect.bl), (rect.bl, rect.tl)))
    if len(segments) < 6:
        return None
    for first in (item[2] for item in segments):
        family_a = [item for item in segments if angle_distance(item[2], first) <= 4]
        second = (first+90) % 180
        family_b = [item for item in segments if angle_distance(item[2], second) <= 4]
        if len(family_a) < 3 or len(family_b) < 3:
            continue

        def offsets(family, angle):
            nx, ny = -sin(radians(angle)), cos(radians(angle))
            return {round(((a.x+b.x)/2)*nx+((a.y+b.y)/2)*ny, 1) for a, b, _ in family}

        if len(offsets(family_a, first)) < 3 or len(offsets(family_b, second)) < 3:
            continue
        crossings = sum(1 for a in family_a for b in family_b if segments_intersect(a[:2], b[:2]))
        if crossings >= 9:
            length_a = sum((a.x-b.x)**2+(a.y-b.y)**2 for a,b,_ in family_a)
            length_b = sum((a.x-b.x)**2+(a.y-b.y)**2 for a,b,_ in family_b)
            return round((first if length_a >= length_b else second) % 180, 2)
    return None


def angle_distance(left, right):
    delta = abs(left-right) % 180
    return min(delta, 180-delta)


def segments_intersect(first, second):
    (ax, ay), (bx, by) = first
    (cx, cy), (dx, dy) = second

    def orient(a, b, c):
        return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x)

    a, b = fitz.Point(ax, ay), fitz.Point(bx, by)
    c, d = fitz.Point(cx, cy), fitz.Point(dx, dy)
    return orient(a, b, c)*orient(a, b, d) <= 0 and orient(c, d, a)*orient(c, d, b) <= 0
