"""Conservative native proofs for simple vector grids and labelled column charts."""

import re
from decimal import Decimal

from app.extraction.pdf_adapters import element, rectangle


def contains(box, other, margin=0):
    return all(box[i] - margin <= other[i] and other[i+2] <= box[i+2] + margin for i in (0, 1))


def overlaps(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def numeric(value):
    return re.fullmatch(r"[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?", value)


def grid(box, paths, lines):
    across, down = {}, {}
    for path in paths:
        if path["fill"] is not None or path.get("dashes") not in (None, "[] 0"):
            return None
        for item in path["items"]:
            if item[0] != "l":
                return None
            a, b = item[1:]
            if abs(a.y-b.y) <= .1 and abs(a.x-b.x) > 1:
                key, extent, edges = round(a.y, 1), sorted((a.x, b.x)), across
            elif abs(a.x-b.x) <= .1 and abs(a.y-b.y) > 1:
                key, extent, edges = round(a.x, 1), sorted((a.y, b.y)), down
            else:
                return None
            if key in edges:
                return None
            edges[key] = extent
    ys, xs = sorted(across), sorted(down)
    if not (3 <= len(ys) <= 41 and 3 <= len(xs) <= 13):
        return None
    if any(abs(a-b) > .5 for extent in across.values() for a, b in zip(extent, (xs[0], xs[-1]))):
        return None
    if any(abs(a-b) > .5 for extent in down.values() for a, b in zip(extent, (ys[0], ys[-1]))):
        return None
    cells = []
    remaining = list(lines)
    for row, (y0, y1) in enumerate(zip(ys, ys[1:])):
        for column, (x0, x1) in enumerate(zip(xs, xs[1:])):
            matches = [line for line in remaining if contains((x0, y0, x1, y1), line["bbox"], .1)]
            if len(matches) != 1:
                return None
            line = matches[0]
            remaining.remove(line)
            value = line["raw_text"].strip()
            if bool(numeric(value)) != (row > 0 and column > 0):
                return None
            cells.append(element("text", rectangle(line["bbox"]), line["raw_text"], "native_grid_cell",
                                 row=row, column=column, row_span=1, column_span=1,
                                 column_header=row == 0, row_header=column == 0 and row > 0,
                                 grid_cell_bbox=[x0, y0, x1, y1]))
    if remaining:
        return None
    result = element("table", rectangle((xs[0], ys[0], xs[-1], ys[-1])), label="native_vector_grid",
                     cell_coordinates_complete=True)
    result["cells"] = cells
    return result


def chart(box, paths, lines, axis):
    marks, baselines = [], []
    for path in paths:
        items = path["items"]
        if len(items) != 1:
            return None
        if path["fill"] is not None and items[0][0] == "re":
            mark = tuple(path["rect"])
            if mark[2]-mark[0] < 4 or mark[3]-mark[1] < 4:
                return None
            marks.append((mark, path["fill"]))
        elif path["fill"] is None and items[0][0] == "l":
            a, b = items[0][1:]
            if abs(a.y-b.y) > .1:
                return None
            baselines.append((min(a.x,b.x), max(a.x,b.x), a.y))
        else:
            return None
    if not 2 <= len(marks) <= 32 or len(baselines) != 1 or len({m[1] for m in marks}) != 1:
        return None
    left, right, baseline = baselines[0]
    bars = sorted(mark for mark, _ in marks)
    if (any(abs(b[3]-baseline) > .5 or b[0] < left or b[2] > right for b in bars)
            or any(a[2] >= b[0] for a, b in zip(bars, bars[1:]))):
        return None
    rows, scales, seen = [], [], set()
    for bar in bars:
        aligned = [i for i, line in enumerate(lines) if bar[0] <= (line["bbox"][0]+line["bbox"][2])/2 <= bar[2]]
        labels = [i for i in aligned if 0 <= lines[i]["bbox"][1]-baseline <= 30]
        values = [i for i in aligned if 0 <= bar[1]-lines[i]["bbox"][3] <= 25]
        if len(labels) != 1 or len(values) != 1:
            return None
        label, value = (lines[i]["raw_text"].strip() for i in (labels[0], values[0]))
        if not re.search(r"[A-Za-z]", label) or not re.fullmatch(r"\d+(?:\.\d+)?", value) or Decimal(value) <= 0:
            return None
        seen.update((labels[0], values[0]))
        rows.append([label, value])
        scales.append((bar[3]-bar[1])/float(value))
    if (len(seen) != len(lines) or len({r[0].casefold() for r in rows}) != len(rows)
            or max(scales) > min(scales)*1.03):
        return None
    return element("chart_or_figure", rectangle(box), label="visual_candidate",
                   chart={"columns": ["Category", axis], "rows": rows}, native_vector_proof=True)


def native_regions(page, jobs, readings, drawings):
    # Keep image, annotation, rotated and complex-vector pages on the existing route.
    if not jobs or page.rotation or page.first_annot or page.first_widget or page.get_image_info() or len(drawings) > 2000:
        return []
    output = []
    for job in jobs:
        box = job["bbox"]
        is_chart = job["kind"] == "chart_or_figure"
        scope = (box[0]-3, box[1]-28, box[2]+3, box[3]+37) if is_chart else box
        # Reject stray legends, ticks or graphics beside a candidate chart as well.
        text_scope = (scope[0]-30, scope[1], scope[2]+30, scope[3]) if is_chart else scope
        lines = [line for line in readings if line["kind"] == "text" and overlaps(text_scope, line["bbox"])]
        paths = [drawing for drawing in drawings if overlaps(scope, drawing["rect"])]
        if (not lines or not paths or any(not contains(scope, p["rect"], .5) for p in paths)
                or any(line["attributes"]["hidden_layer"] or not contains(text_scope, line["bbox"])
                       or line["attributes"]["direction"][0] < .999
                       or abs(line["attributes"]["direction"][1]) > .01
                       or "\ufffd" in line["raw_text"] for line in lines)):
            continue
        if is_chart:
            axes = [line["raw_text"] for line in readings if line["kind"] == "text"
                    and not line["attributes"]["hidden_layer"]
                    and scope[1]-90 <= line["bbox"][3] < scope[1]
                    and re.fullmatch(r"[\w -]+\s+\([A-Za-z][A-Za-z -]{0,24}\)", line["raw_text"])]
            result = chart(box, paths, lines, axes[0]) if len(axes) == 1 else None
        else:
            result = grid(box, paths, lines)
        if result:
            result["attributes"]["native_region_id"] = job["id"]
            output.append(result)
    return output
