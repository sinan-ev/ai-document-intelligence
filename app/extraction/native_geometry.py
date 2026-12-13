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


def grouped_columns(box, paths, lines, readings, drawings):
    bars = sorted((tuple(p["rect"]), p["fill"]) for p in paths
                  if p["fill"] is not None and len(p["items"]) == 1 and p["items"][0][0] == "re")
    other = [p for p in paths if p["fill"] is None]
    if (not 4 <= len(bars) <= 32 or len(bars) + len(other) != len(paths) or len(other) != 1
            or len(other[0]["items"]) != 1 or other[0]["items"][0][0] != "l"):
        return None
    _, first, last = other[0]["items"][0]
    baseline = first.y
    if abs(baseline-last.y) > .1:
        return None
    left, right = sorted((first.x, last.x))
    colors = tuple(dict.fromkeys(color for _, color in bars))
    width = len(colors)
    if not 2 <= width <= 4 or len(bars) % width or len(bars) < width * 2:
        return None
    groups = [bars[i:i+width] for i in range(0, len(bars), width)]
    space = [b[0][0]-a[0][2] for a, b in zip(bars, bars[1:])]
    inner = [gap for n, gap in enumerate(space, 1) if n % width]
    outer = [gap for n, gap in enumerate(space, 1) if not n % width]
    if (min(inner) <= 0 or min(outer) <= max(inner)*1.5
            or any(tuple(c for _, c in group) != colors for group in groups)
            or any(b[0] < left or b[2] > right or abs(b[3]-baseline) > .5 or b[3]-b[1] < 4
                   for b, _ in bars)):
        return None

    def center(line, axis):
        return (line["bbox"][axis]+line["bbox"][axis+2])/2

    legend = []
    for color in colors:
        swatches = [tuple(p["rect"]) for p in drawings if p["fill"] == color and len(p["items"]) == 1
                    and p["items"][0][0] == "re" and 0 <= box[1]-p["rect"].y1 <= 150
                    and 3 <= p["rect"].width <= 45 and 3 <= p["rect"].height <= 30]
        if len(swatches) != 1:
            return None
        x0, y0, x1, y1 = swatches[0]
        labels = [line for line in readings if line["kind"] == "text" and not line["attributes"]["hidden_layer"]
                  and y0 <= center(line, 1) <= y1 and 0 <= line["bbox"][0]-x1 <= 25
                  and re.search(r"[^\W\d_]", line["raw_text"])]
        if len(labels) != 1:
            return None
        legend.append((labels[0], swatches[0]))
    if len({line["raw_text"].casefold() for line, _ in legend}) != width:
        return None

    rows, proofs, used, scales = [], [], set(), []
    for group in groups:
        labels = [i for i, line in enumerate(lines) if group[0][0][0] <= center(line, 0) <= group[-1][0][2]
                  and 0 <= line["bbox"][1]-baseline <= 40 and re.search(r"[^\W\d_]", line["raw_text"])]
        if len(labels) != 1:
            return None
        label = lines[labels[0]]
        used.add(labels[0])
        values = []
        for index, (bar, _) in enumerate(group):
            hits = [i for i, line in enumerate(lines) if bar[0] <= center(line, 0) <= bar[2]
                    and 0 <= bar[1]-line["bbox"][3] <= 25 and re.fullmatch(r"\d+(?:\.\d+)?", line["raw_text"])]
            if len(hits) != 1:
                return None
            value = lines[hits[0]]
            number = Decimal(value["raw_text"])
            if number <= 0 or hits[0] in used:
                return None
            used.add(hits[0])
            values.append(value["raw_text"])
            scales.append((bar[3]-bar[1])/float(number))
            series, swatch = legend[index]
            proofs.append({"label_box": label["bbox"], "value_box": value["bbox"], "series_box": series["bbox"],
                           "mark_bbox": bar, "swatch_bbox": swatch})
        rows.append([label["raw_text"], *values])
    if len(used) != len(lines) or max(scales) > min(scales)*1.03 or len({row[0] for row in rows}) != len(rows):
        return None
    return element("chart_or_figure", rectangle(box), label="visual_candidate",
                   chart={"columns": ["Category", *(line["raw_text"] for line, _ in legend)], "rows": rows},
                   native_series_geometry=proofs)


def directed_boxes(box, paths, lines):
    nodes = [tuple(p["rect"]) for p in paths
             if len(p["items"]) == 1 and p["items"][0][0] == "re" and p["rect"].width > 10 and p["rect"].height > 10]
    if not 2 <= len(nodes) <= 24 or any(overlaps(a, b) for i, a in enumerate(nodes) for b in nodes[i+1:]):
        return None
    labels = [[line for line in lines if contains(node, line["bbox"])] for node in nodes]
    if (any(len(group) != 1 for group in labels) or len(nodes) != len(lines)
            or len({group[0]["raw_text"].casefold() for group in labels}) != len(nodes)):
        return None
    strokes = [p["items"] for p in paths if not (len(p["items"]) == 1 and p["items"][0][0] == "re")]
    if any(p["fill"] is not None or p.get("dashes") not in (None, "[] 0") for p in paths
           if p["items"] in strokes):
        return None
    shafts = [s[0][1:] for s in strokes if len(s) == 1 and s[0][0] == "l"]
    heads = [s for s in strokes if len(s) == 2 and all(i[0] == "l" for i in s) and s[0][2] == s[1][1]]
    if not shafts or len(shafts) != len(heads) or len(shafts)+len(heads) != len(strokes):
        return None

    def boundary(point):
        candidates = [i for i, b in enumerate(nodes) if contains(b, (*point, *point), 2)
                      and min(abs(point.x-b[0]), abs(point.x-b[2]), abs(point.y-b[1]), abs(point.y-b[3])) <= 2]
        return candidates[0] if len(candidates) == 1 else None

    links, edges, used = [], [], set()
    for head in heads:
        wing, tip = head[0][1:]
        other = head[1][2]
        matched = [(i, b if a == tip else a) for i, (a, b) in enumerate(shafts) if tip in (a, b)]
        if len(matched) != 1:
            return None
        i, start = matched[0]
        source, target = boundary(start), boundary(tip)
        dx, dy = tip.x-start.x, tip.y-start.y
        dots = [(p.x-tip.x)*dx+(p.y-tip.y)*dy for p in (wing, other)]
        sides = [(p.x-tip.x)*dy-(p.y-tip.y)*dx for p in (wing, other)]
        if (i in used or source is None or target is None or source == target
                or max(dots) >= 0 or sides[0]*sides[1] >= 0):
            return None
        used.add(i)
        a, b = labels[source][0], labels[target][0]
        edges.append([a["raw_text"], b["raw_text"]])
        links.append({"source_box": a["bbox"], "target_box": b["bbox"],
                      "shaft": [list(start), list(tip)], "arrowhead": [list(wing), list(tip), list(other)]})
    return element("chart_or_figure", rectangle(box), label="visual_candidate",
                   directed_edges=edges, native_arrow_geometry=links)


def native_regions(page, jobs, readings, drawings):
    # Geometry claims still require an upright page and an unobstructed local scope.
    if not jobs or page.rotation or page.first_annot or page.first_widget or len(drawings) > 2000:
        return []
    images = [image["bbox"] for image in page.get_image_info()]
    output = []
    for job in jobs:
        box = job["bbox"]
        is_chart = job["kind"] == "chart_or_figure"
        scope = (box[0]-3, box[1]-28, box[2]+3, box[3]+37) if is_chart else box
        # Reject stray legends, ticks or graphics beside a candidate chart as well.
        text_scope = (scope[0]-30, scope[1], scope[2]+30, scope[3]) if is_chart else scope
        if any(overlaps(text_scope, image) for image in images):
            continue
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
            if result is None:
                result = grouped_columns(box, paths, lines, readings, drawings) or directed_boxes(box, paths, lines)
        else:
            result = grid(box, paths, lines)
        if result:
            result["attributes"]["native_region_id"] = job["id"]
            output.append(result)
    return output
