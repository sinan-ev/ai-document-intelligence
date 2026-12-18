"""Conservative coordinate-based OCR table candidate recovery."""

from statistics import median

from app.reconstruction.document import numeric_attributes


def center_y(element):
    return (element.bbox[1] + element.bbox[3]) / 2


def eligible(element):
    return (
        element.kind == "text"
        and not element.supporting
        and bool(element.raw_text)
        and element.bbox is not None
        and element.bbox[2] > element.bbox[0]
        and element.bbox[3] > element.bbox[1]
        and not element.attributes.get("duplicate_of")
    )


def candidate_rows(elements):
    """Return provisional rows, never verified financial facts."""

    elements = [e for e in elements if eligible(e)]

    numbers = [
        e for e in elements
        if numeric_attributes(e.raw_text)
    ]

    labels = [
        e for e in elements
        if not numeric_attributes(e.raw_text)
        and any(c.isalpha() for c in e.raw_text)
    ]

    if len(numbers) < 6:
        return []

    tolerance = max(
        2.0,
        median(e.bbox[3] - e.bbox[1] for e in numbers) * 0.4
    )

    rows = []

    for element in sorted(numbers, key=center_y):
        if rows and abs(
            center_y(element)
            - median(center_y(e) for e in rows[-1])
        ) <= tolerance:
            rows[-1].append(element)
        else:
            rows.append([element])

    result = []

    for row in rows:
        row = sorted(row, key=lambda e: e.bbox[0])

        if len(row) < 2:
            continue

        if any(
            left.bbox[2] > right.bbox[0]
            for left, right in zip(row, row[1:])
        ):
            continue

        y = median(center_y(e) for e in row)

        candidates = [
            e for e in labels
            if e.bbox[2] <= row[0].bbox[0]
            and abs(center_y(e) - y) <= tolerance
        ]

        if len(candidates) != 1:
            continue

        label = candidates[0]

        result.append({
            "label": label,
            "values": row,
            "status": "unverified_candidate",
            "evidence_ids": [
                label.element_id,
                *[e.element_id for e in row]
            ],
        })

    return result


def stable_columns(rows):
    """Group consecutive candidate rows with consistent columns."""

    groups = []
    current = []

    def compatible(row, group):

        values = row["values"]

        if len(values) != len(group[0]["values"]):
            return False

        heights = [
            e.bbox[3] - e.bbox[1]
            for e in values
        ]

        tolerance = max(2.0, median(heights) * 0.4)

        previous = group[-1]["values"]

        gap = (
            median(center_y(e) for e in values)
            - median(center_y(e) for e in previous)
        )

        if gap <= 0 or gap > median(heights) * 4:
            return False

        for index, value in enumerate(values):

            expected_edge = median(
                r["values"][index].bbox[2]
                for r in group
            )

            if abs(value.bbox[2] - expected_edge) > tolerance:
                return False

        return True

    def finish(group):

        if len(group) < 3:
            return

        width = len(group[0]["values"])

        groups.append({
            "rows": list(group),
            "column_count": width,
            "column_right_edges": [
                median(
                    row["values"][i].bbox[2]
                    for row in group
                )
                for i in range(width)
            ],
            "status": "unverified_candidate",
        })

    ordered = sorted(
        rows,
        key=lambda row: median(
            center_y(e) for e in row["values"]
        )
    )

    for row in ordered:

        if not current:
            current = [row]

        elif compatible(row, current):
            current.append(row)

        else:
            finish(current)
            current = [row]

    finish(current)

    return groups


def associate_period_headers(group, elements):
    """Associate explicit period headers with provisional columns."""

    from app.reconstruction.document import PERIOD

    rows = group["rows"]

    if not rows:
        return None

    first = rows[0]["values"]

    height = median(
        e.bbox[3] - e.bbox[1] for e in first
    )

    top = min(e.bbox[1] for e in first)

    headers = [
        e for e in elements
        if eligible(e)
        and PERIOD.fullmatch(e.raw_text.strip())
        and e.bbox[3] <= top
        and top - e.bbox[3] <= height * 6
    ]

    matched = []

    for index in range(group["column_count"]):

        values = [
            row["values"][index]
            for row in rows
        ]

        left = median(e.bbox[0] for e in values)
        right = median(e.bbox[2] for e in values)

        tolerance = max(2.0, height * 0.4)

        candidates = [
            h for h in headers
            if min(right, h.bbox[2])
            - max(left, h.bbox[0]) > 0
            or abs(h.bbox[2] - right) <= tolerance
        ]

        if len(candidates) != 1:
            return None

        matched.append(candidates[0])

    if len({h.element_id for h in matched}) != len(matched):
        return None

    if len({
        "".join(h.raw_text.split()).casefold()
        for h in matched
    }) != len(matched):
        return None

    header_centers = [center_y(h) for h in matched]

    if max(header_centers) - min(header_centers) > max(
        2.0, height * 0.4
    ):
        return None

    return {
        **group,
        "headers": matched,
        "periods": [h.raw_text for h in matched],
        "header_evidence_ids": [
            h.element_id for h in matched
        ],
        "status": "unverified_candidate",
    }


def associate_hierarchical_headers(group, elements):
    """Recover provisional period and scope relationships."""

    from app.reconstruction.document import PERIOD

    rows = group["rows"]

    if not rows:
        return None

    first = rows[0]["values"]

    height = median(
        e.bbox[3] - e.bbox[1] for e in first
    )

    top = min(e.bbox[1] for e in first)

    nearby = [
        e for e in elements
        if eligible(e)
        and e.bbox[3] <= top
        and top - e.bbox[3] <= height * 8
    ]

    period_headers = [
        e for e in nearby
        if PERIOD.fullmatch(e.raw_text.strip())
    ]

    scope_names = {
        "core department",
        "core department and agencies",
        "departmental group",
        "group",
        "core",
        "agencies",
    }

    scope_headers = [
        e for e in nearby
        if " ".join(
            e.raw_text.casefold().split()
        ) in scope_names
    ]

    columns = []

    for index in range(group["column_count"]):

        values = [
            row["values"][index]
            for row in rows
        ]

        left = median(e.bbox[0] for e in values)
        right = median(e.bbox[2] for e in values)

        center = (left + right) / 2

        periods = [
            h for h in period_headers
            if h.bbox[0] <= center <= h.bbox[2]
        ]

        scopes = [
            h for h in scope_headers
            if h.bbox[0] <= center <= h.bbox[2]
        ]

        if len(periods) != 1 or len(scopes) != 1:
            return None

        period = periods[0]
        scope = scopes[0]

        if min(period.bbox[3], scope.bbox[3]) > max(
            period.bbox[1], scope.bbox[1]
        ):
            return None

        columns.append({
            "column_index": index,
            "period": period.raw_text,
            "scope": scope.raw_text,
            "period_evidence_id": period.element_id,
            "scope_evidence_id": scope.element_id,
        })

    keys = [
        (
            "".join(c["period"].split()).casefold(),
            " ".join(c["scope"].casefold().split()),
        )
        for c in columns
    ]

    if len(set(keys)) != len(keys):
        return None

    return {
        **group,
        "column_contexts": columns,
        "status": "unverified_candidate",
    }


def combined_period_candidates(group, elements):
    """Identify combined headers requiring positional verification."""

    from app.reconstruction.document import PERIOD

    if not group["rows"]:
        return []

    first = group["rows"][0]["values"]

    height = median(
        e.bbox[3] - e.bbox[1] for e in first
    )

    top = min(e.bbox[1] for e in first)

    centers = [
        median(
            (row["values"][i].bbox[0]
             + row["values"][i].bbox[2]) / 2
            for row in group["rows"]
        )
        for i in range(group["column_count"])
    ]

    result = []

    for e in elements:

        if not eligible(e):
            continue

        if e.bbox[3] > top:
            continue

        if top - e.bbox[3] > height * 8:
            continue

        tokens = e.raw_text.strip().split()

        if len(tokens) < 2:
            continue

        if not all(
            PERIOD.fullmatch(token)
            for token in tokens
        ):
            continue

        covered = [
            i for i, center in enumerate(centers)
            if e.bbox[0] <= center <= e.bbox[2]
        ]

        if len(covered) != len(tokens):
            continue

        result.append({
            "source_evidence_id": e.element_id,
            "raw_text": e.raw_text,
            "source_bbox": e.bbox,
            "period_tokens": tokens,
            "candidate_column_indices": covered,
            "status": "requires_positional_verification",
        })

    return result


def validate_combined_header_positions(group, candidate, words):
    """Validate cross-read period positions without admitting facts."""

    from math import isfinite

    if not group["rows"]:
        return None

    if candidate.get("status") != "requires_positional_verification":
        return None

    expected = candidate["period_tokens"]
    indices = candidate["candidate_column_indices"]

    if len(words) != len(expected) or len(indices) != len(expected):
        return None

    if indices != sorted(set(indices)):
        return None

    if any(
        i < 0 or i >= group["column_count"]
        for i in indices
    ):
        return None

    if [w["text"] for w in words] != expected:
        return None

    if len(set(expected)) != len(expected):
        return None

    source_box = candidate["source_bbox"]

    for word in words:

        box = word["bbox"]

        if len(box) != 4 or not all(isfinite(v) for v in box):
            return None

        if box[2] <= box[0] or box[3] <= box[1]:
            return None

        if (
            box[0] < source_box[0]
            or box[1] < source_box[1]
            or box[2] > source_box[2]
            or box[3] > source_box[3]
        ):
            return None

    if any(
        a["bbox"][2] > b["bbox"][0]
        for a, b in zip(words, words[1:])
    ):
        return None

    contexts = []

    for word, expected_index in zip(words, indices):

        box = word["bbox"]

        matches = []

        for index in range(group["column_count"]):

            values = [
                row["values"][index]
                for row in group["rows"]
            ]

            left = median(e.bbox[0] for e in values)
            right = median(e.bbox[2] for e in values)

            overlap = min(right, box[2]) - max(left, box[0])

            if overlap > 0:
                matches.append(index)

        if matches != [expected_index]:
            return None

        contexts.append({
            "column_index": expected_index,
            "period": word["text"],
            "period_bbox": tuple(box),
            "source_evidence_id": candidate["source_evidence_id"],
        })

    return {
        "column_contexts": contexts,
        "status": "cross_read_position_candidate",
        "source_evidence_id": candidate["source_evidence_id"],
    }





def is_explicit_period_header(text):
    """Recognize financial periods without changing source text."""

    import re
    from datetime import date
    from app.reconstruction.document import PERIOD

    text = text.strip()

    if PERIOD.fullmatch(text):
        return True

    match = re.fullmatch(
        r"(\d{1,2})\s*"
        r"(January|February|March|April|May|June|"
        r"July|August|September|October|November|December)"
        r"\s+(\d{4})",
        text,
        flags=re.IGNORECASE,
    )

    if match is None:
        return False

    months = [
        "january", "february", "march", "april",
        "may", "june", "july", "august",
        "september", "october", "november", "december",
    ]

    try:
        date(
            int(match.group(3)),
            months.index(match.group(2).casefold()) + 1,
            int(match.group(1)),
        )
    except ValueError:
        return False

    return True


def associate_shared_period_headers(group, headers):
    """Recover shared period headers as provisional candidates."""

    from math import isfinite

    from app.reconstruction.document import PERIOD

    edges = list(group.get("column_right_edges", []))

    if len(edges) < 2:
        return None

    if len(edges) != group.get("column_count"):
        return None

    if not all(isfinite(edge) for edge in edges):
        return None

    if edges != sorted(set(edges)):
        return None

    if not group.get("rows"):
        return None

    first_values = group["rows"][0]["values"]

    if not first_values:
        return None

    top = min(e.bbox[1] for e in first_values)

    height = median(
        e.bbox[3] - e.bbox[1]
        for e in first_values
    )

    periods = [
        h for h in headers
        if eligible(h)
        and is_explicit_period_header(h.raw_text)
        and h.bbox[3] <= top
        and top - h.bbox[3] <= height * 12
    ]

    periods.sort(
        key=lambda h: (h.bbox[0] + h.bbox[2]) / 2
    )

    if len(periods) < 2:
        return None

    if len(edges) % len(periods):
        return None

    width = len(edges) // len(periods)

    if width < 2:
        return None

    normalized = [
        "".join(h.raw_text.split()).casefold()
        for h in periods
    ]

    if len(set(normalized)) != len(normalized):
        return None

    if max(center_y(h) for h in periods) - min(
        center_y(h) for h in periods
    ) > height:
        return None

    if any(
        a.bbox[2] > b.bbox[0]
        for a, b in zip(periods, periods[1:])
    ):
        return None

    spacing = median(
        b - a for a, b in zip(edges, edges[1:])
    )

    contexts = []

    for index, header in enumerate(periods):

        start = index * width
        stop = start + width

        assigned = edges[start:stop]

        center = (
            header.bbox[0] + header.bbox[2]
        ) / 2

        lower = assigned[0] - spacing * 0.5
        upper = assigned[-1]

        if not lower <= center <= upper:
            return None

        for column in range(start, stop):

            contexts.append({
                "column_index": column,
                "period": header.raw_text,
                "period_bbox": tuple(header.bbox),
                "period_evidence_id": header.element_id,
                "status": "unverified_candidate",
            })

    return {
        **group,
        "column_contexts": contexts,
        "status": "unverified_candidate",
    }



def associate_multiline_scopes(group, headers):
    """Recover explicit multiline financial scopes provisionally."""

    import re

    contexts = group.get("column_contexts", [])
    edges = group.get("column_right_edges", [])

    if not group.get("rows"):
        return None

    if len(edges) < 2 or len(contexts) != len(edges):
        return None

    if list(edges) != sorted(set(edges)):
        return None

    if [c.get("column_index") for c in contexts] != list(
        range(len(edges))
    ):
        return None

    first = group["rows"][0]["values"]

    if not first:
        return None

    top = min(e.bbox[1] for e in first)

    height = median(
        e.bbox[3] - e.bbox[1] for e in first
    )

    allowed = re.compile(
        r"^(?:core|department|departmental|"
        r"agencies|group|and|&|restated|"
        r"[\s()])+$",
        re.IGNORECASE
    )

    fragments = [
        e for e in headers
        if eligible(e)
        and allowed.fullmatch(e.raw_text.strip())
        and e.bbox[3] <= top
        and top - e.bbox[3] <= height * 12
    ]

    assignments = [[] for _ in edges]
    ambiguous = set()

    for fragment in fragments:

        right = fragment.bbox[2]

        distances = [
            abs(right - edge) for edge in edges
        ]

        nearest = min(distances)

        matches = [
            i for i, distance in enumerate(distances)
            if abs(distance - nearest) < 0.001
        ]

        if len(matches) != 1:
            ambiguous.update(matches)
            continue

        index = matches[0]

        if nearest > height:
            contained = [
                i for i, edge in enumerate(edges)
                if i > 0
                and fragment.bbox[0] >= edges[i - 1]
                and fragment.bbox[2] <= edge
            ]

            if len(contained) != 1:
                continue

            index = contained[0]

        if index > 0 and (
            fragment.bbox[0] < edges[index - 1]
        ):
            ambiguous.add(index)
            ambiguous.update(
                i for i in range(index)
                if edges[i] >= fragment.bbox[0]
            )
            continue

        assignments[index].append(fragment)

    recovered = []

    for context, parts in zip(contexts, assignments):

        if context["column_index"] in ambiguous or not parts:
            continue

        parts.sort(
            key=lambda e: (e.bbox[1], e.bbox[0])
        )

        if any(
            a.bbox[3] - b.bbox[1] > height * 0.25
            for a, b in zip(parts, parts[1:])
        ):
            continue

        period_box = context.get("period_bbox")

        if not period_box:
            continue

        if any(
            period_box[3] - e.bbox[1] > height * 0.25
            for e in parts
        ):
            continue

        raw = " ".join(e.raw_text.strip() for e in parts)

        normalized = " ".join(
            raw.casefold().replace("&", " and ").split()
        )

        restated = normalized.endswith("(restated)")

        if restated:
            normalized = normalized[:-len("(restated)")].strip()

        names = {
            "core department and agencies":
                "Core Department & Agencies",
            "core department":
                "Core Department",
            "departmental group":
                "Departmental Group",
        }

        if normalized not in names:
            continue

        recovered.append({
            **context,
            "scope": names[normalized],
            "scope_raw_text": raw,
            "restated": restated,
            "scope_evidence_ids": [
                e.element_id for e in parts
            ],
            "scope_bboxes": [
                tuple(e.bbox) for e in parts
            ],
            "status": "unverified_candidate",
        })

    if not recovered:
        return None

    keys = [
        (c["period"], c["scope"])
        for c in recovered
    ]

    if len(keys) != len(set(keys)):
        return None

    return {
        **group,
        "column_contexts": recovered,
        "status": "unverified_candidate",
    }



def separate_note_references(elements, note_header, financial_edges):
    """Separate explicit note-column candidates without deleting evidence."""

    from math import isfinite

    if not eligible(note_header):
        return None

    if note_header.raw_text.strip().casefold() not in {
        "note", "notes"
    }:
        return None

    edges = list(financial_edges)

    if len(edges) < 2:
        return None

    if not all(isfinite(edge) for edge in edges):
        return None

    if edges != sorted(set(edges)):
        return None

    spacing = median(
        b - a for a, b in zip(edges, edges[1:])
    )

    note_left = note_header.bbox[0]
    note_right = note_header.bbox[2]

    note_height = (
        note_header.bbox[3] - note_header.bbox[1]
    )

    tolerance = max(2.0, note_height * 0.4)

    lower = note_left - tolerance
    upper = note_right + tolerance

    financial_left = edges[0] - spacing * 0.5

    if upper >= financial_left:
        return None

    retained = []
    notes = []

    for e in elements:

        if not eligible(e):
            retained.append(e)
            continue

        if e.element_id == note_header.element_id:
            retained.append(e)
            continue

        if e.bbox[1] < note_header.bbox[3]:
            retained.append(e)
            continue

        if not numeric_attributes(e.raw_text):
            retained.append(e)
            continue

        overlaps = (
            min(upper, e.bbox[2])
            - max(lower, e.bbox[0])
        ) > 0

        if not overlaps:
            retained.append(e)
            continue

        if not (
            lower <= e.bbox[0]
            and e.bbox[2] <= upper
        ):
            return None

        notes.append({
            "raw_text": e.raw_text,
            "bbox": tuple(e.bbox),
            "evidence_id": e.element_id,
            "header_evidence_id": note_header.element_id,
            "status": "unverified_candidate",
        })

    return {
        "elements": retained,
        "note_references": notes,
        "note_header_evidence_id": note_header.element_id,
        "status": "unverified_candidate",
    }



def recover_multiline_row_labels(rows, elements, label_right):
    """Associate multiline labels with bounded provisional rows."""

    from math import isfinite

    if len(rows) < 2 or not isfinite(label_right):
        return None

    if any(not row.get("values") for row in rows):
        return None

    ordered = sorted(
        rows,
        key=lambda row: median(
            center_y(e) for e in row["values"]
        )
    )

    centers = [
        median(center_y(e) for e in row["values"])
        for row in ordered
    ]

    if centers != sorted(set(centers)):
        return None

    height = median(
        e.bbox[3] - e.bbox[1]
        for row in ordered
        for e in row["values"]
    )

    # Reject ambiguous rows individually instead of
    # discarding all recoverable rows in the table.
    ambiguous_rows = set()

    for index, (a, b) in enumerate(
        zip(centers, centers[1:])
    ):
        if b - a <= height * 0.4:
            ambiguous_rows.update((index, index + 1))

    boundaries = [
        centers[0] - height * 1.5,
        *[
            (a + b) / 2
            for a, b in zip(centers, centers[1:])
        ],
        centers[-1] + height * 1.5,
    ]

    labels = [
        e for e in elements
        if eligible(e)
        and not numeric_attributes(e.raw_text)
        and any(c.isalpha() for c in e.raw_text)
        and e.bbox[2] <= label_right
    ]

    recovered = []

    for index, row in enumerate(ordered):

        if index in ambiguous_rows:
            recovered.append({**row})
            continue

        lower = boundaries[index]
        upper = boundaries[index + 1]
        row_top = min(e.bbox[1] for e in row["values"])
        row_bottom = max(e.bbox[3] for e in row["values"])
        if any(.40 <= (min(upper, e.bbox[3]) - max(lower, e.bbox[1])) / (e.bbox[3] - e.bbox[1]) < .60
               for e in labels):
            recovered.append({**row})
            continue

        overlapping = [e for e in labels if lower < center_y(e) < upper
                       and min(upper, e.bbox[3]) - max(lower, e.bbox[1]) >= .60 * (e.bbox[3] - e.bbox[1])
                       and min(row_bottom, e.bbox[3]) - max(row_top, e.bbox[1])
                           >= .25 * (e.bbox[3] - e.bbox[1])]

        if not overlapping:
            recovered.append({**row})
            continue

        parts = sorted(
            overlapping,
            key=lambda e: (e.bbox[1], e.bbox[0])
        )

        if any(
            center_y(b) - center_y(a) < .55 * min(a.bbox[3]-a.bbox[1], b.bbox[3]-b.bbox[1])
            for a, b in zip(parts, parts[1:])
        ):
            recovered.append({**row})
            continue

        if any(
            b.bbox[1] - a.bbox[3] > height
            for a, b in zip(parts, parts[1:])
        ):
            recovered.append({**row})
            continue

        if not any(
            abs(center_y(e) - centers[index]) <= height
            for e in parts
        ):
            recovered.append({**row})
            continue

        recovered.append({
            **row,
            "label_text": " ".join(
                e.raw_text.strip() for e in parts
            ),
            "label_evidence_ids": [
                e.element_id for e in parts
            ],
            "label_bboxes": [
                tuple(e.bbox) for e in parts
            ],
            "evidence_ids": list(dict.fromkeys([
                *[e.element_id for e in parts],
                *[
                    e.element_id
                    for e in row["values"]
                ],
                *row.get("evidence_ids", []),
            ])),
            "status": "unverified_candidate",
        })

    return recovered



def detect_numeric_columns(elements, financial_left):
    """Detect recurring numeric columns in a bounded table body."""

    from math import isfinite

    if not isfinite(financial_left):
        return None

    numbers = [
        e for e in elements
        if eligible(e)
        and numeric_attributes(e.raw_text)
        and e.bbox[0] >= financial_left
    ]

    if len(numbers) < 6:
        return None

    height = median(
        e.bbox[3] - e.bbox[1]
        for e in numbers
    )

    tolerance = max(2.0, height * 0.4)

    clusters = []

    for e in sorted(numbers, key=lambda e: e.bbox[2]):

        matches = [
            cluster for cluster in clusters
            if abs(
                e.bbox[2]
                - median(v.bbox[2] for v in cluster)
            ) <= tolerance
        ]

        if len(matches) > 1:
            return None

        if matches:
            matches[0].append(e)
        else:
            clusters.append([e])

    columns = []

    for cluster in clusters:

        if len(cluster) < 3:
            continue

        ys = sorted(center_y(e) for e in cluster)

        if any(
            b - a <= tolerance
            for a, b in zip(ys, ys[1:])
        ):
            return None

        edge = median(e.bbox[2] for e in cluster)

        if any(
            abs(e.bbox[2] - edge) > tolerance
            for e in cluster
        ):
            return None

        columns.append({
            "right_edge": edge,
            "evidence_ids": [
                e.element_id for e in cluster
            ],
        })

    if len(columns) < 2:
        return None

    columns.sort(key=lambda c: c["right_edge"])

    edges = [c["right_edge"] for c in columns]

    if any(
        b - a <= tolerance * 2
        for a, b in zip(edges, edges[1:])
    ):
        return None

    rows = []

    for e in sorted(numbers, key=center_y):

        matches = [
            row for row in rows
            if abs(
                center_y(e)
                - median(center_y(v) for v in row)
            ) <= tolerance
        ]

        if len(matches) > 1:
            return None

        if matches:
            matches[0].append(e)
        else:
            rows.append([e])

    recovered = []
    unresolved = []

    for row in rows:

        cells = [None] * len(edges)
        conflicts = []

        for e in row:

            matches = [
                i for i, edge in enumerate(edges)
                if abs(e.bbox[2] - edge) <= tolerance
            ]

            if len(matches) != 1:
                conflicts.append(e.element_id)
                continue

            index = matches[0]

            if cells[index] is not None:
                conflicts.extend([
                    cells[index].element_id,
                    e.element_id,
                ])
                continue

            cells[index] = e

        values = [e for e in cells if e is not None]

        if conflicts or len(values) < 2:

            unresolved.append({
                "evidence_ids": [
                    e.element_id for e in row
                ],
                "conflict_ids": conflicts,
                "status": "unresolved",
            })

            continue

        if any(
            a.bbox[2] > b.bbox[0]
            for a, b in zip(values, values[1:])
        ):

            unresolved.append({
                "evidence_ids": [
                    e.element_id for e in row
                ],
                "status": "overlapping_cells",
            })

            continue

        recovered.append({
            "values": values,
            "cells": cells,
            "missing_columns": [
                i for i, e in enumerate(cells)
                if e is None
            ],
            "evidence_ids": [
                e.element_id for e in values
            ],
            "status": "unverified_candidate",
        })

    if len(recovered) < 3:
        return None

    return {
        "rows": recovered,
        "columns": columns,
        "column_count": len(edges),
        "column_right_edges": edges,
        "unresolved_rows": unresolved,
        "status": "unverified_candidate",
    }
