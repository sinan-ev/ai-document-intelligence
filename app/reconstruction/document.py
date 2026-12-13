"""Evidence-constrained reconstruction of an admitted extraction receipt."""

import re
from collections import defaultdict
from time import perf_counter

from app.extraction.service import area, intersection
from app.schemas.prepared_document import Outcome, Reconstruction, Unit

MARKER = re.compile(r"\[(\d+)\]")
PERIOD = re.compile(r"\b(?:FY\s*)?\d{4}(?:\s*[-–/]\s*\d{2,4})?\b", re.IGNORECASE)
MONETARY_SCALE = re.compile(
    r"(AED|AUD|BRL|CAD|CHF|CLP|CNY|CZK|DKK|EGP|EUR|GBP|HKD|HUF|IDR|ILS|INR|ISK|JPY|"
    r"KRW|MXN|MYR|NGN|NOK|NZD|PHP|PKR|PLN|RON|SAR|SEK|SGD|THB|TRY|TWD|USD|VND|ZAR)"
    r"\s*(thousands?|millions?|billions?)"
)
NUMERIC = re.compile(r"(?P<sign>[+−-])?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
BENCHMARK = re.compile(
    r"(?P<period>FY\s+\d{4})\s+(?P<metric>[\w][\w /-]{1,90}\s+(?:target|benchmark|goal|budget))"
    r"\s*:\s*(?P<value>[+-]?\d+(?:\.\d+)?%)\.?$", re.I,
)


def compact(text):
    return "".join((text or "").split())


def occupies(reading, box, threshold=.65):
    return area(reading.bbox) > 0 and area(intersection(reading.bbox, box)) >= threshold * area(reading.bbox)


def bold(element):
    spans = element.attributes.get("spans", [])
    return bool(spans) and all(s.get("flags", 0) & 16 for s in spans)


def numeric_attributes(text):
    literal = text.strip()
    unsigned = literal[1:-1].strip() if literal.startswith("(") and literal.endswith(")") else literal
    matched = NUMERIC.fullmatch(unsigned)
    if not matched:
        return {}
    sign = "negative" if literal.startswith(("(", "-", "−")) else "positive" if literal.startswith("+") else "unsigned"
    return {"numeric_literal": literal, "sign": sign, **({"unit": "percent"} if unsigned.endswith("%") else {})}


def reconstruct(extraction, analysis, intake, extraction_hash, retries=None):
    started = perf_counter()
    retries = retries or {}
    units, outcomes, unresolved, checks = [], {}, [], []
    previous_tables = []

    def bind(raw, unit, reason="retained"):
        outcomes[raw.element_id] = Outcome(source_id=raw.element_id, unit_id=unit.id, reason=reason)
        if raw.element_id not in unit.evidence:
            unit.evidence.append(raw.element_id)

    for page, page_analysis in zip(extraction.pages, analysis.pages, strict=True):
        current_tables = []
        number = page.page_number
        raw = [e for region in page.regions for e in region.elements]
        natives = [e for e in raw if e.label == "native_line" and not e.attributes.get("hidden_layer")]
        text_sizes = [s["size"] for e in natives for s in e.attributes.get("spans", ()) if s.get("size")]
        body_size = sorted(text_sizes)[len(text_sizes)//2] if text_sizes else 0
        table_evidence = [e for e in raw if e.kind == "table" and e.supporting]
        page_units = []
        for region in page.regions:
            if region.status in {"failed", "blocked"}:
                unresolved.append(Outcome(source_id=region.region_id, reason=region.reason))
        for element in raw:
            if element.kind != "table" or element.supporting:
                continue
            table = Unit(id=element.element_id, kind="table", page=number, bbox=element.bbox, evidence=[],
                         attributes={"reported_order": element.attributes.get("block_order")})
            bind(element, table)
            page_units.append(table)
            cells = []
            for cell in sorted(element.cells, key=lambda c: (c.attributes["row"], c.attributes["column"])):
                attr = cell.attributes
                value = cell.raw_text or ""
                native = [item for item in natives if item.element_id not in outcomes and occupies(item, cell.bbox)]
                alternate = [c for t in table_evidence for c in t.cells if occupies(c, cell.bbox)]
                unit = Unit(
                    id=cell.element_id, kind="cell", page=number, bbox=cell.bbox, evidence=[],
                    parent_table=table.id, row=attr["row"], column=attr["column"],
                    row_span=attr["row_span"], column_span=attr["column_span"], role="value",
                )
                bind(cell, unit, "primary_table_cell")
                if len(native) == 1:
                    original = native[0]
                    native_text = original.raw_text or ""
                    if compact(value) == compact(native_text):
                        bind(original, unit, "independent_native_match")
                        if native_text != value:
                            checks.append(dict(unit_id=unit.id, result="native_spacing_confirmed", evidence=unit.evidence.copy()))
                        value = native_text
                    else:
                        retry = retries.get(unit.id)
                        confirmed = retry and compact(retry.get("text")) == compact(native_text)
                        confirmed_ocr = retry and compact(retry.get("text")) == compact(value) and bool(value.strip())
                        checks.append(dict(unit_id=unit.id, page=number, bbox=cell.bbox,
                                           result="cross_validated" if confirmed or confirmed_ocr else "reading_conflict",
                                           native_text=native_text, extraction_text=value, retry=retry,
                                           evidence=[original.element_id, cell.element_id]))
                        if confirmed:
                            value = native_text
                        if not (confirmed or confirmed_ocr):
                            unresolved.append(Outcome(source_id=cell.element_id, unit_id=unit.id, reason="conflicting_readings"))
                        bind(original, unit, "conflicting_native_evidence")
                elif not value.strip() and cell.bbox:
                    retry = retries.get(unit.id)
                    if retry and retry.get("text"):
                        value = retry["text"]
                    checks.append(dict(unit_id=unit.id, page=number, bbox=cell.bbox, result="empty_cell_review",
                                       retry=retry, evidence=[cell.element_id]))
                    if not value:
                        unresolved.append(Outcome(source_id=cell.element_id, unit_id=unit.id, reason="empty_cell_unverified"))
                matched_alternates = [c for c in alternate if compact(c.raw_text) == compact(value)]
                for candidate in matched_alternates:
                    if candidate.element_id not in outcomes:
                        bind(candidate, unit, "alternate_geometry_match")
                is_header = attr.get("header") or attr.get("column_header") or any(
                    c.attributes.get("column_header") for c in matched_alternates
                ) or ((unit.row == 0 or unit.row_span > 1) and len(native) == 1 and bold(native[0]))
                is_row_header = attr.get("row_header") or any(c.attributes.get("row_header") for c in matched_alternates)
                unit.role = "column_header" if is_header else "row_header" if is_row_header else "value"
                unit.text = value
                unit.attributes.update(numeric_attributes(value))
                if unit.role != "value":
                    unit.attributes["role_basis"] = "source_typography_or_explicit_structure"
                cells.append(unit)
            infer_raster_headers(cells)
            for cell in cells:
                if cell.role == "column_header":
                    cell.attributes["periods"] = [re.sub(r"^FY\s*", "FY ", period, flags=re.I)
                                                  for period in PERIOD.findall(cell.text)]
                    if PERIOD.fullmatch(cell.text.strip()):
                        for key in ("numeric_literal", "sign"):
                            cell.attributes.pop(key, None)
            for cell in cells:
                col_headers = [c for c in cells if c.role == "column_header" and c.row < cell.row
                               and c.column < cell.column+cell.column_span and cell.column < c.column+c.column_span]
                row_headers = [c for c in cells if c.role == "row_header" and c.column < cell.column
                               and c.row < cell.row+cell.row_span and cell.row < c.row+c.row_span]
                if col_headers:
                    cell.links["column_headers"] = [c.id for c in col_headers]
                    periods = list(dict.fromkeys(period for c in col_headers for period in c.attributes.get("periods", ())))
                    if periods:
                        cell.attributes["periods"] = periods
                if row_headers:
                    cell.links["row_headers"] = [c.id for c in row_headers]
            table.links["cells"] = [c.id for c in cells]
            signature = tuple((c.column, c.column_span, compact(c.text)) for c in cells if c.role == "column_header")
            bounds = page_analysis.source_box
            if table.bbox and bounds and len(signature) >= 2:
                for previous, old_signature, old_bounds in previous_tables:
                    if (signature == old_signature and previous.bbox[3] >= old_bounds[3]*.75
                            and table.bbox[1] <= bounds[3]*.25
                            and abs(previous.bbox[0]-table.bbox[0]) < 20
                            and abs(previous.bbox[2]-table.bbox[2]) < 20):
                        table.links["continues_candidate"] = [previous.id]
                        break
                current_tables.append((table, signature, bounds))
            table.attributes["cell_count"] = len(cells)
            table.attributes["region_id"] = next(r.region_id for r in page.regions if element in r.elements)
            page_units.extend(cells)
        previous_tables = current_tables

        candidates = [e for e in raw if e.kind == "text" and e.raw_text and e.element_id not in outcomes]
        canonical_natives = [e for e in candidates if e in natives]
        for e in canonical_natives + [e for e in candidates if e not in natives]:
            if e.element_id in outcomes:
                continue
            duplicate = e.attributes.get("duplicate_of")
            linked = outcomes.get(duplicate)
            if linked and linked.unit_id:
                outcomes[e.element_id] = Outcome(source_id=e.element_id, unit_id=linked.unit_id, reason="overlapping_duplicate")
                continue
            if e not in natives:
                overlaps = [n for n in canonical_natives if occupies(n, e.bbox)]
                if len(overlaps) > 1 and compact(e.raw_text) == "".join(compact(n.raw_text) for n in overlaps):
                    target = outcomes.get(overlaps[0].element_id)
                    if target and target.unit_id:
                        outcomes[e.element_id] = Outcome(source_id=e.element_id, unit_id=target.unit_id,
                                                         reason="native_lines_preserve_spacing")
                        continue
            if e.supporting:
                overlaps = [n for n in canonical_natives if occupies(n, e.bbox)]
                joined = "".join(compact(n.raw_text) for n in overlaps)
                if overlaps and compact(e.raw_text) == joined and overlaps[0].element_id in outcomes:
                    target = outcomes[overlaps[0].element_id].unit_id
                    outcomes[e.element_id] = Outcome(source_id=e.element_id, unit_id=target, reason="native_lines_preserve_spacing")
                else:
                    outcomes[e.element_id] = Outcome(source_id=e.element_id, reason="supporting_or_hidden_raw_reading")
                continue
            text = e.raw_text
            direction = e.attributes.get("direction", (1, 0))
            rotated = abs(direction[1]) > .2
            small_footer = e.bbox and page_analysis.source_box and e.bbox[1] > page_analysis.source_box[3]*.92
            is_heading = e.label in {"title", "section_header"} or (
                not rotated and bold(e) and any(s.get("size", 0) > body_size*1.25 for s in e.attributes.get("spans", ()))
            )
            kind = "footnote" if MARKER.match(text) else "footer" if small_footer else "heading" if is_heading else "text"
            unit = Unit(id=e.element_id, kind=kind, text=text, page=number, bbox=e.bbox, evidence=[],
                        attributes={"rotated": rotated, "native_block": e.attributes.get("block")})
            bind(e, unit)
            page_units.append(unit)
            benchmark = BENCHMARK.fullmatch(text.strip())
            if benchmark and e.bbox:
                page_units.append(Unit(
                    id=f"{unit.id}:benchmark", kind="text", text=benchmark["value"], page=number,
                    bbox=e.bbox, evidence=[e.element_id], links={"unit_context": [unit.id]},
                    attributes={**numeric_attributes(benchmark["value"]), "periods": [benchmark["period"]],
                                "explicit_benchmark_metric": benchmark["metric"]},
                ))

        by_element = {u.id: u for u in page_units}
        for figure in raw:
            for row in figure.attributes.get("verified_series_rows", ()):
                if all(row[key] in by_element for key in ("label", "value", "series")):
                    label, value, series = (by_element[row[key]] for key in ("label", "value", "series"))
                    value.evidence.extend([figure.element_id, row["mark_source"]])
                    value.links.update(chart_category=[label.id], chart_series=[series.id])
                    value.attributes["verified_series_mark_bbox"] = row["mark_bbox"]
            for edge in figure.attributes.get("verified_directed_edges", ()):
                if edge["source"] in by_element and edge["target"] in by_element:
                    source, target = by_element[edge["source"]], by_element[edge["target"]]
                    if figure.element_id not in source.evidence:
                        source.evidence.append(figure.element_id)
                    source.links.setdefault("diagram_connects_to", []).append(target.id)
            rows = figure.attributes.get("verified_bar_rows", ())
            if not rows or not all(row["label"] in by_element and row["value"] in by_element for row in rows):
                continue
            axis = [u for u in page_units if u.bbox and u.bbox[3] < figure.bbox[1]
                    and re.fullmatch(r"[\w -]+\s+\([A-Za-z][A-Za-z -]{0,24}\)", u.text)]
            if len(axis) != 1:
                continue
            period_sources = [(u, PERIOD.findall(u.text)) for u in page_units if u.bbox
                              and u.bbox[3] < axis[0].bbox[1] and len(u.text) < 100]
            period_sources = [(u, periods) for u, periods in period_sources if len(periods) == 1]
            if len(period_sources) == 1:
                source, periods = period_sources[0]
                axis[0].attributes["periods"] = periods
                axis[0].links["chart_period_context"] = [source.id]
            for row in rows:
                label, value = by_element[row["label"]], by_element[row["value"]]
                value.attributes["verified_bar"] = dict(figure=figure.element_id, mark_bbox=row["mark_bbox"],
                                                       count=len(rows))
                value.evidence.extend([figure.element_id, row["mark_source"]])
                value.links.update(chart_category=[label.id], chart_axis=[axis[0].id])
        for item in raw + [c for t in raw for c in t.cells]:
            if item.element_id not in outcomes:
                reason = "visual_source_preserved" if item.kind in {"image", "chart_or_figure", "unknown"} else "unselected_raw_evidence"
                outcomes[item.element_id] = Outcome(source_id=item.element_id, reason=reason)
        units.extend(reading_order(page_units, page_analysis))

    attach_context(units)
    units.extend(email_units(intake))
    return Reconstruction(run_id=extraction.run_id, document_id=extraction.document_id, sha256=extraction.sha256,
                          extraction_sha256=extraction_hash, email_sha256=intake.email.sha256, units=units,
                          source_outcomes=list(outcomes.values()), unresolved=unresolved, checks=checks,
                          duration_ms=(perf_counter()-started)*1000)


def infer_raster_headers(cells):
    first = [cell for cell in cells if cell.row == 0]
    body = [cell for cell in cells if cell.row > 0]
    numeric_rows = defaultdict(set)
    for cell in body:
        if "numeric_literal" in cell.attributes:
            numeric_rows[cell.column].add(cell.row)
    columns = {col for col, rows in numeric_rows.items() if len(rows) >= 2}
    periods_by_row = defaultdict(list)
    for cell in cells:
        literal = cell.text.strip()
        if (PERIOD.fullmatch(literal) and (cell.row == 0 or literal.upper().startswith("FY")
                                          or cell.role == "column_header")
                and cell.row_span == cell.column_span == 1
                and any(row > cell.row for row in numeric_rows[cell.column])):
            periods_by_row[cell.row].append(cell)
    period_grid = []
    for row, periods in sorted(periods_by_row.items()):
        if (len(periods) >= 2 and len({compact(c.text).casefold() for c in periods}) == len(periods)
                and len({c.column for c in periods}) == len(periods)
                and not any(r < row for c in periods for r in numeric_rows[c.column])):
            period_grid = periods
            break
    if period_grid:
        period_columns = {cell.column for cell in period_grid}
        period_row = period_grid[0].row
        for cell in period_grid:
            if cell.role == "value":
                cell.role = "column_header"
                cell.attributes["role_basis"] = "explicit_period_above_numeric_body"
        for cell in cells:
            if (cell.row + cell.row_span <= period_row and MONETARY_SCALE.fullmatch(cell.text.strip())
                    and any(cell.column <= col < cell.column+cell.column_span for col in period_columns)):
                cell.role = "column_header"
                cell.attributes["role_basis"] = "explicit_scale_above_period_columns"
    elif (len(first) >= 2 and all(cell.text.strip() and "numeric_literal" not in cell.attributes for cell in first)
          and columns and not any(cell.role == "column_header" for cell in cells)):
        for cell in first:
            cell.role = "column_header"
            cell.attributes["role_basis"] = "inferred_text_header_above_repeating_numeric_column"
    if columns and min(columns) > 0:
        for cell in body:
            if (cell.column == 0 and cell.text.strip() and "numeric_literal" not in cell.attributes
                    and any(cell.row in numeric_rows[column] for column in columns)):
                cell.role = "row_header"
                cell.attributes["role_basis"] = "inferred_label_left_of_repeating_numeric_column"
    for cell in body:
        if cell.column != 0 or cell.role != "value" or cell.row_span != 1 or cell.column_span != 1:
            continue
        peers = [c for c in body if c.row == cell.row and c.column > 0]
        if (cell.text.strip() and "numeric_literal" not in cell.attributes and len(peers) >= 2
                and all("numeric_literal" in c.attributes and c.row_span == c.column_span == 1
                        and any(h.column == c.column and h.role == "column_header"
                                and h.row < cell.row and PERIOD.search(h.text) for h in cells) for c in peers)):
            cell.role = "row_header"
            cell.attributes["role_basis"] = "label_left_of_distinct_period_values"


def reading_order(units, analysis):
    def key(u):
        x, y = u.bbox[:2] if u.bbox else (0, 0)
        if u.kind == "footer":
            return (4, y, x)
        if u.attributes.get("rotated"):
            return (3, u.attributes.get("native_block") or 0, x)
        if analysis.multi_column and u.bbox and analysis.source_box:
            middle = analysis.source_box[2]/2
            if u.bbox[0] < middle < u.bbox[2] or u.kind == "heading":
                return (0, y, x)
            return (1 if x < middle else 2, y, x)
        return (0, y, x)

    parents = defaultdict(list)
    for unit in units:
        if unit.parent_table:
            parents[unit.parent_table].append(unit)
    ordered = []
    for position, root in enumerate(sorted((u for u in units if not u.parent_table), key=key), 1):
        root.attributes["reading_order"] = position
        ordered.extend((root, *parents[root.id]))
    return ordered


def monetary_context(text):
    if match := MONETARY_SCALE.fullmatch(text.strip()):
        return {"currency": match[1], "reported_scale": match[2].rstrip("s") + "s"}
    fields = {}
    if currency := re.search(r"\bcurrency\s*:\s*([A-Z]{3})\b", text, re.IGNORECASE):
        fields["currency"] = currency[1].upper()
    if scale := re.search(r"\bfigures\s+in\s+([^,.]+)", text, re.IGNORECASE):
        fields["reported_scale"] = scale[1].strip()
    return fields


def attach_context(units):
    notes = [u for u in units if u.kind == "footnote"]
    tables = {u.id: u for u in units if u.kind == "table"}
    by_id = {u.id: u for u in units}
    for unit in units:
        if unit.kind != "cell":
            continue
        marker_ids = set(MARKER.findall(unit.text))
        if marker_ids:
            candidates = [n for n in notes if n.page == unit.page and MARKER.match(n.text).group(1) in marker_ids]
            if not candidates:
                near = [n for n in notes if abs(n.page-unit.page) == 1 and MARKER.match(n.text).group(1) in marker_ids]
                candidates = near if len(near) == 1 else []
            for note in candidates:
                unit.links.setdefault("footnotes", []).append(note.id)
                note.links.setdefault("referenced_by", []).append(unit.id)
        if "numeric_literal" not in unit.attributes or unit.attributes.get("unit") == "percent":
            continue
        table = tables[unit.parent_table]
        header_context = [(header, context) for key in unit.links.get("column_headers", [])
                          if (context := monetary_context((header := by_id[key]).text))]
        for header_id in unit.links.get("row_headers", []):
            header = by_id[header_id]
            count_unit = re.fullmatch(r".+\(([A-Za-z][A-Za-z -]{0,30})\)\s*", header.text)
            if count_unit and count_unit[1].casefold() in {"items", "units", "people", "cases", "visits", "transactions"}:
                unit.attributes["unit"] = count_unit[1].casefold()
        declarations = [u for u in units if u.page == unit.page and u.kind == "text" and u.bbox
                        and table.bbox and u.bbox[3] <= table.bbox[1]
                        and (MONETARY_SCALE.fullmatch(u.text.strip()) or
                             re.search(r"\b(?:currency|units?|figures\s+in)\s*[: ]", u.text, re.IGNORECASE))]
        contexts = header_context + ([(declarations[-1], monetary_context(declarations[-1].text))] if declarations else [])
        if contexts:
            unit.links["unit_context"] = [source.id for source, _ in contexts]
            fields = defaultdict(set)
            for _, context in contexts:
                for field, value in context.items():
                    fields[field].add(value)
            if any(len(values) > 1 for values in fields.values()) or (fields and unit.attributes.get("unit")):
                unit.attributes["unit_context_conflict"] = True
            else:
                unit.attributes.update({field: next(iter(values)) for field, values in fields.items()})
    for cell in units:
        if cell.kind != "cell" or cell.role != "value":
            continue
        inherited = [
            note for header in cell.links.get("row_headers", [])
            for note in by_id[header].links.get("footnotes", [])
        ]
        if inherited:
            cell.links["footnotes"] = list(dict.fromkeys(cell.links.get("footnotes", []) + inherited))
            for note in inherited:
                by_id[note].links.setdefault("referenced_by", []).append(cell.id)


def email_units(intake):
    metadata = {name.lower(): value for name, value in intake.headers}
    records = []
    for index, segment in enumerate(intake.conversation_segments):
        text = segment.get("text")
        if not text or not text.strip():
            continue
        kind = segment.get("kind")
        relative = segment.get("observed_date_relative_to_envelope")
        rank = {"earlier": 0, "same": 1, "later": 2}.get(relative, 1 if kind == "current" else 3)
        identifier = f"{intake.email.sha256}:segment:{index}"
        records.append((rank, index, Unit(
            id=identifier, kind="email", text=text, evidence=[identifier],
            attributes={"mime_path": segment.get("mime_path"), "source_order": index, "kind": kind,
                        "message_boundary": segment.get("message_boundary"), "relative_to_envelope": relative,
                        "observed_dates": segment.get("observed_date_headers", []),
                        "envelope_date": metadata.get("date"), "envelope_message_id": metadata.get("message-id"),
                        "in_reply_to": metadata.get("in-reply-to"), "references": metadata.get("references")},
        )))
    return [unit for _, _, unit in sorted(records)]
