"""Verified literal visual reporting, separate from arithmetic operand policy."""
import re

from app.generation.request_checks import explicit_total_columns
from decimal import Decimal

from app.calculations.decimal_ops import NUMBER, VerificationError, read_number, periods_compatible
from app.extraction.service import area, intersection


def normalize(value):
    return " ".join(re.findall(r"\w+", (value or "").casefold()))


def row_provenance(key, row, sources, blocked):
    payload = row.get("payload", {})
    raw_ids = payload.get("evidence", [])
    box = payload.get("bbox")
    return (
        isinstance(row.get("page"), int) and bool(row.get("raw_text"))
        and bool(box) and len(box) == 4 and bool(raw_ids)
        and key not in blocked and (key[0], payload.get("id")) not in blocked
        and all((key[0], "raw:" + rid) in sources
                and (key[0], "raw:" + rid) not in blocked
                and (key[0], rid) not in blocked for rid in raw_ids)
    )


def deterministic_final_page_contact(task_id, task, sources, scopes, aliases, blocked,
                                     identities, documents, *, verification_scope, strict_quotes=False):
    from app.extraction.service import area, intersection
    from app.generation.verdict import ProposedFinding, verify_finding
    from app.retrieval.narrative_supplement import ADDRESS, final_page_contact

    if strict_quotes or not final_page_contact(task):
        return None
    index = int(task_id[1:]) - 1
    receipts = [(doc["revision_id"], doc["results"][index]["final_page_contact"]) for doc in documents
                if index < len(doc["results"]) and doc["results"][index].get("final_page_contact")]
    if len(receipts) != 1:
        return None
    revision, receipt = receipts[0]
    matches, proof = set(), []
    for identifier in receipt["ids"]:
        key = revision, identifier
        row = sources.get(key) or {}
        if (key not in verification_scope or row.get("page") != receipt["page"]
                or not row_provenance(key, row, sources, blocked)):
            continue
        found = ADDRESS.findall(row["raw_text"])
        matches.update(found)
        if len(found) != 1:
            continue
        for raw_id in row["payload"]["evidence"]:
            reading = sources[revision, "raw:" + raw_id]
            box = reading.get("payload", {}).get("bbox")
            engine = re.fullmatch(r"(.+):(Tesseract|PaddleOCR|Docling):(\d+|full-page:\d+)", raw_id)
            if engine and box and area(box) and reading["page"] == row["page"] and found == ADDRESS.findall(
                reading.get("raw_text") or ""
            ):
                proof.append((key, engine[1], engine[2], engine[3].startswith("full-page:"), box))
    if len(matches) != 1:
        return None
    pairs = [(a, b) for a in proof for b in proof if a[1] == b[1] and a[2] != b[2] and a[3] == b[3]
             and area(intersection(a[4], b[4])) >= .65 * min(area(a[4]), area(b[4]))]
    if not pairs:
        return None
    aliases_by_key = {key: alias for alias, key in aliases.items()}
    first, second = pairs[0]
    proposed = ProposedFinding(task=task_id, mode="quote", citations=list(dict.fromkeys(
        [aliases_by_key[first[0]], aliases_by_key[second[0]]])))
    try:
        finding = verify_finding(proposed, task, verification_scope, sources, scopes, aliases, blocked, identities,
                                 verification_scope=verification_scope)
    except VerificationError:
        return None
    if finding.get("status") != "reported":
        return None
    finding["answer"] = f"{next(iter(matches))} (physical PDF page {receipt['page']})."
    finding["reasoning_method"] = "deterministic_final_page_contact"
    return finding


def _balanced_outer_expression(text):
    """Require the expression's first and last parentheses to be its outer pair."""
    value = (text or "").strip()
    if len(value) < 3 or value[0] != "(" or value[-1] != ")":
        return False
    depth = 0
    for index, char in enumerate(value):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0 or (depth == 0 and index != len(value) - 1):
                return False
    return depth == 0


def _verified_outer_comparative_punctuation(key, raw, literal, attrs, sources):
    """Accept one OCR-captured outer ')' only when period, text and geometry prove it."""
    raw_text = raw.get("raw_text") or ""
    compact = lambda value: "".join((value or "").split()).casefold()
    if compact(raw_text) != compact(literal) + ")":
        return False
    links = sources[key].get("payload", {}).get("links", {})
    period_ids = links.get("chart_period_context", [])
    columns = links.get("column_headers", [])
    periods = attrs.get("periods", [])
    if len(period_ids) != 1 or columns != period_ids or len(periods) != 1:
        return False
    period_key = key[0], "unit:" + period_ids[0]
    period_row = sources.get(period_key)
    if (not period_row or period_row.get("kind") != "unit" or period_row.get("page") != raw.get("page")
            or not periods_compatible(periods[0], period_row.get("raw_text", ""))):
        return False
    child_box = raw.get("payload", {}).get("bbox")
    if not isinstance(child_box, list) or len(child_box) != 4:
        return False
    period_text, literal_text = compact(period_row.get("raw_text")), compact(literal)
    for (revision, _), wrapper in sources.items():
        if revision != key[0] or wrapper.get("kind") != "raw_reading" or wrapper.get("page") != raw.get("page"):
            continue
        text = wrapper.get("raw_text") or ""
        box = wrapper.get("payload", {}).get("bbox")
        if (not _balanced_outer_expression(text) or not isinstance(box, list) or len(box) != 4
                or not (box[0] <= child_box[0] and box[1] <= child_box[1]
                        and box[2] >= child_box[2] and box[3] >= child_box[3])):
            continue
        body = compact(text[1:-1])
        period_at = body.find(period_text)
        literal_at = body.rfind(literal_text)
        if period_at >= 0 and literal_at >= period_at + len(period_text) and literal_at + len(literal_text) == len(body):
            return True
    return False


def verified_literal(key, sources, blocked, *, visual):
    """Recheck stored numeric literal, sign, units, links and raw provenance."""
    row = sources[key]
    payload = row["payload"]
    attrs = payload["attributes"]
    expected = (
        "independent_ocr_match", "same_figure_geometry_and_cross_engine_value"
    ) if visual else (
        "independently_verified", "authenticated_financial_artifact_and_table_geometry"
    )
    if (row["kind"] != "reported_fact" or row["numeric_value"] is None
            or row["raw_text"] != attrs.get("numeric_literal")
            or (attrs.get("verification_state"), attrs.get("relationship_verification")) != expected
            or not row_provenance(key, row, sources, blocked)):
        raise VerificationError("literal_report_provenance_unverified")
    literal = row["raw_text"]
    value = read_number(literal)
    sign = "negative" if value.is_signed() else "positive" if literal.startswith("+") else "unsigned"
    if value != Decimal(row["numeric_value"]) or sign != attrs.get("sign"):
        raise VerificationError("operand_sign_or_value_mismatch")
    unit = attrs.get("unit") or ("currency" if attrs.get("currency") else None)
    if not unit or (attrs.get("currency") and not attrs.get("reported_scale")):
        raise VerificationError("literal_report_unit_unverified")
    # Both admitted recovery types have independent numeric source evidence.
    def compact(value):
        return "".join((value or "").split())
    matching, corrected, tools, authenticated_hashes, comparative_engines = set(), set(), set(), set(), set()
    scoped_words = set()
    if visual and attrs.get("scoped_word_proof"):
        from app.reconstruction.document import scoped_word_agreement
        from app.schemas.extracted_pdf import SourceElement

        observations = [sources[key[0], "raw:" + rid] for rid in payload["evidence"]]
        if any(item["page"] != row["page"] for item in observations):
            raise VerificationError("literal_report_independent_readings_unverified")
        lines = [SourceElement.model_validate(item["payload"]) for item in observations
                 if item["payload"].get("label") == "ocr_line"]
        words = [SourceElement.model_validate(item["payload"]) for item in observations
                 if item["payload"].get("label") == "ocr_word"]
        if (len(lines) != 1 or len(observations) != len(words) + 1
                or not (scoped_words := set(scoped_word_agreement(lines[0], words, compact_spacing=True)))):
            raise VerificationError("literal_report_independent_readings_unverified")
        matching.update(scoped_words)
        comparative_engines.add("Tesseract")
    for rid in payload["evidence"]:
        if rid in scoped_words:
            continue
        source_key = key[0], "raw:" + rid
        source = sources[source_key]
        source_attrs = source.get("payload", {}).get("attributes", {})
        reading = source.get("raw_text") or ""
        if visual and attrs.get("source_literal_with_period"):
            from app.reconstruction.document import FIGURE_PERIOD_AMOUNT

            wrapped = FIGURE_PERIOD_AMOUNT.fullmatch(reading.strip())
            engine = re.search(r":(Docling|PP-StructureV3|PaddleOCR|Tesseract):", rid)
            if (not wrapped or not engine or attrs.get("periods") != [wrapped[1]]
                    or compact(wrapped[2]) != compact(literal)
                    or source.get("page") != row["page"]
                    or not area(source["payload"].get("bbox"))
                    or area(intersection(payload["bbox"], source["payload"]["bbox"]))
                    < .65 * min(area(payload["bbox"]), area(source["payload"]["bbox"]))):
                continue
            parsed = read_number(wrapped[2])
            matching.add(rid)
            comparative_engines.add(engine[1])
        elif compact(reading) == compact(literal):
            if attrs.get("comparative_figure_pair"):
                engine = re.search(r":(Docling|PP-StructureV3|PaddleOCR|Tesseract):", rid)
                box = source["payload"].get("bbox")
                if (not engine or source.get("page") != row["page"] or not area(box)
                        or area(intersection(payload["bbox"], box)) < .65 * min(area(payload["bbox"]), area(box))):
                    continue
                comparative_engines.add(engine[1])
            parsed = read_number(reading)
            matching.add(rid)
        else:
            monetary = None
            try:
                monetary = read_number(reading)
            except VerificationError:
                pass
            if monetary is not None:
                if monetary != value:
                    raise VerificationError("literal_report_independent_readings_conflict")
                continue
            if reading.rstrip().endswith(")"):
                try:
                    candidate = read_number(reading.rstrip()[:-1].strip())
                except VerificationError:
                    candidate = None
                if candidate is not None and candidate != value:
                    raise VerificationError("literal_report_independent_readings_conflict")
            if not _verified_outer_comparative_punctuation(key, source, literal, attrs, sources):
                continue
            parsed = read_number(reading[:-1].strip())
            attempt = source_attrs.get("ocr_attempt", {})
            if (not attempt.get("tool") or not attempt.get("input_artifact_sha256")
                    or not re.fullmatch(r"[a-f0-9]{64}", source_attrs.get("source_pdf_sha256", ""))):
                raise VerificationError("literal_report_independent_readings_unverified")
            matching.add(rid)
            corrected.add(rid)
            tools.add(attempt["tool"])
            authenticated_hashes.add((source_attrs["source_pdf_sha256"], attempt["input_artifact_sha256"]))
        if parsed != value:
            raise VerificationError("literal_report_independent_readings_conflict")
        attempt = source_attrs.get("ocr_attempt", {})
        if attempt.get("tool"):
            tools.add(attempt["tool"])
            if source_attrs.get("source_pdf_sha256") and attempt.get("input_artifact_sha256"):
                authenticated_hashes.add((source_attrs["source_pdf_sha256"], attempt["input_artifact_sha256"]))
    if len(matching) < 2 or (attrs.get("comparative_figure_pair") and len(comparative_engines) < 2):
        raise VerificationError("literal_report_independent_readings_unverified")
    if corrected:
        if len(tools) < 2 or len(authenticated_hashes) != 1:
            raise VerificationError("literal_report_independent_readings_unverified")
    context = {}
    for relation in ("row_headers", "column_headers", "unit_context", "chart_category", "chart_period_context"):
        ids = [(key[0], "unit:" + rid) for rid in payload.get("links", {}).get(relation, [])]
        if any(ref not in sources or sources[ref]["kind"] != "unit"
               or sources[ref]["page"] != row["page"]
               or not row_provenance(ref, sources[ref], sources, blocked)
               for ref in ids):
            raise VerificationError("literal_report_context_unverified")
        context[relation] = ids
    if len(context["row_headers"]) != 1:
        raise VerificationError("literal_report_row_header_unverified")
    if visual and context["chart_category"] != context["row_headers"]:
        raise VerificationError("literal_report_visual_label_unverified")
    if not visual and (len(context["column_headers"]) != 1 or len(context["unit_context"]) != 1):
        raise VerificationError("literal_report_table_context_unverified")
    return value, attrs, context


def _number_tokens(text):
    token = re.compile(
        rf"(?<![\d.,])(?:\(\s*{NUMBER.pattern}\s*\)|{NUMBER.pattern})(?![\d.,])"
    )
    for match in token.finditer(text or ""):
        literal = re.sub(r"\s+", "", match.group())
        try:
            yield literal, read_number(literal)
        except VerificationError:
            continue


def _overlap_ratio(left, right):
    if (not isinstance(left, list) or not isinstance(right, list) or len(left) != 4
            or len(right) != 4):
        return 0
    overlaps = []
    for low, high in ((0, 2), (1, 3)):
        span = min(left[high] - left[low], right[high] - right[low])
        intersection = min(left[high], right[high]) - max(left[low], right[low])
        if span > 0:
            overlaps.append(max(0, intersection) / span)
    return max(overlaps, default=0)


def _same_box(left, right):
    return (isinstance(left, list) and isinstance(right, list) and len(left) == len(right) == 4
            and all(abs(a - b) <= 1.0 for a, b in zip(left, right, strict=True)))


def _contains_box(outer, inner):
    return (isinstance(outer, list) and isinstance(inner, list) and len(outer) == len(inner) == 4
            and outer[0] <= inner[0] + 1.0 and outer[1] <= inner[1] + 1.0
            and outer[2] >= inner[2] - 1.0 and outer[3] >= inner[3] - 1.0)


def _verified_table_literal(key, sources, blocked, identity):
    """Verify a cell against its admitted financial fact and independent OCR regions."""
    row = sources[key]
    payload = row["payload"]
    attrs = payload.get("attributes", {})
    if attrs.get("relationship_verification") == "dual_ocr_and_rotated_ruled_grid":
        return verified_rotated_literal(key, sources, blocked, identity)
    if (row.get("kind") != "reported_fact" or row.get("numeric_value") is None
            or row.get("raw_text") != attrs.get("numeric_literal")
            or attrs.get("verification_state") != "independently_verified"
            or attrs.get("relationship_verification") !=
            "authenticated_financial_artifact_and_table_geometry"
            or not row_provenance(key, row, sources, blocked)):
        raise VerificationError("table_literal_provenance_unverified")
    value = read_number(row["raw_text"])
    sign = "negative" if value.is_signed() else "positive" if row["raw_text"].startswith("+") else "unsigned"
    if value != Decimal(row["numeric_value"]) or sign != attrs.get("sign"):
        raise VerificationError("table_literal_sign_or_value_mismatch")

    relationships = payload.get("links", {})
    resolved = {}
    for relation in ("row_headers", "column_headers", "unit_context"):
        targets = relationships.get(relation, [])
        if len(targets) != 1:
            raise VerificationError("table_relationship_cardinality_unverified")
        ref = (key[0], "unit:" + targets[0])
        context = sources.get(ref)
        if (not context or context.get("kind") != "unit" or context.get("page") != row.get("page")
                or not row_provenance(ref, context, sources, blocked)):
            raise VerificationError("table_relationship_provenance_unverified")
        resolved[relation] = (ref, context)
    table_id = payload.get("parent_table")
    row_key, row_header = resolved["row_headers"]
    column_key, column_header = resolved["column_headers"]
    unit_key, unit_context = resolved["unit_context"]
    if (not table_id or any(item.get("payload", {}).get("parent_table") != table_id
                            for item in (row_header, column_header))
            or not row_header.get("payload", {}).get("bbox")
            or not column_header.get("payload", {}).get("bbox")
            or _overlap_ratio(payload.get("bbox"), row_header["payload"]["bbox"]) < 0.5
            or _overlap_ratio(payload.get("bbox"), column_header["payload"]["bbox"]) < 0.5):
        raise VerificationError("table_cell_geometry_unverified")

    periods = attrs.get("periods", [])
    if len(periods) != 1 or not periods_compatible(periods[0], unit_context.get("raw_text", "")):
        # Some unit captions declare the period in structured attributes only.
        unit_attrs = unit_context.get("payload", {}).get("attributes", {})
        if len(periods) != 1 or not any(periods_compatible(periods[0], item)
                                        for item in unit_attrs.get("periods", [])):
            raise VerificationError("table_period_unverified")
    unit_attrs = unit_context.get("payload", {}).get("attributes", {})
    currency, scale = attrs.get("currency"), attrs.get("reported_scale")
    unit_text = (unit_context.get("raw_text") or "").casefold()
    scale_patterns = {
        "thousands": r"(?:\b000s?\b|\bthousands?\b|\bk\b)",
        "millions": r"(?:\bmillions?\b|£\s*m\b|\bgbp\s*m\b)",
        "billions": r"(?:\bbillions?\b|£\s*bn\b|\bgbp\s*bn\b)",
    }
    if (not currency or not scale or unit_attrs.get("currency") != currency
            or unit_attrs.get("reported_scale") != scale
            or (currency == "GBP" and not ("£" in unit_text or "gbp" in unit_text))
            or scale not in scale_patterns or not re.search(scale_patterns[scale], unit_text)):
        raise VerificationError("table_monetary_unit_unverified")

    matched, tools, pdf_hashes, input_hashes, scopes = set(), set(), set(), set(), set()
    cell_box = payload.get("bbox")
    for raw_id in payload.get("evidence", []):
        raw_key = key[0], "raw:" + raw_id
        source = sources.get(raw_key)
        if not source or source.get("kind") != "raw_reading" or source.get("page") != row.get("page"):
            continue
        source_payload = source.get("payload", {})
        source_attrs = source_payload.get("attributes", {})
        attempt = source_attrs.get("ocr_attempt", {})
        box = source_payload.get("bbox")
        scope_box = attempt.get("scope_bbox")
        if (not _contains_box(box, cell_box) or not _contains_box(scope_box, cell_box)
                or source_attrs.get("source_pdf_sha256") != identity.get("pdf_sha256")
                or not re.fullmatch(r"[a-f0-9]{64}", attempt.get("input_artifact_sha256", ""))
                or attempt.get("status") != "extracted" or not attempt.get("tool")
                or not isinstance(scope_box, list) or not attempt.get("scope_id")):
            continue
        tokens = list(_number_tokens(source.get("raw_text", "")))
        hits = [(literal, number) for literal, number in tokens if number == value]
        # A cell-scoped OCR box must contain exactly this financial token. A wider
        # OCR region may contain other cells, but must identify this value exactly once.
        same_cell = _same_box(cell_box, box)
        if len(hits) != 1 or (same_cell and (len(tokens) != 1 or hits[0][1] != value)):
            if same_cell and tokens:
                raise VerificationError("table_literal_independent_readings_conflict")
            continue
        matched.add(raw_id)
        tools.add(attempt["tool"])
        pdf_hashes.add(source_attrs["source_pdf_sha256"])
        input_hashes.add(attempt["input_artifact_sha256"])
        scopes.add(tuple(scope_box))
    if len(matched) < 2 or len(tools) < 2 or len(pdf_hashes) != 1 or len(input_hashes) != 1 or len(scopes) != 1:
        raise VerificationError("table_literal_independent_readings_unverified")
    return value, attrs, {"row_headers": [row_key], "column_headers": [column_key],
                          "unit_context": [unit_key]}


def verified_rotated_literal(key, sources, blocked, identity):
    from app.reconstruction.document import (
        mixed_period_header, monetary_context, normalize_rotated_declaration, numeric_attributes, rotated_caption_period,
    )

    row = sources[key]
    cell = row["payload"]
    attrs = cell["attributes"]
    table = sources.get((key[0], "unit:" + cell["parent_table"]), {})
    table_payload = table.get("payload", {})
    if (row["kind"] != "reported_fact" or attrs.get("verification_state") != "independently_verified"
            or row["raw_text"] != attrs.get("numeric_literal") or row.get("numeric_value") is None
            or table_payload.get("attributes", {}).get("recovery_method") != "rotated_table_region_extraction"
            or cell["id"] not in table_payload.get("links", {}).get("cells", [])):
        raise VerificationError("rotated_table_fact_unverified")

    def verified_readings(ref, candidate):
        if not row_provenance(ref, candidate, sources, blocked) or candidate["page"] != row["page"]:
            return False
        grouped = {}
        hashes = set()
        for raw_id in candidate["payload"]["evidence"]:
            raw = sources[ref[0], "raw:" + raw_id]
            payload = raw["payload"]
            attempt = payload.get("attributes", {}).get("ocr_attempt", {})
            tool = attempt.get("tool")
            if (raw["page"] == row["page"] and tool in {"Tesseract", "PaddleOCR"}
                    and attempt.get("status") == "extracted" and not attempt.get("error")
                    and payload["attributes"].get("source_pdf_sha256") == identity["pdf_sha256"]
                    and _same_box(attempt.get("scope_bbox"), candidate["payload"]["bbox"])
                    and _contains_box(candidate["payload"]["bbox"], payload.get("bbox"))
                    and re.fullmatch(r"[a-f0-9]{64}", attempt.get("input_artifact_sha256", ""))):
                hashes.add(attempt["input_artifact_sha256"])
                grouped.setdefault(tool, []).append(raw.get("raw_text") or "")
        normalize_reading = (normalize_rotated_declaration if monetary_context(candidate["raw_text"])
                             else lambda text: " ".join(text.casefold().replace("&", " and ").split()))
        expected = normalize_reading(candidate["raw_text"])
        return (len(grouped) == 2 and len(hashes) == 1 and all(
            normalize_reading(" ".join(values)) == expected
            for values in grouped.values()))

    links = {kind: [(key[0], "unit:" + target) for target in cell["links"].get(kind, [])]
             for kind in ("row_headers", "column_headers", "unit_context")}
    if len(links["row_headers"]) != 1 or not links["column_headers"] or len(links["unit_context"]) != 1:
        raise VerificationError("rotated_table_relationships_incomplete")
    if not verified_readings(key, row) or any(not verified_readings(ref, sources.get(ref, {}))
                                              for refs in links.values() for ref in refs):
        raise VerificationError("rotated_table_dual_readings_unverified")
    label = sources[links["row_headers"][0]]["payload"]
    column_rows = [sources[ref] for ref in links["column_headers"]]
    columns = [source["payload"] for source in column_rows]
    headings = [source["raw_text"] for source in column_rows]
    caption = sources[links["unit_context"][0]]["raw_text"]
    context = monetary_context(caption)
    periods = attrs.get("periods", [])
    column_periods = [p for col in columns for p in col["attributes"].get("periods", [])]
    if not column_periods and attrs.get("period_source") == "table_caption":
        if declared := rotated_caption_period(caption, headings):
            column_periods = [declared]
    if (label["parent_table"] != cell["parent_table"] or label["row"] != cell["row"]
            or label["column"] >= cell["column"]
            or any(col["parent_table"] != cell["parent_table"] or col["row"] >= cell["row"]
                   or not col["column"] <= cell["column"] < col["column"] + col["column_span"] for col in columns)
            or any(mixed_period_header(text) for text in headings)
            or len(periods) != 1 or not any(periods_compatible(periods[0], p) for p in column_periods)
            or not context or any(context.get(field) != attrs.get(field) for field in ("currency", "reported_scale"))):
        raise VerificationError("rotated_table_geometry_or_scope_unverified")
    value = read_number(row["raw_text"])
    if value != Decimal(row["numeric_value"]) or numeric_attributes(row["raw_text"]).get("sign") != attrs.get("sign"):
        raise VerificationError("table_literal_sign_or_value_mismatch")
    return value, attrs, links


def deterministic_table_report(task_id, task, allowed, sources, scopes, aliases,
                               blocked, identities, *, verification_scope, strict_quotes=False, requests=()):
    """Report a uniquely linked combined-total row without converting it to an operand."""
    objective = normalize(task.get("objective"))
    if (task.get("kind") != "retrieve" or task.get("required_operations") or strict_quotes
            or len(task.get("periods", [])) != 1):
        return None

    def unavailable(reason):
        print("DETERMINISTIC_TABLE_UNAVAILABLE:", reason, flush=True)
        return None

    # The requested grouped scope must be explicit in the task objective. Scope
    # hints from a planner cannot override the email-derived objective.
    groups = re.search(r"\b(?:total|combined|both)\s+([a-z]+)\s+and\s+([a-z]+(?:\s+[a-z]+)?)\b", objective)
    if not groups or "total" not in objective.split():
        return unavailable("combined_total_request_unconfirmed")
    requested_groups = [groups[1], groups[2]]
    terms = explicit_total_columns(task, requests, requested_groups) or list(dict.fromkeys(
        normalize(item) for item in task.get("search_terms", [])
        if normalize(item).startswith("total ") and normalize(item) in objective
    ))
    if len(terms) < 2:
        terms = explicit_total_columns(task, requests, requested_groups)
    if len(terms) < 2:
        candidates = []
        for requirement in task.get("evidence_requirements", []):
            match = re.search(r"\b(?:row/column|column)\s+labels\s+for\s+(.+)", requirement, re.I)
            if not match or "," not in match[1]:
                continue
            columns = [normalize(part) for part in match[1].split(",")]
            for group in requested_groups:
                if columns[0].startswith(group + " "):
                    columns[0] = columns[0].removeprefix(group + " ")
                    break
            columns = [label.removeprefix("total ") for label in columns]
            if len(columns) == len(set(columns)) and all(columns):
                candidates.append(columns)
        if len(candidates) != 1:
            return unavailable("requested_table_columns_unconfirmed")
        terms = candidates[0]
    requested_period = task["periods"][0]
    candidates = {}
    display = {}
    for key in verification_scope:
        row = sources.get(key, {})
        if row.get("kind") != "reported_fact" or not row.get("payload", {}).get("parent_table"):
            continue
        links = row["payload"].get("links", {})
        row_ids, column_ids = links.get("row_headers", []), links.get("column_headers", [])
        if len(row_ids) != 1 or not column_ids:
            continue
        label = normalize(sources.get((key[0], "unit:" + row_ids[0]), {}).get("raw_text"))
        if ("total" not in label.split()
                or any(not re.search(rf"\b{re.escape(group)}\b", label) for group in requested_groups)):
            continue
        headers = [sources.get((key[0], "unit:" + ref), {}).get("raw_text") or "" for ref in column_ids]
        columns = [normalize(header) for header in headers]
        subtotal = any(column in {"total", "subtotal", "combined total"} for column in columns)
        if not subtotal and any(column in {"voted", "non voted"} for column in columns):
            continue
        matches = {}
        for header, column in zip(headers, columns, strict=True):
            row_matches = [term for term in terms if f" {term} " in f" {column} "
                           or (subtotal and f" {term.removeprefix('total ')} " in f" {column} ")]
            if len(row_matches) > 1:
                row_matches = [term for term in row_matches if re.search(r"\b(?:saving|variance|excess)\b", term)]
            for term in row_matches:
                matches[term] = header
        periods = row["payload"].get("attributes", {}).get("periods", [])
        if len(matches) != 1 or len(periods) != 1 or not periods_compatible(requested_period, periods[0]):
            continue
        term, = matches
        candidates.setdefault(term, []).append(key)
        display[key] = matches[term]
    if set(candidates) != set(terms) or any(len(keys) != 1 for keys in candidates.values()):
        return unavailable("combined_total_population_ambiguous_or_incomplete")

    selected, values, context_rows = {}, {}, {}
    try:
        for term in terms:
            key = candidates[term][0]
            value, attrs, context = _verified_table_literal(key, sources, blocked, identities[key[0]])
            if not periods_compatible(requested_period, attrs["periods"][0]):
                return unavailable("table_period_unverified")
            if (attrs.get("relationship_verification") != "dual_ocr_and_rotated_ruled_grid"
                    and not any(periods_compatible(requested_period, period) for ref in context["column_headers"]
                                for period in sources[ref]["payload"].get("attributes", {}).get("periods", []))):
                return unavailable("table_column_period_unverified")
            selected[term], values[term], context_rows[term] = key, value, context
    except (VerificationError, KeyError, TypeError) as error:
        return unavailable(str(error))

    first = selected[terms[0]]
    table_id = sources[first]["payload"]["parent_table"]
    row_ids = {sources[key]["payload"]["links"]["row_headers"][0] for key in selected.values()}
    unit_ids = {sources[key]["payload"]["links"]["unit_context"][0] for key in selected.values()}
    periods = {sources[key]["payload"]["attributes"]["periods"][0] for key in selected.values()}
    currencies = {sources[key]["payload"]["attributes"].get("currency") for key in selected.values()}
    scales = {sources[key]["payload"]["attributes"].get("reported_scale") for key in selected.values()}
    if (len({key[0] for key in selected.values()}) != 1 or len({sources[key]["page"] for key in selected.values()}) != 1
            or len({sources[key]["payload"].get("parent_table") for key in selected.values()}) != 1
            or len(row_ids) != 1 or len(unit_ids) != 1 or len(periods) != 1
            or len(currencies) != 1 or len(scales) != 1
            or next(iter(currencies)) is None or next(iter(scales)) is None):
        return unavailable("combined_total_table_context_conflict")

    cited = set(selected.values())
    for context in context_rows.values():
        for keys in context.values():
            cited.update(keys)
    aliases_by_key = {key: alias for alias, key in aliases.items()}
    if any(key not in verification_scope or key not in aliases_by_key for key in cited):
        return unavailable("combined_total_citation_not_task_eligible")

    # Check the conventional estimate/outturn/saving identity only when the
    # source supplies all three semantic columns; it is a table consistency
    # check, not a generated arithmetic finding or entity-scope inference.
    display_headers = {term: display[selected[term]] for term in terms}
    roles = {}
    for term in terms:
        header = normalize(display_headers[term])
        if re.search(r"\b(?:saving|excess|variance)\b", header):
            roles["variance"] = term
        elif re.search(r"\b(?:estimate|budget)\b", header):
            roles["estimate"] = term
        elif re.search(r"\b(?:outturn|actual)\b", header):
            roles["outturn"] = term
    reconciliation = None
    if set(roles) == {"estimate", "outturn", "variance"}:
        expected = values[roles["estimate"]] - values[roles["outturn"]]
        if expected != values[roles["variance"]]:
            return unavailable("reported_table_variance_does_not_reconcile")
        reconciliation = {
            "operation": "estimate_minus_outturn", "value": format(expected, "f"),
            "reported_value": format(values[roles["variance"]], "f"), "status": "balanced",
            "unit": next(iter(scales)), "currency": next(iter(currencies)),
            "source_ids": [selected[roles[name]][1] for name in ("estimate", "outturn", "variance")],
        }

    from app.generation.verdict import ProposedFinding, verify_finding
    proposal = ProposedFinding(task=task_id, mode="quote", citations=[aliases_by_key[key] for key in sorted(cited)])
    try:
        finding = verify_finding(proposal, task, verification_scope, sources, scopes, aliases, blocked, identities,
                                 verification_scope=verification_scope, strict_quotes=False)
    except VerificationError as error:
        return unavailable(str(error))
    if finding.get("status") != "reported":
        return unavailable("ordinary_verifier_did_not_accept_table_report")
    first_context = next(iter(context_rows.values()))
    row_label = sources[first_context["row_headers"][0]]["raw_text"]
    unit_text = sources[first_context["unit_context"][0]]["raw_text"]
    details = [f"{display_headers[term]}: "
               f"{sources[selected[term]]['raw_text']}" for term in terms]
    page = sources[first]["page"]
    answer = (f"PDF page {page}, {requested_period}, {row_label}: " + "; ".join(details)
              + f". Original unit: {unit_text}.")
    if reconciliation:
        estimate = values[roles["estimate"]]
        outturn = values[roles["outturn"]]
        answer += (f" Reconciliation: {format(estimate, 'f')} - {format(outturn, 'f')} = "
                   f"{format(values[roles['variance']], 'f')}; balanced with the reported saving/(excess).")
    finding["answer"] = answer
    finding["reasoning_method"] = "deterministic_verified_combined_table_report"
    if reconciliation:
        finding["report_validation"] = {"reconciliation": reconciliation}
    print("DETERMINISTIC_TABLE_VERIFIED:", task_id, flush=True)
    return finding


def deterministic_visual_report(task_id, task, allowed, sources, scopes, aliases,
                                blocked, identities, *, verification_scope, strict_quotes=False):
    """Report unique requested visual metrics and qualify an unlabelled period.

    This path does not treat a visual fact without entity scope as an arithmetic
    operand, and does not assign a period that is absent from its source.
    """
    objective = normalize(task["objective"])
    if (task.get("kind") != "retrieve" or task.get("required_operations")
            or len(task.get("periods", [])) != 1 or "at a glance" not in objective
            or strict_quotes):
        return None

    def unavailable(reason):
        print("DETERMINISTIC_VISUAL_UNAVAILABLE:", reason, flush=True)
        return None

    from app.generation.verdict import ProposedFinding, verify_finding

    requested = task["periods"][0]
    from app.retrieval.visual_supplement import visual_terms
    terms = visual_terms(task)
    if not terms or len(terms) > 12:
        return unavailable("explicit_metric_population_unconfirmed")
    headings = {}
    for key in verification_scope:
        row = sources.get(key, {})
        if (row.get("kind") == "unit" and row.get("payload", {}).get("kind") in {"heading", "text"}
                and re.search(r"\bat a glance\b$", normalize(row.get("raw_text")))
                and row_provenance(key, row, sources, blocked)):
            headings.setdefault((key[0], row["page"]), []).append(key)
    if not headings:
        return unavailable("visual_heading_not_verified")
    groups = {}
    for key in sorted(verification_scope):
        row = sources.get(key, {})
        if row.get("kind") != "reported_fact":
            continue
        page_key = (key[0], row.get("page"))
        if page_key not in headings:
            continue
        payload = row["payload"]
        attrs = payload.get("attributes", {})
        if (attrs.get("verification_state") != "independent_ocr_match"
                or attrs.get("relationship_verification") != "same_figure_geometry_and_cross_engine_value"):
            continue
        headers = payload.get("links", {}).get("row_headers", [])
        if len(headers) != 1:
            continue
        label = normalize(sources.get((key[0], "unit:" + headers[0]), {}).get("raw_text"))
        periods = attrs.get("periods", [])
        if len(periods) == 1:
            suffix = normalize(periods[0])
            if label.endswith(" in " + suffix):
                label = label[:-(len(suffix)+4)]
        if label not in terms:
            continue
        if periods and (len(periods) != 1 or not periods_compatible(requested, periods[0])):
            continue
        try:
            value, attrs, context = verified_literal(key, sources, blocked, visual=True)
        except VerificationError as error:
            return unavailable(str(error))
        groups.setdefault(page_key, {}).setdefault(label, []).append((key, attrs, context))
    complete = [page for page, group in groups.items()
                if set(group) == set(terms) and all(len(items) == 1 for items in group.values())]
    if len(complete) != 1:
        return unavailable("visual_metric_population_not_unique_or_complete")
    page = complete[0]
    selected = [groups[page][term][0] for term in terms]
    if not any(attrs.get("periods") for _, attrs, _ in selected):
        return unavailable("no_requested_period_context")
    # The deterministic path uses only the task's full verified retrieval
    # population, not an AI-generated citation or an arbitrary database row.
    title_keys = sorted(headings[page])
    if len({normalize(sources[key]["raw_text"]) for key in title_keys}) != 1:
        return unavailable("visual_heading_ambiguous")
    cited = [title_keys[0]]
    lines = []
    for key, attrs, context in selected:
        cited.append(key)
        for keys in context.values():
            cited.extend(keys)
        label = sources[context["row_headers"][0]]["raw_text"]
        line = f"{label}: {sources[key]['raw_text']} (PDF page {sources[key]['page']})"
        if not attrs.get("periods"):
            line += " — the individual visual card does not explicitly state its period."
        lines.append(line)
    if distinction := re.search(r"\bdistinguish (?:them|these metrics) from ([\w -]+)[.?!]?\s*$",
                                task.get("bound_source_request", ""), re.I):
        lines.append(f"The request identifies {distinction[1]} as a separate metric.")
    cited = list(dict.fromkeys(cited))
    aliases_by_key = {key: alias for alias, key in aliases.items()}
    if len(cited) > 24 or any(key not in verification_scope or key not in aliases_by_key for key in cited):
        return unavailable("visual_context_not_task_eligible")
    proposal = ProposedFinding(task=task_id, mode="quote", citations=[aliases_by_key[key] for key in cited])
    try:
        finding = verify_finding(proposal, task, verification_scope, sources, scopes, aliases, blocked, identities,
                                 verification_scope=verification_scope, strict_quotes=False)
    except VerificationError as error:
        return unavailable(str(error))
    if finding.get("status") != "reported":
        return unavailable("ordinary_verifier_did_not_accept_visual_report")
    actual = {(item["revision_id"], item["source_id"]) for item in finding.get("citations", [])}
    if not set(cited) <= actual:
        return unavailable("visual_citations_incomplete")
    finding["answer"] = "\n".join(lines)
    finding["reasoning_method"] = "deterministic_verified_visual_report"
    print("DETERMINISTIC_VISUAL_VERIFIED:", task_id, flush=True)
    return finding
