"""Evidence-constrained reconstruction of an admitted extraction receipt."""

import re
from collections import defaultdict
from time import perf_counter

from app.extraction.image_geometry import bounding_box, rectangle
from app.extraction.service import area, intersection
from app.schemas.prepared_document import Outcome, Reconstruction, ReviewedReading, Unit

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
    from app.calculations.monetary import parse_monetary

    monetary = parse_monetary(text)
    if monetary is not None:
        return {
            key: value for key, value in monetary.items()
            if key != "value" and value is not None
        }

    literal = text.strip()
    unsigned = literal[1:-1].strip() if literal.startswith("(") and literal.endswith(")") else literal
    matched = NUMERIC.fullmatch(unsigned)
    if not matched:
        return {}
    sign = "negative" if literal.startswith(("(", "-", "−")) else "positive" if literal.startswith("+") else "unsigned"
    return {"numeric_literal": literal, "sign": sign, **({"unit": "percent"} if unsigned.endswith("%") else {})}


def failed_table_card_scopes(regions):
    """Identify the matched cropped picture/flat OCR pair from a failed table route."""
    deferred, scoped = set(), {}
    for region in regions:
        if region.reason != "structured_table_missing":
            continue
        deferred.update(e.element_id for e in region.elements)
        attempts = [a for a in region.attempts if a.error == "structured_table_missing" and a.scope_id
                    and a.status == "failed" and a.input_artifact_sha256 and area(a.scope_bbox)]
        docling = [a for a in attempts if a.tool == "Docling"]
        if len(docling) != 1:
            continue
        source, = docling
        matched = [a for a in attempts if a.tool == "PP-StructureV3" and a.scope_id == source.scope_id
                   and a.scope_bbox == source.scope_bbox]
        if len(matched) != 1:
            continue
        picture, words = [], []
        for element in region.elements:
            parts = element.element_id.rsplit(":", 2)
            if (parts[0] != source.scope_id or len(parts) != 3 or not element.raw_text
                    or element.kind != "text" or not occupies(element, source.scope_bbox)):
                continue
            if parts[1] == "Docling":
                picture.append(element)
            elif parts[1] == "PP-StructureV3" and element.label == "table_crop_ocr":
                words.append(element)
        scoped.update((value.element_id, (picture, words)) for value in picture)
    return deferred, scoped


def visual_card_facts(elements, units, page, outcomes, regions=()):
    """Link OCR-corroborated visual-card values to one nearby, same-figure label."""
    by_id = {item.element_id: item for item in elements}
    by_unit = {unit.id: unit for unit in units}
    used = set()
    deferred, scopes = failed_table_card_scopes(regions)

    def below(value, label, *, isolated=False):
        left, right = value.bbox, label.bbox
        horizontal = min(left[2], right[2]) - max(left[0], right[0])
        smaller = min(left[2] - left[0], right[2] - right[0])
        if horizontal < .55 * smaller or not -2 <= right[1] - left[3] <= 45:
            return False
        return not isolated or (left[0] < (right[0]+right[2])/2 < left[2]
                                and right[0] < (left[0]+left[2])/2 < right[2])

    def bounded(reading, words):
        box = reading.bbox
        return [word for word in words if box[0] <= (word.bbox[0]+word.bbox[2])/2 <= box[2]
                and box[1] <= (word.bbox[1]+word.bbox[3])/2 <= box[3]]

    def engine(element_id):
        parts = element_id.rsplit(":", 2)
        return parts[-2] if len(parts) == 3 else None

    def corroborators(value):
        peers = []
        direct = by_id.get(value.attributes.get("duplicate_of"))
        candidates = [direct] if direct else [item for item in elements
                                              if item.attributes.get("duplicate_of") == value.element_id]
        for peer in candidates:
            if (peer and peer.element_id != value.element_id and peer.raw_text
                    and compact(peer.raw_text).casefold() == compact(value.raw_text).casefold()
                    and engine(peer.element_id) != engine(value.element_id)
                    and peer.bbox and value.bbox
                    and area(intersection(peer.bbox, value.bbox))
                    >= .65 * min(area(peer.bbox), area(value.bbox))):
                peers.append(peer)
        return peers

    for value in elements:
        if (not value.raw_text or not value.bbox or not value.attributes.get("parent")
                or not numeric_attributes(value.raw_text) or value.element_id in used):
            continue
        scope = scopes.get(value.element_id)
        if value.element_id in deferred and (not scope or not value.attributes["parent"].startswith("#/pictures/")):
            continue
        figure_elements, words = scope if scope else (elements, [])
        if scope:
            peers = bounded(value, words)
            if (len(peers) != 1 or not occupies(peers[0], value.bbox)
                    or peers[0].raw_text.strip() != value.raw_text.strip()):
                continue
        else:
            peers = corroborators(value)
        if not peers:
            continue
        # A visual panel may print its reporting period once for several cards.
        # Inherit that context only when the same figure has one unambiguous period.
        figure_labels = [label for label in figure_elements if label is not value and label.kind == "text"
                         and label.raw_text and label.bbox
                         and label.attributes.get("parent") == value.attributes.get("parent")
                         and not numeric_attributes(label.raw_text)]
        figure_periods = [] if scope else list(dict.fromkeys(
            period for label in figure_labels for period in PERIOD.findall(label.raw_text)))
        choices = []
        for label in figure_labels:
            if not below(value, label, isolated=bool(scope)):
                continue
            overlap = area(intersection(value.bbox, label.bbox))
            gap = label.bbox[1] - value.bbox[3]
            choices.append((gap, -overlap, label))
        if scope and len(choices) != 1:
            continue
        choices = [choice for choice in choices if PERIOD.findall(choice[2].raw_text)
                   or len(figure_periods) == 1 or numeric_attributes(value.raw_text).get("unit") == "currency"]
        choices.sort(key=lambda item: (item[0], item[1], item[2].element_id))
        if not choices or (len(choices) > 1 and choices[0][:2] == choices[1][:2]):
            continue
        label = choices[0][2]
        label_unit = by_unit.get(label.element_id)
        if not label_unit:
            continue
        if scope:
            if any(other is not value and other.attributes.get("parent") == value.attributes["parent"]
                   and numeric_attributes(other.raw_text) and below(other, label, isolated=True)
                   for other in figure_elements):
                continue
            fragments = sorted(bounded(label, words), key=lambda word: (word.bbox[1], word.bbox[0]))
            if (not fragments or any(not occupies(word, label.bbox) for word in fragments)
                    or " ".join(word.raw_text for word in fragments).casefold().split() != label.raw_text.casefold().split()):
                continue
            label_unit.evidence = list(dict.fromkeys(label_unit.evidence + [word.element_id for word in fragments]))
        attributes = numeric_attributes(value.raw_text)
        attributes.update(periods=list(dict.fromkeys(PERIOD.findall(label.raw_text) or (figure_periods if len(figure_periods) == 1 else []))),
                          verification_state="independent_ocr_match",
                          relationship_verification="same_figure_geometry_and_cross_engine_value")
        identifier = f"visual-card-value:{value.element_id}"
        if identifier in by_unit:
            continue
        unit = Unit(id=identifier, kind="text", text=value.raw_text, page=page, bbox=value.bbox,
                    evidence=list(dict.fromkeys([value.element_id, *(peer.element_id for peer in peers)])),
                    links={"row_headers": [label_unit.id], "chart_category": [label_unit.id]},
                    attributes=attributes)
        units.append(unit)
        by_unit[identifier] = unit
        used.add(value.element_id)
        outcomes[value.element_id] = Outcome(source_id=value.element_id, unit_id=identifier,
                                             reason="cross_engine_visual_card_value")
        for peer in peers:
            outcomes[peer.element_id] = Outcome(source_id=peer.element_id, unit_id=identifier,
                                                reason="cross_engine_visual_card_corroboration")


FIGURE_PERIOD_AMOUNT = re.compile(r"\(\s*(\d{4}\s*[-\u2013/]\s*\d{2})\s*([+\-\u2212]?[\u00a3$\u20ac][^()]*)\s*\)")
FIGURE_CAPTION = re.compile(r"^Figure\s+\d+\s*:\s*.+\bas at\s+\d{1,2}\s+[A-Za-z]+\s+\d{4}\s*\([^)]+\)$", re.I)


PROSE_SEPARATOR = re.compile(r"(?<!\S)([^\W\d_]+)(\s+[\u2013\u2014]\s+)(?=([^\W\d_]+))")
PROSE_APOSTROPHE = re.compile(r"(?<=[^\W\d_])[\u2018\u2019](?=[^\W\d_])")


def narrative_ocr_text(text):
    """Compare prose punctuation without folding signs, ranges or word joins."""
    def separator(match):
        left, dash, right = match.groups()
        return left + (" — " if any(c.islower() for c in left) and any(c.islower() for c in right) else dash)

    text = PROSE_SEPARATOR.sub(separator, text)
    return " ".join(PROSE_APOSTROPHE.sub("'", text).split())


def scoped_word_agreement(line, words, *, compact_spacing=False, narrative=False):
    """Corroborate one line with complete, ordered words from its OCR scope."""
    parts = line.element_id.rsplit(":", 2)
    if (len(parts) != 3 or parts[1] != "PaddleOCR" or line.label != "ocr_line"
            or not line.raw_text or not area(line.bbox) or not words):
        return []
    if any(word.element_id.rsplit(":", 2)[:-1] != [parts[0], "Tesseract"]
           or word.label != "ocr_word" or not word.raw_text or not occupies(word, line.bbox)
           or not line.bbox[1] <= (word.bbox[1] + word.bbox[3]) / 2 <= line.bbox[3] for word in words):
        return []
    ordered = sorted(words, key=lambda word: word.bbox[0])
    if any(a.bbox[2] > b.bbox[0] + 1 for a, b in zip(ordered, ordered[1:])):
        return []
    observed = " ".join(word.raw_text for word in ordered)
    if compact_spacing:
        from app.calculations.monetary import parse_monetary

        for text in (line.raw_text, observed):
            wrapped = FIGURE_PERIOD_AMOUNT.fullmatch(text.strip())
            if not parse_monetary(wrapped[2] if wrapped else text):
                return []
        matches = compact(line.raw_text) == compact(observed)
    elif narrative:
        matches = narrative_ocr_text(line.raw_text) == narrative_ocr_text(observed)
    else:
        matches = line.raw_text.split() == observed.split()
    if not matches:
        return []
    return [word.element_id for word in ordered]


def paired_region_readings(region):
    attempts = defaultdict(list)
    for attempt in region.attempts:
        if (attempt.tool in {"PaddleOCR", "Tesseract"} and attempt.status == "extracted"
                and not attempt.error and attempt.input_artifact_sha256 and area(attempt.scope_bbox)):
            attempts[attempt.scope_id].append(attempt)
    for scope, readings in attempts.items():
        pair = {attempt.tool: attempt for attempt in readings}
        if (len(readings) != 2 or pair.keys() != {"PaddleOCR", "Tesseract"}
                or pair["PaddleOCR"].scope_bbox != pair["Tesseract"].scope_bbox
                or pair["PaddleOCR"].input_artifact_sha256 != pair["Tesseract"].input_artifact_sha256):
            continue
        yield [element for element in region.elements if element.raw_text and area(element.bbox)
               and element.element_id.rsplit(":", 2)[0] == scope
               and occupies(element, pair["PaddleOCR"].scope_bbox)]


def corroborating_words(line, scope, *, compact_spacing=False, narrative=False):
    words = [word for word in scope if word.label == "ocr_word" and ":Tesseract:" in word.element_id
             and line.bbox[1] <= (word.bbox[1] + word.bbox[3]) / 2 <= line.bbox[3]
             and intersection(word.bbox, line.bbox)]
    return scoped_word_agreement(line, words, compact_spacing=compact_spacing, narrative=narrative)


AUDIT_PASSAGES = {
    "opinion": r"^In (?:my|our) opinion[, ]+(?:the )?financial statements\s*:",
    "definition": r"^Key audit matters are (?:those )?matters\b",
    "qualification": r"^These matters were addressed in the context of (?:the )?audit\b",
    "additions": r"\b(?:additions|added|new)\b.*\b(?:risks?|key audit matters)\b"
                 r"|\b(?:risks?|key audit matters)\b.*\b(?:additions|added|new)\b",
}


def scoped_narrative_lines(page, source_box, units, checks, retries, reviewed_readings, audit_definition_pages=(),
                           *, established=()):
    """Corroborate individual lines without resolving unrelated text in their region."""
    by_id = {unit.id: unit for unit in units}
    scopes = {line.element_id: scope for region in page.regions for scope in paired_region_readings(region)
              for line in scope if line.label == "ocr_line" and ":PaddleOCR:" in line.element_id}
    lines = sorted((line for region in page.regions for line in region.elements if line.element_id in scopes),
                   key=lambda line: (line.bbox[1], line.bbox[0]))
    selected = {line.element_id: {} for line in lines if "@" in line.raw_text}
    excerpts = {}
    before_definition = any(0 <= number-page.page_number <= 3 for number in audit_definition_pages)
    after_definition = any(0 <= page.page_number-number <= 2 for number in audit_definition_pages)
    for index, anchor in enumerate(lines):
        for kind, pattern in AUDIT_PASSAGES.items():
            if not (before_definition if kind == "opinion" else after_definition):
                continue
            if not re.search(pattern, anchor.raw_text.strip(), re.I):
                continue
            if anchor.element_id in by_id:
                by_id[anchor.element_id].attributes["audit_scope_pending"] = True
            passage = [anchor]
            for line in lines[index+1:]:
                if passage[-1].raw_text.rstrip().endswith(".") or len(passage) == 10:
                    break
                if line.bbox[1] - passage[-1].bbox[1] > 32:
                    break
                if abs(line.bbox[0]-anchor.bbox[0]) <= 32 and any(char.isalnum() for char in line.raw_text):
                    passage.append(line)
            if not passage[-1].raw_text.rstrip().endswith("."):
                continue
            if kind == "additions" and not re.search(r"\b(?:prior|previous)\s+(?:year|period)\b",
                                                       " ".join(line.raw_text for line in passage), re.I):
                continue
            if kind == "qualification":
                # An ambiguous pronoun before the disclaimer need not block its exact wording.
                for offset, line in enumerate(passage[:-1]):
                    match = re.search(r"\b((?:do|does) not provide a separate opinion on)\s*$", line.raw_text, re.I)
                    if not match or corroborating_words(line, scopes[line.element_id], narrative=True):
                        continue
                    peers = sorted((word for word in scopes[line.element_id] if word.label == "ocr_word"
                                    and ":Tesseract:" in word.element_id and occupies(word, line.bbox)
                                    and line.bbox[1] <= (word.bbox[1]+word.bbox[3])/2 <= line.bbox[3]),
                                   key=lambda word: word.bbox[0])
                    trailing = peers[-len(match[1].split()):]
                    if len(peers) <= len(trailing):
                        continue
                    box = bounding_box([point for word in trailing for point in rectangle(word.bbox)])
                    if peers[-len(trailing)-1].bbox[2] > box[0]:
                        continue
                    excerpt = line.model_copy(update={"raw_text": match[1], "bbox": box})
                    if proof := scoped_word_agreement(excerpt, trailing, narrative=True):
                        excerpts[line.element_id] = excerpt, proof
                        passage = passage[offset:]
                        break
            for position, line in enumerate(passage):
                selected[line.element_id] = dict(audit_passage=kind, audit_anchor=anchor.element_id,
                                                  audit_index=position, audit_size=len(passage))

    for line in lines:
        if line.element_id not in selected:
            continue
        context = selected[line.element_id]
        text, proof = excerpts.get(line.element_id, (line, []))
        unit = Unit(id="verified-line:" + line.element_id, kind="text", page=page.page_number,
                    bbox=text.bbox, text=text.raw_text, evidence=[],
                    attributes=dict(context, verification_state="independently_verified",
                                    scoped_ocr_line=True))
        if unit.id in established:
            continue
        if words := proof or corroborating_words(line, scopes[line.element_id], narrative=bool(context)):
            unit.evidence = [line.element_id, *words]
            units.append(unit)
            continue
        if not context:
            continue
        key = "audit-line:" + line.element_id
        specs = [(key + ":source-4x", line.bbox, 4)]
        if specs[0][0] in retries and source_box:
            box = intersection(source_box, (line.bbox[0]-2, line.bbox[1]-1,
                                            line.bbox[2]+2, line.bbox[3]+1))
            if box:
                specs.append((key + ":source-6x", box, 6))
        for review_id, box, scale in specs:
            check = dict(result="audit_line_review", page=page.page_number, bbox=box,
                         unit_id=review_id, alternate=scale == 6, source_scale=scale)
            retry = retries.get(review_id)
            if agreed := admit_rotated_readings(unit, check, retry, reviewed_readings,
                                                prefix="audit-review"):
                unit.text = agreed
                units.append(unit)
                break
            if retry:
                check.update(retry=retry, verification_state="independent_source_readings_unconfirmed")
            checks.append(check)


def verified_numbered_footnotes(regions, units, page, source_box):
    if not source_box:
        return
    for region in regions:
        if not region.bbox or region.bbox[1] <= source_box[3] * .92:
            continue
        for scope in paired_region_readings(region):
            for line in scope:
                if line.label != "ocr_line" or ":PaddleOCR:" not in line.element_id:
                    continue
                note = re.match(r"^(\d{1,3})\s+([A-Z][^.!?]*[.!?])(?:\s|$)", line.raw_text)
                if not note or not (words := corroborating_words(line, scope)):
                    continue
                units.append(Unit(id="verified-footnote:" + line.element_id, kind="footnote", page=page,
                                  bbox=line.bbox, text=f"[{note[1]}] {note[2]}", evidence=[line.element_id, *words],
                                  attributes={"verification_state": "independently_verified"}))


def comparative_chart_facts(elements, units, page, outcomes, regions=()):
    """Recover pairs only from one figure's agreeing OCR and explicit period labels."""
    from app.calculations.monetary import parse_monetary

    readings = [e for e in elements if e.kind == "text" and e.raw_text and area(e.bbox)]
    by_unit = {unit.id: unit for unit in units}

    def horizontal(a, b):
        return max(0, min(a[2], b[2])-max(a[0], b[0])) >= .6 * min(a[2]-a[0], b[2]-b[0])

    def corroborated(item):
        matches = [e for e in readings if compact(e.raw_text) == compact(item.raw_text)
                   and area(intersection(e.bbox, item.bbox)) >= .65 * min(area(e.bbox), area(item.bbox))]
        engines = {re.search(r":(Docling|PP-StructureV3|PaddleOCR|Tesseract):", e.element_id)[1]
                   for e in matches if re.search(r":(Docling|PP-StructureV3|PaddleOCR|Tesseract):", e.element_id)}
        return list(dict.fromkeys(e.element_id for e in matches)) if len(engines) >= 2 else []

    scope_by_reading = {element.element_id: scope for region in regions for scope in paired_region_readings(region)
                        for element in scope if element.label == "ocr_line" and ":PaddleOCR:" in element.element_id}

    used = set()
    for caption in readings:
        parent = caption.attributes.get("parent") or ""
        scoped = scope_by_reading.get(caption.element_id, []) if not parent else []
        if (not (parent.startswith("#/pictures/") or scoped)
                or not FIGURE_CAPTION.fullmatch(caption.raw_text.strip())):
            continue
        owner = outcomes.get(caption.element_id)
        heading = by_unit.get(owner.unit_id) if owner else None
        def proof(item):
            if not scoped:
                return corroborated(item)
            numeric = bool(parse_monetary(item.raw_text) or FIGURE_PERIOD_AMOUNT.fullmatch(item.raw_text.strip()))
            words = corroborating_words(item, scoped, compact_spacing=numeric)
            return [item.element_id, *words] if words else []

        if not heading or heading.id in used or not proof(caption):
            continue
        # The parent is local to this engine result. Do not join neighboring figures
        # or independently running whole-page fallback results by parent name alone.
        group = [e for e in scoped if e.label == "ocr_line" and ":PaddleOCR:" in e.element_id] if scoped else [
            e for e in readings if e.attributes.get("parent") == parent
            and e.element_id.rsplit(":", 1)[0] == caption.element_id.rsplit(":", 1)[0]]
        if sum(bool(FIGURE_CAPTION.fullmatch(e.raw_text.strip())) for e in group) != 1:
            continue
        pairs = []
        for previous in group:
            prior = FIGURE_PERIOD_AMOUNT.fullmatch(previous.raw_text.strip())
            if not prior or not parse_monetary(prior[2]):
                continue
            for current in group:
                amount = parse_monetary(current.raw_text)
                if (not amount or not horizontal(current.bbox, previous.bbox)
                        or not -3 <= previous.bbox[1] - current.bbox[3] <= 20
                        or not (previous.bbox[1] > current.bbox[1] > caption.bbox[3])):
                    continue
                periods = [e for e in group if re.fullmatch(r"\d{4}\s*[-\u2013/]\s*\d{2}", e.raw_text.strip())
                           and horizontal(e.bbox, current.bbox) and e.bbox[1] < current.bbox[1]
                           and -3 <= current.bbox[1] - e.bbox[3] <= 20]
                if len(periods) == 1 and compact(periods[0].raw_text) != compact(prior[1]):
                    pairs.append((current, periods[0], current.raw_text, previous, prior[1], prior[2]))
        if len(pairs) != 1:
            continue
        current, label, amount, previous, prior_period, prior_amount = pairs[0]
        if not all(proof(e) for e in (current, label, previous)):
            continue
        if any(numeric_attributes(v).get("sign") != "unsigned" for v in (amount, prior_amount)):
            continue
        used.add(heading.id)
        if scoped:
            heading.evidence = list(dict.fromkeys(heading.evidence + proof(caption)))
        for value, period_source, period, literal in ((current, label, label.raw_text.strip(), amount.strip()),
                                                     (previous, previous, prior_period, prior_amount.strip())):
            context = Unit(id=f"chart-period:{value.element_id}", kind="text", page=page,
                           text=period_source.raw_text, bbox=period_source.bbox,
                           evidence=proof(period_source), attributes={"periods": [period]})
            unit = Unit(id=f"chart-comparison:{value.element_id}", kind="text", page=page, text=literal,
                        bbox=value.bbox, evidence=proof(value), links={
                            "row_headers": [heading.id], "chart_category": [heading.id], "unit_context": [heading.id],
                            "column_headers": [context.id], "chart_period_context": [context.id]},
                        attributes={**numeric_attributes(literal), "periods": [period],
                                    "verification_state": "independent_ocr_match",
                                    "relationship_verification": "same_figure_geometry_and_cross_engine_value",
                                    "comparative_figure_pair": True,
                                    **({"scoped_word_proof": True} if scoped else {}),
                                    "source_literal_with_period": value is previous})
            units.extend((context, unit))



def verify_financial_numeric_review(check, retry):
    """Require agreement with an independent, bounded OCR reading."""
    if not retry:
        return "not_reviewed"

    attempt = retry.get("attempt") or {}

    if (
        attempt.get("status") != "extracted"
        or attempt.get("error")
        or attempt.get("tool") != "Tesseract"
        or attempt.get("scope_id") != check.get("unit_id")
        or tuple(attempt.get("scope_bbox") or ())
           != tuple(check.get("bbox") or ())
        or not attempt.get("input_artifact_sha256")
    ):
        return "review_failed_or_blank"

    readings = retry.get("readings") or []

    if not readings:
        return "review_failed_or_blank"

    original = check.get("raw_text") or ""
    reviewed = " ".join(
        reading.get("raw_text") or ""
        for reading in readings
    )

    def normalize(value):
        return compact(value).replace("\u2212", "-")

    if not numeric_attributes(original):
        return "invalid_numeric_candidate"

    if not numeric_attributes(normalize(reviewed)):
        return "invalid_independent_numeric_reading"

    if normalize(original) != normalize(reviewed):
        return "independent_reading_conflict"

    return "independent_numeric_match"




def ordered_review_readings(check, readings):
    angle = check.get("orientation_correction_degrees")
    if check.get("result") == "rotated_context_review" and angle in {-90, 90}:
        return sorted(readings, key=lambda item: angle * (item["bbox"][1] + item["bbox"][3]))
    return readings


def verified_dual_ocr_text(check, retry):
    """Validate independent OCR agreement within the same source region."""
    if not retry:
        return None

    paddle = retry.get("paddle_review") or {}
    first = retry.get("attempt") or {}
    second = paddle.get("attempt") or {}

    expected_id = check.get("unit_id")
    expected_box = tuple(check.get("bbox") or ())

    if not expected_id or len(expected_box) != 4:
        return None

    if first.get("tool") != "Tesseract":
        return None

    if second.get("tool") != "PaddleOCR":
        return None

    if first.get("scope_id") != expected_id:
        return None

    if second.get("scope_id") != expected_id + ":paddle":
        return None

    for attempt in (first, second):
        if attempt.get("status") != "extracted":
            return None
        if attempt.get("error"):
            return None
        if tuple(attempt.get("scope_bbox") or ()) != expected_box:
            return None

    artifact = first.get("input_artifact_sha256")

    if not artifact or artifact != second.get("input_artifact_sha256"):
        return None

    def normalize(text):
        if check.get("result") == "audit_line_review":
            return narrative_ocr_text(text)
        if check.get("result") == "financial_header_review":
            return normalize_financial_scope_text(text)
        if check.get("result") == "rotated_context_review":
            return normalize_rotated_declaration(text)
        return " ".join(text.casefold().replace("&", " and ").split())

    texts = []

    for review in (retry, paddle):
        readings = review.get("readings") or []

        if not readings:
            return None

        for reading in readings:
            box = reading.get("bbox") or ()

            if len(box) != 4:
                return None

            if box[2] <= box[0] or box[3] <= box[1]:
                return None

            if (
                box[0] < expected_box[0] - 1
                or box[1] < expected_box[1] - 1
                or box[2] > expected_box[2] + 1
                or box[3] > expected_box[3] + 1
            ):
                return None

        text = " ".join(
            reading.get("raw_text") or ""
            for reading in ordered_review_readings(check, readings)
        ).strip()

        if not text:
            return None

        texts.append(text)

    if normalize(texts[0]) != normalize(texts[1]):
        return None

    if check.get("result") == "financial_header_review":
        return strip_scope_note_marker(texts[1])
    return texts[1]


def normalize_verified_date(value):
    """Normalize complete calendar dates without changing their meaning."""
    from datetime import datetime
    import re

    text = str(value or "").strip()

    match = re.fullmatch(
        r"([0-9]{1,2})\s*([A-Za-z]+)\s+([0-9]{4}),?",
        text
    )

    if not match:
        return None

    day, month, year = match.groups()

    try:
        return datetime.strptime(
            f"{day} {month} {year}", "%d %B %Y"
        ).date().isoformat()
    except ValueError:
        return None


def _verify_financial_row_label_original(check, retry):
    """Verify a recovered row label against independent OCR."""
    candidate = check.get("candidate_label") or ""

    if not candidate.strip() or not check.get("label_evidence"):
        return "missing_source_label"

    if not retry:
        return "not_reviewed"

    attempt = retry.get("attempt") or {}

    if (
        attempt.get("status") != "extracted"
        or attempt.get("error")
        or attempt.get("tool") != "Tesseract"
        or attempt.get("scope_id") != check.get("unit_id")
        or tuple(attempt.get("scope_bbox") or ())
           != tuple(check.get("bbox") or ())
        or not attempt.get("input_artifact_sha256")
    ):
        return "review_failed_or_blank"

    readings = retry.get("readings") or []

    reviewed = " ".join(
        reading.get("raw_text") or ""
        for reading in readings
    )

    if not reviewed.strip():
        return "review_failed_or_blank"

    def normalize(text):
        return " ".join(text.split()).casefold()

    if normalize(candidate) != normalize(reviewed):
        return "independent_label_conflict"

    return "independent_label_match"


def verify_financial_row_label(check, retry):
    result = _verify_financial_row_label_original(check, retry)

    if result != "independent_label_conflict":
        return result

    if check.get("result") != "financial_period_review":
        return result

    candidate = normalize_verified_date(
        check.get("candidate_label")
    )

    observed = normalize_verified_date(
        " ".join(
            reading.get("raw_text", "")
            for reading in (retry or {}).get("readings", [])
        )
    )

    if candidate is not None and candidate == observed:
        return "independent_label_match"

    return result




def admit_verified_financial_units(units, checks):
    """Convert independently verified financial candidates into linked cells."""

    existing = {unit.id: unit for unit in units}
    reviews = defaultdict(list)

    for check in checks:
        reviews[check.get("result")].append(check)

    def bounds(boxes):
        return (
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        )

    def evidence_available(ids, page):
        return bool(ids) and all(
            any(
                evidence_id in unit.evidence and unit.page == page
                for unit in existing.values()
            )
            for evidence_id in ids
        )

    for geometry in reviews["financial_geometry_candidate"]:
        page = geometry["page"]
        contexts = geometry.get("verified_column_contexts", [])
        column_count = geometry.get("column_count", 0)

        if not column_count or not contexts:
            continue

        columns = {
            context["column_index"]: context
            for context in contexts
        }

        if len(columns) != len(contexts) or not set(columns).issubset(range(column_count)):
            continue

        table_id = f"verified-financial-table:{page}"

        if table_id in existing:
            continue

        staged = []
        header_ids = {}
        admitted_sources = set()
        admitted_count = 0

        for index, context in sorted(columns.items()):
            evidence = list(dict.fromkeys(
                [context["period_evidence_id"]]
                + context.get("scope_evidence_ids", [])
            ))

            boxes = (
                [context.get("period_bbox")]
                + context.get("scope_bboxes", [])
            )

            if not all(boxes) or not evidence_available(evidence, page):
                continue

            header_id = f"{table_id}:column:{index}"

            staged.append(Unit(
                id=header_id,
                kind="cell",
                page=page,
                bbox=bounds(boxes),
                text=f'{context["scope_raw_text"]} {context["period"]}',
                evidence=evidence,
                parent_table=table_id,
                row=0,
                column=index + 1,
                role="column_header",
                attributes={
                    "periods": [context["period"]],
                    "scope": context.get("scope"),
                    "restated": context.get("restated"),
                    "verification_state": "independently_verified",
                },
            ))

            header_ids[index] = header_id

        if not header_ids:
            continue

        for row_index, row in enumerate(geometry.get("rows", [])):
            cells = row.get("cells", [])

            if len(cells) != column_count:
                continue

            labels = [
                check for check in reviews["financial_row_label_review"]
                if check.get("page") == page
                and check.get("row_index") == row_index
                and check.get("verification_state") == "independent_label_match"
            ]

            if len(labels) != 1:
                continue

            label = labels[0]
            label_evidence = label.get("label_evidence", [])

            if not evidence_available(label_evidence, page):
                continue

            label_id = f"{table_id}:row:{row_index}"
            row_units = []
            row_sources = set()

            for index, cell in enumerate(cells):
                if cell is None or index not in header_ids:
                    continue

                source_id = cell["source_id"]

                if source_id in admitted_sources or source_id in row_sources:
                    continue

                matches = [
                    check for check in reviews["financial_numeric_review"]
                    if check.get("page") == page
                    and check.get("row_index") == row_index
                    and check.get("column_index") == index
                    and check.get("evidence") == [source_id]
                    and check.get("verification_state") == "independent_numeric_match"
                ]

                if len(matches) != 1:
                    continue

                if not evidence_available([source_id], page):
                    continue

                if any(
                    source_id in unit.evidence
                    and unit.attributes.get("numeric_literal") is not None
                    for unit in existing.values()
                ):
                    continue

                value = cell["raw_text"]
                attributes = numeric_attributes(value)

                if "numeric_literal" not in attributes:
                    continue

                context = columns[index]

                attributes.update({
                    "periods": [context["period"]],
                    "scope": context.get("scope"),
                    "restated": context.get("restated"),
                    "verification_state": "independently_verified",
                })

                row_units.append(Unit(
                    id=f"{table_id}:value:{row_index}:{index}",
                    kind="cell",
                    page=page,
                    bbox=cell["bbox"],
                    text=value,
                    evidence=[source_id],
                    parent_table=table_id,
                    row=row_index + 1,
                    column=index + 1,
                    role="value",
                    links={
                        "row_headers": [label_id],
                        "column_headers": [header_ids[index]],
                    },
                    attributes=attributes,
                ))

                row_sources.add(source_id)

            if not row_units:
                continue

            staged.append(Unit(
                id=label_id,
                kind="cell",
                page=page,
                bbox=label["bbox"],
                text=label["candidate_label"],
                evidence=label_evidence,
                parent_table=table_id,
                row=row_index + 1,
                column=0,
                role="row_header",
                attributes={
                    "verification_state": "independently_verified"
                },
            ))

            staged.extend(row_units)
            admitted_sources.update(row_sources)
            admitted_count += len(row_units)

        if not admitted_count:
            continue

        table = Unit(
            id=table_id,
            kind="table",
            page=page,
            bbox=bounds([unit.bbox for unit in staged]),
            evidence=list(dict.fromkeys(
                evidence_id
                for unit in staged
                for evidence_id in unit.evidence
            )),
            links={"cells": [unit.id for unit in staged]},
            attributes={
                "cell_count": len(staged),
                "recovery_method": "verified_financial_geometry",
                "verification_state": "independently_verified",
            },
        )

        units.extend([table] + staged)

        existing.update({
            unit.id: unit for unit in [table] + staged
        })

        geometry["verified_facts_admitted"] = admitted_count

    return units


def admit_authenticated_financial_artifact(source_units, financial_values, checks, monetary_reviews):
    """Rebind already authenticated numeric units to verified table geometry.

    Artifact byte identity and independent OCR authentication are enforced by
    ``admit_recovery_artifacts`` before this structural admission helper runs.
    """
    existing = {unit.id: unit for unit in source_units}
    parsed_values = [value if isinstance(value, Unit) else Unit.model_validate(value)
                     for value in financial_values]
    # A retry may replay the same receipt. Identical records are harmless and
    # idempotent; conflicting records with a stable ID fail closed.
    unique_values = {}
    for value in parsed_values:
        prior = unique_values.get(value.id)
        if prior is not None and prior.model_dump(mode="json") != value.model_dump(mode="json"):
            raise ValueError("Conflicting financial artifact value identifier")
        unique_values[value.id] = value
    verified_values = [value for value in unique_values.values()
                       if value.attributes.get("verification_state") == "independently_verified"]
    geometries = {item.get("page"): item for item in checks
                  if item.get("result") == "financial_geometry_candidate"}
    reviews = {item.get("verified_unit_id"): item for item in monetary_reviews
               if item.get("verification_state") == "independent_monetary_match"}
    rows_by_table = defaultdict(dict)
    columns_by_table = defaultdict(dict)
    contexts_by_id = {}

    def bounds(boxes):
        return (min(box[0] for box in boxes), min(box[1] for box in boxes),
                max(box[2] for box in boxes), max(box[3] for box in boxes))

    grouped_values = defaultdict(list)
    for value in verified_values:
        if (value.kind != "cell" or value.role != "value" or not value.page or not value.bbox
                or not value.attributes.get("numeric_literal") or not value.links.get("row_headers")
                or not value.links.get("column_headers") or not value.links.get("unit_context")):
            continue
        geometry = geometries.get(value.page)
        if geometry is None or value.row is None or value.column is None:
            continue
        row_index, column_index = value.row - 1, value.column - 1
        grid = geometry.get("rows", [])
        context = next((item for item in geometry.get("verified_column_contexts", [])
                        if item.get("column_index") == column_index), None)
        if not (0 <= row_index < len(grid)) or context is None:
            continue
        if not all(any(source in unit.evidence and unit.page == value.page for unit in source_units)
                   for source in value.evidence):
            # The exact source identity must already belong to a source unit on this page.
            continue
        grouped_values[value.parent_table, row_index].append(value)
        columns_by_table[value.parent_table][column_index] = context
        for context_id in value.links["unit_context"]:
            review = reviews.get(context_id)
            if review:
                contexts_by_id[context_id] = review

    added = []
    row_labels = {}
    for (table_id, row_index), values in grouped_values.items():
        page = values[0].page
        geometry = geometries[page]
        centers = []
        left_edges = []
        for grid_row in geometry.get("rows", []):
            boxes = [cell["bbox"] for cell in grid_row.get("cells", []) if cell and cell.get("bbox")]
            centers.append(sum((box[1] + box[3]) / 2 for box in boxes) / len(boxes) if boxes else None)
            left_edges.append(min((box[0] for box in boxes), default=float("inf")))
        cell_boxes = [value.bbox for value in values]
        center = sum((box[1] + box[3]) / 2 for box in cell_boxes) / len(cell_boxes)
        left = min(box[0] for box in cell_boxes)
        candidates = []
        for unit in source_units:
            box = unit.bbox
            if (unit.page != page or not box or not unit.text.strip() or unit.kind not in {"text", "cell"}
                    or box[2] >= left or "numeric_literal" in unit.attributes):
                continue
            nearest = min((index for index, y in enumerate(centers) if y is not None),
                          key=lambda index: abs((box[1] + box[3]) / 2 - centers[index]))
            if (nearest == row_index and abs((box[1] + box[3]) / 2 - centers[nearest]) <= 9
                    and box[2] < left_edges[nearest] + 1 and unit.evidence):
                candidates.append(unit)
        candidates.sort(key=lambda unit: (unit.bbox[1], unit.bbox[0], unit.id))
        lines = []
        evidence = []
        label_boxes = []
        seen = set()
        for unit in candidates:
            key = (round((unit.bbox[1] + unit.bbox[3]) / 2), compact(unit.text).casefold())
            evidence.extend(unit.evidence)
            label_boxes.append(unit.bbox)
            if key not in seen:
                lines.append(unit.text.strip())
                seen.add(key)
        label = " ".join(lines)
        row_id = values[0].links["row_headers"][0]
        if not label or not evidence:
            continue
        row_labels[table_id, row_index] = Unit(
            id=row_id, kind="cell", page=page, bbox=bounds(label_boxes), text=label,
            evidence=list(dict.fromkeys(evidence)), parent_table=table_id, row=row_index + 1,
            column=0, role="row_header", attributes={
                "verification_state": "independently_verified",
                "relationship_verification": "authenticated_financial_artifact_and_table_geometry",
            },
        )

    table_pages = {}
    for table_id, row_index in grouped_values:
        label = row_labels.get((table_id, row_index))
        if label is not None:
            table_pages[table_id] = geometries[label.page]
    for table_id, geometry in table_pages.items():
        page = geometry["page"]
        table_rows = [row for (parent, _), row in row_labels.items() if parent == table_id]
        contexts = columns_by_table[table_id]
        header_ids = {value.links["column_headers"][0]: value.column - 1
                      for value in verified_values if value.parent_table == table_id and value.page == page}
        for header_id, column_index in header_ids.items():
            context = contexts.get(column_index)
            if context is None:
                continue
            evidence = list(dict.fromkeys([context["period_evidence_id"], *context.get("scope_evidence_ids", [])]))
            boxes = [context.get("period_bbox"), *context.get("scope_bboxes", [])]
            if not evidence or not all(boxes) or not all(any(source in unit.evidence and unit.page == page
                                                                for unit in source_units) for source in evidence):
                continue
            columns_by_table[table_id][column_index] = context
            added.append(Unit(
                id=header_id, kind="cell", page=page, bbox=bounds(boxes),
                text=f"{context['scope_raw_text']} {context['period']}", evidence=evidence,
                parent_table=table_id, row=0, column=column_index + 1, role="column_header",
                attributes={"periods": [context["period"]], "scope": context.get("scope"),
                            "restated": context.get("restated"),
                            "verification_state": "independently_verified"},
            ))
        added.extend(table_rows)
        for context_id, review in contexts_by_id.items():
            if review.get("page") != page:
                continue
            verified = review["verified_context"]
            evidence = list(dict.fromkeys(review.get("evidence", [])))
            if not evidence or not all(any(source in unit.evidence and unit.page == page
                                           for unit in source_units) for source in evidence):
                continue
            added.append(Unit(
                id=context_id, kind="text", page=page, bbox=review["bbox"], text=review["retry"]["text"],
                evidence=evidence, attributes={**verified, "verification_state": "independently_verified"},
            ))

    table_units = []
    for table_id, geometry in table_pages.items():
        page = geometry["page"]
        page_values = [value for value in verified_values if value.parent_table == table_id and value.page == page
                       and (table_id, value.row - 1) in row_labels]
        if not page_values:
            continue
        links = list(dict.fromkeys([value.id for value in page_values]
                                   + [row_labels[table_id, value.row - 1].id for value in page_values]))
        boxes = [value.bbox for value in page_values] + [row_labels[table_id, value.row - 1].bbox
                                                        for value in page_values]
        evidence = list(dict.fromkeys(source for value in page_values for source in value.evidence))
        table_units.append(Unit(
            id=table_id, kind="table", page=page, bbox=bounds(boxes), text="",
            evidence=evidence, links={"cells": links}, attributes={
                "recovery_method": "authenticated_financial_artifact",
                "verification_state": "independently_verified",
            },
        ))

    values_added = [value for value in verified_values
                    if value.row is not None
                    and (value.parent_table, value.row - 1) in row_labels
                    and value.id not in existing]
    added.extend(values_added)
    added = [unit for unit in added if unit.id not in existing]
    table_units = [unit for unit in table_units if unit.id not in existing]
    return list(source_units) + table_units + added


def admit_recovery_artifacts(source_units, artifacts, *, source_pdf_sha256, extraction_sha256,
                             extraction_attempts, review_attempts=()):
    """Authenticate reusable OCR receipts, then structurally admit their facts.

    The receipt is intentionally data-only. It must bind to the exact PDF and
    extraction revision and cite two distinct OCR engines over the same
    authenticated image artifacts. Source IDs and coordinates must already be
    present in reconstruction units; this function never creates source text.
    """
    def attempt_field(attempt, name, default=None):
        return attempt.get(name, default) if isinstance(attempt, dict) else getattr(attempt, name, default)

    known_attempts = {
        (attempt_field(attempt, "input_artifact_sha256"), str(attempt_field(attempt, "tool")),
         attempt_field(attempt, "scope_id"), tuple(attempt_field(attempt, "scope_bbox") or ()))
        for attempt in [*extraction_attempts, *review_attempts]
        if attempt_field(attempt, "status") == "extracted" and attempt_field(attempt, "input_artifact_sha256")
    }
    result = list(source_units)
    for artifact in artifacts or ():
        import json
        from hashlib import sha256
        if (not isinstance(artifact, dict) or artifact.get("version") != 1
                or artifact.get("source_pdf_sha256") != source_pdf_sha256
                or artifact.get("extraction_sha256") != extraction_sha256):
            raise ValueError("Unauthenticated financial recovery artifact")
        payload = {key: value for key, value in artifact.items() if key != "artifact_sha256"}
        canonical_hash = sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                           separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if artifact.get("artifact_sha256") != canonical_hash:
            raise ValueError("Financial recovery artifact digest mismatch")
        readings = artifact.get("independent_readings") or []
        engines = {reading.get("engine") for reading in readings}
        artifact_hashes = {reading.get("input_artifact_sha256") for reading in readings}
        if len(engines) < 2 or None in engines or len(artifact_hashes) != 1 or None in artifact_hashes:
            raise ValueError("Independent OCR provenance is incomplete")
        for reading in readings:
            key = (reading.get("input_artifact_sha256"), reading.get("engine"),
                   reading.get("scope_id"), tuple(reading.get("scope_bbox") or ()))
            if key not in known_attempts:
                raise ValueError("Recovery OCR attempt is not in the authenticated extraction")
            source = next((unit for unit in result if reading.get("evidence_id") in unit.evidence
                           and unit.page == reading.get("page")), None)
            if (source is None or source.text.strip() != str(reading.get("raw_text", "")).strip()
                    or tuple(source.bbox or ()) != tuple(reading.get("bbox") or ())):
                raise ValueError("Recovery reading does not match original source geometry")
        values = artifact.get("financial_values") or []
        geometry_by_page = {}
        for check in artifact.get("checks") or []:
            if check.get("result") == "financial_geometry_candidate":
                if check.get("page") in geometry_by_page:
                    raise ValueError("Ambiguous recovered table geometry")
                geometry_by_page[check.get("page")] = check
        reviews_by_id = {review.get("verified_unit_id"): review
                         for review in artifact.get("monetary_reviews") or []
                         if review.get("verification_state") == "independent_monetary_match"}
        if not values:
            raise ValueError("Recovery artifact contains no financial values")
        evidence_ids = {source for value in values for source in value.get("evidence", [])}
        if not evidence_ids or not all(any(source in unit.evidence for unit in result)
                                       for source in evidence_ids):
            raise ValueError("Recovery artifact source evidence is unavailable")
        for value in values:
            value_evidence = set(value.get("evidence", []))
            literal = value.get("attributes", {}).get("numeric_literal")
            geometry = geometry_by_page.get(value.get("page"))
            row_index, column_index = (value.get("row", 0) - 1, value.get("column", 0) - 1)
            rows = geometry.get("rows", []) if geometry else []
            cells = rows[row_index].get("cells", []) if 0 <= row_index < len(rows) else []
            cell = cells[column_index] if 0 <= column_index < len(cells) else None
            contexts = [context for context in (geometry or {}).get("verified_column_contexts", [])
                        if context.get("column_index") == column_index]
            unit_contexts = [reviews_by_id.get(context_id)
                             for context_id in value.get("links", {}).get("unit_context", [])]
            if (not geometry or value.get("kind") != "cell" or value.get("role") != "value"
                    or not literal or cell is None
                    or cell.get("source_id") not in value_evidence
                    or tuple(cell.get("bbox", ())) != tuple(value.get("bbox", ()))
                    or len(contexts) != 1
                    or value.get("attributes", {}).get("periods") != [contexts[0].get("period")]
                    or any(review is None or review.get("verified_context", {}).get("currency")
                           != value.get("attributes", {}).get("currency")
                           or review.get("verified_context", {}).get("reported_scale")
                           != value.get("attributes", {}).get("reported_scale")
                           for review in unit_contexts)
                    or not value.get("links", {}).get("row_headers")
                    or not value.get("links", {}).get("column_headers")
                    or not value.get("links", {}).get("unit_context")
                    or not all(context in reviews_by_id for context in value["links"]["unit_context"])):
                raise ValueError("Financial recovery value lacks verified table or unit relationships")
            matching_readings = [reading for reading in readings
                                 if reading.get("role") == "value"
                                 and reading.get("evidence_id") in value_evidence
                                 and reading.get("raw_text", "").strip() == str(literal).strip()
                                 and any(reading.get("evidence_id") in unit.evidence
                                         and unit.page == value.get("page")
                                         and unit.text.strip() == reading.get("raw_text", "").strip()
                                         and tuple(unit.bbox or ()) == tuple(reading.get("bbox") or ())
                                         for unit in result)]
            if not literal or len({reading.get("engine") for reading in matching_readings}) < 2:
                raise ValueError("Financial literal lacks independent source readings")
            label_readings = [reading for reading in readings
                              if reading.get("role") == "row_label"
                              and reading.get("page") == value.get("page")
                              and reading.get("row_index") == row_index]
            if (len({reading.get("engine") for reading in label_readings}) < 2
                    or len({" ".join(reading.get("raw_text", "").casefold().split())
                            for reading in label_readings}) != 1
                    or not label_readings[0].get("raw_text", "").strip()):
                raise ValueError("Financial row label lacks independent source readings")
        result = admit_authenticated_financial_artifact(
            result, values, artifact.get("checks") or [], artifact.get("monetary_reviews") or []
        )
        by_id = {unit.id: unit for unit in result}
        for value in values:
            row_id = value.get("links", {}).get("row_headers", [None])[0]
            observed = by_id.get(row_id)
            labels = [reading for reading in readings if reading.get("role") == "row_label"
                      and reading.get("page") == value.get("page")
                      and reading.get("row_index") == value.get("row", 0) - 1]
            if (observed is None or not labels
                    or " ".join(observed.text.casefold().split())
                    != " ".join(labels[0].get("raw_text", "").casefold().split())):
                raise ValueError("Recovered row label conflicts with verified geometry")
    return result


def authenticated_rotated_table_receipts(units, checks, retries, *, source_pdf_sha256, extraction_sha256):
    """Build authenticated receipts only from source-bound, independently reviewed rotated tables."""
    import json
    from hashlib import sha256

    rotated_pages = {unit.page for unit in units if unit.kind == "table"
                     and unit.attributes.get("recovery_method") == "rotated_table_region_extraction"}
    receipts = []
    all_review_attempts = []
    for page in sorted(rotated_pages):
        geometry = [check for check in checks if check.get("result") == "financial_geometry_candidate"
                    and check.get("page") == page and check.get("verified_column_contexts")]
        if len(geometry) != 1:
            continue
        values = [unit for unit in units if unit.kind == "cell" and unit.role == "value"
                  and unit.page == page and unit.attributes.get("verification_state") == "independently_verified"
                  and unit.attributes.get("numeric_literal") and unit.links.get("row_headers")
                  and unit.links.get("column_headers") and unit.links.get("unit_context")]
        monetary = [check for check in checks if check.get("result") == "financial_monetary_review"
                    and check.get("page") == page and check.get("verification_state") == "independent_monetary_match"]
        if not values or not monetary:
            continue
        readings = []
        review_attempts = []
        complete = True
        for value in values:
            check = next((c for c in checks if c.get("result") == "financial_numeric_review"
                          and c.get("unit_id") == value.id), None)
            retry = (retries or {}).get(value.id) or (check or {}).get("retry") or {}
            first, second = retry.get("attempt") or {}, (retry.get("paddle_review") or {}).get("attempt") or {}
            if verify_financial_numeric_review(check or {}, retry) != "independent_numeric_match" \
                    or first.get("tool") != "Tesseract" or second.get("tool") != "PaddleOCR" \
                    or first.get("status") != "extracted" or second.get("status") != "extracted" \
                    or first.get("input_artifact_sha256") != second.get("input_artifact_sha256") \
                    or tuple(first.get("scope_bbox") or ()) != tuple(value.bbox or ()) \
                    or tuple(second.get("scope_bbox") or ()) != tuple(value.bbox or ()):
                complete = False
                break
            source_by_reading = {}
            for engine, attempt, review in (("Tesseract", first, retry),
                                            ("PaddleOCR", second, retry.get("paddle_review") or {})):
                engine_readings = review.get("readings") or []
                if len(engine_readings) != 1:
                    complete = False
                    break
                for reading in engine_readings:
                    source_id = next((source for source in value.evidence if any(
                        source in unit.evidence and unit.page == page
                        and unit.text.strip() == str(reading.get("raw_text", "")).strip()
                        and tuple(unit.bbox or ()) == tuple(reading.get("bbox") or ()) for unit in units)), None)
                    if not source_id or reading.get("raw_text", "").strip() != value.text.strip():
                        complete = False
                        break
                    readings.append({"role": "value", "page": page, "engine": engine,
                                     "input_artifact_sha256": attempt["input_artifact_sha256"],
                                     "scope_id": attempt["scope_id"], "scope_bbox": attempt["scope_bbox"],
                                     "evidence_id": source_id, "raw_text": reading.get("raw_text", ""),
                                     "bbox": reading.get("bbox")})
                if not complete:
                    break
            if not complete:
                break
            review_attempts.extend([first, second])
            row_index = value.row - 1
            label_check = next((c for c in checks if c.get("result") == "financial_row_label_review"
                                and c.get("page") == page and c.get("row_index") == row_index
                                and c.get("verification_state") == "independent_label_match"), None)
            label_retry = (retries or {}).get(label_check.get("unit_id")) if label_check else None
            label_retry = label_retry or (label_check or {}).get("retry") or {}
            label_text = verified_dual_ocr_text(label_check or {}, label_retry)
            if not label_text:
                complete = False
                break
            for engine, attempt, review in (("Tesseract", label_retry.get("attempt") or {}, label_retry),
                                            ("PaddleOCR", (label_retry.get("paddle_review") or {}).get("attempt") or {},
                                             label_retry.get("paddle_review") or {})):
                engine_readings = review.get("readings") or []
                if len(engine_readings) != 1 or not attempt.get("input_artifact_sha256"):
                    complete = False
                    break
                reading = engine_readings[0]
                source = next((u for u in units if u.page == page
                               and u.text.strip() == str(reading.get("raw_text", "")).strip()
                               and u.bbox and tuple(u.bbox) == tuple(reading.get("bbox") or ()) and u.evidence), None)
                if not source or " ".join(str(reading.get("raw_text", "")).casefold().split()) != \
                        " ".join(label_text.casefold().split()):
                    complete = False
                    break
                readings.append({"role": "row_label", "page": page, "row_index": row_index,
                                 "engine": engine, "input_artifact_sha256": attempt["input_artifact_sha256"],
                                 "scope_id": attempt.get("scope_id"), "scope_bbox": attempt.get("scope_bbox"),
                                 "evidence_id": source.evidence[0], "raw_text": reading["raw_text"],
                                 "bbox": reading.get("bbox")})
                review_attempts.append(attempt)
            if not complete:
                break
        if not complete or len({r["input_artifact_sha256"] for r in readings}) != 1:
            continue
        payload = {"version": 1, "source_pdf_sha256": source_pdf_sha256,
                   "extraction_sha256": extraction_sha256,
                   "financial_values": [unit.model_dump(mode="json") for unit in values],
                   "checks": geometry, "monetary_reviews": monetary, "independent_readings": readings}
        payload["artifact_sha256"] = sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        receipts.append(payload)
        all_review_attempts.extend(review_attempts)
    return receipts, all_review_attempts


def admit_rotated_readings(unit, check, retry, readings, *, preserve_text=False, prefix="rotated-review"):
    """Bind both source-crop readings to one reconstructed cell or declaration."""
    agreed = verified_dual_ocr_text(check, retry)
    normalize = (normalize_rotated_declaration if check.get("result") == "rotated_context_review"
                 else lambda text: compact(text).casefold())
    if not agreed or (preserve_text and normalize(agreed) != normalize(unit.text)):
        return None
    paired = [retry, retry["paddle_review"]]
    if any(len(item["readings"]) > 16 for item in paired):
        return None
    for item in paired:
        attempt = item["attempt"]
        for index, observation in enumerate(ordered_review_readings(check, item["readings"])):
            raw_id = f'{prefix}:{attempt["scope_id"]}:{index}'
            data = {**observation, "element_id": raw_id}
            readings.append(ReviewedReading(page=unit.page, unit_id=unit.id, attempt=attempt, reading=data,
                                            source_crop=retry.get("source_crop")))
            unit.evidence.append(raw_id)
    unit.attributes["dual_cell_review"] = True
    return agreed


def admit_reviewed_rotated_facts(units, checks, pdf_sha256, extraction_sha256):
    """Admit only independently read, unambiguous cells with complete table context."""
    from hashlib import sha256
    import json

    by_id = {unit.id: unit for unit in units}
    admitted = defaultdict(list)
    for cell in units:
        attr = cell.attributes
        table = by_id.get(cell.parent_table)
        if (not table or table.attributes.get("recovery_method") != "rotated_table_region_extraction"
                or cell.role != "value" or not attr.get("numeric_literal") or not attr.get("dual_cell_review")
                or len(attr.get("periods", [])) != 1 or attr.get("unit_context_conflict")
                or not attr.get("currency") or not attr.get("reported_scale")):
            continue
        row_headers = cell.links.get("row_headers", [])
        column_headers = cell.links.get("column_headers", [])
        contexts = cell.links.get("unit_context", [])
        if (len(row_headers) != 1 or not column_headers or len(contexts) != 1
                or any(not by_id[ref].attributes.get("dual_cell_review")
                       for ref in row_headers + column_headers + contexts)
                or any(mixed_period_header(by_id[ref].text) for ref in column_headers)):
            continue
        attr.update(verification_state="independently_verified",
                    relationship_verification="dual_ocr_and_rotated_ruled_grid")
        admitted[table.id].append(cell)
    for table_id, facts in admitted.items():
        proof = {"source_pdf_sha256": pdf_sha256, "extraction_sha256": extraction_sha256,
                 "cells": [cell.model_dump(mode="json") for cell in facts]}
        digest = sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest()
        checks.append(dict(result="authenticated_financial_recovery_receipt", page=facts[0].page,
                           table_id=table_id, artifact_sha256=digest, method="dual_ocr_and_rotated_ruled_grid",
                           source_pdf_sha256=pdf_sha256, extraction_sha256=extraction_sha256))


def audit_definition_page_numbers(extraction):
    return {page.page_number for page in extraction.pages for region in page.regions
            for element in region.elements if element.label == "ocr_line" and element.raw_text
            and re.search(AUDIT_PASSAGES["definition"], element.raw_text.strip(), re.I)}


def reconstruct(extraction, analysis, intake, extraction_hash, retries=None):
    started = perf_counter()
    retries = retries or {}
    units, outcomes, unresolved, checks = [], {}, [], []
    reviewed_readings = []
    previous_tables = []
    audit_definition_pages = audit_definition_page_numbers(extraction)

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
                         attributes={"reported_order": element.attributes.get("block_order"),
                                     **({"orientation_correction_degrees": element.attributes["orientation_correction_degrees"],
                                         "recovery_method": element.attributes.get("recovery_method")}
                                        if element.attributes.get("orientation_correction_degrees") is not None else {})})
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
                    attributes={"rotated_table_source": True,
                                **({"cell_polygon": cell.polygon} if len(cell.polygon) == 4 else {})}
                    if table.attributes.get("recovery_method") == "rotated_table_region_extraction" else {},
                )
                bind(cell, unit, "primary_table_cell")
                polygon = unit.attributes.get("cell_polygon")
                if polygon:
                    check = dict(unit_id=unit.id, page=number, bbox=cell.bbox, result="rotated_cell_review")
                    checks.append(check)
                    agreed = admit_rotated_readings(unit, check, retries.get(unit.id), reviewed_readings)
                    # Independent reviewers can resolve conflicting PP/native observations only
                    # inside this specific ruled cell.
                    if agreed:
                        value = agreed
                        native = []
                    elif not value.strip() or attr.get("geometry_source") == "aligned_numeric_gutters":
                        unresolved.append(Outcome(source_id=cell.element_id, unit_id=unit.id,
                                                  reason="rotated_cell_reading_unverified"))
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
                elif not polygon and not value.strip() and cell.bbox:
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
            if table.attributes.get("recovery_method") == "rotated_table_region_extraction":
                # A verified fiscal heading may occupy a separate header row.
                for cell in cells:
                    if (cell.attributes.get("dual_cell_review") and PERIOD.fullmatch(cell.text)
                            and re.search(r"\d{4}\s*[-\u2013/]\s*\d{2,4}", cell.text)
                            and any(later.column == cell.column and later.row > cell.row
                                    and later.attributes.get("numeric_literal") for later in cells)
                            and not any(earlier.column == cell.column and earlier.row < cell.row
                                        and earlier.attributes.get("numeric_literal") for earlier in cells)):
                        cell.role = "column_header"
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


        checks.extend(discover_page_financial_candidates(page, page_analysis.source_box, outcomes))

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

        visual_card_facts(raw, page_units, number, outcomes, page.regions)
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
        rotated_tables = [u for u in page_units if u.kind == "table"
                          and u.attributes.get("recovery_method") == "rotated_table_region_extraction"]
        if len(rotated_tables) == 1:
            seen_declarations = set()
            for u in page_units:
                if u.kind not in {"text", "heading"} or not u.bbox or not monetary_context(u.text):
                    continue
                declaration = (compact(u.text), tuple(u.bbox))
                if declaration in seen_declarations:
                    continue
                seen_declarations.add(declaration)
                key = "rotated-context:" + u.id
                check = dict(unit_id=key, page=number, bbox=u.bbox, result="rotated_context_review")
                angle = rotated_tables[0].attributes.get("orientation_correction_degrees")
                if angle in {-90, 90} and u.bbox[3] - u.bbox[1] > 2 * (u.bbox[2] - u.bbox[0]):
                    check["orientation_correction_degrees"] = angle
                checks.append(check)
                admit_rotated_readings(u, check, retries.get(key), reviewed_readings, preserve_text=True)
        comparative_chart_facts(raw, page_units, number, outcomes, page.regions)
        verified_numbered_footnotes(page.regions, page_units, number, page_analysis.source_box)
        scoped_narrative_lines(page, page_analysis.source_box, page_units, checks, retries, reviewed_readings,
                               audit_definition_pages)
        units.extend(reading_order(page_units, page_analysis))

    for check in checks:
        if check.get("result") in {
            "financial_header_review",
            "financial_numeric_review",
            "financial_row_label_review",
            "financial_monetary_review",
        }:
            retry = retries.get(check["unit_id"])
            check["retry"] = retry

            if retry is None:
                check["verification_state"] = "not_reviewed"
            elif retry.get("attempt", {}).get("status") != "extracted":
                check["verification_state"] = "review_failed_or_blank"
            elif not retry.get("readings"):
                check["verification_state"] = "review_failed_or_blank"
            else:
                check["verification_state"] = "independent_reading_available"

            if check["result"] == "financial_numeric_review":
                check["verification_state"] = verify_financial_numeric_review(
                    check, retry
                )

    for check in checks:
        if check.get("result") == "financial_row_label_review":
            check["verification_state"] = verify_financial_row_label(
                check, check.get("retry")
            )


    for header in list(checks):
        if header.get("result") != "financial_header_review":
            continue

        period = header.get("period")
        bbox = header.get("period_bbox")
        evidence = header.get("period_evidence_id")

        if not period or not bbox or not evidence:
            continue

        review_id = f'{header["unit_id"]}:period'
        retry = (retries or {}).get(review_id)

        period_check = {
            "result": "financial_period_review",
            "unit_id": review_id,
            "page": header["page"],
            "column_index": header["column_index"],
            "bbox": bbox,
            "candidate_label": period,
            "label_evidence": [evidence],
            "evidence": [evidence],
            "retry": retry,
        }

        period_check["verification_state"] = (
            verify_financial_row_label(period_check, retry)
        )

        checks.append(period_check)



    # Recover associations using corroborated original source units.
    def normalized_label(text):
        return " ".join(
            text.casefold().replace("&", " and ").split()
        )

    page_sources = defaultdict(list)

    for unit in units:
        if unit.page and unit.bbox and unit.text and unit.evidence:
            if unit.kind == "text":
                page_sources[unit.page].append(unit)

    for check in checks:
        if check.get("result") != "financial_row_label_review":
            continue

        text = verified_dual_ocr_text(check, check.get("retry"))

        if not text:
            continue

        box = check["bbox"]

        matches = [
            unit for unit in page_sources[check["page"]]
            if normalized_label(unit.text) == normalized_label(text)
            and unit.bbox[0] >= box[0] - 2
            and unit.bbox[2] <= box[2] + 2
            and unit.bbox[1] >= box[1] - 2
            and unit.bbox[3] <= box[3] + 2
        ]

        recovery_method = "original_source_and_dual_ocr"

        if not matches:
            candidates = []

            for unit in page_sources[check["page"]]:
                if unit.kind != "text":
                    continue

                b = unit.bbox

                if b[0] < box[0] - 2 or b[2] > box[2] + 2:
                    continue

                height = b[3] - b[1]

                if height <= 0:
                    continue

                overlap = max(
                    0,
                    min(b[3], box[3]) - max(b[1], box[1])
                )

                if overlap / height < 0.60:
                    continue

                if not normalized_label(unit.text):
                    continue

                candidates.append(unit)

            candidates.sort(
                key=lambda u: (u.bbox[1], u.bbox[0])
            )

            target = normalized_label(text)
            sequences = []

            for start in range(len(candidates)):
                for end in range(
                    start + 2,
                    min(len(candidates), start + 8) + 1
                ):
                    sequence = candidates[start:end]

                    combined = normalized_label(
                        " ".join(u.text for u in sequence)
                    )

                    if combined != target:
                        continue

                    valid = True

                    for first, second in zip(
                        sequence, sequence[1:]
                    ):
                        h1 = first.bbox[3] - first.bbox[1]
                        h2 = second.bbox[3] - second.bbox[1]

                        center1 = (
                            first.bbox[1] + first.bbox[3]
                        ) / 2

                        center2 = (
                            second.bbox[1] + second.bbox[3]
                        ) / 2

                        gap = second.bbox[1] - first.bbox[3]

                        if (
                            center2 <= center1
                            or gap > max(h1, h2)
                            or gap < -0.5 * min(h1, h2)
                            or abs(
                                first.bbox[0] - second.bbox[0]
                            ) > max(h1, h2)
                        ):
                            valid = False
                            break

                    if valid:
                        sequences.append(sequence)

            if len(sequences) != 1:
                continue

            matches = sequences[0]
            recovery_method = "bounded_multiline_dual_ocr"

        elif len(matches) != 1:
            continue

        check["candidate_label"] = " ".join(
            unit.text for unit in matches
        )

        check["label_evidence"] = list(dict.fromkeys(
            evidence
            for unit in matches
            for evidence in unit.evidence
        ))

        check["verification_state"] = "independent_label_match"
        check["recovery_method"] = recovery_method

    associate_reviewed_financial_headers(checks)


    financial_headers = defaultdict(list)
    financial_periods = defaultdict(list)

    for check in checks:
        key = (check.get("page"), check.get("column_index"))

        if check.get("result") == "financial_header_review":
            financial_headers[key].append(check)

        elif check.get("result") == "financial_period_review":
            financial_periods[key].append(check)

    for geometry in checks:
        if geometry.get("result") != "financial_geometry_candidate":
            continue


        contexts = list(geometry.get("scope_contexts", []))
        existing_columns = {
            c["column_index"] for c in contexts
        }

        for period_context in geometry.get("period_contexts", []):
            index = period_context["column_index"]

            if index in existing_columns:
                continue

            key = (geometry["page"], index)
            headers = financial_headers.get(key, [])

            if len(headers) != 1:
                continue

            header = headers[0]
            text = verified_dual_ocr_text(
                header, header.get("retry")
            )

            if not text:
                continue

            match = re.fullmatch(
                r"(Core Department & Agencies|Departmental Group)"
                r"( \(Restated\))?",
                text,
                flags=re.IGNORECASE,
            )

            if not match:
                continue

            box = header["bbox"]

            candidates = [
                unit for unit in page_sources[geometry["page"]]
                if unit.bbox[0] >= box[0] - 2
                and unit.bbox[2] <= box[2] + 2
                and unit.bbox[1] >= box[1] - 2
                and unit.bbox[3] <= box[3] + 2
            ]

            candidates.sort(
                key=lambda unit: (unit.bbox[1], unit.bbox[0])
            )

            joined = " ".join(unit.text for unit in candidates)

            recovery_method = "original_source_and_dual_ocr"
            scope_boxes = [unit.bbox for unit in candidates]

            if (
                not candidates
                or normalize_financial_scope_text(joined)
                != normalize_financial_scope_text(text)
            ):
                recovered = recover_spatial_header_sources(
                    text,
                    box,
                    page_sources[geometry["page"]],
                )

                if recovered:
                    candidates = recovered
                    recovery_method = "spatial_source_and_dual_ocr"
                else:
                    # The original OCR may merge neighboring headings. Admit fresh
                    # source readings only for this checked column crop and period.
                    period_reviews = financial_periods[key]
                    if len(period_reviews) != 1 or period_reviews[0].get("verification_state") != "independent_label_match":
                        continue
                    opposing_scope = any(re.fullmatch(
                        r"(?:core department (?:and|&) agencies|departmental group)(?: \(restated\))?",
                        normalize_financial_scope_text(unit.text), flags=re.I)
                        and normalize_financial_scope_text(unit.text) != normalize_financial_scope_text(text)
                        for unit in candidates)
                    if opposing_scope:
                        continue
                    reviewed = Unit(id=header["unit_id"] + ":reviewed-scope", kind="text", page=geometry["page"],
                                    bbox=box, text=text, evidence=[])
                    if not admit_rotated_readings(reviewed, header, header.get("retry"), reviewed_readings,
                                                  preserve_text=True, prefix="financial-review"):
                        continue
                    units.append(reviewed)
                    candidates = [reviewed]
                    recovery_method = "independent_column_scope_ocr"
                scope_boxes = [box]

            contexts.append({
                **period_context,
                "scope": match.group(1),
                "scope_raw_text": text,
                "restated": bool(match.group(2)),
                "scope_evidence_ids": list(dict.fromkeys(
                    evidence
                    for unit in candidates
                    for evidence in unit.evidence
                )),
                "scope_bboxes": scope_boxes,
                "recovery_method": recovery_method,
            })

            existing_columns.add(index)

        verified_contexts = []

        for context in contexts:
            key = (
                geometry["page"],
                context.get("column_index"),
            )

            headers = financial_headers.get(key, [])
            periods = financial_periods.get(key, [])

            if len(headers) != 1 or len(periods) != 1:
                continue

            header = headers[0]
            period = periods[0]

            scope_state = verify_financial_scope(header, context)

            header["scope_verification_state"] = scope_state

            if scope_state != "independent_scope_match":
                continue

            if period.get("verification_state") != "independent_label_match":
                continue

            def normalize_period(value):
                import re
                value = str(value or "").casefold()
                return re.sub(r"\s+", "", value)

            if (
                normalize_period(period.get("candidate_label"))
                != normalize_period(context.get("period"))
            ):
                continue

            if header.get("period_evidence_id") != context.get("period_evidence_id"):
                continue

            verified_contexts.append({
                **context,
                "status": "independently_verified_context",
                "scope_review_id": header["unit_id"],
                "period_review_id": period["unit_id"],
            })

        geometry["verified_column_contexts"] = verified_contexts

    admit_verified_financial_units(units, checks)
    admit_verified_monetary_context(units, checks)
    attach_context(units)
    admit_reviewed_rotated_facts(units, checks, extraction.sha256, extraction_hash)
    recovery_artifacts = list(retries.get("__authenticated_financial_recovery_artifacts__", []))
    review_attempts = []
    if not recovery_artifacts:
        recovery_artifacts, review_attempts = authenticated_rotated_table_receipts(
            units, checks, retries, source_pdf_sha256=extraction.sha256,
            extraction_sha256=extraction_hash,
        )
    if recovery_artifacts:
        extraction_attempts = [attempt for page in extraction.pages for region in page.regions
                               for attempt in region.attempts]
        units = admit_recovery_artifacts(
            units, recovery_artifacts, source_pdf_sha256=extraction.sha256,
            extraction_sha256=extraction_hash, extraction_attempts=extraction_attempts,
            review_attempts=review_attempts,
        )
        for artifact in recovery_artifacts:
            checks.append({"result": "authenticated_financial_recovery_receipt",
                           "artifact_sha256": artifact["artifact_sha256"],
                           "page": next((value["page"] for value in artifact["financial_values"]), None)})
    units.extend(email_units(intake))
    return Reconstruction(run_id=extraction.run_id, document_id=extraction.document_id, sha256=extraction.sha256,
                          extraction_sha256=extraction_hash, email_sha256=intake.email.sha256, units=units,
                          source_outcomes=list(outcomes.values()), unresolved=unresolved, checks=checks,
                          reviewed_readings=reviewed_readings,
                          duration_ms=(perf_counter()-started)*1000)


def infer_horizontal_monthly_headers(cells):
    """Recognize a bounded, independently reviewed monthly count table."""
    from app.calculations.decimal_ops import MONTHS

    if not 6 <= len(cells) <= 26:
        return False

    grid = {}
    for cell in cells:
        coord = (cell.row, cell.column)
        if (
            type(cell.row) is not int
            or type(cell.column) is not int
            or coord in grid
            or cell.row_span != 1
            or cell.column_span != 1
            or cell.attributes.get("dual_cell_review") is not True
            or any(cell.attributes.get(k) for k in
                   ("currency", "reported_scale", "scope"))
        ):
            return False
        grid[coord] = cell

    width = len(cells) // 2
    if set(grid) != {(i, j) for i in range(2) for j in range(width)}:
        return False

    if grid[0, 0].text.strip().lower() not in ("measure", "metric"):
        return False

    metric = grid[1, 0].text.strip().lower()
    if not re.fullmatch(
        r"visits|visitors|employees|orders|tickets|students|deliveries|"
        r"incidents|requests|patients|participants|attendees|"
        r"enrolments|applications", metric
    ):
        return False

    months = [grid[0, j].text.strip().lower() for j in range(1, width)]

    if any(month not in MONTHS for month in months):
        return False
    if len(set(months)) != len(months):
        return False

    for j in range(1, width):
        cell = grid[1, j]
        literal = cell.text.strip()
        if (
            not re.fullmatch(r"[0-9]{1,16}", literal)
            or cell.attributes.get("numeric_literal") != literal
        ):
            return False

    for (i, j), cell in grid.items():
        expected = "column_header" if i == 0 else (
            "row_header" if j == 0 else "value"
        )
        if cell.role not in ("value", expected):
            return False

    for (i, j), cell in grid.items():
        if i == 0:
            cell.role = "column_header"
        elif j == 0:
            cell.role = "row_header"
        else:
            continue
        cell.attributes["role_basis"] = "reviewed_horizontal_monthly_grid"

    return True


def infer_raster_headers(cells):
    if infer_horizontal_monthly_headers(cells):
        return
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


def normalize_rotated_declaration(text):
    return " ".join(text.replace("\u2019", "'").casefold().replace("&", " and ").split())


def mixed_period_header(text):
    return (bool(re.search(r"\b(?:prior|previous)\s+year\b", text, re.I))
            and bool(re.search(r"\b(?:saving|excess|variance)\b", text, re.I)))


def rotated_caption_period(text, headings):
    # The caption describes the current schedule. A prior/comparative heading
    # requires its own explicit date and cannot borrow this one.
    if (not monetary_context(text) or not headings
            or any(re.search(r"\b(?:prior|previous|comparative|restated)\b", heading, re.I)
                   for heading in headings)
            or not any(re.search(r"\b(?:outturn|estimate|actual|saving|excess|variance)\b", heading, re.I)
                       for heading in headings)):
        return None
    match = re.match(r"(?:summary )?table,\s*(\d{4}\s*[-\u2010-\u2015/]\s*\d{2,4})\s*,", text, re.I)
    return match[1] if match else None


def monetary_context(text):
    caption = re.fullmatch(r"(?:summary )?table,\s*\d{4}\s*[-\u2010-\u2015/]\s*\d{2,4},\s*"
                           r"(?:all )?figures(?: presented)? in\s+(.+)", text.strip(), re.IGNORECASE)
    if caption:
        text = caption[1]
    text = re.sub(r"^(?:all\s+)?(?:amounts|figures|values)\s+in\s+", "", text.strip(), flags=re.I)
    if re.fullmatch(r"\u00a3\s*0{3}(?:['\u2019]?s)?", text, re.IGNORECASE):
        return {"currency": "GBP", "reported_scale": "thousands"}
    sterling = re.fullmatch(
        r"\u00a3\s*(k|m|bn|thousands?|millions?|billions?)",
        re.sub(r"^in(?:\s+|(?=\u00a3))", "", text.strip(), flags=re.IGNORECASE),
        re.IGNORECASE,
    )
    if sterling:
        scale = sterling[1].casefold()
        aliases = {
            "k": "thousands",
            "m": "millions",
            "bn": "billions",
        }
        return {
            "currency": "GBP",
            "reported_scale": aliases.get(
                scale, scale.rstrip("s") + "s"
            ),
        }

    if match := MONETARY_SCALE.fullmatch(text.strip()):
        return {"currency": match[1], "reported_scale": match[2].rstrip("s") + "s"}
    fields = {}
    if currency := re.search(r"\bcurrency\s*:\s*([A-Z]{3})\b", text, re.IGNORECASE):
        fields["currency"] = currency[1].upper()
    if scale := re.search(r"\bfigures\s+in\s+([^,.]+)", text, re.IGNORECASE):
        fields["reported_scale"] = scale[1].strip()
    return fields



def admit_verified_monetary_context(units, checks):
    """Preserve independently corroborated monetary declarations."""

    for check in checks:
        if check.get("result") != "financial_monetary_review":
            continue

        text = verified_dual_ocr_text(
            check, check.get("retry")
        )

        if not text:
            check["verification_state"] = "monetary_reading_unresolved"
            continue

        context = monetary_context(text)

        if not context.get("currency") or not context.get("reported_scale"):
            check["verification_state"] = "monetary_context_unresolved"
            continue

        candidates = [
            unit for unit in units
            if unit.page == check["page"]
            and unit.kind == "text"
            and unit.bbox
            and unit.text == check["raw_text"]
            and set(check["evidence"]).issubset(unit.evidence)
        ]

        if len(candidates) != 1:
            check["verification_state"] = "monetary_source_unresolved"
            continue

        original = candidates[0]
        box = check["bbox"]

        tables = [
            unit for unit in units
            if unit.page == check["page"]
            and unit.kind == "table"
            and unit.id.startswith("verified-financial-table:")
            and unit.bbox
        ]

        if len(tables) != 1:
            check["verification_state"] = "monetary_table_unresolved"
            continue

        table = tables[0]

        headers = [
            unit for unit in units
            if unit.parent_table == table.id
            and unit.role == "column_header"
            and unit.bbox
        ]

        if not headers:
            continue

        header_top = min(h.bbox[1] for h in headers)
        header_bottom = max(h.bbox[3] for h in headers)

        if (
            box[0] < table.bbox[0] - 5
            or box[2] > table.bbox[2] + 5
            or box[1] < header_top - 5
            or box[3] > header_bottom + 5
        ):
            check["verification_state"] = "monetary_geometry_unresolved"
            continue

        recovered_id = check["unit_id"] + ":verified"

        if any(unit.id == recovered_id for unit in units):
            continue

        units.append(Unit(
            id=recovered_id,
            kind="text",
            page=check["page"],
            bbox=original.bbox,
            text=text,
            evidence=list(original.evidence),
            attributes={
                **context,
                "original_reading": original.text,
                "verification_state": "independently_verified",
                "recovery_method": "dual_ocr_monetary_review",
            },
        ))

        check["verification_state"] = "independent_monetary_match"
        check["verified_context"] = context
        check["verified_unit_id"] = recovered_id

    return units


def attach_context(units):
    notes = [u for u in units if u.kind == "footnote"]
    tables = {u.id: u for u in units if u.kind == "table"}
    by_id = {u.id: u for u in units}
    rotated_declarations = {}
    for table in tables.values():
        angle = table.attributes.get("orientation_correction_degrees")
        if (table.attributes.get("recovery_method") != "rotated_table_region_extraction"
                or angle not in {-90, 90} or not table.bbox):
            continue
        x0, y0, x1, y1 = table.bbox
        candidates = [u for u in units if u.page == table.page and u.kind in {"text", "heading"}
                      and u.bbox and u.attributes.get("dual_cell_review")
                      and monetary_context(u.text) and u.bbox[1] >= y0 - 5 and u.bbox[3] <= y1 + 5
                      and -2 <= (x0 - u.bbox[2] if angle == -90 else u.bbox[0] - x1) <= 40]
        if len(candidates) == 1:
            rotated_declarations[table.id] = candidates[0]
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
                        and (monetary_context(u.text) or
                             re.search(r"\b(?:currency|units?|figures\s+in)\s*[: ]", u.text, re.IGNORECASE))]
        if declaration := rotated_declarations.get(table.id):
            declarations = [declaration]
            headings = [by_id[ref].text for ref in unit.links.get("column_headers", [])]
            if not unit.attributes.get("periods") and (period := rotated_caption_period(declaration.text, headings)):
                unit.attributes.update(periods=[period], period_source="table_caption")
        # Financial tables can declare their monetary unit
        # inside the header rather than above the table.
        if (
            table.id.startswith("verified-financial-table:")
            and table.bbox
        ):
            table_headers = [
                h for h in units
                if h.parent_table == table.id
                and h.role == "column_header"
                and h.bbox
            ]

            if table_headers:
                header_bottom = max(
                    h.bbox[3] for h in table_headers
                )

                internal_declarations = [
                    u for u in units
                    if u.page == unit.page
                    and u.kind == "text"
                    and u.bbox
                    and u.evidence
                    and u.bbox[0] >= table.bbox[0] - 2
                    and u.bbox[2] <= table.bbox[2] + 2
                    and u.bbox[1] >= table.bbox[1] - 2
                    and u.bbox[3] <= header_bottom + 2
                    and monetary_context(u.text)
                ]

                if internal_declarations:
                    declarations = internal_declarations

        if table.id.startswith("verified-financial-table:"):
            contexts = header_context + [
                (declaration, monetary_context(declaration.text))
                for declaration in declarations
                if monetary_context(declaration.text)
            ]
        else:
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


QUOTED_MESSAGE = re.compile(r"^[ \t]*-{2,}[ \t]*(?:Original|Forwarded) Message[ \t]*-{2,}[ \t]*\r?$",
                            re.I | re.M)


def quoted_email_blocks(segment):
    """Project explicit quoted headers while retaining the exact quoted text."""
    from email.utils import parsedate_to_datetime

    text = segment["text"]
    starts = [match.start() for match in QUOTED_MESSAGE.finditer(text)]
    if not starts or text[:starts[0]].strip():
        return []
    blocks = []
    for start, end in zip(starts, [*starts[1:], len(text)]):
        block = text[start:end]
        header = re.split(r"\r?\n[ \t]*\r?\n", block, maxsplit=1)[0]
        senders = re.findall(r"^From:[ \t]*([^\r\n]+)", header, re.I | re.M)
        dates = re.findall(r"^(?:Sent|Date):[ \t]*([^\r\n]+)", header, re.I | re.M)
        if len(senders) != 1 or len(dates) != 1:
            return []
        try:
            date = parsedate_to_datetime(dates[0])
        except (ValueError, TypeError, OverflowError):
            return []
        blocks.append((start, block, senders[0], dates[0], date))
    return blocks


def email_units(intake):
    from datetime import timedelta, timezone
    from email.utils import parsedate_to_datetime

    metadata = {name.lower(): value for name, value in intake.headers}
    records = []
    try:
        envelope = parsedate_to_datetime(metadata.get("date", ""))
    except (ValueError, TypeError, OverflowError):
        envelope = None
    for index, segment in enumerate(intake.conversation_segments):
        text = segment.get("text")
        if not text or not text.strip():
            continue
        kind = segment.get("kind")
        relative = segment.get("observed_date_relative_to_envelope")
        identifier = f"{intake.email.sha256}:segment:{index}"
        attrs = {"mime_path": segment.get("mime_path"), "source_order": index, "kind": kind,
                 "message_boundary": segment.get("message_boundary"), "relative_to_envelope": relative,
                 "observed_dates": segment.get("observed_date_headers", []),
                 "envelope_date": metadata.get("date"), "envelope_message_id": metadata.get("message-id"),
                 "in_reply_to": metadata.get("in-reply-to"), "references": metadata.get("references")}
        if kind == "current" and metadata.get("from"):
            attrs["envelope_from"] = metadata["from"]
        blocks = quoted_email_blocks(segment) if kind in {"quoted_history", "forwarded_history"} else []
        if blocks:
            for offset, block, sender, label, date in blocks:
                relation = None
                if envelope and envelope.tzinfo:
                    # Preserve the printed zone. When its offset is unknown,
                    # compare only if every possible offset gives the same order.
                    earliest = latest = date
                    if not date.tzinfo:
                        utc = date.replace(tzinfo=timezone.utc)
                        earliest, latest = utc-timedelta(hours=14), utc+timedelta(hours=14)
                    relation = "earlier" if latest < envelope else "later" if earliest > envelope else None
                rank = {"earlier": 0, "later": 2}.get(relation, 3)
                source_id = f"{identifier}:quoted:{offset}"
                records.append((rank, date.replace(tzinfo=None).isoformat(), index, offset, Unit(
                    id=source_id, kind="email", text=block, evidence=[source_id],
                    attributes=dict(attrs, message_boundary="observed_quoted_headers", relative_to_envelope=relation,
                                    observed_dates=[label], quoted_from=sender, quoted_offset=offset),
                )))
            continue
        rank = {"earlier": 0, "same_time": 1, "later": 2}.get(relative, 1 if kind == "current" else 3)
        records.append((rank, "", index, 0, Unit(
            id=identifier, kind="email", text=text, evidence=[identifier],
            attributes=attrs,
        )))
    return [unit for *_, unit in sorted(records)]



def discover_page_financial_candidates(page, source_box, outcomes):
    """Preserve legacy discovery and retry mixed OCR pages on isolated primary scopes."""
    available = [element for region in page.regions for element in region.elements
                 if element.element_id not in outcomes]
    checks = discover_financial_candidates(available, page.page_number, source_box)
    if checks:
        return checks

    candidate = []
    for region in page.regions:
        scopes = defaultdict(list)
        for element in region.elements:
            if element.label == "ocr_line" and element.element_id not in outcomes:
                scope, _, route = element.element_id.rpartition(":")[0].rpartition(":")
                if route == "PaddleOCR":
                    scopes[scope].append(element)
        for attempt in region.attempts:
            if (attempt.tool != "PaddleOCR" or attempt.status != "extracted" or attempt.error
                    or not attempt.input_artifact_sha256 or not area(attempt.scope_bbox)
                    or attempt.scope_id not in scopes):
                continue
            readings = [element for element in scopes[attempt.scope_id] if occupies(element, attempt.scope_bbox)]
            scoped = discover_financial_candidates(readings, page.page_number, source_box)
            if scoped:
                # The existing reconstruction keys identify one reconstructed grid per page.
                if candidate:
                    return []
                candidate = scoped
    return candidate


def discover_financial_candidates(elements, page_number, source_box):
    """Discover provisional financial geometry without admitting facts."""

    from app.reconstruction.table_recovery import (
        eligible,
        detect_numeric_columns,
        associate_shared_period_headers,
        associate_multiline_scopes,
        separate_note_references,
        recover_multiline_row_labels,
    )

    if not source_box:
        return []

    usable = [
        e for e in elements
        if eligible(e)
        and e.bbox[1] >= source_box[1]
        and e.bbox[3] <= source_box[3] * 0.92
    ]

    note_headers = [
        e for e in usable
        if e.raw_text.strip().casefold() in {"note", "notes"}
    ]

    if len(note_headers) != 1:
        return []

    note = note_headers[0]

    body = [
        e for e in usable
        if e.bbox[1] >= note.bbox[3]
    ]

    group = detect_numeric_columns(
        body,
        note.bbox[2] + 5,
    )

    if group is None:
        return []

    periods = associate_shared_period_headers(
        group,
        usable,
    )

    scopes = (
        associate_multiline_scopes(periods, usable)
        if periods is not None
        else None
    )

    labels = recover_multiline_row_labels(
        group["rows"],
        body,
        note.bbox[0] - 2,
    )

    notes = separate_note_references(
        body,
        note,
        group["column_right_edges"],
    )

    evidence = list(dict.fromkeys([
        note.element_id,
        *[
            e.element_id
            for row in group["rows"]
            for e in row["values"]
        ],
    ]))

    header_reviews = []

    if periods is not None:
        contexts = periods["column_contexts"]
        edges = group["column_right_edges"]

        first_top = min(
            e.bbox[1]
            for e in group["rows"][0]["values"]
        )

        for index, context in enumerate(contexts):

            left = (
                note.bbox[2] + 2
                if index == 0
                else edges[index - 1]
            )

            right = min(
                edges[index] + 2,
                source_box[2],
            )

            top = max(
                source_box[1],
                context["period_bbox"][3] - 3,
            )

            bottom = first_top

            if right <= left or bottom <= top:
                continue

            header_reviews.append({
                "result": "financial_header_review",
                "status": "unverified_candidate",
                "unit_id": (
                    f"financial-header:{page_number}:{index}"
                ),
                "page": page_number,
                "column_index": index,
                "period": context["period"],
                "period_bbox": context["period_bbox"],
                "period_evidence_id": context["period_evidence_id"],
                "bbox": (left, top, right, bottom),
                "evidence": [
                    context["period_evidence_id"],
                    note.element_id,
                ],
            })

    financial_reviews = []
    edges = group["column_right_edges"]

    for row_index, row in enumerate(group["rows"]):
        values = row["values"]

        if not values:
            continue

        row_top = min(e.bbox[1] for e in values)
        row_bottom = max(e.bbox[3] for e in values)

        for column_index, element in enumerate(row["cells"]):
            if element is None:
                continue

            left, top, right, bottom = element.bbox

            column_left = (
                note.bbox[2]
                if column_index == 0
                else edges[column_index - 1]
            )

            bbox = (
                max(column_left, left - 3),
                max(source_box[1], top - 1),
                min(source_box[2], edges[column_index] + 3, right + 3),
                min(source_box[3], bottom + 1),
            )

            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue

            financial_reviews.append({
                "result": "financial_numeric_review",
                "status": "unverified_candidate",
                "unit_id": f"financial-value:{element.element_id}",
                "page": page_number,
                "row_index": row_index,
                "column_index": column_index,
                "raw_text": element.raw_text,
                "bbox": bbox,
                "evidence": [element.element_id],
            })

        label = (
            labels[row_index]
            if labels is not None
            and row_index < len(labels)
            else {}
        )
        label_bboxes = label.get("label_bboxes", [])

        review_top = row_top
        review_bottom = row_bottom

        if not label_bboxes:
            row_center = (row_top + row_bottom) / 2

            previous_centers = []
            following_centers = []

            for other_index, other_row in enumerate(group["rows"]):
                if other_index == row_index or not other_row["values"]:
                    continue

                other_top = min(e.bbox[1] for e in other_row["values"])
                other_bottom = max(e.bbox[3] for e in other_row["values"])
                other_center = (other_top + other_bottom) / 2

                if other_center < row_center:
                    previous_centers.append(other_center)
                elif other_center > row_center:
                    following_centers.append(other_center)

            upper_limit = source_box[1]
            lower_limit = source_box[3]

            if previous_centers:
                upper_limit = max(
                    upper_limit,
                    (max(previous_centers) + row_center) / 2
                )

            if following_centers:
                lower_limit = min(
                    lower_limit,
                    (min(following_centers) + row_center) / 2
                )

            review_top = max(
                source_box[1],
                min(row_top, max(row_top - 2, upper_limit))
            )

            review_bottom = min(
                source_box[3],
                max(row_bottom, min(row_bottom + 2, lower_limit))
            )


        label_box = (
            max(source_box[0], min(b[0] for b in label_bboxes) - 1),
            max(source_box[1], min(b[1] for b in label_bboxes) - 1),
            min(note.bbox[0] - 2, max(b[2] for b in label_bboxes) + 1),
            min(source_box[3], max(b[3] for b in label_bboxes) + 1),
        ) if label_bboxes else (
            source_box[0],
            review_top,
            note.bbox[0] - 2,
            review_bottom,
        )

        if label_box[2] > label_box[0] and label_box[3] > label_box[1]:
            financial_reviews.append({
                "result": "financial_row_label_review",
                "status": "unverified_candidate",
                "unit_id": f"financial-row:{page_number}:{row_index}",
                "page": page_number,
                "row_index": row_index,
                "bbox": label_box,
                "evidence": [e.element_id for e in values],
                "candidate_label": (
                    labels[row_index].get("label_text")
                    if labels is not None
                    and row_index < len(labels)
                    else None
                ),
                "label_evidence": (
                    labels[row_index].get("label_evidence_ids", [])
                    if labels is not None
                    and row_index < len(labels)
                    else []
                ),
            })

    monetary_reviews = []

    if periods is not None:
        first_top = min(
            e.bbox[1]
            for e in group["rows"][0]["values"]
        )

        header_top = min(
            c["period_bbox"][1]
            for c in periods["column_contexts"]
        )

        for element in usable:
            text = (element.raw_text or "").strip()
            box = element.bbox

            if not box or not text:
                continue

            if box[2] > note.bbox[0]:
                continue

            if box[1] < header_top - 3:
                continue

            if box[3] > first_top:
                continue

            # This pattern identifies candidates only.
            # It does not establish currency or scale.
            if not re.fullmatch(
                r"in\s*[^\s]{1,4}",
                text,
                flags=re.IGNORECASE,
            ):
                continue

            crop = (
                max(source_box[0], box[0] - 3),
                max(source_box[1], box[1] - 2),
                min(note.bbox[0], box[2] + 4),
                min(first_top, box[3] + 2),
            )

            if crop[2] <= crop[0] or crop[3] <= crop[1]:
                continue

            monetary_reviews.append({
                "result": "financial_monetary_review",
                "status": "unverified_candidate",
                "unit_id": f"financial-monetary:{element.element_id}",
                "page": page_number,
                "bbox": crop,
                "raw_text": text,
                "evidence": [element.element_id],
            })

    return monetary_reviews + header_reviews + financial_reviews + [{
        "result": "financial_geometry_candidate",
        "status": "unverified_candidate",
        "page": page_number,
        "evidence": evidence,
        "column_count": group["column_count"],
        "column_right_edges": group["column_right_edges"],
        "candidate_row_count": len(group["rows"]),
        "unresolved_rows": group["unresolved_rows"],
        "periods_recovered": periods is not None,
        "scopes_recovered": scopes is not None,
        "scope_contexts": (
            scopes.get("column_contexts", [])
            if isinstance(scopes, dict)
            else scopes if isinstance(scopes, list)
            else []
        ),
        "period_contexts": (
            periods["column_contexts"]
            if periods is not None else []
        ),
        "labels_recovered": labels is not None,
        "notes_recovered": notes is not None,
        "rows": [
            {
                "cells": [
                    {
                        "source_id": e.element_id,
                        "raw_text": e.raw_text,
                        "bbox": tuple(e.bbox),
                    }
                    if e is not None else None
                    for e in row["cells"]
                ],
                "missing_columns": row["missing_columns"],
            }
            for row in group["rows"]
        ],
        "verified_facts_admitted": 0,
    }]




def normalize_financial_scope_text(text):
    """Normalize formatting without changing financial meaning."""
    text = strip_scope_note_marker(text)
    text = re.sub(r"['\u2018\u2019]\s*(?=&)", "", text)
    text = re.sub(r"\s*&\s*", " and ", text)
    return " ".join(text.casefold().split())


def strip_scope_note_marker(text):
    # OCR may attach a numeric footnote marker to the complete restatement label.
    # Only the header comparison ignores that marker. Footnote text remains separate evidence.
    return re.sub(r"(?<=\(Restated\))\s*\[?\u00b0?\d{1,3}\]?\s*$", "", text.strip(), flags=re.I)


def recover_spatial_header_sources(text, box, source_units):
    """Recover corroborating fragments without assigning merged
    source elements exclusively to either adjacent column."""

    target = normalize_financial_scope_text(text).split()

    if not target or not box:
        return []

    fragments = []

    for unit in source_units:
        if unit.kind != "text" or not unit.bbox or not unit.evidence:
            continue

        b = unit.bbox

        width = b[2] - b[0]
        height = b[3] - b[1]

        if width <= 0 or height <= 0:
            continue

        horizontal = max(
            0, min(b[2], box[2]) - max(b[0], box[0])
        )

        vertical = max(
            0, min(b[3], box[3]) - max(b[1], box[1])
        )

        if horizontal <= 0 or vertical / height < 0.8:
            continue

        tokens = normalize_financial_scope_text(unit.text).split()

        if not tokens:
            continue

        if b[0] >= box[0] - 2 and b[2] <= box[2] + 2:
            fragments.append((unit, tokens))
            continue

        # A merged source element may corroborate a boundary
        # token, but must not supply an entire column heading.
        if len(tokens) < 2:
            continue

        matches = []

        for index, token in enumerate(tokens):
            if token not in target:
                continue

            if tokens.count(token) != 1:
                continue

            estimated_center = (
                b[0] + width * (index + 0.5) / len(tokens)
            )

            if box[0] <= estimated_center <= box[2]:
                matches.append(token)

        if matches:
            fragments.append((unit, matches))

    fragments.sort(
        key=lambda item: (item[0].bbox[1], item[0].bbox[0])
    )

    # Require one unambiguous sequence covering the complete
    # independently reviewed header.
    solutions = []

    def search(position, start, selected):
        if len(solutions) > 1:
            return

        if position == len(target):
            solutions.append(selected)
            return

        for index in range(start, len(fragments)):
            unit, tokens = fragments[index]
            end = position + len(tokens)

            if target[position:end] == tokens:
                search(end, index + 1, selected + [unit])

    search(0, 0, [])

    return solutions[0] if len(solutions) == 1 else []

def verify_financial_scope(check, context):
    """Require independent agreement with original scope evidence."""
    candidate = context.get("scope_raw_text") or ""

    if not candidate.strip() or not context.get("scope_evidence_ids"):
        return "missing_scope_evidence"

    if context.get("column_index") != check.get("column_index"):
        return "column_context_conflict"

    if context.get("period") != check.get("period"):
        return "period_context_conflict"

    retry = check.get("retry") or {}
    attempt = retry.get("attempt") or {}

    if (
        attempt.get("status") != "extracted"
        or attempt.get("error")
        or attempt.get("tool") != "Tesseract"
        or attempt.get("scope_id") != check.get("unit_id")
        or tuple(attempt.get("scope_bbox") or ())
           != tuple(check.get("bbox") or ())
        or not attempt.get("input_artifact_sha256")
    ):
        return "review_failed_or_blank"

    readings = retry.get("readings") or []

    if not readings:
        return "review_failed_or_blank"

    reviewed = " ".join(
        reading.get("raw_text") or ""
        for reading in readings
    )

    def normalize(text):
        return normalize_financial_scope_text(text)

    if normalize(candidate) != normalize(reviewed):
        return "independent_scope_conflict"

    return "independent_scope_match"



def associate_reviewed_financial_headers(checks):
    from collections import defaultdict
    import re

    headers = defaultdict(list)

    for check in checks:
        if check.get("result") != "financial_header_review":
            continue

        retry = check.get("retry") or {}
        attempt = retry.get("attempt") or {}

        if attempt.get("status") != "extracted":
            continue

        raw = retry.get("text", "").strip()
        normalized = " ".join(raw.split())

        match = re.fullmatch(
            r"(Core Department & Agencies|Departmental Group)"
            r"( \(Restated\))?",
            normalized,
            flags=re.IGNORECASE,
        )

        readings = retry.get("readings", [])

        confidences = [
            reading.get("attributes", {}).get("confidence", 0)
            for reading in readings
        ]

        confidence = min(confidences, default=0)

        context = {
            "page": check["page"],
            "column_index": check["column_index"],
            "period": check["period"],
            "raw_scope": raw,
            "scope": match.group(1) if match else None,
            "restated_marker_detected": bool(match.group(2)) if match else None,
            "header_bbox": check["bbox"],
            "evidence": check["evidence"],
            "minimum_word_confidence": confidence,
            "review_id": check["unit_id"],
            "status": (
                "recognized_candidate"
                if match and confidence >= 85
                else "requires_review"
            ),
        }

        headers[
            (check["page"], check["column_index"])
        ].append(context)

    for check in checks:
        if check.get("result") != "financial_geometry_candidate":
            continue

        for row in check.get("rows", []):
            for index, cell in enumerate(row.get("cells", [])):
                if cell is None:
                    continue

                matches = headers.get(
                    (check["page"], index), []
                )

                if len(matches) == 1:
                    cell["column_context"] = matches[0]
                else:
                    cell["column_context"] = {
                        "status": "unresolved"
                    }

    return checks
