"""Task-local narrative context from the immutable relational evidence catalog."""
import re
from collections import defaultdict

from app.extraction.service import area, intersection

ADDRESS = re.compile(r"(?<![\w@])[a-z0-9][a-z0-9._+-]*@[a-z0-9.-]+\.[a-z]{2,}(?![\w@-])", re.I)


def request_text(spec):
    return " ".join([
        spec.get("objective") or "", spec.get("scope") or "",
        *spec.get("evidence_requirements", ()),
    ]).casefold()


def narrative_requirements(spec):
    request = request_text(spec)
    return (
        "restat" in request and "footnote" in request,
        "opinion" in request and "key audit matters" in request,
    )


def final_page_contact(spec):
    request = request_text(spec)
    return (spec.get("kind") == "retrieve" and not spec.get("required_operations")
            and bool(re.search(r"\b(?:final|last) (?:physical |pdf )*page\b", request))
            and bool(re.search(r"\b(?:e-?mail|correspondence address)\b", request)))


def enrich_final_page_contact(result, tasks, catalog):
    census = {row["page"] for row in catalog.values() if row["kind"] == "page"}
    if not census or None in census or census != set(range(1, max(census) + 1)):
        return
    final = max(census)
    matches = [row for row in catalog.values() if row["kind"] == "unit" and row["page"] == final
               and row["payload"].get("kind") in {"text", "footer"} and ADDRESS.search(row.get("raw_text") or "")]
    scoped = [row for row in matches if row["payload"].get("attributes", {}).get("scoped_ocr_line")]
    if scoped:
        matches = scoped
    if not 1 <= len(matches) <= 16:
        return
    extras = {row["id"]: row for row in matches}
    for row in matches:
        for rid in row["payload"].get("evidence", []):
            key = "raw:" + rid
            if key in catalog:
                extras[key] = catalog[key]
    for task, item in zip(tasks, result["results"], strict=True):
        if final_page_contact(task):
            evidence = {row["id"]: row for row in item["evidence"]}
            evidence.update(extras)
            item["evidence"] = list(evidence.values())
            item["final_page_contact"] = {"page": final, "ids": [row["id"] for row in matches]}


def enrich_narrative_evidence(result, tasks, catalog, edges):
    """Admit only bounded, uniquely anchored passages, with original evidence.

    Missing or ambiguous passages stay unresolved. No inference of a page,
    missing text, opinion, or answer is made from neighboring numeric facts.
    """
    if not any(any(narrative_requirements(spec)) for spec in tasks):
        return result
    pages = defaultdict(list)
    scoped_audit = defaultdict(list)
    audit_from_scopes = False
    for row in catalog.values():
        payload = row.get("payload", {})
        attrs = payload.get("attributes", {})
        if attrs.get("audit_scope_pending"):
            audit_from_scopes = True
        if attrs.get("audit_passage") and attrs.get("scoped_ocr_line"):
            scoped_audit[attrs["audit_passage"]].append(row)
        box = payload.get("bbox")
        if (row.get("kind") == "unit" and isinstance(row.get("page"), int)
                and payload.get("kind") in {"text", "heading", "footnote", "footer"}
                and box and len(box) == 4 and row.get("raw_text")):
            pages[row["page"]].append(row)
    for page, rows in pages.items():
        # Deduplicate identical readings, but never choose among distinct anchors.
        rows.sort(key=lambda row: (
            row["payload"]["bbox"][1], row["payload"]["bbox"][0], row["id"]))
        unique = {}
        for row in rows:
            unique.setdefault(" ".join(row["raw_text"].split()), row)
        rows = list(unique.values())
        # Full-width line readings and token-level OCR can coexist on a page.
        # Keep the original line intact when forming a passage. The token
        # readings remain in the immutable catalog as alternative evidence.
        line_rows = [row for row in rows if len(row["raw_text"].split()) >= 3]
        pages[page] = [row for row in rows if len(row["raw_text"].split()) >= 3 or not any(
            area(intersection(row["payload"]["bbox"], line["payload"]["bbox"]))
            >= .60 * area(row["payload"]["bbox"])
            for line in line_rows
            if abs(row["payload"]["bbox"][1] - line["payload"]["bbox"][1]) <= 20
        )]

    def find(pattern, page_numbers=None):
        return [
            row for page, rows in pages.items()
            if page_numbers is None or page in page_numbers
            for row in rows if re.search(pattern, row["raw_text"].strip(), re.I)
        ]

    def passage(anchor, limit):
        rows = pages[anchor["page"]]
        selected = []
        last = None
        for row in rows[rows.index(anchor):]:
            value = row["raw_text"].strip()
            if not any(char.isalnum() for char in value) or (last is not None and len(value) <= 2):
                continue
            box = row["payload"]["bbox"]
            if last is not None and (
                    box[1] - last[1] > 32
                    or row["payload"]["kind"] == "heading"):
                break
            selected.append(row)
            last = box
            if value.endswith("."):
                return selected
            if len(selected) >= limit:
                break
        return []

    for spec, item in zip(tasks, result["results"], strict=True):
        restatement, audit = narrative_requirements(spec)
        if not (restatement or audit):
            continue
        issues = []
        selected = []
        additions = set()

        def admit_rows(label, rows):
            # Include all direct raw evidence before assigning priority.
            bundle = set()
            for row in rows:
                raw_ids = {"raw:" + key for key in row["payload"].get("evidence", [])}
                if not raw_ids or not raw_ids <= catalog.keys():
                    issues.append({"passage": label, "reason": "source_evidence_missing"})
                    return
                bundle.add(row["id"])
                bundle.update(raw_ids)
            selected.extend(row["id"] for row in rows)
            additions.update(bundle)

        def admit(label, anchors, limit, validate=lambda rows: True):
            if len(anchors) != 1:
                issues.append({"passage": label, "reason": "anchor_missing_or_ambiguous",
                               "matches": len(anchors)})
                return
            rows = passage(anchors[0], limit)
            if not rows or not validate(rows):
                issues.append({"passage": label, "reason": "passage_incomplete"})
                return
            admit_rows(label, rows)

        if restatement:
            comparative_pages = set()
            for identifier in item.get("supplemental_record_ids", []):
                row = catalog.get(identifier, {})
                attrs = row.get("payload", {}).get("attributes", {})
                if (row.get("kind") == "reported_fact"
                        and attrs.get("verification_state") == "independently_verified"
                        and attrs.get("periods") and isinstance(row.get("page"), int)):
                    comparative_pages.add(row["page"])
            notes = find(r"^\s*(?:\d+[.)]?|\[\d+\])\s+.*restated", comparative_pages)
            verified_notes = [note for note in notes if note["payload"].get("kind") == "footnote"
                              and note["payload"].get("attributes", {}).get("verification_state")
                              == "independently_verified"]
            admit("restatement_footnote", verified_notes or notes, 5)

        if audit and (audit_from_scopes or scoped_audit):
            for label in ("opinion", "definition", "qualification", "additions"):
                rows = scoped_audit[label]
                attrs = [row["payload"]["attributes"] for row in rows]
                if (not rows or {a.get("audit_size") for a in attrs} != {len(rows)}
                        or len({a.get("audit_anchor") for a in attrs}) != 1
                        or {a.get("audit_index") for a in attrs} != set(range(len(rows)))):
                    issues.append({"passage": label, "reason": "independent_passage_incomplete"})
                    continue
                admit_rows(label, sorted(rows, key=lambda row: row["payload"]["attributes"]["audit_index"]))
        elif audit:
            heading = find(r"^Opinion on (?:the )?financial statements$")
            heading_pages = {row["page"] for row in heading}
            opinion = find(r"^In (?:my|our) opinion[, ]+(?:the )?financial statements\s*:",
                           heading_pages)
            # Restrict to the identified opinion section, not other opinions.
            admit("financial_statement_opinion", opinion if len(heading) == 1 else [], 10)
            definition = find(r"^Key audit matters are (?:those )?matters\b")
            admit("key_audit_matters_definition", definition, 10)
            audit_pages = (
                set(range(definition[0]["page"], definition[0]["page"] + 3))
                if len(definition) == 1 else set()
            )
            prior_period = lambda rows: bool(re.search(
                r"\b(?:prior|previous)\s+(?:year|period)\b",
                " ".join(row["raw_text"] for row in rows), re.I))
            anchors = find(r"following additions to the risks identified", audit_pages)
            if not anchors:
                anchors = find(
                    r"\b(?:additions|added|new)\b.*\b(?:risks?|key audit matters)\b"
                    r"|\b(?:risks?|key audit matters)\b.*\b(?:additions|added|new)\b",
                    audit_pages)
            admit("added_audit_risks", anchors, 10, prior_period)

        if issues:
            item["narrative_supplement_issues"] = issues
        if not selected:
            continue
        visible = {row["id"]: row for row in item["evidence"]}
        visible.update({identifier: catalog[identifier] for identifier in sorted(additions)})
        item["evidence"] = list(visible.values())
        relevant = [
            tuple(edge) for edge in edges
            if (edge[0] in additions or edge[1] in additions)
            and all(key in visible for key in (edge[0], edge[1], edge[3]))
        ]
        item["links"] = [list(edge) for edge in dict.fromkeys([
            *(tuple(edge) for edge in item["links"]), *relevant,
        ])]
        item["supplemental_record_ids"] = sorted(
            set(item.get("supplemental_record_ids", [])) | additions)
        item["narrative_context_ids"] = list(dict.fromkeys([
            *item.get("narrative_context_ids", []), *selected,
        ]))
    return result
