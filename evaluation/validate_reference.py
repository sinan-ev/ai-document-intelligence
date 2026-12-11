"""Validate a private assessment reference and emit only freeze metadata."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker


def unique_index(rows, key, label):
    index = {key(row): row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate {label}")
    return index


def validate_population(reference, expected_pages=None):
    source = reference["source"]
    attachments = unique_index(source["attachments"], lambda row: row["sha256"], "attachment")
    pages = unique_index(reference["pages"], lambda row: (row["attachment_sha256"], row["physical_page"]), "page")
    fields = unique_index(reference["fields"], lambda row: row["id"], "field")
    questions = unique_index(reference["questions"], lambda row: row["id"], "question")
    unique_index([claim for q in questions.values() for claim in q["material_claims"]],
                 lambda claim: claim["id"], "claim")
    pdfs = [item for item in attachments.values() if item["media_type"] == "application/pdf"]
    if expected_pages is not None and (len(attachments) != 1 or len(pdfs) != 1
                                       or pdfs[0]["physical_pages"] != expected_pages):
        raise ValueError("Independent attachment census differs from the brief. Resolve before freezing.")
    for attachment in attachments.values():
        pdf = attachment["media_type"] == "application/pdf"
        if pdf != (attachment["physical_pages"] is not None):
            raise ValueError("Physical page counts apply to PDF attachments")
    expected = {(digest, i) for digest, entry in attachments.items()
                for i in range(1, (entry["physical_pages"] or 0) + 1)}
    if set(pages) != expected:
        raise ValueError("Page census is incomplete or contains unknown pages")

    located = defaultdict(set)
    order = set()
    for identifier, field in fields.items():
        grid = field.get("grid")
        if grid and fields.get(grid["table_field_id"], {}).get("kind") != "table":
            raise ValueError("Table grid refers to an unknown table")
        for location in field["locations"]:
            is_email = "email_sha256" in location
            if is_email != (field["kind"] == "email_text"):
                raise ValueError("Field location type differs from its source")
            if is_email:
                if location["email_sha256"] != source["email_sha256"] or location["end"] <= location["start"]:
                    raise ValueError("Invalid original email location")
                continue
            key = location["attachment_sha256"], location["physical_page"]
            page = pages.get(key)
            a, b, c, d = location["bbox"]
            if not page or not (0 <= a < c <= page["width_points"] and 0 <= b < d <= page["height_points"]):
                raise ValueError("Missing physical page or out-of-page field box")
            order_key = (*key, location["reading_order"])
            if order_key in order:
                raise ValueError("Duplicate page reading order")
            order.add(order_key)
            located[key].add(identifier)
        for relationship in field["relationships"]:
            target = relationship["target_field_id"]
            if target == identifier or target not in fields:
                raise ValueError("Unresolved or self-referential field relationship")
    for key, page in pages.items():
        if set(page["required_field_ids"]) != located[key]:
            raise ValueError("Declared page fields differ from the location inventory")
        readable = page["review_status"] == "readable_reviewed"
        if readable != bool(located[key]) or (not readable and not page.get("review_note", "").strip()):
            raise ValueError("Missing readable fields or independent blank/unreadable rationale")
    for question in questions.values():
        required = set(question["required_field_ids"])
        if not required <= fields.keys():
            raise ValueError("Question refers to an unknown field")
        for claim in question["material_claims"]:
            claim_fields = set(claim["required_field_ids"])
            if not claim_fields <= required:
                raise ValueError("Claim evidence is missing from the question population")
            if calculation := claim.get("calculation"):
                operands = calculation["ordered_operand_field_ids"]
                if ("numeric" not in claim or not set(operands) <= claim_fields
                        or any("numeric" not in fields[key] for key in operands)):
                    raise ValueError("Calculated claim lacks a result or supported numeric operands")
    return {"pages": len(pages), "fields": len(fields), "questions": len(questions),
            "claims": sum(len(q["material_claims"]) for q in questions.values()),
            "additional_questions": sum(q["population"] == "additional" for q in questions.values()),
            "page_status": dict(Counter(page["review_status"] for page in pages.values()))}


def strict_object(items):
    value = dict(items)
    if len(value) != len(items):
        raise ValueError("Duplicate JSON member")
    return value


def invalid_constant(_):
    raise ValueError("Non-JSON numeric constant")


def finite_float(literal):
    result = float(literal)
    if not isfinite(result):
        raise ValueError("Non-finite JSON number")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--candidate-tree-sha256", required=True)
    parser.add_argument("--expected-pdf-pages", type=int)
    args = parser.parse_args()
    schema = json.loads(Path(__file__).with_name("financial-reference.schema.json").read_bytes())
    Draft202012Validator.check_schema(schema)
    try:
        raw = args.reference.read_bytes()
        reference = json.loads(raw, object_pairs_hook=strict_object, parse_constant=invalid_constant,
                               parse_float=finite_float)
    except (OSError, ValueError):
        parser.error("Private reference could not be read as strict JSON.")
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    if (error := next(validator.iter_errors(reference), None)) is not None:
        parser.error(f"Schema violation at {error.json_path}. See the schema for constraints.")
    if reference["freeze"]["candidate_tree_sha256"] != args.candidate_tree_sha256:
        parser.error("Reference identifies a different candidate tree.")
    try:
        counts = validate_population(reference, args.expected_pdf_pages)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({"valid": True, "reference_sha256": sha256(raw).hexdigest(),
                      "candidate_tree_sha256": args.candidate_tree_sha256, **counts}, sort_keys=True))


if __name__ == "__main__":
    main()
