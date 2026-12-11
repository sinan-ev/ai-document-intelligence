"""Offline evaluator. Accepts explicit frozen truth and exported evidence only."""

import argparse
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from uuid import UUID


def normalized(text):
    return " ".join(text.split()).casefold()


def reconcile(snapshot):
    units = {item["id"]: item for item in snapshot["reconstruction"]["units"]}
    receipt = snapshot["chunking"]
    spans = defaultdict(list)
    tables = set()
    for chunk in receipt["chunks"]:
        pieces = []
        for fragment in chunk["fragments"]:
            unit = units[fragment["unit_id"]]
            start, end = fragment["start"], fragment["end"]
            assert 0 <= start < end <= len(unit["text"])
            assert unit["parent_table"] == chunk["parent_table"]
            spans[unit["id"]].append((start, end))
            pieces.append(unit["text"][start:end])
        assert "\n".join(pieces) == chunk["text"]
        assert 0 < chunk["tokens"] <= receipt["token_budget"]
        assert all(key in units for key in chunk["context_ids"])
        if chunk["parent_table"]:
            assert chunk["parent_table"] in chunk["context_ids"]
            tables.add(chunk["parent_table"])
    for key, unit in units.items():
        if unit["kind"] == "table":
            assert key in tables and not spans[key]
            continue
        offset = 0
        for start, end in sorted(spans[key]):
            assert start == offset
            offset = end
        assert offset == len(unit["text"])
    assert not receipt["failures"]
    return units, {"chunks": len(receipt["chunks"]), "budget": receipt["token_budget"], "units": len(units),
                   "owned_characters": sum(end-start for items in spans.values() for start,end in items),
                   "tables": len(tables), "exceptions": receipt["source_exceptions"]}


def fields(reference):
    for item in reference["evidence"].values():
        texts = item.get("text", item.get("fields"))
        for text in texts if isinstance(texts, list) else [texts]:
            yield item, text, item.get("cell_boxes", {}).get(text, item["box"])


def located(item, text, box, unit, heights):
    if unit["page"] != item["page"] or normalized(unit["text"]) != normalized(text) or not unit["bbox"]:
        return False
    x1, y1, x2, y2 = unit["bbox"]
    x, y = (x1+x2)/2, heights[item["page"]] - (y1+y2)/2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def evaluate(reference, snapshots, verdict, *, admitted_sha256=None):
    latest = snapshots[-1]
    units, report_latest = reconcile(latest)
    reports = [report_latest]
    def ownership(snapshot):
        for chunk in snapshot["chunking"]["chunks"]:
            for part in chunk["fragments"]:
                yield from ((part["unit_id"], offset) for offset in range(part["start"], part["end"]))

    if len(snapshots) == 2:
        older, report_older = reconcile(snapshots[0])
        assert older == units
        assert report_older["exceptions"] == report_latest["exceptions"]
        assert all(a == b for a, b in zip(ownership(snapshots[0]), ownership(latest), strict=True))
        reports.insert(0, report_older)
    heights = {page["page_number"]: page["media_box"][3] for page in latest["analysis"]["pages"]}
    source_fields = {f"{item['page']}:{text}":
                     any(located(item, text, box, unit, heights) for unit in units.values())
                     for item, text, box in fields(reference)}
    expected_fixture = reference["fixture"]
    verdict_checks = {
        "email_sha256": verdict["email_sha256"] == (admitted_sha256 or expected_fixture["eml_sha256"]),
        "attachment_sha256": verdict["documents"][0]["pdf_sha256"] == expected_fixture["attachment"]["sha256"],
        "physical_pages": verdict["documents"][0]["pages"] == expected_fixture["attachment"]["physical_page_count"],
    }
    for key, status in (("latest", "applicable"), ("superseded", "superseded")):
        expected = normalized(reference["instructions"][key]["text"])
        verdict_checks[key] = any(item["status"] == status and expected in normalized(item["citation"]["quote"])
                                  for item in verdict["instructions"])
    operations = {calc["id"]: calc for finding in verdict["findings"] for calc in finding["calculations"]}
    mapping = {"subtract": "absolute_change", "percent_change": "percent_change",
               "subtract_percentages": "percentage_point_difference"}
    matched = {}
    for expected in reference["calculations"]:
        names = expected["operands"]
        if isinstance(names, dict):
            names = [names["baseline"], names["current"]]
        elif expected["operation"] == "subtract":
            names = list(reversed(names))
        for actual in operations.values():
            if actual["operation"] != mapping[expected["operation"]]:
                continue
            if (Decimal(actual["value"]) != Decimal(expected["expected_value"])
                    or (actual["currency"] or actual["unit"]).replace(" ", "_") != expected["unit"]
                    or len(actual["inputs"]) != len(names)):
                continue
            for name, operand in zip(names, actual["inputs"], strict=True):
                if name in matched:
                    if operand.get("calculation_id") not in matched[name]:
                        break
                else:
                    evidence = reference["evidence"][name]
                    if not (operand.get("literal") == evidence["text"]
                            and operand.get("periods") == [evidence["period"]]
                            and (operand.get("currency") or operand.get("unit")) == evidence["unit"]):
                        break
            else:
                matched.setdefault(expected["finding"], set()).add(actual["id"])
        verdict_checks[expected["finding"]] = bool(matched.get(expected["finding"]))
    verdict_checks["target_verdict"] = any(operations[key]["comparison"] == "above"
                                           for key in matched.get("target_difference", ()))
    approval = [item for item in verdict["findings"] if "approv" in item["objective"].casefold()]
    verdict_checks["approval_abstention"] = (reference["verdict"]["expansion"]["status"] == "cannot_establish"
        and len(approval) == 1 and approval[0]["status"] == "abstained"
        and not approval[0]["calculations"] and not approval[0].get("decision"))
    numeric = [item for finding in verdict["findings"] if finding["calculations"] for item in finding["citations"]]
    coverage = {}
    for name in reference["verdict"]["evidence"]:
        item = reference["evidence"][name]
        texts = item.get("text", item.get("fields"))
        coverage[name] = all(any(located(item, text, item.get("cell_boxes", {}).get(text, item["box"]),
                                       {"page": cite["page"], "text": cite["quote"], "bbox": cite["bbox"]}, heights)
                                 for cite in numeric) for text in (texts if isinstance(texts, list) else [texts]))
    for name in reference["verdict"]["expansion"]["evidence"]:
        item = reference["evidence"][name]
        coverage[name] = any(located(item, text, item["box"], {
            "page": cite["page"], "text": cite["quote"], "bbox": cite["bbox"]}, heights)
            for finding in approval for cite in finding["citations"] for text in item["text"])
    return {"chunk_reconciliation": reports, "readable_fields": source_fields,
            "verdict_checks": verdict_checks, "citation_groups": coverage}


def verify_fresh_email(reference, fixture, admitted, attempt):
    if sha256(fixture).hexdigest() != reference["fixture"]["eml_sha256"]:
        raise ValueError("Original fixture does not match the frozen reference")
    prefix, separator, body = admitted.partition(b"\n")
    expected = b"X-Synthetic-Isolation-Run: " + attempt.hex.encode("ascii")
    if fixture.partition(b"\n")[0].endswith(b"\r"):
        expected += b"\r"
    if not separator or prefix != expected or body != fixture:
        raise ValueError("Admitted email differs from the fixture by more than its exact attempt header")
    return sha256(admitted).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("older_snapshot", type=Path, nargs="?")
    parser.add_argument("latest_snapshot", type=Path, help="Latest snapshot or fresh storage export")
    parser.add_argument("verdict", type=Path)
    parser.add_argument("--fresh", nargs=3, metavar=("ATTEMPT", "FIXTURE", "ADMITTED_EML"))
    options = parser.parse_args()
    reference = options.reference.read_bytes()
    truth = json.loads(reference)
    latest = json.loads(options.latest_snapshot.read_text(encoding="utf-8"))
    admitted_sha256 = None
    if options.fresh and not options.older_snapshot:
        attempt, fixture, admitted = options.fresh
        admitted_sha256 = verify_fresh_email(truth, Path(fixture).read_bytes(), Path(admitted).read_bytes(),
                                             UUID(attempt))
        revision = latest["revision"]
        latest = revision["manifests"]
        if revision["email_sha256"] != admitted_sha256 or latest["intake"]["email"]["sha256"] != admitted_sha256:
            raise ValueError("Admitted email does not match committed storage and intake")
        snapshots = [latest]
    elif not options.fresh and options.older_snapshot:
        snapshots = [json.loads(options.older_snapshot.read_text(encoding="utf-8")), latest]
    else:
        parser.error("Use either a two-snapshot comparison or --fresh with a storage export.")
    result = evaluate(truth, snapshots, json.loads(options.verdict.read_text(encoding="utf-8")),
                      admitted_sha256=admitted_sha256)
    print(json.dumps({"reference_sha256": sha256(reference).hexdigest(), **result}, indent=2))
    if not all(all(result[group].values()) for group in ("readable_fields", "verdict_checks", "citation_groups")):
        raise SystemExit(1)
