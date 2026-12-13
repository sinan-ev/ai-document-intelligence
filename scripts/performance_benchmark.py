"""Run a prepared synthetic benchmark, or score saved exports offline."""

import argparse
import json
import re
from collections import defaultdict
from decimal import Decimal
from email import policy
from email.parser import BytesParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import NAMESPACE_OID, UUID, uuid5

# No application settings, HTTP client or candidate runtime is imported by the scorer.


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def benchmark_input(folder, *, pages=254):
    data = (folder / "benchmark.eml").read_bytes()
    identity = load(folder / "input-manifest.json")
    digest = sha256(data).hexdigest()
    mail = BytesParser(policy=policy.default).parsebytes(data)
    attachments = list(mail.iter_attachments())
    if (identity["pages"] != pages or identity["eml_sha256"] != digest
            or mail["From"].addresses[0].addr_spec != "benchmark@water.example"
            or mail["X-DocIntel-Synthetic-Benchmark"] != str(UUID(identity["attempt"]))
            or len(attachments) != 1 or attachments[0].get_content_type() != "application/pdf"
            or attachments[0].get_filename() != "synthetic-water-service.pdf"
            or identity["pdf_sha256"] != sha256(attachments[0].get_payload(decode=True)).hexdigest()):
        raise ValueError("Input is not the matching prepared synthetic benchmark.")
    return data, identity, str(uuid5(NAMESPACE_OID, "eml:" + digest))


def run_benchmark(input_dir, output, profile, allow_cloud, *, pause_after_intake=False):
    if not allow_cloud:
        raise ValueError("A fresh synthetic run requires explicit cloud authorization.")
    import httpx
    import psutil

    from app.core.config import load_settings

    original, identity, run_id = benchmark_input(input_dir)
    settings = load_settings()
    root = output.resolve()
    if root == settings.evidence_dir or not root.is_relative_to(settings.evidence_dir):
        raise ValueError("Save benchmark outputs in a new private runtime evidence subdirectory.")
    trace_root = settings.processed_dir / "performance"
    before = set(trace_root.glob("*.json"))
    samples = {}
    results = {"profile": profile, "input": identity, "run_id": run_id, "steps": samples}
    headers = {"Authorization": "Bearer " + settings.intake_api_key.get_secret_value()}
    with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False, follow_redirects=False,
                      timeout=httpx.Timeout(6 * 3600, connect=5), headers=headers) as client:
        # A duplicate receipt is a warm checkpoint, never a fresh benchmark.
        status = client.get(f"/intake/{run_id}", timeout=10)
        if status.status_code != 404:
            raise ValueError("Benchmark attempt is already present or its absence could not be verified.")
        root.mkdir(parents=True, exist_ok=False)

        def step(name, method, path, *, expected=200, **kwargs):
            start = perf_counter()
            response = client.request(method, path, **kwargs)
            samples[name] = {"wall_ms": (perf_counter() - start) * 1000, "http_status": response.status_code}
            if response.status_code != expected:
                raise ValueError(f"Benchmark stopped at {name} (HTTP {response.status_code}).")
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("Benchmark endpoint returned an invalid receipt.")
            return body

        started = perf_counter()
        try:
            intake = step("intake", "POST", "/intake/eml", expected=201, content=original,
                          headers={"Content-Type": "message/rfc822", "X-EML-Filename": "benchmark.eml"})
            save(root / "intake.json", intake)
            if intake["run_id"] != run_id or intake["status"] != "accepted":
                raise ValueError("Benchmark intake did not clear the live scanner.")
            if pause_after_intake:
                wait_started = perf_counter()
                input("Verify scans are idle and free sufficient RAM. Press Enter to check headroom. ")
                results["operator_pause_ms"] = (perf_counter() - wait_started) * 1000
            available = psutil.virtual_memory().available
            results["available_before_workflow_bytes"] = available
            if available < 3328 * 1024**2:
                raise ValueError("Insufficient prelaunch RAM. The accepted intake and run ID are retained.")
            verdict = step("workflow", "POST", f"/workflow/{run_id}", params={"cloud_authorized": "true"})
            save(root / "verdict.json", verdict)
            results["end_to_end_ms"] = (perf_counter() - started) * 1000
            results["active_intake_and_workflow_ms"] = samples["intake"]["wall_ms"] + samples["workflow"]["wall_ms"]
            for i in range(3):
                readback = step(f"warm_committed_readback_{i+1}", "GET", f"/workflow/{run_id}")
                if readback != verdict:
                    raise ValueError("Committed verdict changed during readback.")
            if len(verdict["documents"]) != 1:
                raise ValueError("Expected one committed benchmark document.")
            document = verdict["documents"][0]
            endpoint = f"/workflow/{run_id}/documents/{document['attachment_id']}/{document['revision_id']}"
            save(root / "document.json", step("document_export", "GET", endpoint, params={"view": "export"}))
            save(root / "retrieval.json", step("retrieval_export", "GET", endpoint,
                                             params={"view": "retrieval", "verdict_id": verdict["verdict_id"]}))
        finally:
            # Files remain in runtime storage. Do not ingest log bodies or export credentials.
            results["new_trace_files"] = sorted(path.name for path in set(trace_root.glob("*.json")) - before)
            save(root / "timings.json", results)


def normalized(text):
    return " ".join(text.split()).casefold()


def center_in(box, zone):
    if not box or len(box) != 4 or box[0] >= box[2] or box[1] >= box[3]:
        return False
    x = (box[0] + box[2]) / 2
    y = (box[1] + box[3]) / 2
    return zone[0] <= x <= zone[2] and zone[1] <= y <= zone[3]


def covers_offsets(ranges, length):
    offset = 0
    for start, end in sorted(ranges):
        if start != offset or end <= start:
            return False
        offset = end
    return offset == length


def benchmark_retrieval_quality(results, chunking, units, expected_page, focus_terms):
    """Measure whether each authored task retrieved its scoped evidence at K=16."""
    chunks = {chunk["id"]: chunk for chunk in chunking["chunks"]}
    if len(results) != len(focus_terms):
        return []
    quality = []
    for task, terms in zip(results, focus_terms, strict=True):
        order = task.get("reranked", task["rrf"])
        relevant = set()
        for key, chunk in chunks.items():
            text = normalized(chunk["text"])
            if any(normalized(term) in text for term in terms) and any(
                units.get(fragment["unit_id"], {}).get("page") == expected_page for fragment in chunk["fragments"]
            ):
                relevant.add(key)
        ranks = [rank for rank, key in enumerate(order, 1) if key in relevant]
        hits = set(order[:16]) & relevant
        quality.append({"relevant_chunks": len(relevant), "hits_at_16": len(hits), "first_rank": min(ranks, default=None),
                        "recall_at_16": len(hits)/len(relevant) if relevant else None})
    return quality


def score(reference_dir, run_dir, *, summary_replay=False, retrieval_replay=False, coverage_only=False):
    started = perf_counter()
    truth_bytes = (reference_dir / "expected.json").read_bytes()
    if sha256(truth_bytes).hexdigest() != (reference_dir / "expected.sha256").read_text().strip():
        raise ValueError("The independent reference hash differs.")
    truth = json.loads(truth_bytes)
    intake = load(run_dir / "intake.json")
    if coverage_only and (summary_replay or retrieval_replay):
        raise ValueError("Coverage-only scoring cannot assess replay outputs.")
    verdict = ({"findings": [], "instructions": []} if coverage_only else
               load(run_dir / ("summary-verdict.json" if summary_replay else "verdict.json")))
    if summary_replay and (not verdict.get("benchmark_only") or verdict.get("verification_scope") != "summary exhibit"):
        raise ValueError("Expected an isolated summary verification control.")
    doc = load(run_dir / "document.json")
    retrieval = (None if coverage_only else
                 load(run_dir / ("retrieval-anchored.json" if retrieval_replay else "retrieval.json")))
    if retrieval_replay and (not verdict.get("benchmark_only") or not retrieval.get("summary_locator_control")):
        raise ValueError("Expected an isolated retrieval locator control.")
    manifests = doc["manifests"]
    pages = {page["page_number"]: page for page in manifests["extraction"]["pages"]}
    units = {unit["id"]: unit for unit in manifests["reconstruction"]["units"]}
    by_page = defaultdict(list)
    for unit in units.values():
        by_page[unit["page"]].append(unit)
    offsets = defaultdict(list)
    for chunk in manifests["chunking"]["chunks"]:
        for fragment in chunk["fragments"]:
            offsets[fragment["unit_id"]].append((fragment["start"], fragment["end"]))
    fields, missing, covered, structures = 0, [], 0, []
    for expected in truth["page_population"]:
        page_number = expected["page"]
        for field in expected["fields"]:
            fields += 1
            needle = r"(?<!\w)" + re.escape(normalized(field["text"])) + r"(?!\w)"
            matches = [u for u in by_page[page_number] if re.search(needle, normalized(u["text"]))
                       and center_in(u["bbox"], field["zone"])]
            if not matches:
                missing.append({"page": page_number, "field": field["text"]})
            elif any(covers_offsets(offsets[u["id"]], len(u["text"])) for u in matches):
                covered += 1
        if "table_rows" in expected:
            tables = defaultdict(dict)
            for unit in by_page[page_number]:
                if unit["kind"] == "cell" and unit["parent_table"]:
                    tables[unit["parent_table"]][unit["row"], unit["column"]] = normalized(unit["text"])
            wanted = {(row, col): normalized(value) for row, values in enumerate(expected["table_rows"])
                      for col, value in enumerate(values)}
            structures.append({"page": page_number, "kind": "table",
                               "match": any(table == wanted for table in tables.values())})
        if "chart_marks" in expected:
            attempts = [element for region in pages.get(page_number, {}).get("regions", []) for element in region["elements"]]
            raw = {element["element_id"]: element["raw_text"] for element in attempts}
            found = [(raw.get(item["label"]), raw.get(item["value"]), item["mark_bbox"])
                     for element in attempts for item in element["attributes"].get("verified_bar_rows", [])]
            matches = all(any(category == mark["category"] and value == str(mark["value"])
                              and max(abs(a-b) for a, b in zip(box, mark["mark_bbox"], strict=True)) <= .1
                              for category, value, box in found) for mark in expected["chart_marks"])
            structures.append({"page": page_number, "kind": "chart", "match": matches})
    want = truth["expected_findings"]
    calculations = [c for finding in verdict["findings"] if finding["status"] == "calculated"
                    for c in finding["calculations"]
                    if any(cite["page"] == want["source_page"] and cite["bbox"]
                           and cite["original_sha256"] == truth["pdf_sha256"] for cite in finding["citations"])]
    answers = {}
    for operation in ("absolute_change", "percent_change", "percentage_point_difference"):
        selected = [calculation for calculation in calculations if calculation["operation"] == operation]
        answers[operation] = bool(selected) and all(
            Decimal(c["value"]) == want[operation]
            and (operation != "percentage_point_difference" or c.get("comparison") == want["comparison"])
            for c in selected
        )
    decisions = [f for f in verdict["findings"] if "weekend" in f["objective"].lower()]
    answers["weekend_expansion"] = bool(decisions) and all(f["status"] == "abstained" for f in decisions)
    instructions = [(normalized(item["request"]), item["status"]) for item in verdict["instructions"]]

    def disposition(field, expected_status):
        expected = normalized(truth[field])
        matching = [status for text, status in instructions if expected in text]
        return matching == [expected_status]
    quality = []
    if verdict.get("benchmark_only"):
        summary_page, = [item for item in truth["page_population"] if item["kind"] == "summary"]
        quality = benchmark_retrieval_quality(
            retrieval["results"], manifests["chunking"], units, want["source_page"],
            [summary_page["table_rows"][1][1:],
             [item["text"] for item in summary_page["fields"] if "growth target" in item["text"].casefold()],
             [item["text"] for item in summary_page["fields"] if "remains under review" in item["text"].casefold()]],
        )
    return {
        "stage": "13_evaluation", "wall_ms": (perf_counter()-started)*1000,
        "integrity": (intake["status"] == "accepted" and intake["email"]["sha256"] == truth["eml_sha256"]
                      and doc["pdf_sha256"] == truth["pdf_sha256"]
                      and len(intake["attachments"]) == 1
                      and intake["attachments"][0]["integrity"]["sha256"] == truth["pdf_sha256"]
                      and intake["attachments"][0]["scan"]["verdict"] == "clean"),
        "chronology": None if coverage_only else (disposition("latest_instruction", "applicable")
                       and disposition("superseded_instruction", "superseded")),
        "physical_pages_expected": truth["pages"], "physical_pages_accounted": len(pages),
        "page_status": {number: page["status"] for number, page in pages.items()},
        "missing_physical_pages": sorted(set(range(1, truth["pages"]+1))-pages.keys()),
        "expected_fields": fields, "matched_fields": fields-len(missing), "chunk_covered_fields": covered,
        "missing_fields": missing, "structure_checks": structures, "answer_checks": None if coverage_only else answers,
        "retrieval_tasks": None if coverage_only else len(retrieval["results"]),
        "reranker": None if coverage_only else retrieval["reranker_status"],
        "offline_retrieval_quality": quality,
        "remaining_evaluator_checks": ["Claim completeness and exact operand citations",
                                       "Committed storage and index reconciliation", "A05 negative controls"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--input-dir", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--profile", choices=["cold", "warm"], required=True)
    run.add_argument("--allow-cloud", action="store_true")
    run.add_argument("--pause-after-intake", action="store_true")
    grade = sub.add_parser("score")
    grade.add_argument("--reference-dir", type=Path, required=True)
    grade.add_argument("--run-dir", type=Path, required=True)
    grade.add_argument("--output", type=Path, required=True)
    grade.add_argument("--summary-replay", action="store_true")
    grade.add_argument("--retrieval-replay", action="store_true")
    grade.add_argument("--coverage-only", action="store_true")
    args = parser.parse_args()
    if args.action == "run":
        run_benchmark(args.input_dir, args.output, args.profile, args.allow_cloud,
                      pause_after_intake=args.pause_after_intake)
    else:
        save(args.output, score(args.reference_dir, args.run_dir, summary_replay=args.summary_replay,
                                retrieval_replay=args.retrieval_replay, coverage_only=args.coverage_only))


if __name__ == "__main__":
    main()
