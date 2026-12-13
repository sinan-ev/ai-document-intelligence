"""Isolated local-stage runner for the authored 254-page synthetic benchmark."""

import argparse
import json
import os
from io import BytesIO
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import psutil

from app.core.config import PROJECT_ROOT, Settings
from app.core.performance import measured, trace_attempt
from app.generation import verdict
from app.indexing.graph import sync_graph
from app.indexing.vector_index import index_census, index_revision
from app.ingestion.service import IntakeService
from app.planning.service import BusinessTask, ProposedPlan, committed_conversation, validate_plan
from app.retrieval.checkpoint import read_checkpoint, write_checkpoint
from app.retrieval.service import retrieve_plan
from app.storage.document import admit_snapshot, put_snapshot, readback
from app.storage.postgres import migrate, open_engine
from scripts.performance_benchmark import benchmark_input, save


@measured(9, "offline_planning")
def control_plan(engine, revision, *, anchored=False):
    conversation = committed_conversation(engine, revision)
    segments = conversation["segments"]
    applicable, = [segment for segment in segments if "Calculate" in segment["text"] and
                   "weekend service expansion" in segment["text"]]
    scope = "Entire municipal water service"
    # These authored locators identify the summary exhibit named in the source email.
    locators = ["Exhibit 001", "WS-0001"] if anchored and "on the summary exhibit" in applicable["text"].casefold() else []
    tasks = [
        BusinessTask(objective=objective, kind=kind, source_ids=[applicable["source_id"]], scope=scope,
                     periods=["FY 2024", "FY 2025"] if intent else [], deadline=None,
                     evidence_requirements=[objective], search_terms=[*terms, *locators] if intent else terms,
                     calculation_intent=intent)
        for objective, kind, terms, intent in [
            ("Calculate FY 2024 to FY 2025 change in service visits", "calculate",
             ["service visits", "FY 2024", "FY 2025"], "absolute_change and percent_change"),
            ("Compare FY 2025 service visit growth to the target", "compare",
             ["service visit growth target", "service visits", "FY 2025"], "percentage_point_difference"),
            ("Verify whether an authorized decision approved weekend service expansion", "verify_decision",
             ["weekend service expansion", "authorized decision"], None),
        ]
    ]
    requests = [{"source_id": item["source_id"], "request": item["text"],
                 "status": "applicable" if item is applicable else
                 "superseded" if "north district" in item["text"] else "informational"} for item in segments]
    plan = ProposedPlan(objective="Authored offline water-service retrieval controls", requests=requests,
                        tasks=tasks, unresolved=[])
    return validate_plan(plan, {item["source_id"] for item in segments})


def offline_proposals(settings, revision, stage, request, accept, *, attempts):
    """Produce source-bound proposals from the bounded payload, without expected answer data."""
    payload = json.loads(request["messages"][-1]["content"])
    findings = []
    for key, task in payload["tasks"].items():
        row = dict(task=key, mode="abstain", citations=[], calculations=[], decision=None)
        if task["kind"] in {"calculate", "compare"}:
            evidence = [e for e in payload["evidence"] if key in e["allowed_tasks"] and e["page"] == 1
                        and e["numeric"] is not None]
            cells = [e for e in evidence if any("service visits" in h.casefold()
                                              for h in e["headers"] if h)]
            operands = [[e["id"] for e in cells if f"FY {year}" in e["attributes"].get("periods", []) or
                         f"FY {year}" in e["headers"]] for year in (2024, 2025)]
            targets = [e["id"] for e in evidence if "growth target" in (
                e["text"] + " " + str(e["attributes"].get("explicit_benchmark_metric", ""))
            ).casefold()]
            if all(len(ids) == 1 for ids in operands) and (task["kind"] != "compare" or len(targets) == 1):
                pair = [ids[0] for ids in operands]
                operations = [dict(key="R1", operation="percent_change", operands=pair)]
                operations.append(dict(key="R2", operation="absolute_change", operands=pair) if task["kind"] == "calculate"
                                  else dict(key="R2", operation="percentage_point_difference",
                                            operands=["R1", targets[0]]))
                row.update(mode="calculate", calculations=operations)
        findings.append(row)
    attempts.append({"outcome": "complete", "provider": "offline_control"})
    return accept(json.dumps({"findings": findings}), None)


def verify_summary_control(settings, plan, retrieved, identity):
    """Replay the explicitly requested summary-exhibit calculation scope."""
    if not any("on the summary exhibit" in request["request"].casefold()
               for request in plan["requests"] if request["status"] == "applicable"):
        raise ValueError("The source request does not authorize summary-exhibit scoping.")
    results = []
    for result in retrieved["results"][:2]:
        summary = [row for row in result["evidence"] if row["page"] == 1]
        if not any(row["kind"] == "unit" and row["raw_text"] == "Municipal water service | Exhibit 001"
                   for row in summary):
            raise ValueError("The authored summary exhibit is missing from retrieved evidence.")
        results.append({**result, "evidence": summary})
    scoped = {**retrieved, "results": results}
    calculation_plan = {**plan, "tasks": plan["tasks"][:2]}
    with patch.object(verdict, "structured_call", offline_proposals):
        return verdict.reason(settings, calculation_plan, [scoped], {identity["id"]: identity})


def replay_summary(output):
    """Run only offline verification against the already measured benchmark outputs."""
    from scripts.performance_benchmark import load

    if not output.is_relative_to(PROJECT_ROOT / ".cache"):
        raise ValueError("Summary replay requires an ignored local benchmark directory.")
    timing = load(output/"timings.json")
    if timing.get("offline_controls") is not True:
        raise ValueError("Summary replay requires an isolated offline run.")
    identity = load(output/"document.json")
    retrieved = load(output/"retrieval.json")
    original = load(output/"verdict.json")
    if (not original.get("benchmark_only") or retrieved["revision_id"] != identity["id"]
            or timing["input"]["pdf_sha256"] != identity["pdf_sha256"]):
        raise ValueError("Summary replay requires matching offline benchmark outputs.")
    settings = Settings(data_dir=output/"runtime", groq_api_key=None, postgres_port=15432)
    engine = open_engine(settings)
    started = perf_counter()
    try:
        plan = control_plan(engine, identity["id"]).model_dump(mode="json")
        findings, audits = verify_summary_control(settings, plan, retrieved, identity)
    finally:
        engine.dispose()
    decisions = [finding for finding in original["findings"] if "weekend" in finding["objective"].casefold()]
    save(output/"summary-verdict.json", {**original, "findings": findings+decisions, "offline_audit": audits,
                                        "verification_scope": "summary exhibit", "wall_ms": (perf_counter()-started)*1000})


def replay_retrieval(output):
    """Re-evaluate the authored summary locator against the same committed index."""
    from scripts.performance_benchmark import load

    if not output.is_relative_to(PROJECT_ROOT / ".cache") or load(output/"timings.json").get("offline_controls") is not True:
        raise ValueError("Retrieval replay requires an isolated offline benchmark directory.")
    identity = load(output/"document.json")
    settings = Settings(data_dir=output/"runtime", groq_api_key=None, postgres_port=15432)
    engine = open_engine(settings)
    started = perf_counter()
    try:
        plan = control_plan(engine, identity["id"], anchored=True)
        result = retrieve_plan(engine, settings, identity["id"], plan)
    finally:
        engine.dispose()
    save(output/"retrieval-anchored.json", {**result, "summary_locator_control": True,
                                            "replay_wall_ms": (perf_counter()-started)*1000})


def recover_retrieval(output):
    """Recover a failed retrieval from its committed synthetic index, with separate timing."""
    from scripts.performance_benchmark import load

    if not output.is_relative_to(PROJECT_ROOT / ".cache"):
        raise ValueError("Recovery requires an ignored local benchmark directory.")
    timing = load(output/"timings.json")
    identity = load(output/"document.json")
    if (timing.get("offline_controls") is not True or (output/"verdict.json").exists()
            or "retrieval" not in timing["steps"] or timing["input"]["pdf_sha256"] != identity["pdf_sha256"]):
        raise ValueError("Recovery requires a failed isolated offline retrieval attempt.")
    if psutil.virtual_memory().available < 3072 * 1024**2:
        raise RuntimeError("Insufficient headroom for retrieval-only recovery")
    stage = output/"recovery"
    stage.mkdir(exist_ok=False)
    settings = Settings(data_dir=output/"runtime", groq_api_key=None, postgres_port=15432)
    os.environ["DOCINTEL_PERFORMANCE_TRACE"] = "1"
    engine = open_engine(settings)
    started = perf_counter()
    trace = None
    try:
        with trace_attempt(stage, "offline_retrieval_recovery") as trace:
            revision = identity["id"]
            if not index_census(engine, revision)["complete"]:
                raise RuntimeError("Recovery requires a complete committed index.")
            plan = control_plan(engine, revision).model_dump(mode="json")
            retrieved = local_retrieval(engine, settings, revision, plan, stage)
            save(stage/"retrieval.json", retrieved)
            with patch.object(verdict, "structured_call", offline_proposals):
                findings, audits = verdict.reason(settings, plan, [retrieved], {revision: identity})
            original = {"benchmark_only": True, "findings": findings, "instructions": plan["requests"],
                        "offline_audit": audits}
            save(stage/"verdict.json", original)
            scoped, scoped_audits = verify_summary_control(settings, plan, retrieved, identity)
            decisions = [finding for finding in findings if "weekend" in finding["objective"].casefold()]
            save(stage/"summary-verdict.json", {**original, "findings": scoped+decisions,
                                              "offline_audit": scoped_audits, "verification_scope": "summary exhibit"})
            for file in ("intake.json", "document.json", "index.json"):
                save(stage/file, load(output/file))
    finally:
        engine.dispose()
        save(stage/"timings.json", {"profile": "recovery", "local_wall_ms": (perf_counter()-started)*1000,
                                      "timing_interrupted": trace.get("timing_interrupted") if trace else None})


@measured(10, "stage")
def local_retrieval(engine, settings, revision, plan, output):
    result = retrieve_plan(engine, settings, revision, plan)
    folder = output / "retrieval-checkpoint"
    write_checkpoint(folder, revision, result)
    return read_checkpoint(folder, revision, revision)


def run(input_dir, output, profile):
    original, identity, run_id = benchmark_input(input_dir)
    output = output.resolve()
    if not output.is_relative_to(PROJECT_ROOT / ".cache"):
        raise ValueError("Use a fresh ignored benchmark output directory beneath .cache.")
    if psutil.virtual_memory().available < 3328 * 1024**2:
        raise RuntimeError("Insufficient host RAM for the full visual benchmark")
    output.mkdir(parents=True, exist_ok=False)
    settings = Settings(data_dir=output/"runtime", originals_dir=Path("originals"), quarantine_dir=Path("quarantine"),
                        processed_dir=Path("processed"), manifests_dir=Path("manifests"), evidence_dir=Path("evidence"),
                        groq_api_key=None, paddle_vl_enabled=True, compute_device="cpu", document_workers=1,
                        postgres_port=15432)
    os.environ["DOCINTEL_PERFORMANCE_TRACE"] = "1"
    engine = open_engine(settings)
    migrate(engine)
    timings = {}
    started = perf_counter()

    def step(name, fn, *args):
        print(f"{profile}: {name}", flush=True)
        then = perf_counter()
        try:
            return fn(*args)
        finally:
            timings[name] = (perf_counter()-then)*1000

    trace = None
    try:
        with trace_attempt(settings.processed_dir, f"offline_{profile}") as trace:
            receipt = step("intake", IntakeService(settings).ingest, BytesIO(original), "benchmark.eml")
            save(output/"intake.json", receipt.model_dump(mode="json"))
            if str(receipt.run_id) != run_id or receipt.status != "accepted":
                raise RuntimeError("Fresh synthetic delivery did not pass ClamAV admission")
            attachment, = receipt.attachments
            snapshot = step("prepare_document", admit_snapshot, settings, receipt.run_id, attachment.attachment_id)
            save(output/"document.json", snapshot.revision)
            committed = step("storage", put_snapshot, engine, snapshot)
            if not committed["created"]:
                raise RuntimeError("Expected a fresh document revision")
            revision = committed["revision_id"]
            indexed = step("vector_index", index_revision, engine, settings, revision)
            graph = step("graph", sync_graph, engine, settings, revision)
            save(output/"index.json", {"index": indexed, "census": index_census(engine, revision),
                                      "graph": graph, "storage": committed})
            plan = step("planning_control", control_plan, engine, revision).model_dump(mode="json")
            retrieved = step("retrieval", local_retrieval, engine, settings, revision, plan, output)
            save(output/"retrieval.json", retrieved)
            with patch.object(verdict, "structured_call", offline_proposals):
                findings, audits = step("verification_control", verdict.reason, settings, plan, [retrieved],
                                        {revision: snapshot.revision})
            original = {"benchmark_only": True, "findings": findings, "instructions": plan["requests"],
                        "offline_audit": audits}
            save(output/"verdict.json", original)
            scoped, scoped_audits = step("summary_verification_control", verify_summary_control, settings, plan,
                                           retrieved, snapshot.revision)
            decisions = [finding for finding in findings if "weekend" in finding["objective"].casefold()]
            save(output/"summary-verdict.json", {**original, "findings": scoped+decisions,
                                                "offline_audit": scoped_audits,
                                                "verification_scope": "summary exhibit"})
            step("committed_evidence_readback", readback, engine, snapshot)
    finally:
        engine.dispose()
        save(output/"timings.json", {"profile": profile, "input": identity, "offline_controls": True,
                                    "local_wall_ms": (perf_counter()-started)*1000, "steps": timings,
                                    "timing_interrupted": trace.get("timing_interrupted") if trace else None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("cold", "warm", "replay-summary", "replay-retrieval", "recover-retrieval"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.profile == "replay-summary":
        replay_summary(args.input.resolve())
    elif args.profile == "replay-retrieval":
        replay_retrieval(args.input.resolve())
    elif args.profile == "recover-retrieval":
        recover_retrieval(args.input.resolve())
    elif args.output is None:
        parser.error("A fresh output directory is required.")
    else:
        run(args.input, args.output, args.profile)
