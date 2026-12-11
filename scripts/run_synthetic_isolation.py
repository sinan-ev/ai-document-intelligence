"""Run the built-in synthetic ticket and produce private isolation evidence."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess
from uuid import UUID

from sqlalchemy import select

from app.core.config import PROJECT_ROOT, load_settings
from app.core.logging import Stage, configure_logging
from app.generation.workflow import execute_workflow, read_verdict
from app.indexing.graph import graph_snapshot, open_graph, reconcile
from app.ingestion.service import IntakeService
from app.planning.service import request_observer
from app.retrieval.checkpoint import read_checkpoint
from app.retrieval.service import read_evidence
from app.schemas.intake import IntakeStatus, ScanVerdict
from app.storage.document import digest
from app.storage.intake import intake_lock
from app.storage.postgres import open_engine
from app.storage.schema_v1 import chunks, embeddings, revisions
from scripts.check_reference_isolation import STAGES


FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "synthetic" / "business_review.eml"
REQUEST_STAGES = {Stage.PLANNING: "planning-request", Stage.GENERATION: "reasoning-request"}


def publish(path, payload):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
    temporary.replace(path)


def fresh_message(original, attempt):
    newline = b"\r\n" if original.partition(b"\n")[0].endswith(b"\r") else b"\n"
    return b"X-Synthetic-Isolation-Run: " + attempt.hex.encode("ascii") + newline + original


def clean_pdf(receipt):
    if receipt is None or receipt.status != IntakeStatus.ACCEPTED or len(receipt.attachments) != 1:
        return False
    attachment = receipt.attachments[0]
    scan = attachment.scan
    return (attachment.detected_type == "application/pdf" and attachment.retained_as_file
            and scan.verdict == ScanVerdict.CLEAN and scan.scanner is not None and scan.checked_at is not None)


def committed_exports(engine, settings, revision, plan_id):
    with engine.connect() as db:
        source = dict(db.execute(select(revisions).where(revisions.c.id == revision)).mappings().one())
        chunk_rows = [dict(row) for row in db.execute(
            select(chunks).where(chunks.c.revision_id == revision).order_by(chunks.c.id)).mappings()]
        vectors = [dict(row) for row in db.execute(select(
            embeddings.c.chunk_id, embeddings.c.model_revision, embeddings.c.input_sha256,
        ).where(embeddings.c.revision_id == revision).order_by(embeddings.c.chunk_id)).mappings()]
    if (not chunk_rows or {row["id"]: row["body_sha256"] for row in chunk_rows}
            != {row["chunk_id"]: row["input_sha256"] for row in vectors}):
        raise ValueError("Committed vector index coverage is incomplete")
    attempts = [attempt for page in source["manifests"]["extraction"]["pages"]
                for region in page["regions"] for attempt in region["attempts"]]
    if not any(attempt["tool"] in {"PaddleOCR", "PP-StructureV3", "Docling", "Tesseract", "PaddleOCR-VL"}
               and attempt["status"] == "extracted" and attempt["version"] and attempt["duration_ms"] > 0
               for attempt in attempts):
        raise ValueError("Missing successful extraction inference evidence")
    records, links = read_evidence(engine, revision)
    nodes, edges = graph_snapshot(engine, revision)
    with open_graph(settings) as driver, driver.session(database="neo4j") as session:
        graph = session.execute_read(reconcile, revision, nodes, edges)
    key = digest(["retrieval-v1", revision, plan_id])
    retrieval = read_checkpoint(settings.processed_dir / "verdict-retrieval" / key, key, revision)
    return {
        "storage": {"revision": source, "records": records, "links": links},
        "chunks": chunk_rows,
        "index": {"vectors": vectors, "fts": {row["id"]: row["lexical"] for row in chunk_rows},
                  "graph": {"reconciled": graph, "nodes": nodes, "edges": edges}},
        "retrieval": retrieval,
    }


def run_and_export(root, settings, receipt):
    def capture(stage, revision, body):
        # Capture only the body at the outbound request boundary. No credential or headers are passed.
        if stage in REQUEST_STAGES:
            path = root / (REQUEST_STAGES[stage] + ".json")
            entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            publish(path, [*entries, {"revision": revision, "request": body}])

    engine = open_engine(settings)
    token = request_observer.set(capture)
    try:
        result = execute_workflow(engine, settings, receipt, cloud_authorized=True)
        committed = read_verdict(engine, receipt.run_id, verdict_id=result["verdict_id"])
        if not committed or len(committed["documents"]) != 1:
            raise ValueError("Missing single-document committed verdict")
        if not any(item["calculations"] for item in committed["findings"]):
            raise ValueError("Missing verified calculations in the committed verdict")
        revision = committed["documents"][0]["revision_id"]
        exports = committed_exports(engine, settings, revision, committed["plan_id"])
        exports["verdict"] = result
        audit = committed["ai_audit"]
        if not audit or audit[0]["outcome"] != "complete" or not any(
                item["outcome"] == "complete" for item in audit[1:]):
            raise ValueError("A successful live planning and reasoning call is required")
        for stage in REQUEST_STAGES.values():
            capture_path = root / f"{stage}.json"
            entries = json.loads(capture_path.read_text(encoding="utf-8")) if capture_path.exists() else []
            if not entries or any(item["revision"] != revision for item in entries):
                raise ValueError("Missing fresh outbound request capture for " + stage)
        if set(exports) | set(REQUEST_STAGES.values()) != STAGES:
            raise ValueError("Unexpected isolation export stages")
        for stage, payload in exports.items():
            publish(root / f"{stage}.json", payload)
        publish(root / "export-map.json", {stage: str(root / f"{stage}.json") for stage in sorted(STAGES)})
    finally:
        request_observer.reset(token)
        engine.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("intake", "resume"))
    parser.add_argument("--attempt", required=True, type=UUID)
    parser.add_argument("--allow-cloud", action="store_true")
    args = parser.parse_args()
    account = subprocess.check_output(["whoami"], text=True).strip()
    if account.casefold() != r"sinan\docintelruntime":
        parser.error("Run under the commissioned SINAN\\DocIntelRuntime account.")
    if args.stage == "resume" and not args.allow_cloud:
        parser.error("Resume requires explicit cloud authorization for the synthetic fixture.")
    settings = load_settings()
    configure_logging(settings.log_level)
    root = settings.data_dir / "isolation-runs" / args.attempt.hex
    root.mkdir(parents=True, exist_ok=True)
    intake_path = root / "intake.json"
    service = IntakeService(settings)
    with intake_lock(root / ".attempt.lock"):
        if args.stage == "intake":
            if intake_path.exists():
                parser.error("Attempt already has a receipt. Use resume or choose a new attempt.")
            receipt = service.ingest(BytesIO(fresh_message(FIXTURE.read_bytes(), args.attempt)), FIXTURE.name)
            publish(intake_path, receipt.model_dump(mode="json"))
        else:
            if (root / "export-map.json").exists():
                parser.error("This attempt already published its exports.")
            intake = json.loads(intake_path.read_text(encoding="utf-8"))
            receipt = service.status(UUID(intake["run_id"]))
            if receipt is None or receipt.email.sha256 != intake["email"]["sha256"]:
                parser.error("Intake receipt integrity mismatch.")
        if not clean_pdf(receipt):
            parser.error("A live clean scanner receipt for the synthetic PDF is required.")
        if args.stage == "resume":
            run_and_export(root, settings, receipt)
    print(f"{args.stage} passed for run {receipt.run_id}. Evidence directory: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
