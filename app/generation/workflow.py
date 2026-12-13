"""Resume a verified intake through document stages and publish a durable verdict."""

from decimal import Decimal
from time import perf_counter

from sqlalchemy import select, tuple_
from sqlalchemy.dialects.postgresql import insert

from app.core.exceptions import IndexingError, SecurityError, StorageError
from app.core.performance import measured, record, trace_attempt
from app.generation.verdict import citation, reason, with_comparison_margins
from app.indexing.graph import sync_graph
from app.indexing.vector_index import index_revision
from app.planning.service import plan_revision, read_plan
from app.retrieval.checkpoint import read_checkpoint, write_checkpoint
from app.retrieval.service import read_evidence, retrieve_plan
from app.schemas.intake import IntakeStatus
from app.storage.document import admit_snapshot, digest, put_snapshot
from app.storage.intake import intake_lock, open_clean_attachment_receipt
from app.storage.schema_v1 import records, revisions
from app.storage.schema_v2 import plans
from app.storage.schema_v3 import verdict_sources, verdicts


def verdict_digest(value):
    # JSONB may normalize the scale or notation of a JSON number on readback.
    def canonical(item):
        if isinstance(item, dict):
            return {key: canonical(val) for key, val in item.items()}
        if isinstance(item, list):
            return [canonical(val) for val in item]
        if type(item) in (int, float):
            decimal = Decimal(str(item))
            return {"number": str(decimal.normalize() if decimal else Decimal(0))}
        return item

    return digest(canonical(value))


def read_verdict(engine, run_id, *, request_key=None, verdict_id=None):
    with engine.connect() as db:
        query = select(verdicts).where(verdicts.c.run_id == str(run_id))
        if request_key is not None:
            query = query.where(verdicts.c.request_key == request_key)
        if verdict_id is not None:
            query = query.where(verdicts.c.id == verdict_id)
        row = db.execute(query.order_by(verdicts.c.created_at.desc(), verdicts.c.id.desc()).limit(1)).one_or_none()
        if row is None:
            return None
        actual_sources = set(db.scalars(select(verdict_sources.c.revision_id)
                                        .where(verdict_sources.c.verdict_id == row.id)))
        citations = [item["citation"] for item in row.payload["instructions"]]
        citations.extend(cite for finding in row.payload["findings"] for cite in finding["citations"])
        keys = {(cite["revision_id"], cite["source_id"]) for cite in citations}
        anchors = {(item.revision_id, item.id): item for item in db.execute(select(
            records.c.revision_id, records.c.id, records.c.page, records.c.raw_text, records.c.payload,
            revisions.c.email_sha256, revisions.c.pdf_sha256).join(
                revisions, revisions.c.id == records.c.revision_id).where(
                    tuple_(records.c.revision_id, records.c.id).in_(keys)))} if keys else {}
    if (row.id not in {verdict_digest(row.payload), digest(row.payload)}
            or actual_sources != {source["revision_id"] for source in row.payload["documents"]}):
        raise StorageError("Committed verdict integrity check failed")
    for cite in citations:
        item = anchors.get((cite["revision_id"], cite["source_id"]))
        if (item is None or cite["revision_id"] not in actual_sources or cite["page"] != item.page
                or cite["bbox"] != item.payload.get("bbox") or cite["quote"] != item.raw_text
                or cite["original_sha256"] != (item.email_sha256 if item.payload.get("kind") == "email"
                                               else item.pdf_sha256)):
            raise StorageError("Verdict citation no longer matches committed evidence")
    for finding in row.payload["findings"]:
        cited = {(cite["revision_id"], cite["source_id"]) for cite in finding["citations"]}
        for fact in finding.get("thread_facts", ()):
            key = fact["revision_id"], fact["source_id"]
            item = anchors.get(key)
            if (key not in cited or item is None or item.payload.get("kind") != "email"
                    or not fact["quote"] or not item.raw_text or fact["quote"] not in item.raw_text):
                raise StorageError("Verdict thread fact no longer matches committed email evidence")
    return {"verdict_id": row.id, **row.payload}


@measured(12, "commit_verdict")
def commit_verdict(engine, run_id, request_key, plan, payload):
    identifier = verdict_digest(payload)
    with engine.begin() as db:
        new = db.execute(insert(verdicts).values(
            id=identifier, run_id=str(run_id), request_key=request_key, plan_id=plan["plan_id"],
            plan_revision_id=plan["revision_id"], payload=payload,
        ).on_conflict_do_nothing(index_elements=[verdicts.c.request_key]).returning(verdicts.c.id)).scalar()
        if new:
            db.execute(insert(verdict_sources), [{"verdict_id": identifier, "revision_id": item["revision_id"]}
                                                for item in payload["documents"]])
    return read_verdict(engine, run_id, request_key=request_key)


@measured(9, "plan_lookup")
def existing_plan(engine, revision):
    with engine.connect() as db:
        plan_id = db.scalar(select(plans.c.id).where(plans.c.revision_id == revision)
                            .order_by(plans.c.created_at.desc(), plans.c.id.desc()).limit(1))
    if plan_id:
        record("checkpoint_hits")
        return read_plan(engine, revision, plan_id)
    return None


@measured(10, "stage")
def retrieve_checkpoint(engine, settings, revision, plan):
    root = settings.processed_dir / "verdict-retrieval"
    root.mkdir(parents=True, exist_ok=True)
    key = digest(["retrieval-v1", revision, plan["plan_id"]])
    folder = root / key
    if folder.exists():
        record("checkpoint_hits")
        return read_checkpoint(folder, key, revision)
    result = retrieve_plan(engine, settings, revision, plan["plan"])
    if (result["reranker_status"] in {"complete", "no_candidates"}
            and all(item["graph_status"] == "complete" for item in result["results"])):
        write_checkpoint(folder, key, result)
    return result


def revise_comparison_margins(engine, run_id, prior, request_key, plan_revision_id):
    findings = []
    for finding in prior["findings"]:
        calculated = with_comparison_margins(finding["calculations"])
        if calculated == finding["calculations"]:
            findings.append(finding)
            continue
        amended = {key: value for key, value in finding.items() if key != "id"}
        amended.update(calculations=calculated, amends_finding_id=finding["id"])
        findings.append({"id": digest(amended), **amended})
    if findings == prior["findings"]:
        return prior
    payload = {key: value for key, value in prior.items() if key != "verdict_id"}
    payload.update(findings=findings, previous_verdict_id=prior["verdict_id"],
                   revision_reason="computed_margin_from_previously_verified_operands")
    plan = read_plan(engine, plan_revision_id, prior["plan_id"])
    return commit_verdict(engine, run_id, request_key, plan, payload)


def add_calculation_context(engine, run_id, result, identities):
    """Publish missing linked headers and explicit reporting-period context."""
    key = digest(["verdict-citation-context-v1", result["verdict_id"]])
    existing = read_verdict(engine, run_id, request_key=key)
    if existing:
        return existing
    evidence = {revision: read_evidence(engine, revision)[0] for revision in identities}
    updated = []
    for finding in result["findings"]:
        if not finding["calculations"]:
            updated.append(finding)
            continue
        citations = {(item["revision_id"], item["source_id"]): item for item in finding["citations"]}
        original_count = len(citations)
        periods = {period for calc in finding["calculations"] for period in calc["periods"]}
        visited = set()
        pending = list(citations)
        while pending:
            revision, source_id = pending.pop()
            if (revision, source_id) in visited:
                continue
            visited.add((revision, source_id))
            row = evidence[revision][source_id]
            for relation in ("row_headers", "column_headers"):
                for target in row["payload"].get("links", {}).get(relation, ()):
                    target_id = "unit:" + target
                    target_row = evidence[revision].get(target_id)
                    if target_row and target_row["page"] and target_row["payload"].get("bbox"):
                        citations[revision, target_id] = citation(target_row, identities[revision])
                        pending.append((revision, target_id))
        pages = {(item["revision_id"], item["page"]) for item in citations.values() if item["page"]}
        for revision, page in pages:
            for source_id, row in evidence[revision].items():
                text = row["raw_text"] or ""
                if (row["kind"] == "unit" and row["page"] == page and row["payload"].get("bbox")
                        and text.casefold().startswith(("reporting period:", "reporting periods:"))
                        and any(period.casefold() in text.casefold() for period in periods)):
                    citations[revision, source_id] = citation(row, identities[revision])
        if len(citations) == original_count:
            updated.append(finding)
        else:
            revised = {field: value for field, value in finding.items() if field != "id"}
            revised.update(citations=[citations[item] for item in sorted(citations)], amends_finding_id=finding["id"])
            updated.append({"id": digest(revised), **revised})
    if updated == result["findings"]:
        return result
    payload = {field: value for field, value in result.items() if field != "verdict_id"}
    payload.update(findings=updated, previous_verdict_id=result["verdict_id"],
                   revision_reason="added_linked_headers_and_reporting_period_citations")
    plan = read_plan(engine, next(iter(identities)), result["plan_id"])
    return commit_verdict(engine, run_id, key, plan, payload)


def execute_workflow(engine, settings, receipt, *, cloud_authorized=False, progress=None):
    if receipt.status != IntakeStatus.ACCEPTED:
        raise SecurityError("An accepted intake is required")
    started = perf_counter()
    run_id = receipt.run_id
    work = settings.processed_dir
    work.mkdir(parents=True, exist_ok=True)
    with trace_attempt(work, "workflow"), intake_lock(work / ".verdict-worker.lock"):
        return _execute(engine, settings, receipt, run_id, started, cloud_authorized, progress or (lambda stage: None))


def _execute(engine, settings, receipt, run_id, started, cloud_authorized, progress):
    documents, identities, stages, limitations = [], {}, [], []
    for attachment in receipt.attachments:
        document_id = attachment.attachment_id
        with open_clean_attachment_receipt(settings.originals_dir, run_id, document_id):
            if attachment.detected_type != "application/pdf":
                limitations.append({"attachment_id": str(document_id), "reason": "document_type_not_supported"})
                continue
        if any(source["pdf_sha256"] == attachment.integrity.sha256 for source in identities.values()):
            limitations.append({"attachment_id": str(document_id), "reason": "duplicate_content_already_represented"})
            continue
        progress("analysis_extraction_and_chunking")
        snapshot = admit_snapshot(settings, run_id, document_id)
        progress("committing_evidence")
        committed = put_snapshot(engine, snapshot)
        revision = committed["revision_id"]
        identities[revision] = snapshot.revision
        stages.append({"revision_id": revision, "attachment_id": str(document_id),
                       "pdf_sha256": attachment.integrity.sha256, "scan": attachment.scan.model_dump(mode="json"),
                       "pages": len(snapshot.revision["manifests"]["analysis"]["pages"]),
                       "records": committed["records"], "chunks": committed["chunks"]})
    if not identities:
        raise StorageError("No scan-cleared supported document was available")
    key = digest(["verdict-v2", str(run_id), list(identities)])
    progress("checking_committed_verdict")
    previous = read_verdict(engine, run_id, request_key=key)
    if previous:
        pending = [item for item in previous["findings"]
                   if (item["reason"] or "").startswith("invalid_finding_fields_")
                   or item["reason"] == "unknown_operand"]
        if not pending or not cloud_authorized:
            return add_calculation_context(engine, run_id, previous, identities)
        retry_key = digest(["verdict-v3", key])
        revised = read_verdict(engine, run_id, request_key=retry_key)
        if revised:
            return add_calculation_context(engine, run_id, revised, identities)
        first = next(iter(identities))
        plan = read_plan(engine, first, previous["plan_id"])
        documents = [retrieve_checkpoint(engine, settings, revision, plan) for revision in identities]
        findings, attempts = reason(settings, plan["plan"], documents, identities, retained=[
            item for item in previous["findings"] if item not in pending])
        payload = {field: value for field, value in previous.items() if field != "verdict_id"}
        payload.update(findings=findings, previous_verdict_id=previous["verdict_id"],
                       revision_reason="selective_retry_of_invalid_proposals",
                       ai_audit=previous["ai_audit"] + attempts)
        revised = commit_verdict(engine, run_id, retry_key, plan, payload)
        return add_calculation_context(engine, run_id, revised, identities)
    prior_key = digest(["verdict-v1", str(run_id), list(identities)])
    prior = read_verdict(engine, run_id, request_key=prior_key)
    if prior:
        revised = revise_comparison_margins(engine, run_id, prior, key, next(iter(identities)))
        return add_calculation_context(engine, run_id, revised, identities)
    if not cloud_authorized:
        raise SecurityError("External reasoning requires authorization")
    progress("indexing")
    for detail in stages:
        revision = detail["revision_id"]
        detail["vector"] = index_revision(engine, settings, revision)
        try:
            detail["graph"] = sync_graph(engine, settings, revision)
        except IndexingError:
            detail["graph"] = {"complete": False, "reason": "graph_unavailable"}
            limitations.append({"revision_id": revision, "reason": "graph_unavailable"})
    progress("planning")
    first = next(iter(identities))
    plan = existing_plan(engine, first) or plan_revision(engine, settings, first, cloud_authorized=True)
    progress("retrieving_evidence")
    for detail in stages:
        revision = detail["revision_id"]
        retrieved = retrieve_checkpoint(engine, settings, revision, plan)
        detail["retrieval"] = {"timing": retrieved["model_timing"], "reranker": retrieved["reranker_status"],
                               "channels": [{name: len(keys) for name, keys in task["channels"].items()}
                                            for task in retrieved["results"]]}
        issues = retrieved["source_exceptions"] + retrieved["chunk_failures"]
        if issues:
            evidence, _ = read_evidence(engine, revision)
            for issue in issues:
                source_id = issue["source_id"]
                anchor = next((evidence[prefix + source_id] for prefix in ("region:", "unit:", "raw:")
                               if prefix + source_id in evidence), None)
                location = {"page": anchor["page"], "bbox": anchor["payload"].get("bbox")} if anchor else {}
                limitations.append({"revision_id": revision, "original_sha256": detail["pdf_sha256"],
                                    **location, **issue})
        if retrieved["reranker_status"] not in {"complete", "no_candidates"}:
            limitations.append({"revision_id": revision, "reason": "reranker_" + retrieved["reranker_status"]})
        documents.append(retrieved)
    progress("calculating_and_verifying")
    findings, attempts = reason(settings, plan["plan"], documents, identities)
    if (not any(item["outcome"] == "complete" for item in attempts)
            and any(finding["reason"] == "reasoning_unavailable" for finding in findings)):
        raise StorageError("Reasoning service unavailable. Verified intermediate records are retained.")
    limitations.extend({"task": finding["task"], "reason": "reasoning_context_bounded", **finding["context_limit"]}
                       for finding in findings if "context_limit" in finding)
    evidence, _ = read_evidence(engine, first)
    requests = [{**request, "citation": citation(evidence[request["source_id"]], identities[first])}
                for request in plan["plan"]["requests"]]
    antecedent = read_verdict(engine, run_id)
    payload = {
        "run_id": str(run_id), "email_sha256": receipt.email.sha256,
        "status": "completed_with_limitations" if limitations or plan["plan"]["unresolved"]
        or any(item["status"] in {"partial", "abstained"} for item in findings) else "completed",
        "objective": plan["plan"]["objective"], "instructions": requests,
        "plan_id": plan["plan_id"], "findings": findings, "documents": stages,
        "limitations": limitations, "planning_uncertainties": plan["plan"]["unresolved"],
        "ai_audit": [plan["audit"], *attempts],
        "previous_verdict_id": antecedent["verdict_id"] if antecedent else None,
        "revision_reason": "committed_evidence_population_changed" if antecedent else "initial_verification",
        "duration_ms": round((perf_counter() - started) * 1000, 2),
    }
    verdict = commit_verdict(engine, run_id, key, plan, payload)
    return add_calculation_context(engine, run_id, verdict, identities)
