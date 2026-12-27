"""Resume a verified intake through document stages and publish a durable verdict."""

from decimal import Decimal
import os
from time import perf_counter

from sqlalchemy import select, tuple_
from sqlalchemy.dialects.postgresql import insert

from app.core.exceptions import IndexingError, SecurityError, StorageError
from app.core.performance import measured, record, trace_attempt
from app.generation.verdict import citation, reason, with_comparison_margins
from app.indexing.graph import sync_graph
from app.indexing.vector_index import index_revision
from app.planning.service import PlanningError, ProposedPlan, plan_revision, read_plan, validate_planned_operations
from app.retrieval.checkpoint import read_checkpoint, write_checkpoint
from app.retrieval.service import read_evidence, read_evidence_records, retrieve_plan
from app.schemas.intake import IntakeStatus
from app.storage.document import admit_snapshot, digest, put_snapshot
from app.storage.intake import intake_lock, open_clean_attachment_receipt
from app.storage.schema_v1 import records, revisions
from app.storage.schema_v2 import plans
from app.storage.schema_v3 import verdict_sources, verdicts

VERDICT_REVISION = 15
RETRIEVAL_REVISION = 8


def workflow_revision(settings):
    from app.extraction.service import EXTRACTION_REVISION
    from app.planning.service import PLANNING_REVISION
    from app.reconstruction.service import CHUNKING_REVISION, RECONSTRUCTION_REVISION
    from app.schemas.pdf_analysis import CLASSIFIER_REVISION, RENDER_LAYOUT_REVISION

    return digest([VERDICT_REVISION, RETRIEVAL_REVISION, PLANNING_REVISION, RENDER_LAYOUT_REVISION,
                   CLASSIFIER_REVISION, EXTRACTION_REVISION, RECONSTRUCTION_REVISION, CHUNKING_REVISION,
                   settings.paddle_vl_enabled, settings.max_document_pages,
                   os.environ.get("DOCINTEL_HISTORICAL_RECOVERY") == "1",
                   os.environ.get("DOCINTEL_EXTENDED_FINANCIAL_REVIEW") == "1"])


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
        linked = set(finding.get("instruction_source_ids", ()))
        if linked - {request["source_id"] for request in row.payload["instructions"]
                     if request["status"] == "applicable"
                     and request["citation"]["source_id"] == request["source_id"]
                     and request["citation"].get("email_metadata") is not None}:
            raise StorageError("Verdict instruction link no longer matches committed email evidence")
        if request_link := finding.get("instruction_request"):
            from app.planning.source_bindings import source_contains
            if request_link["source_id"] not in linked or not any(
                request["status"] == "applicable" and request["source_id"] == request_link["source_id"]
                and request["request"] == request_link["quote"]
                and source_contains(request["citation"]["quote"], request_link["quote"])
                for request in row.payload["instructions"]
            ):
                raise StorageError("Verdict question no longer matches its committed email excerpt")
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
def existing_plan(engine, revision, *, require_current_operations=False):
    from app.planning.service import PLANNING_REVISION

    with engine.connect() as db:
        query = select(plans.c.id).where(plans.c.revision_id == revision)
        if require_current_operations:
            query = query.where(plans.c.audit["planning_revision"].as_integer() == PLANNING_REVISION)
        plan_id = db.scalar(query.order_by(plans.c.created_at.desc(), plans.c.id.desc()).limit(1))
    if plan_id:
        record("checkpoint_hits")
        saved = read_plan(engine, revision, plan_id)
        if not require_current_operations or has_current_operations(saved):
            return saved
    return None


def has_current_operations(saved):
    plan = ProposedPlan.model_validate(saved["plan"])
    try:
        for task in plan.tasks:
            validate_planned_operations(task)
    except PlanningError:
        return False
    return True


def reuse_conversation_plan(engine, ancestor, revision):
    """Rebind a current plan only when both revisions carry the same email evidence."""
    from app.planning.service import PLANNING_REVISION, commit_plan, committed_conversation, plan_identity

    if not ancestor or not ancestor.get("documents"):
        return None
    previous_revision = ancestor["documents"][0]["revision_id"]
    saved = read_plan(engine, previous_revision, ancestor["plan_id"])
    if (saved["audit"].get("planning_revision") != PLANNING_REVISION or not has_current_operations(saved)
            or committed_conversation(engine, previous_revision) != committed_conversation(engine, revision)):
        return None
    audit = {"planning_revision": PLANNING_REVISION, "outcome": "reused",
             "source_revision_id": previous_revision, "source_plan_id": saved["plan_id"]}
    plan = saved["plan"]
    return commit_plan(engine, {"revision_id": revision, "plan": plan, "audit": audit,
                                "plan_id": plan_identity(revision, plan, audit)})


@measured(10, "stage")
def retrieve_checkpoint(engine, settings, revision, plan):
    root = settings.processed_dir / "verdict-retrieval"
    root.mkdir(parents=True, exist_ok=True)
    from sqlalchemy import select
    from app.storage.schema_v1 import jobs

    with engine.connect() as db:
        graph_state = db.scalar(select(jobs.c.status).where(
            jobs.c.revision_id == revision,
            jobs.c.stage == "graph",
        ))
    key = digest(["retrieval", RETRIEVAL_REVISION, revision, plan["plan_id"], graph_state])
    folder = root / key
    if folder.exists():
        record("checkpoint_hits")
        result = read_checkpoint(folder, key, revision)
    else:
        result = retrieve_plan(engine, settings, revision, plan["plan"])
        if retrieval_checkpointable(result):
            write_checkpoint(folder, key, result)
    from app.retrieval.financial_supplement import supplement_comparative_evidence
    from app.generation.request_checks import verification_tasks
    evidence = supplement_comparative_evidence(
        engine, revision, result, verification_tasks(plan["plan"])
    )
    if folder.is_dir():
        evidence["checkpoint_key"] = key
    return evidence


def retrieval_checkpointable(result):
    # Graph enrichment is optional; it must not force repeat vector/lexical retrieval.
    return result.get("reranker_status") in {"complete", "no_candidates"}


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


def execute_workflow(engine, settings, receipt, *, cloud_authorized=False, progress=None,
                     task_ids=None, retry_id=None):
    if receipt.status != IntakeStatus.ACCEPTED:
        raise SecurityError("An accepted intake is required")
    started = perf_counter()
    run_id = receipt.run_id
    work = settings.processed_dir
    work.mkdir(parents=True, exist_ok=True)
    with trace_attempt(work, "workflow"), intake_lock(work / ".verdict-worker.lock"):
        return _execute(engine, settings, receipt, run_id, started, cloud_authorized,
                        progress or (lambda stage: None), task_ids=task_ids, retry_id=retry_id)


def findings_need_retry(findings):
    return any(item.get("status") in {"abstained", "partial"}
               or (item.get("reason") or "").startswith("invalid_finding_fields_")
               or item.get("reason") == "unknown_operand" for item in findings)


def committed_revision_identities(engine, settings, receipt, verdict):
    """Return source identities only when a committed verdict exactly matches this intake."""
    if not verdict or verdict.get("email_sha256") != receipt.email.sha256:
        return None
    documents = verdict.get("documents", [])
    expected = {}
    for attachment in receipt.attachments:
        if attachment.detected_type != "application/pdf" or attachment.integrity.sha256 in expected:
            continue
        with open_clean_attachment_receipt(settings.originals_dir, receipt.run_id, attachment.attachment_id):
            pass
        expected[attachment.integrity.sha256] = str(attachment.attachment_id)
    if not expected or {item.get("pdf_sha256") for item in documents} != set(expected):
        return None
    by_hash = {item.get("pdf_sha256"): item for item in documents}
    if any(by_hash[fingerprint].get("attachment_id") != attachment_id
           for fingerprint, attachment_id in expected.items()):
        return None
    ids = [item.get("revision_id") for item in documents]
    if not ids or any(not isinstance(item, str) for item in ids):
        return None
    with engine.connect() as db:
        rows = db.execute(select(*(column for column in revisions.c if column.name != "manifests")).where(
            revisions.c.id.in_(ids), revisions.c.run_id == str(receipt.run_id))).mappings().all()
    if len(rows) != len(ids):
        return None
    by_id = {row["id"]: dict(row) for row in rows}
    identities = {identifier: by_id[identifier] for identifier in ids if identifier in by_id}
    for item in documents:
        identity = identities.get(item["revision_id"])
        if (identity is None or identity["document_id"] != item.get("attachment_id")
                or identity["email_sha256"] != receipt.email.sha256
                or identity["pdf_sha256"] != item.get("pdf_sha256")):
            return None
    return identities


def _execute(engine, settings, receipt, run_id, started, cloud_authorized, progress, *,
             task_ids=None, retry_id=None):
    documents, identities, stages, limitations = [], {}, [], []
    pipeline = workflow_revision(settings)
    committed = read_verdict(engine, run_id)
    if committed and committed.get("workflow_revision") == pipeline:
        identities = committed_revision_identities(engine, settings, receipt, committed) or {}
        if identities:
            key = digest(["verdict", pipeline, str(run_id), list(identities)])
            previous = read_verdict(engine, run_id, request_key=key)
            if previous:
                source_verdict = committed
                pending = [item for item in source_verdict["findings"] if findings_need_retry([item])
                           and (task_ids is None or item["task"] in task_ids)]
                if not pending or not cloud_authorized:
                    return add_calculation_context(engine, run_id, source_verdict, identities)
                retry_key = digest([
                    "verdict-retry-v2", key,
                    source_verdict["verdict_id"],
                    sorted(item["task"] for item in pending),
                    retry_id or "default",
                ])
                revised = read_verdict(engine, run_id, request_key=retry_key)
                if revised:
                    return add_calculation_context(engine, run_id, revised, identities)
                first = next(iter(identities))
                plan = read_plan(engine, first, source_verdict["plan_id"])
                if not has_current_operations(plan):
                    return add_calculation_context(engine, run_id, source_verdict, identities)
                docs = [retrieve_checkpoint(engine, settings, revision, plan) for revision in identities]
                validation_history = {item["task"]: item["prior_validation_feedback"]
                                      for item in source_verdict["findings"]
                                      if item.get("prior_validation_feedback")
                                      and (task_ids is None or item["task"] in task_ids)}
                findings, attempts = reason(settings, plan["plan"], docs, identities, retained=[
                    item for item in source_verdict["findings"] if item not in pending], task_ids=task_ids,
                    prior_validation=validation_history)
                payload = {field: value for field, value in source_verdict.items() if field != "verdict_id"}
                payload.update(findings=findings, previous_verdict_id=source_verdict["verdict_id"],
                               revision_reason="selective_reverification_with_bounded_retrieval",
                               ai_audit=source_verdict["ai_audit"] + attempts)
                revised = commit_verdict(engine, run_id, retry_key, plan, payload)
                return add_calculation_context(engine, run_id, revised, identities)
    if task_ids is not None:
        raise StorageError("Task-selective retry requires a matching committed verdict and plan")
    ancestor = committed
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
        parent = next((item["revision_id"] for item in (ancestor or {}).get("documents", ())
                       if item["attachment_id"] == str(document_id)
                       and item["pdf_sha256"] == attachment.integrity.sha256), None)
        snapshot = (admit_snapshot(settings, run_id, document_id, parent_revision_id=parent)
                    if parent and os.environ.get("DOCINTEL_HISTORICAL_RECOVERY") == "1"
                    else admit_snapshot(settings, run_id, document_id))
        progress("committing_evidence")
        committed = put_snapshot(engine, snapshot)
        revision = committed["revision_id"]
        identities[revision] = {key: value for key, value in snapshot.revision.items() if key != "manifests"}
        stages.append({"revision_id": revision, "attachment_id": str(document_id),
                       "pdf_sha256": attachment.integrity.sha256, "scan": attachment.scan.model_dump(mode="json"),
                       "pages": len(snapshot.revision["manifests"]["analysis"]["pages"]),
                       "records": committed["records"], "chunks": committed["chunks"]})
        # Keep the revision used for verification. Drop the staging record/link/blob collections.
        del snapshot
    if not identities:
        raise StorageError("No scan-cleared supported document was available")
    key = digest(["verdict", pipeline, str(run_id), list(identities)])
    progress("checking_committed_verdict")
    previous = read_verdict(engine, run_id, request_key=key)
    if previous:
        pending = [item for item in previous["findings"] if findings_need_retry([item])
                   and (task_ids is None or item["task"] in task_ids)]
        if not pending or not cloud_authorized:
            return add_calculation_context(engine, run_id, previous, identities)
        retry_key = digest([
            "verdict-retry-v2", key,
            previous["verdict_id"],
            sorted(item["task"] for item in pending),
            retry_id or "default",
        ])
        revised = read_verdict(engine, run_id, request_key=retry_key)
        if revised:
            return add_calculation_context(engine, run_id, revised, identities)
        first = next(iter(identities))
        plan = read_plan(engine, first, previous["plan_id"])
        if not has_current_operations(plan):
            return add_calculation_context(engine, run_id, previous, identities)
        documents = [retrieve_checkpoint(engine, settings, revision, plan) for revision in identities]
        findings, attempts = reason(settings, plan["plan"], documents, identities, retained=[
            item for item in previous["findings"] if item not in pending], task_ids=task_ids)
        payload = {field: value for field, value in previous.items() if field != "verdict_id"}
        payload.update(findings=findings, previous_verdict_id=previous["verdict_id"],
                       revision_reason="selective_reverification_with_bounded_retrieval",
                       ai_audit=previous["ai_audit"] + attempts)
        revised = commit_verdict(engine, run_id, retry_key, plan, payload)
        return add_calculation_context(engine, run_id, revised, identities)
    prior_key = digest(["verdict-v1", str(run_id), list(identities)])
    prior = None  # Do not migrate obsolete verdicts into v4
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
    plan = (existing_plan(engine, first, require_current_operations=True)
            or reuse_conversation_plan(engine, ancestor, first)
            or plan_revision(engine, settings, first, cloud_authorized=True))
    progress("retrieving_evidence")
    for detail in stages:
        revision = detail["revision_id"]
        retrieved = retrieve_checkpoint(engine, settings, revision, plan)
        detail["retrieval"] = {"timing": retrieved["model_timing"], "reranker": retrieved["reranker_status"],
                               "channels": [{name: len(keys) for name, keys in task["channels"].items()}
                                            for task in retrieved["results"]]}
        if retrieved.get("checkpoint_key"):
            detail["retrieval"]["checkpoint_key"] = retrieved["checkpoint_key"]
        issues = retrieved["source_exceptions"] + retrieved["chunk_failures"]
        if issues:
            evidence = read_evidence_records(engine, revision, (
                prefix + issue["source_id"] for issue in issues for prefix in ("region:", "unit:", "raw:")
            ))
            for issue in issues:
                source_id = issue["source_id"]
                anchor = next((evidence[prefix + source_id] for prefix in ("region:", "unit:", "raw:")
                               if prefix + source_id in evidence), None)
                location = {"page": anchor["page"], "bbox": anchor["payload"].get("bbox")} if anchor else {}
                limitations.append({"revision_id": revision, "original_sha256": detail["pdf_sha256"],
                                    **location, **issue})
            del evidence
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
    evidence = read_evidence_records(engine, first, (request["source_id"] for request in plan["plan"]["requests"]))
    requests = [{**request, "citation": citation(evidence[request["source_id"]], identities[first])}
                for request in plan["plan"]["requests"]]
    antecedent = read_verdict(engine, run_id)
    revision_reason = "initial_verification"
    if antecedent:
        earlier_revisions = {item["revision_id"] for item in antecedent["documents"]}
        revision_reason = ("workflow_version_changed" if earlier_revisions == set(identities)
                           else "committed_evidence_population_changed")
    payload = {
        "run_id": str(run_id), "email_sha256": receipt.email.sha256,
        "workflow_revision": pipeline,
        "status": "completed_with_limitations" if limitations or plan["plan"]["unresolved"]
        or any(item["status"] in {"partial", "abstained"} for item in findings) else "completed",
        "objective": plan["plan"]["objective"], "instructions": requests,
        "plan_id": plan["plan_id"], "findings": findings, "documents": stages,
        "limitations": limitations, "planning_uncertainties": plan["plan"]["unresolved"],
        "ai_audit": [plan["audit"], *attempts],
        "previous_verdict_id": antecedent["verdict_id"] if antecedent else None,
        "revision_reason": revision_reason,
        "duration_ms": round((perf_counter() - started) * 1000, 2),
    }
    verdict = commit_verdict(engine, run_id, key, plan, payload)
    return add_calculation_context(engine, run_id, verdict, identities)
