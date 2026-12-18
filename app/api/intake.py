"""Authorized streaming upload endpoint for original EML files."""

import asyncio
import logging
import re
import secrets
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from subprocess import TimeoutExpired
from tempfile import TemporaryFile
from threading import Lock
from urllib.parse import unquote
from uuid import NAMESPACE_OID, UUID, uuid5
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException, Path, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response
from starlette.requests import ClientDisconnect

from app.api.workflow_progress import WorkflowProgress, read_progress
from app.core.config import Settings
from app.core.exceptions import ExtractionError, PipelineError, SecurityError, StorageError
from app.core.performance import LIVE
from app.core.logging import Event, Stage, log_event
from app.extraction.service import PdfExtractionService
from app.generation.follow_up import FollowUpNotFound, FollowUpRequest, answer_follow_up
from app.ingestion.eml import InvalidEmail, valid_filename
from app.ingestion.service import IntakeService
from app.preprocessing.service import PdfAnalysisService
from app.reconstruction.service import PreparedDocumentService
from app.schemas.intake import IntakeReceipt, IntakeStatus, ScanVerdict
from app.schemas.extracted_pdf import ExtractedPdf
from app.schemas.pdf_analysis import AnalysisOptions, PdfAnalysis
from app.schemas.prepared_document import ChunkReceipt, Reconstruction


def intake_router(settings: Settings, service: IntakeService) -> APIRouter:
    router = APIRouter()
    workers = asyncio.Semaphore(settings.document_workers)
    pdf_analysis = PdfAnalysisService(settings)
    extraction = PdfExtractionService(settings)
    prepared = PreparedDocumentService(settings)
    job_lock = Lock()
    preview_lock = Lock()
    job = {}

    def authorize(request: Request) -> None:
        configured = settings.intake_api_key
        if configured is None or not configured.get_secret_value():
            raise HTTPException(503, "Authorized intake is not configured.")
        scheme, _, credential = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(
            credential.encode("utf-8"), configured.get_secret_value().encode("utf-8"),
        ):
            raise HTTPException(401, "Intake authorization required.", {"WWW-Authenticate": "Bearer"})

    @router.get("/intake/history")
    def intake_history(request: Request, response: Response, offset: int = Query(0, ge=0),
                       limit: int = Query(25, ge=1, le=50)):
        authorize(request)
        response.headers["Cache-Control"] = "no-store"
        try:
            return service.history(offset=offset, limit=limit)
        except (OSError, StorageError):
            raise HTTPException(503, "Processing history is unavailable.") from None

    @router.get("/intake/{run_id}", response_model=IntakeReceipt)
    def intake_status(run_id: UUID, request: Request) -> IntakeReceipt:
        authorize(request)
        try:
            receipt = service.status(run_id)
        except StorageError:
            raise HTTPException(503, "Intake receipt is unavailable.") from None
        if receipt is None:
            raise HTTPException(404, "Intake receipt not found.")
        return receipt

    @router.post("/intake/{run_id}/attachments/{document_id}/pdf-analysis", response_model=PdfAnalysis)
    def analyze_pdf(run_id: UUID, document_id: UUID, request: Request, options: AnalysisOptions | None = None):
        authorize(request)
        try:
            return pdf_analysis.analyze(run_id, document_id, options)
        except SecurityError:
            raise HTTPException(423, "The attachment could not be admitted for PDF analysis.") from None
        except ExtractionError as exc:
            raise HTTPException(504 if str(exc) == "pdf_worker_timeout" else 503, str(exc)) from None
        except (OSError, StorageError, ValueError):
            raise HTTPException(503, "PDF analysis storage is unavailable.") from None

    @router.post("/intake/{run_id}/attachments/{document_id}/pdf-extraction", response_model=ExtractedPdf)
    def extract_pdf(run_id: UUID, document_id: UUID, request: Request, options: AnalysisOptions | None = None):
        authorize(request)
        try:
            return extraction.extract(run_id, document_id, options)
        except SecurityError:
            raise HTTPException(423, "The attachment could not be admitted for extraction.") from None
        except ExtractionError as exc:
            raise HTTPException(503, str(exc)) from None
        except (OSError, StorageError, ValueError):
            raise HTTPException(503, "PDF extraction storage is unavailable.") from None

    @router.post("/intake/{run_id}/attachments/{document_id}/pdf-reconstruction", response_model=Reconstruction)
    def reconstruct_pdf(run_id: UUID, document_id: UUID, request: Request, options: AnalysisOptions | None = None):
        authorize(request)
        try:
            return prepared.reconstruct(run_id, document_id, options)
        except SecurityError:
            raise HTTPException(423, "The attachment cannot be reconstructed.") from None
        except (ExtractionError, OSError, StorageError, ValueError):
            raise HTTPException(503, "PDF reconstruction is unavailable.") from None

    @router.post("/intake/{run_id}/attachments/{document_id}/pdf-chunks", response_model=ChunkReceipt)
    def chunk_pdf(run_id: UUID, document_id: UUID, request: Request,
                  options: AnalysisOptions | None = None, budget: int = Query(512, ge=64, le=8192)):
        authorize(request)
        try:
            return prepared.chunks(run_id, document_id, options, budget)
        except SecurityError:
            raise HTTPException(423, "The attachment cannot be chunked.") from None
        except (ExtractionError, OSError, StorageError, ValueError):
            raise HTTPException(503, "PDF chunking is unavailable.") from None

    @router.post("/intake/{run_id}/attachments/{document_id}/storage")
    def store_pdf(run_id: UUID, document_id: UUID, request: Request,
                  options: AnalysisOptions | None = None, budget: int = Query(512, ge=64, le=8192)):
        authorize(request)
        from sqlalchemy.exc import SQLAlchemyError
        from app.storage.document import admit_snapshot, put_snapshot
        from app.storage.postgres import open_engine

        try:
            snapshot = admit_snapshot(settings, run_id, document_id, options=options, budget=budget)
            engine = open_engine(settings)
            try:
                return put_snapshot(engine, snapshot)
            finally:
                engine.dispose()
        except SecurityError:
            raise HTTPException(423, "The attachment cannot be stored.") from None
        except (PipelineError, SQLAlchemyError, OSError, ValueError):
            raise HTTPException(503, "Durable storage is unavailable.") from None

    @router.post("/intake/{run_id}/attachments/{document_id}/storage/{revision_id}/{stage}")
    def index_pdf(run_id: UUID, document_id: UUID, revision_id: str,
                  stage: Literal["vector", "graph", "plan", "retrieve"], request: Request,
                  cloud_authorized: bool = False, use_graph: bool = True, use_reranker: bool = True,
                  plan_id: str | None = Query(None, pattern=r"^[0-9a-f]{64}$")):
        authorize(request)
        from sqlalchemy import select
        from sqlalchemy.exc import SQLAlchemyError
        from app.indexing.graph import sync_graph
        from app.indexing.vector_index import index_revision
        from app.storage.intake import open_clean_attachment_receipt
        from app.storage.postgres import open_engine
        from app.storage.schema_v1 import revisions

        try:
            with open_clean_attachment_receipt(settings.originals_dir, run_id, document_id) as (_, receipt):
                engine = open_engine(settings)
                try:
                    with engine.connect() as db:
                        exists = db.execute(select(revisions.c.id).where(
                            revisions.c.id == revision_id, revisions.c.run_id == str(run_id),
                            revisions.c.document_id == str(document_id), revisions.c.pdf_sha256 == receipt.integrity.sha256,
                        )).scalar_one_or_none()
                    if exists is None:
                        raise HTTPException(404, "Committed revision not found.")
                    if stage in ("plan", "retrieve"):
                        from app.planning.service import plan_revision, read_plan

                        if plan_id:
                            result = read_plan(engine, revision_id, plan_id)
                        elif cloud_authorized:
                            result = plan_revision(engine, settings, revision_id, cloud_authorized=True)
                        else:
                            raise HTTPException(403, "External planning requires authorization for this revision.")
                        if stage == "retrieve":
                            from app.retrieval.service import retrieve_plan

                            result["retrieval"] = retrieve_plan(
                                engine, settings, revision_id, result["plan"],
                                use_graph=use_graph, use_reranker=use_reranker)
                        return result
                    operation = index_revision if stage == "vector" else sync_graph
                    return operation(engine, settings, revision_id)
                finally:
                    engine.dispose()
        except SecurityError:
            raise HTTPException(423, "The attachment cannot be indexed.") from None
        except (PipelineError, SQLAlchemyError, OSError, ValueError) as exc:
            import traceback
            import re

            print("INDEX_OPERATION_FAILED:", stage, flush=True)
            print("ERROR_TYPE:", type(exc).__name__, flush=True)

            if isinstance(exc, SQLAlchemyError):
                original = getattr(exc, "orig", exc)
                detail = str(original).lower()

                patterns = {
                    "password authentication failed": "AUTHENTICATION_FAILED",
                    "connection refused": "CONNECTION_REFUSED",
                    "timeout": "CONNECTION_TIMEOUT",
                    "server closed": "SERVER_CLOSED_CONNECTION",
                    "too many": "CONNECTION_LIMIT",
                    "does not exist": "DATABASE_OR_ROLE_NOT_FOUND",
                    "permission denied": "PERMISSION_DENIED",
                    "ssl": "SSL_ERROR",
                    "connection reset": "CONNECTION_RESET",
                    "no pg_hba.conf entry": "ACCESS_RULE_REJECTED",
                    "could not translate host": "HOST_RESOLUTION_FAILED",
                    "connection failed": "CONNECTION_FAILED"
                }

                cause = next(
                    (code for pattern, code in patterns.items()
                     if pattern in detail),
                    "UNCLASSIFIED"
                )

                print("DB_CAUSE:", cause, flush=True)
                print("DB_SQLSTATE:", getattr(original, "sqlstate", None), flush=True)
                print("DB_HOST:", settings.postgres_host, flush=True)
                print("DB_PORT:", settings.postgres_port, flush=True)
                print("DB_USER:", settings.postgres_user, flush=True)
                print("DB_NAME:", settings.postgres_db, flush=True)

            message = str(exc)

            if isinstance(exc, PipelineError) and re.fullmatch(r"[a-z][a-z0-9_]{2,120}", message):
                print("ERROR_CODE:", message, flush=True)

            if isinstance(exc, OSError):
                print("OS_ERROR_NUMBER:", exc.errno, flush=True)

            for frame in traceback.extract_tb(exc.__traceback__):
                print("ERROR_LOCATION:", frame.filename, frame.lineno, frame.name, flush=True)

            raise HTTPException(503, "Index operation is unavailable. The committed source is retained.") from None

    def verdict_operation(run_id, receipt, *, run=False, cloud_authorized=False, verdict_id=None,
                          progress=None, task_ids=None, retry_id=None):
        from sqlalchemy.exc import SQLAlchemyError
        from app.generation.workflow import execute_workflow, read_verdict
        from app.storage.postgres import open_engine

        if receipt is None:
            raise HTTPException(404, "Intake was not found.")
        if receipt.status != IntakeStatus.ACCEPTED:
            raise HTTPException(423, "Intake is held. Document processing was blocked.")

        def record_failure(error):
            tracker = LIVE.get()
            stage_name = ((tracker.data.get("failed_stage") if tracker else None)
                          or (tracker.active[-1] if tracker and tracker.active else None)
                          or (tracker.data.get("stage") if tracker else None))
            try:
                failure_stage = Stage(stage_name)
            except (TypeError, ValueError):
                failure_stage = Stage.APPLICATION
            log_event(logging.getLogger("document_intelligence"), logging.ERROR,
                      event=Event.STAGE_FAILED, stage=failure_stage,
                      run_id=run_id, error=error)
            if tracker is not None:
                tracker.record_failure(error)

        try:
            engine = open_engine(settings)
            try:
                result = (execute_workflow(engine, settings, receipt, cloud_authorized=cloud_authorized,
                                           progress=progress, task_ids=task_ids, retry_id=retry_id)
                          if run else read_verdict(engine, run_id, verdict_id=verdict_id))
            finally:
                engine.dispose()
        except SecurityError:
            raise HTTPException(423, "The secure workflow could not admit this input.") from None
        except ExtractionError as exc:
            record_failure(exc)
            messages = {
                "pdf_worker_timeout": (504, "PDF analysis stopped after exceeding its progress or runtime limit. "
                                       "Extraction did not start. The original and committed checkpoints are retained."),
                "pdf_worker_unavailable": (503, "The PDF analysis worker could not start. "
                                           "Check the worker environment and runtime permissions."),
                "pdf_worker_failed": (503, "The PDF analysis worker exited before producing a result."),
                "pdf_worker_invalid_result": (503, "The PDF analysis result could not be validated."),
            }
            code, message = messages.get(str(exc), (503, "Document extraction could not finish. "
                                                  "Committed checkpoints are retained."))
            raise HTTPException(code, message) from None
        except (PipelineError, SQLAlchemyError, OSError, ValueError) as exc:
            record_failure(exc)
            raise HTTPException(503, "A workflow stage is unavailable. Committed checkpoints are retained.") from None
        if result is None:
            raise HTTPException(404, "No committed verdict is available.")
        return result

    def require_intake(run_id):
        try:
            receipt = service.status(run_id)
        except StorageError:
            raise HTTPException(503, "Intake receipt is unavailable.") from None
        if receipt is None:
            raise HTTPException(404, "Intake was not found.")
        if receipt.status != IntakeStatus.ACCEPTED:
            raise HTTPException(423, "Intake is held. Document processing was blocked.")
        return receipt

    def saved_progress(run_id):
        try:
            return read_progress(settings.processed_dir, run_id)
        except (OSError, StorageError, ValueError):
            raise HTTPException(503, "Saved progress is unavailable.") from None

    def resumable_jobs(receipt):
        return sum(extraction.resumable_jobs(receipt.run_id, item.attachment_id, item.integrity.sha256)
                   for item in receipt.attachments if item.detected_type == "application/pdf"
                   and item.scan.verdict == ScanVerdict.CLEAN)

    def reserve_job(run_id, *, recovery, receipt=None):
        with job_lock:
            if job.get("run_id"):
                if job["run_id"] != run_id:
                    raise HTTPException(409, "Another document is being processed.")
                return None
            try:
                previous = saved_progress(run_id)
                if receipt is not None and previous and previous.get("resumable_extraction_jobs"):
                    if resumable_jobs(receipt) < previous["resumable_extraction_jobs"]:
                        raise HTTPException(409, "Saved extraction checkpoints no longer match this runtime.")
                tracker = WorkflowProgress(
                    settings.processed_dir, run_id,
                    recovery=recovery or bool(previous and previous["status"] != "complete"),
                )
            except (OSError, StorageError):
                raise HTTPException(503, "Workflow progress storage is unavailable.") from None
            job["run_id"] = run_id
            return tracker

    @contextmanager
    def claim_synchronous_job(run_id):
        with job_lock:
            if job.get("run_id"):
                raise HTTPException(409, "Another workflow is active.")
            job["run_id"] = run_id
        try:
            yield
        finally:
            with job_lock:
                job.clear()

    def run_job(tracker, run_id, *, receipt=None, source=None, filename=None):
        token = LIVE.set(tracker)
        status, stage, detail = "failed", "workflow_interrupted", "Processing stopped. Committed checkpoints are retained."
        try:
            if source is not None:
                receipt = service.ingest(source, filename)
                if receipt.run_id != run_id:
                    raise SecurityError("Intake identity mismatch")
            if receipt.status != IntakeStatus.ACCEPTED:
                status, stage, detail = "held", "intake_blocked", "The email did not pass intake and scan admission."
                if tracker.data["stages"]["security"]["status"] == "complete":
                    tracker.data["stages"]["security"]["status"] = "blocked"
                return
            if tracker.data["stages"]["intake"]["status"] == "pending":
                tracker.data["stages"]["intake"]["status"] = "reused"
            if tracker.data["stages"]["security"]["status"] == "pending":
                tracker.data["stages"]["security"]["status"] = "reused"
            verdict = verdict_operation(run_id, receipt, run=True, cloud_authorized=True, progress=tracker.activity)
            if verdict.get("verdict_id"):
                tracker.data["verdict_id"] = verdict["verdict_id"]
            status, stage, detail = "complete", "verdict_committed", None
        except HTTPException as exc:
            detail = exc.detail
        except (InvalidEmail, PipelineError, OSError, ValueError) as exc:
            tracker.record_failure(exc)
            try:
                failure_stage = Stage(tracker.data.get("failed_stage") or tracker.data.get("stage"))
            except (TypeError, ValueError):
                failure_stage = Stage.APPLICATION
            log_event(logging.getLogger("document_intelligence"), logging.ERROR,
                      event=Event.STAGE_FAILED, stage=failure_stage,
                      run_id=run_id, error=exc)
        finally:
            LIVE.reset(token)
            try:
                tracker.finish(status, stage, detail)
            finally:
                try:
                    if source is not None:
                        source.close()
                finally:
                    with job_lock:
                        job.clear()

    @router.post("/workflow/{run_id:uuid}/start", status_code=202)
    def start_workflow(run_id: UUID, request: Request, tasks: BackgroundTasks, cloud_authorized: bool = False):
        authorize(request)
        if not cloud_authorized:
            raise HTTPException(403, "External reasoning requires authorization for this intake.")
        receipt = require_intake(run_id)
        tracker = reserve_job(run_id, recovery=True, receipt=receipt)
        if tracker is not None:
            tasks.add_task(run_job, tracker, run_id, receipt=receipt)
        return {"run_id": run_id, "status": "running", "stage": "queued"}

    @router.get("/workflow/{run_id:uuid}/progress")
    def workflow_progress(run_id: UUID, request: Request, response: Response):
        authorize(request)
        response.headers["Cache-Control"] = "no-store"
        with job_lock:
            state = saved_progress(run_id)
            active = job.get("run_id") == run_id
            if state:
                if state["status"] == "running":
                    if active:
                        start = datetime.fromisoformat(state["started_at"])
                        state["elapsed_ms"] = max(state["elapsed_ms"], round(
                            (datetime.now(timezone.utc) - start).total_seconds() * 1000))
                    else:
                        state.update(status="interrupted", stage="workflow_interrupted",
                                     detail="The worker stopped. Committed checkpoints are retained.")
                        for item in state["stages"].values():
                            if item["status"] == "running":
                                item["status"] = "interrupted"
                if active or state["status"] in {"interrupted", "held", "failed"} or state.get("verdict_id"):
                    return state
        receipt = require_intake(run_id)
        try:
            verdict_operation(run_id, receipt)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
            return state or {"run_id": run_id, "status": "idle", "stage": "scan_cleared"}
        return {"run_id": run_id, "status": "complete", "stage": "verdict_committed"}

    @router.get("/workflow/{run_id:uuid}/documents/{document_id}/{revision_id}")
    def document_evidence(run_id: UUID, document_id: UUID, request: Request, response: Response,
                          revision_id: str = Path(pattern=r"^[0-9a-f]{64}$"), page: int | None = Query(None, ge=1),
                          view: Literal["evidence", "preview", "citation", "export", "retrieval"] = "evidence",
                          source_id: str | None = Query(None, min_length=1, max_length=512),
                          verdict_id: str | None = Query(None, pattern=r"^[0-9a-f]{64}$")):
        authorize(request)
        response.headers["Cache-Control"] = "no-store"
        require_intake(run_id)
        from sqlalchemy.exc import SQLAlchemyError
        from app.api.evidence import read_revision, render_preview, source_details
        from app.storage.intake import open_clean_attachment_receipt
        from app.storage.postgres import open_engine

        try:
            with open_clean_attachment_receipt(settings.originals_dir, run_id, document_id) as (_, attachment):
                if attachment.detected_type != "application/pdf":
                    raise SecurityError("Expected a scan-cleared PDF")
                engine = open_engine(settings)
                try:
                    revision = read_revision(engine, run_id, document_id, revision_id)
                    if not revision or revision["pdf_sha256"] != attachment.integrity.sha256:
                        raise HTTPException(404, "Committed document revision not found.")
                    manifests = revision["manifests"]
                    analysis = manifests["analysis"]
                    extraction = manifests["extraction"]
                    if view == "export":
                        return JSONResponse(jsonable_encoder(dict(revision)), headers={
                            "Cache-Control": "no-store",
                            "Content-Disposition": f'attachment; filename="evidence-{revision["id"]}.json"',
                        })
                    if view == "retrieval":
                        from app.generation.workflow import read_verdict
                        from app.retrieval.checkpoint import read_checkpoint
                        from app.storage.document import digest

                        verdict = read_verdict(engine, run_id, verdict_id=verdict_id)
                        document = next((item for item in (verdict or {}).get("documents", [])
                                         if item["revision_id"] == revision_id), None)
                        if document is None:
                            raise HTTPException(404, "No matching committed retrieval is available.")
                        key = document.get("retrieval", {}).get("checkpoint_key")
                        if key is None and not verdict.get("workflow_revision"):
                            key = digest(["retrieval-v4", revision_id, verdict["plan_id"]])
                        if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key):
                            raise HTTPException(404, "No complete retrieval checkpoint was published for this verdict.")
                        folder = settings.processed_dir / "verdict-retrieval" / key
                        if not folder.is_dir():
                            raise HTTPException(404, "No complete retrieval checkpoint was published for this verdict.")
                        return read_checkpoint(folder, key, revision_id)
                    if page is None:
                        if view in {"preview", "citation"} or source_id:
                            raise HTTPException(422, "A physical page is required.")
                        statuses = {item["page_number"]: item["status"] for item in extraction["pages"]}
                        return {"page_count": analysis["page_count"], "coverage_complete": analysis["coverage_complete"],
                                "pages": [{"page": item["page_number"], "analysis": item["status"],
                                           "extraction": statuses.get(item["page_number"], "missing")}
                                          for item in analysis["pages"]],
                                "email_segments": [unit for unit in manifests["reconstruction"]["units"]
                                                   if unit["kind"] == "email"]}
                    page_analysis = next((item for item in analysis["pages"] if item["page_number"] == page), None)
                    if page_analysis is None:
                        raise HTTPException(404, "Physical page not found in the committed manifest.")
                    if view in {"preview", "citation"}:
                        if view == "citation" and not source_id:
                            raise HTTPException(422, "A committed source ID is required.")
                        detail = source_details(engine, revision_id, source_id, page,
                                                page_analysis.get("source_box"), revision["pdf_sha256"]
                                                ) if source_id else None
                        if view == "citation":
                            return detail
                        if detail and detail["highlight_scope"] == "unavailable":
                            raise HTTPException(422, "The source box could not be verified. Request the unmarked page.")
                        bbox = detail["preview_bbox"] if detail else None
                    else:
                        return {"analysis": page_analysis,
                                "extraction": next((item for item in extraction["pages"]
                                                    if item["page_number"] == page), None),
                                "units": [item for item in manifests["reconstruction"]["units"] if item["page"] == page]}
                finally:
                    engine.dispose()
            if not preview_lock.acquire(blocking=False):
                raise HTTPException(409, "Another PDF preview is rendering.")
            try:
                png = render_preview(settings, run_id, document_id, revision["pdf_sha256"], page, bbox)
            finally:
                preview_lock.release()
            return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})
        except LookupError:
            raise HTTPException(404, "Exact PDF coordinates are unavailable for that source on this page.") from None
        except SecurityError:
            raise HTTPException(423, "The PDF did not pass the evidence access gate.") from None
        except (PipelineError, SQLAlchemyError, OSError, TimeoutExpired, ValueError, KeyError, TypeError):
            raise HTTPException(503, "Committed document evidence or preview is unavailable.") from None

    @router.get("/workflow/{run_id:uuid}")
    def get_verdict(run_id: UUID, request: Request, verdict_id: str | None = Query(None, pattern=r"^[0-9a-f]{64}$")):
        authorize(request)
        return verdict_operation(run_id, service.status(run_id), verdict_id=verdict_id)

    @router.post("/workflow/{run_id:uuid}/questions")
    def follow_up(run_id: UUID, query: FollowUpRequest, request: Request, response: Response):
        authorize(request)
        if not query.cloud_authorized:
            raise HTTPException(403, "Follow-up answering requires explicit cloud authorization.")
        require_intake(run_id)
        from sqlalchemy.exc import SQLAlchemyError
        from app.storage.postgres import open_engine

        try:
            engine = open_engine(settings)
            try:
                answer = answer_follow_up(engine, settings, run_id, query)
            finally:
                engine.dispose()
        except FollowUpNotFound:
            raise HTTPException(404, "Committed revision not found in this verdict.") from None
        except SecurityError:
            raise HTTPException(403, "The source or conversation context could not be authorized.") from None
        except (PipelineError, SQLAlchemyError, OSError, ValueError):
            raise HTTPException(503, "Follow-up answering is unavailable. The saved review is unchanged.") from None
        response.headers["Cache-Control"] = "no-store"
        return answer

    @router.post("/workflow/{run_id:uuid}")
    def resume_workflow(run_id: UUID, request: Request, cloud_authorized: bool = False,
                        task_ids: str | None = None, retry_id: UUID | None = None):
        authorize(request)
        if not cloud_authorized:
            raise HTTPException(403, "External reasoning requires authorization for this intake.")
        selected_tasks = None
        if task_ids is not None:
            selected_tasks = [item.strip() for item in task_ids.split(",") if item.strip()]
            if not selected_tasks or len(selected_tasks) != len(set(selected_tasks)) or any(
                not re.fullmatch(r"T[1-9]\d*", item) for item in selected_tasks
            ):
                raise HTTPException(422, "Task selection must contain unique task IDs such as T4.")
        with claim_synchronous_job(run_id):
            return verdict_operation(run_id, service.status(run_id), run=True, cloud_authorized=True,
                                     task_ids=selected_tasks,
                                     retry_id=str(retry_id) if retry_id is not None else None)

    @router.post("/workflow/eml", status_code=201)
    @router.post(
        "/intake/eml", status_code=201, response_model=IntakeReceipt,
        responses={422: {"description": "Invalid EML"}, 423: {"description": "Held in quarantine"}},
    )
    async def receive_eml(request: Request, tasks: BackgroundTasks, cloud_authorized: bool = False,
                          background: bool = False) -> JSONResponse:
        authorize(request)
        workflow = request.url.path == "/workflow/eml"
        if workflow and not cloud_authorized:
            raise HTTPException(403, "External reasoning requires authorization for this intake.")
        content_type = request.headers.get("Content-Type", "").partition(";")[0].strip().lower()
        if content_type != "message/rfc822" or request.headers.get("Content-Encoding", "identity") != "identity":
            raise HTTPException(415, "Send original EML bytes as message/rfc822.")
        try:
            filename = unquote(request.headers.get("X-EML-Filename", ""), errors="strict")
        except UnicodeError:
            raise HTTPException(422, "An EML filename is required.") from None
        if not valid_filename(filename) or not filename.lower().endswith(".eml"):
            raise HTTPException(422, "A safe EML filename is required.")

        declared = request.headers.get("Content-Length")
        if declared is not None:
            if not declared.isascii() or not declared.isdigit() or len(declared) > 20:
                raise HTTPException(400, "Invalid content length.")
            if int(declared) > settings.max_email_bytes:
                raise HTTPException(413, "EML size limit exceeded.")

        try:
            async with asyncio.timeout(settings.request_timeout_seconds):
                await workers.acquire()
        except TimeoutError:
            raise HTTPException(503, "Intake is busy.") from None
        source = None
        handed_off = False
        try:
            received = 0
            digest = sha256() if workflow and background else None
            source = TemporaryFile(mode="w+b", dir=service.quarantine_root())
            async with asyncio.timeout(settings.request_timeout_seconds):
                async for block in request.stream():
                    received += len(block)
                    if received > settings.max_email_bytes:
                        raise HTTPException(413, "EML size limit exceeded.")
                    if source.write(block) != len(block):
                        raise StorageError("Upload write was incomplete")
                    if digest is not None:
                        digest.update(block)
            if declared is not None and int(declared) != received:
                raise HTTPException(400, "Content length does not match received bytes.")
            source.seek(0)
            if digest is not None:
                run_id = uuid5(NAMESPACE_OID, "eml:" + digest.hexdigest())
                tracker = reserve_job(run_id, recovery=False)
                if tracker is not None:
                    tasks.add_task(run_job, tracker, run_id, source=source, filename=filename)
                    handed_off = True
                return JSONResponse(status_code=202, content={
                    "run_id": str(run_id), "status": "running", "stage": "queued",
                })
            receipt = await run_in_threadpool(service.ingest, source, filename)
        except TimeoutError:
            raise HTTPException(408, "EML upload timed out.") from None
        except ClientDisconnect:
            raise HTTPException(400, "EML upload disconnected.") from None
        except InvalidEmail as exc:
            code = 413 if exc.reason == "email_size_exceeded" else 422
            raise HTTPException(code, "EML could not be accepted.") from None
        except (OSError, StorageError):
            raise HTTPException(503, "Intake storage is unavailable.") from None
        finally:
            if source is not None and not handed_off:
                source.close()
            workers.release()
        status_code = {
            IntakeStatus.ACCEPTED: 201, IntakeStatus.REJECTED: 422, IntakeStatus.HELD: 423,
        }[receipt.status]
        content = receipt.model_dump(mode="json")
        if workflow and receipt.status == IntakeStatus.ACCEPTED:
            try:
                with claim_synchronous_job(receipt.run_id):
                    verdict = await run_in_threadpool(
                        verdict_operation, receipt.run_id, receipt, run=True, cloud_authorized=True)
            except HTTPException as exc:
                return JSONResponse(status_code=exc.status_code, content={"intake": content, "detail": exc.detail})
            content = {"intake": content, "verdict": verdict}
        return JSONResponse(status_code=status_code, content=content)

    return router
