"""Authorized streaming upload endpoint for original EML files."""

import asyncio
import secrets
from tempfile import TemporaryFile
from urllib.parse import unquote
from uuid import UUID
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect

from app.core.config import Settings
from app.core.exceptions import ExtractionError, PipelineError, SecurityError, StorageError
from app.extraction.service import PdfExtractionService
from app.ingestion.eml import InvalidEmail, valid_filename
from app.ingestion.service import IntakeService
from app.preprocessing.service import PdfAnalysisService
from app.reconstruction.service import PreparedDocumentService
from app.schemas.intake import IntakeReceipt, IntakeStatus
from app.schemas.extracted_pdf import ExtractedPdf
from app.schemas.pdf_analysis import AnalysisOptions, PdfAnalysis
from app.schemas.prepared_document import ChunkReceipt, Reconstruction


def intake_router(settings: Settings, service: IntakeService) -> APIRouter:
    router = APIRouter()
    workers = asyncio.Semaphore(settings.document_workers)
    pdf_analysis = PdfAnalysisService(settings)
    extraction = PdfExtractionService(settings)
    prepared = PreparedDocumentService(settings)

    def authorize(request: Request) -> None:
        configured = settings.intake_api_key
        if configured is None or not configured.get_secret_value():
            raise HTTPException(503, "Authorized intake is not configured.")
        scheme, _, credential = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(
            credential.encode("utf-8"), configured.get_secret_value().encode("utf-8"),
        ):
            raise HTTPException(401, "Intake authorization required.", {"WWW-Authenticate": "Bearer"})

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
        except (PipelineError, SQLAlchemyError, OSError, ValueError):
            raise HTTPException(503, "Index operation is unavailable. The committed source is retained.") from None

    def verdict_operation(run_id, receipt, *, run=False, cloud_authorized=False, verdict_id=None):
        from sqlalchemy.exc import SQLAlchemyError
        from app.generation.workflow import execute_workflow, read_verdict
        from app.storage.postgres import open_engine

        if receipt is None:
            raise HTTPException(404, "Intake was not found.")
        if receipt.status != IntakeStatus.ACCEPTED:
            raise HTTPException(423, "Intake is held. Document processing was blocked.")
        try:
            engine = open_engine(settings)
            try:
                result = (execute_workflow(engine, settings, receipt, cloud_authorized=cloud_authorized)
                          if run else read_verdict(engine, run_id, verdict_id=verdict_id))
            finally:
                engine.dispose()
        except SecurityError:
            raise HTTPException(423, "The secure workflow could not admit this input.") from None
        except (PipelineError, SQLAlchemyError, OSError, ValueError):
            raise HTTPException(503, "A workflow stage is unavailable. Committed checkpoints are retained.") from None
        if result is None:
            raise HTTPException(404, "No committed verdict is available.")
        return result

    @router.get("/workflow/{run_id:uuid}")
    def get_verdict(run_id: UUID, request: Request, verdict_id: str | None = Query(None, pattern=r"^[0-9a-f]{64}$")):
        authorize(request)
        return verdict_operation(run_id, service.status(run_id), verdict_id=verdict_id)

    @router.post("/workflow/{run_id:uuid}")
    def resume_workflow(run_id: UUID, request: Request, cloud_authorized: bool = False):
        authorize(request)
        if not cloud_authorized:
            raise HTTPException(403, "External reasoning requires authorization for this intake.")
        return verdict_operation(run_id, service.status(run_id), run=True, cloud_authorized=True)

    @router.post("/workflow/eml", status_code=201)
    @router.post(
        "/intake/eml", status_code=201, response_model=IntakeReceipt,
        responses={422: {"description": "Invalid EML"}, 423: {"description": "Held in quarantine"}},
    )
    async def receive_eml(request: Request, cloud_authorized: bool = False) -> JSONResponse:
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
        try:
            received = 0
            with TemporaryFile(mode="w+b", dir=service.quarantine_root()) as source:
                async with asyncio.timeout(settings.request_timeout_seconds):
                    async for block in request.stream():
                        received += len(block)
                        if received > settings.max_email_bytes:
                            raise HTTPException(413, "EML size limit exceeded.")
                        if source.write(block) != len(block):
                            raise StorageError("Upload write was incomplete")
                if declared is not None and int(declared) != received:
                    raise HTTPException(400, "Content length does not match received bytes.")
                source.seek(0)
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
            workers.release()
        status_code = {
            IntakeStatus.ACCEPTED: 201, IntakeStatus.REJECTED: 422, IntakeStatus.HELD: 423,
        }[receipt.status]
        content = receipt.model_dump(mode="json")
        if workflow and receipt.status == IntakeStatus.ACCEPTED:
            try:
                verdict = await run_in_threadpool(
                    verdict_operation, receipt.run_id, receipt, run=True, cloud_authorized=True)
            except HTTPException as exc:
                return JSONResponse(status_code=exc.status_code, content={"intake": content, "detail": exc.detail})
            content = {"intake": content, "verdict": verdict}
        return JSONResponse(status_code=status_code, content=content)

    return router
