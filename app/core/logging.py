"""Emit structured events without serializing document data or exception text."""

import json
import logging
from datetime import datetime, timezone
from enum import StrEnum
from uuid import UUID

from app.core.exceptions import PipelineError
from app.schemas.intake import Integrity, IntakeStatus, ScanVerdict


class Stage(StrEnum):
    APPLICATION = "application"
    INGESTION = "ingestion"
    SECURITY = "security"
    PREPROCESSING = "preprocessing"
    EXTRACTION = "extraction"
    RECONSTRUCTION = "reconstruction"
    CHUNKING = "chunking"
    STORAGE = "storage"
    INDEXING = "indexing"
    PLANNING = "planning"
    RETRIEVAL = "retrieval"
    RERANKING = "reranking"
    GENERATION = "generation"
    CALCULATIONS = "calculations"
    VERIFICATION = "verification"
    EVALUATION = "evaluation"


class Event(StrEnum):
    APPLICATION_STARTED = "Application started"
    STAGE_STARTED = "Processing stage started"
    STAGE_COMPLETED = "Processing stage completed"
    STAGE_FAILED = "Processing stage failed"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        stage = getattr(record, "pipeline_stage", None)
        event = getattr(record, "pipeline_event", None)
        run_id = getattr(record, "processing_run_id", None)
        duration_ms = getattr(record, "duration_ms", None)
        error = getattr(record, "pipeline_error", None)
        status = getattr(record, "intake_status", None)
        integrity = getattr(record, "artifact_integrity", None)
        attachment_id = getattr(record, "attachment_id", None)
        entry = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "severity": record.levelname,
            "run_id": str(run_id) if isinstance(run_id, UUID) else None,
            "stage": stage.value if isinstance(stage, Stage) else None,
            "event": event.value if isinstance(event, Event) else "Unstructured message omitted",
        }
        if type(duration_ms) in (int, float) and 0 <= duration_ms < float("inf"):
            entry["duration_ms"] = duration_ms
        if isinstance(error, BaseException):
            entry["error_code"] = (
                type(error).code if type(error) in PipelineError.__subclasses__()
                else "unexpected_error"
            )
        if isinstance(status, (IntakeStatus, ScanVerdict)):
            entry["status"] = status.value
        if isinstance(integrity, Integrity):
            entry["sha256"] = integrity.sha256
            entry["size_bytes"] = integrity.size_bytes
        if isinstance(attachment_id, UUID):
            entry["attachment_id"] = str(attachment_id)
        if stage in {Stage.PLANNING, Stage.GENERATION} and isinstance(getattr(record, "ai_call", None), dict):
            entry["ai_call"] = record.ai_call
        return json.dumps(entry)


def configure_logging(level: str) -> logging.Logger:
    logger = logging.getLogger("document_intelligence")
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    return logger


def log_event(
    logger: logging.Logger,
    level: int,
    *,
    event: Event,
    stage: Stage,
    run_id: UUID | None = None,
    duration_ms: float | None = None,
    error: Exception | None = None,
    status: IntakeStatus | ScanVerdict | None = None,
    integrity: Integrity | None = None,
    attachment_id: UUID | None = None,
) -> None:
    logger.log(level, "", extra={
        "pipeline_event": event,
        "pipeline_stage": stage,
        "processing_run_id": run_id,
        "duration_ms": duration_ms,
        "pipeline_error": error,
        "intake_status": status,
        "artifact_integrity": integrity,
        "attachment_id": attachment_id,
    })
