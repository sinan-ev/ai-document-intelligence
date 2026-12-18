"""Emit structured events without serializing document data or exception text."""

import json
import logging
import os
import re
import traceback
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


def safe_failure_diagnostic(error: BaseException) -> dict:
    """Return actionable exception metadata without messages, arguments, or full paths."""
    error_type = type(error).__name__
    if isinstance(error, PipelineError):
        code = getattr(type(error), "code", "pipeline_error")
    elif type(error).__module__.startswith("sqlalchemy."):
        code = "database_error"
    elif isinstance(error, OSError):
        number = error.errno
        code = f"os_error_{number}" if type(number) is int and number >= 0 else "os_error"
    elif isinstance(error, ValueError):
        code = "invalid_value"
    else:
        code = "unexpected_error"
    result = {"error_code": code, "error_type": error_type}
    phase = getattr(error, "extraction_finalization_phase", None)
    if isinstance(phase, str) and re.fullmatch(r"[a-z][a-z0-9_]{1,80}", phase):
        result["phase"] = phase
    try:
        frames = traceback.extract_tb(error.__traceback__)
    except (AttributeError, TypeError, ValueError):
        frames = ()
    if frames:
        frame = frames[-1]
        component = os.path.basename(frame.filename)
        function = frame.name
        if re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", component):
            result["component"] = component
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,100}", function):
            result["function"] = function
        if type(frame.lineno) is int and frame.lineno > 0:
            result["line"] = frame.lineno
    return result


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
            entry.update(safe_failure_diagnostic(error))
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
