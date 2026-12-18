import json
import logging
from io import StringIO
from uuid import UUID

import pytest

from app.core.exceptions import (
    ConfigurationError,
    ExtractionError,
    IndexingError,
    IngestionError,
    ModelAccessError,
    PipelineError,
    RetrievalError,
    SecurityError,
    StorageError,
    ValidationError,
)
from app.core.logging import Event, JsonFormatter, Stage, log_event
from app.api.workflow_progress import WorkflowProgress, read_progress


def test_structured_logging_omits_untrusted_messages_and_exception_details():
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.Logger("foundation.test")
    logger.addHandler(handler)
    run_id = UUID("600bc036-d378-45e6-9317-abc7ddaf243d")
    private = "postgresql://person:secret@localhost/private plus raw private email"
    try:
        raise StorageError(private)
    except StorageError as exc:
        log_event(
            logger, logging.ERROR, event=Event.STAGE_FAILED, stage=Stage.STORAGE,
            run_id=run_id, duration_ms=12.5, error=exc,
        )
        logger.exception(private)

    structured, unstructured = map(json.loads, stream.getvalue().splitlines())
    assert structured["timestamp"].endswith("+00:00")
    assert structured["severity"] == "ERROR"
    assert structured["run_id"] == str(run_id)
    assert structured["stage"] == "storage"
    assert structured["event"] == "Processing stage failed"
    assert structured["duration_ms"] == 12.5
    assert structured["error_code"] == "storage_error"
    assert structured["error_type"] == "StorageError"
    assert structured["component"] == "test_logging_and_exceptions.py"
    assert structured["function"] == "test_structured_logging_omits_untrusted_messages_and_exception_details"
    assert unstructured["event"] == "Unstructured message omitted"
    assert "postgresql://" not in stream.getvalue()
    assert "raw private email" not in stream.getvalue()
    assert "Traceback" not in stream.getvalue()


def test_workflow_progress_persists_sanitized_failure_location(tmp_path):
    run_id = UUID("600bc036-d378-45e6-9317-abc7ddaf243d")
    tracker = WorkflowProgress(tmp_path, run_id, recovery=True)
    try:
        raise ValueError("private document content and credential")
    except ValueError as exc:
        tracker.record_failure(exc)
    tracker.finish("failed", "workflow_interrupted", "A workflow stage is unavailable.")
    saved = read_progress(tmp_path, run_id)
    diagnostic = saved["failure_diagnostic"]
    assert diagnostic["error_code"] == "invalid_value"
    assert diagnostic["error_type"] == "ValueError"
    assert diagnostic["component"] == "test_logging_and_exceptions.py"
    assert diagnostic["function"] == "test_workflow_progress_persists_sanitized_failure_location"
    assert "private document content" not in str(saved)
    assert "credential" not in str(saved)


@pytest.mark.parametrize(("error_type", "code"), [
    (ConfigurationError, "configuration_error"),
    (IngestionError, "ingestion_error"),
    (SecurityError, "security_error"),
    (ExtractionError, "extraction_error"),
    (StorageError, "storage_error"),
    (IndexingError, "indexing_error"),
    (RetrievalError, "retrieval_error"),
    (ModelAccessError, "model_access_error"),
    (ValidationError, "validation_error"),
])
def test_pipeline_error_types_have_stable_codes(error_type, code):
    with pytest.raises(PipelineError) as raised:
        raise error_type()

    assert raised.value.code == code
