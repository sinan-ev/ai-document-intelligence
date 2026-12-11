"""Errors shared by pipeline boundaries."""


class PipelineError(Exception):
    code = "pipeline_error"


class ConfigurationError(PipelineError):
    code = "configuration_error"


class IngestionError(PipelineError):
    code = "ingestion_error"


class SecurityError(PipelineError):
    code = "security_error"


class ExtractionError(PipelineError):
    code = "extraction_error"


class StorageError(PipelineError):
    code = "storage_error"


class IndexingError(PipelineError):
    code = "indexing_error"


class RetrievalError(PipelineError):
    code = "retrieval_error"


class ModelAccessError(PipelineError):
    code = "model_access_error"


class ValidationError(PipelineError):
    code = "validation_error"
