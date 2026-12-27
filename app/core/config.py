"""Settings for the local API and its future stage workers."""

from itertools import combinations
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, PositiveFloat, PositiveInt, SecretStr, model_validator
from pydantic import ValidationError as PydanticValidationError
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict
from pydantic_settings.exceptions import SettingsError

from app.core.exceptions import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Port = Annotated[int, Field(ge=1, le=65535)]
Host = Annotated[str, Field(min_length=1, pattern=r"^[a-zA-Z0-9.:-]+$")]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8-sig",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
        allow_inf_nan=False,
    )

    app_name: str = Field(
        default="Autonomous Business Document Intelligence System", min_length=1
    )
    app_env: Literal["development", "test", "production"] = "development"
    api_version: str = Field(default="0.1.0", pattern=r"^\d+\.\d+\.\d+$")

    data_dir: Path = PROJECT_ROOT / "data"
    originals_dir: Path = Path("originals")
    quarantine_dir: Path = Path("quarantine")
    processed_dir: Path = Path("processed")
    manifests_dir: Path = Path("manifests")
    evidence_dir: Path = Path("evidence")
    reasoning_diagnostics_enabled: bool = False

    postgres_host: Host = "127.0.0.1"
    postgres_port: Port = 5432
    postgres_db: str = "document_intelligence"
    postgres_user: str = "document_intelligence"
    postgres_password: SecretStr | None = None
    neo4j_host: Host = "127.0.0.1"
    neo4j_http_port: Port = 7474
    neo4j_bolt_port: Port = 7687
    neo4j_user: Literal["neo4j"] = "neo4j"
    neo4j_password: SecretStr | None = None
    clamav_host: Host = "127.0.0.1"
    clamav_port: Port = 3310
    clamav_max_signature_age_hours: PositiveFloat = 72
    intake_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    groq_model: Literal["openai/gpt-oss-120b"] = "openai/gpt-oss-120b"

    request_timeout_seconds: PositiveFloat = 30
    groq_timeout_seconds: PositiveFloat = 60
    clamav_timeout_seconds: PositiveFloat = 120
    retry_limit: int = Field(default=2, ge=0, le=5)
    max_email_bytes: PositiveInt = 75 * 1024 * 1024
    max_attachment_bytes: PositiveInt = 64 * 1024 * 1024
    max_attachments: PositiveInt = 10
    max_mime_parts: PositiveInt = 256
    max_mime_depth: PositiveInt = 16
    max_document_pages: PositiveInt = 500
    pdf_analysis_timeout_seconds: PositiveFloat = 180
    pdf_extraction_timeout_seconds: PositiveFloat = 240
    paddle_vl_enabled: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    compute_device: Literal["cpu", "cuda"] = "cpu"
    paddle_gpu_python: Path | None = None
    torch_gpu_python: Path | None = None
    gpu_memory_fraction: float = Field(default=0.75, gt=0.1, le=0.9)
    document_workers: PositiveInt = 1
    ocr_batch_size: PositiveInt = 1
    reuse_cpu_review_worker: bool = True
    embedding_batch_size: PositiveInt = 4
    index_embedding_batch_size: Literal[1, 2, 4] = 1
    embedding_window_timeout_seconds: PositiveFloat = Field(default=300, le=1800)
    reranking_batch_size: PositiveInt = 8

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return init_settings, dotenv_settings, env_settings, file_secret_settings

    @model_validator(mode="after")
    def validate_storage(self) -> "Settings":
        root = (PROJECT_ROOT / self.data_dir).resolve()
        protected = (PROJECT_ROOT / "assessment", PROJECT_ROOT / "tests" / "references")
        for directory in protected:
            resolved = directory.resolve()
            if root.is_relative_to(resolved) or resolved.is_relative_to(root):
                raise ValueError("Storage root overlaps a protected development directory")

        fields = (
            "originals_dir", "quarantine_dir", "processed_dir", "manifests_dir", "evidence_dir"
        )
        directories = {field: (root / getattr(self, field)).resolve() for field in fields}
        for directory in directories.values():
            if directory == root or not directory.is_relative_to(root):
                raise ValueError("Storage directories must be inside the data directory")
        for left, right in combinations(directories.values(), 2):
            if left.is_relative_to(right) or right.is_relative_to(left):
                raise ValueError("Storage directories must be separate")

        if self.max_attachment_bytes > self.max_email_bytes:
            raise ValueError("The attachment size limit cannot exceed the email size limit")
        self.data_dir = root
        for field, directory in directories.items():
            setattr(self, field, directory)
        return self


def load_settings() -> Settings:
    try:
        return Settings()
    except (PydanticValidationError, SettingsError, OSError, UnicodeError):
        raise ConfigurationError("Application configuration failed validation.") from None
