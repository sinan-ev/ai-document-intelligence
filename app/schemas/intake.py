"""Private intake manifests and their caller-safe receipts."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

Sha256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class ScanVerdict(StrEnum):
    PENDING = "pending"
    CLEAN = "clean"
    INFECTED = "infected"
    UNVERIFIED = "unverified"


class IntakeStatus(StrEnum):
    ACCEPTED = "accepted"
    HELD = "held"
    REJECTED = "rejected"


class Integrity(BaseModel):
    sha256: Sha256
    size_bytes: int = Field(ge=0)


class ScannerIdentity(BaseModel):
    engine_version: str
    database_version: int
    database_timestamp: datetime


class ScanResult(BaseModel):
    verdict: ScanVerdict = ScanVerdict.PENDING
    reason: str | None = None
    scanner: ScannerIdentity | None = None
    signature: str | None = None
    checked_at: datetime | None = None
    duration_ms: float | None = None


class AttachmentReceipt(BaseModel):
    attachment_id: UUID
    integrity: Integrity
    scan: ScanResult = Field(default_factory=ScanResult)
    detected_type: str | None = None
    retained_as_file: bool = True
    retention_error: Literal["host_storage_blocked", "attachment_storage_failed"] | None = None


class Attachment(AttachmentReceipt):
    display_name: str | None
    mime_path: tuple[int, ...]
    declared_type: str


class MimePart(BaseModel):
    message_headers: list[tuple[str, str]] = Field(default_factory=list)
    path: tuple[int, ...]
    content_type: str
    disposition: str | None
    transfer_encoding: str | None
    body_text: str | None = None


class IntakeReceipt(BaseModel):
    run_id: UUID
    email_id: Sha256
    status: IntakeStatus
    reason: str | None = None
    email: Integrity
    attachments: list[AttachmentReceipt] = Field(default_factory=list)
    email_metadata: dict[str, list[str]] = Field(default_factory=dict)


class IntakeManifest(BaseModel):
    version: Literal[1] = 1
    run_id: UUID
    status: IntakeStatus
    reason: str | None = None
    email: Integrity
    submitted_name: str
    headers: list[tuple[str, str]] = Field(default_factory=list)
    mime_parts: list[MimePart] = Field(default_factory=list)
    attachments: list[Attachment] = Field(default_factory=list)
    conversation_segments: list[dict] = Field(default_factory=list)
    recorded_at: datetime | None = None

    def receipt(self) -> IntakeReceipt:
        return IntakeReceipt(
            run_id=self.run_id, email_id=self.email.sha256, status=self.status, reason=self.reason, email=self.email,
            email_metadata={
                field: [value for name, value in self.headers if name.lower() == field]
                for field in ("from", "to", "cc", "subject", "date", "message-id", "in-reply-to", "references")
            },
            attachments=[
                AttachmentReceipt.model_validate(item.model_dump()) for item in self.attachments
            ],
        )
