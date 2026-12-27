"""Reconstructed source units and independently reconciled chunk coverage."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from app.schemas.intake import Sha256
from app.schemas.pdf_analysis import Artifact, Box
from app.schemas.extracted_pdf import Attempt, SourceElement


class Unit(BaseModel):
    id: str
    kind: Literal["heading", "text", "footnote", "footer", "table", "cell", "email"]
    text: str = ""
    page: int | None = None
    bbox: Box | None = None
    evidence: list[str]
    parent_table: str | None = None
    row: int | None = None
    column: int | None = None
    row_span: int = Field(default=1, ge=1)
    column_span: int = Field(default=1, ge=1)
    role: Literal["column_header", "row_header", "value"] | None = None
    links: dict[str, list[str]] = Field(default_factory=dict)
    attributes: dict = Field(default_factory=dict)


class Outcome(BaseModel):
    source_id: str
    unit_id: str | None = None
    reason: str


class ReviewedReading(BaseModel):
    page: int = Field(ge=1)
    unit_id: str
    attempt: Attempt
    reading: SourceElement
    source_crop: Artifact | None = Field(default=None, exclude_if=lambda value: value is None)


class Reconstruction(BaseModel):
    version: Literal[1] = 1
    run_id: UUID
    document_id: UUID
    sha256: Sha256
    extraction_sha256: Sha256
    email_sha256: Sha256
    units: list[Unit]
    source_outcomes: list[Outcome]
    unresolved: list[Outcome]
    checks: list[dict]
    reviewed_readings: list[ReviewedReading] = Field(default_factory=list, exclude_if=lambda value: not value)
    duration_ms: float

    @model_validator(mode="after")
    def unique_coverage(self):
        ids = {unit.id for unit in self.units}
        sources = {outcome.source_id for outcome in self.source_outcomes}
        if len(ids) != len(self.units) or len(sources) != len(self.source_outcomes):
            raise ValueError("Duplicate reconstruction identifiers")
        if any(o.unit_id is not None and o.unit_id not in ids for o in self.source_outcomes):
            raise ValueError("Invalid reconstruction coverage target")
        if any(u.parent_table is not None and u.parent_table not in ids for u in self.units):
            raise ValueError("Missing parent table")
        if any(target not in ids for u in self.units for targets in u.links.values() for target in targets):
            raise ValueError("Missing reconstruction relationship target")
        reviewed = {item.reading.element_id for item in self.reviewed_readings}
        if len(reviewed) != len(self.reviewed_readings) or reviewed & sources:
            raise ValueError("Duplicate independent review reading")
        by_unit = {unit.id: unit for unit in self.units}
        if any(item.unit_id not in by_unit or by_unit[item.unit_id].page != item.page
               or item.reading.element_id not in by_unit[item.unit_id].evidence for item in self.reviewed_readings):
            raise ValueError("Unbound independent review reading")
        return self


class Fragment(BaseModel):
    unit_id: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class DocumentChunk(BaseModel):
    id: Sha256
    text: str
    tokens: int = Field(gt=0, le=8192)
    fragments: list[Fragment] = Field(min_length=1)
    context_ids: list[str] = Field(default_factory=list)
    parent_table: str | None = None


class ChunkReceipt(BaseModel):
    version: Literal[1] = 1
    run_id: UUID
    document_id: UUID
    reconstruction_sha256: Sha256
    tokenizer_revision: str
    token_budget: int = Field(ge=64, le=8192)
    chunks: list[DocumentChunk]
    failures: list[Outcome]
    source_exceptions: list[Outcome] = Field(default_factory=list)
    hybrid_candidates: int = Field(ge=0)
    duration_ms: float
