"""Step 04 evidence records and explicit region outcomes."""

from math import isfinite
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.intake import Sha256
from app.schemas.pdf_analysis import Box, Tool

VisualOutcome = Literal["unscheduled", "unavailable", "deferred", "failed", "extracted"]


class SourceElement(BaseModel):
    element_id: str
    kind: Literal["text", "image", "table", "chart_or_figure", "unknown"]
    bbox: Box | None = None
    polygon: list[tuple[float, float]] = Field(default_factory=list)
    raw_text: str | None = None
    label: str | None = None
    attributes: dict = Field(default_factory=dict)
    cells: list["SourceElement"] = Field(default_factory=list)
    supporting: bool = False

    @field_validator("bbox")
    @classmethod
    def finite_box(cls, box):
        if box and (not all(isfinite(v) for v in box) or box[0] > box[2] or box[1] > box[3]):
            raise ValueError("Invalid source box")
        return box

    @field_validator("polygon")
    @classmethod
    def finite_polygon(cls, polygon):
        if any(not isfinite(x) or not isfinite(y) for x, y in polygon):
            raise ValueError("Invalid source polygon")
        return polygon


class InferenceSite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    component: Literal["worker", "adapter", "paddleocr", "paddlex", "paddle", "docling", "docling_core",
                       "rapidocr", "onnxruntime"]
    line: int = Field(ge=1, le=100_000)


class InferenceDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phase: Literal["initialization", "image", "inference"]
    category: Literal["key", "attribute", "type", "value", "index", "runtime", "memory", "io", "other"]
    field: Literal["res", "table_res_list", "cell_box_list", "pred_html", "parsing_res_list", "block_label",
                   "block_order", "overall_ocr_res", "rec_texts", "rec_polys", "rec_scores"] | None = None
    sites: list[InferenceSite] = Field(max_length=4)


class Attempt(BaseModel):
    tool: Tool
    status: Literal["extracted", "blank", "empty", "failed"]
    compute_device: Literal["cpu", "cuda"] | None = None
    scope_id: str | None = None
    scope_bbox: Box | None = None
    input_artifact_sha256: Sha256 | None = None
    error: str | None = None
    duration_ms: float = Field(default=0, ge=0)
    peak_working_set_bytes: int | None = Field(default=None, ge=0)
    version: str | None = None
    dispatched: bool = Field(default=True, exclude_if=lambda value: value)
    diagnostic: InferenceDiagnostic | None = Field(default=None, exclude_if=lambda value: value is None)


class ExtractionRegion(BaseModel):
    region_id: str
    bbox: Box | None = None
    planned_tool: Tool | None = None
    status: Literal["extracted", "preserved", "blank", "blocked", "failed"]
    reason: str
    attempts: list[Attempt] = Field(default_factory=list)
    elements: list[SourceElement] = Field(default_factory=list)
    uncertainty: list[str] = Field(default_factory=list)
    visual_outcome: VisualOutcome | None = Field(default=None, exclude_if=lambda value: value is None)


class ExtractedPage(BaseModel):
    page_id: str
    page_number: int = Field(ge=1)
    status: Literal["extracted", "blank", "partial", "failed"]
    regions: list[ExtractionRegion]


class ExtractedPdf(BaseModel):
    version: Literal[1] = 1
    run_id: UUID
    document_id: UUID
    sha256: Sha256
    analysis_sha256: Sha256
    page_count: int = Field(ge=1)
    status: Literal["extracted", "partial"]
    pages: list[ExtractedPage]
    duration_ms: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_receipt(self):
        if len(self.pages) != self.page_count:
            raise ValueError("Incomplete physical page population")
        for index, page in enumerate(self.pages, 1):
            if page.page_number != index or page.page_id != f"{self.document_id.hex}:{index}" or not page.regions:
                raise ValueError("Invalid page provenance")
            if len({r.region_id for r in page.regions}) != len(page.regions):
                raise ValueError("Duplicate region")
        complete = all(p.status in {"extracted", "blank"} for p in self.pages)
        if complete != (self.status == "extracted"):
            raise ValueError("Document status does not match page outcomes")
        return self
