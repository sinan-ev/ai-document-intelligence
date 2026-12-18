"""Durable, versioned findings from PDF analysis, before extraction."""

from math import isfinite
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.intake import Sha256

Box = tuple[float, float, float, float]
Matrix = tuple[float, float, float, float, float, float]
REGION_PADDING = {"table": 9, "chart_or_figure": 24}
RENDER_LAYOUT_REVISION = 5
CLASSIFIER_REVISION = 1
RENDER_BATCH_PAGES = 8
DEFAULT_RETAINED_ARTIFACT_BYTES = 4 * 1024**3
DISK_RESERVE_BYTES = 512 * 1024**2
Content = Literal["native_text", "raster", "mixed", "blank", "unknown"]
Tool = Literal["PyMuPDF", "PaddleOCR", "PP-StructureV3", "Docling", "PaddleOCR-VL", "Tesseract"]


class AnalysisOptions(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    dpi: int = Field(default=120, ge=72, le=300)
    max_pixels: int = Field(default=8_000_000, ge=10_000, le=16_000_000)
    max_artifact_bytes: int = Field(default=256 * 1024**2, ge=1024, le=512 * 1024**2)
    max_retained_artifact_bytes: int | None = Field(default=None, ge=1024, le=8 * 1024**3,
                                                   exclude_if=lambda value: value is None)
    max_page_observations: int | None = Field(default=None, ge=1, le=32_768,
                                              exclude_if=lambda value: value is None)
    max_page_regions: int | None = Field(default=None, ge=1, le=16_384,
                                         exclude_if=lambda value: value is None)
    min_native_chars: int = Field(default=35, ge=1, le=1000)
    substantial_raster: float = Field(default=.15, gt=0, le=1)
    blank_ink_fraction: float = Field(default=.001, ge=0, lt=.05)
    min_skew_degrees: float = Field(default=.7, gt=0, le=5)
    max_skew_degrees: float = Field(default=12, ge=5, le=20)
    enhance_low_contrast: bool = True
    grayscale_raster: bool = False


class Artifact(BaseModel):
    name: str = Field(pattern=r"^p[0-9]+-(?:raw|upright|r[0-9]+-crop|prepared)\.png$")
    sha256: Sha256
    size_bytes: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_to_image: Matrix
    image_to_source: Matrix
    operations: list[str]

    @model_validator(mode="after")
    def validate_mapping(self):
        a, b, c, d, e, f = self.source_to_image
        g, h, i, j, k, l = self.image_to_source
        if not all(isfinite(x) for x in (*self.source_to_image, *self.image_to_source)):
            raise ValueError("Non-finite image mapping")
        composition = (g*a+i*b, h*a+j*b, g*c+i*d, h*c+j*d, g*e+i*f+k, h*e+j*f+l)
        if any(abs(x-y) > 1e-5 for x, y in zip(composition, (1, 0, 0, 1, 0, 0), strict=True)):
            raise ValueError("Image mapping is not reversible")
        return self


class ExtractionPlan(BaseModel):
    primary: Tool | None
    alternative: Tool | None = None
    reason: str
    capabilities: list[str]
    availability: Literal["verified_synthetic", "blocked", "not_required"]


class Region(BaseModel):
    region_id: str
    bbox: Box
    kind: Literal["text", "image", "table", "chart_or_figure", "unknown"]
    inferred: bool
    uncertainty: list[str]
    plan: ExtractionPlan
    crop: str | None = None
    rotation_degrees: float | None = None
    visual_classification: Literal["chart", "diagram", "decorative", "ambiguous"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )


class PageAnalysis(BaseModel):
    page_index: int = Field(ge=0)
    page_number: int = Field(ge=1)
    page_id: str
    status: Literal["analyzed", "failed", "inaccessible"]
    error: str | None = None
    content: Content = "unknown"
    source_box: Box | None = None
    media_box: Box | None = None
    crop_box: Box | None = None
    rotation: Literal[0, 90, 180, 270] | None = None
    pdf_to_source: Matrix | None = None
    native_characters: int = 0
    raster_coverage: float = Field(default=0, ge=0, le=1)
    ink_fraction: float | None = Field(default=None, ge=0, le=1)
    multi_column: bool = False
    rotated_text: bool = False
    skew_degrees: float | None = None
    uncertainty: list[str] = Field(default_factory=list)
    regions: list[Region] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)
    plan: ExtractionPlan | None = None
    duration_ms: float = Field(ge=0)
    render_ms: float = Field(default=0, ge=0)
    observation_counts: dict[str, int] | None = Field(default=None, exclude_if=lambda value: value is None)


class RenderBatch(BaseModel):
    first_page: int = Field(ge=1)
    last_page: int = Field(ge=1)
    size_bytes: int = Field(ge=0)


class PdfAnalysis(BaseModel):
    version: Literal[1] = 1
    run_id: UUID
    document_id: UUID
    sha256: Sha256
    status: Literal["analyzed", "partial", "failed", "held"]
    page_count: int | None = Field(default=None, ge=0)
    encrypted: bool | None = None
    password_required: bool | None = None
    repaired: bool | None = None
    error: str | None = None
    coverage_complete: bool = False
    pages: list[PageAnalysis] = Field(default_factory=list)
    duration_ms: float = Field(ge=0)
    peak_working_set_bytes: int | None = Field(default=None, ge=0)
    options: AnalysisOptions
    render_batches: list[RenderBatch] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def validate_coverage(self):
        if self.coverage_complete:
            if self.page_count is None or len(self.pages) != self.page_count:
                raise ValueError("Physical page coverage is incomplete")
        elif self.pages or self.status in {"analyzed", "partial"}:
            raise ValueError("Unexpected page coverage state")
        if self.status == "analyzed" and (
            not self.pages or self.error or self.repaired or any(p.status != "analyzed" for p in self.pages)
        ):
            raise ValueError("Page failure is inconsistent with document status")
        names = set()
        for index, page in enumerate(self.pages):
            if (page.page_index, page.page_number, page.page_id) != (
                index, index + 1, f"{self.document_id.hex}:{index + 1}",
            ):
                raise ValueError("Invalid physical page identity")
            page_names = {item.name for item in page.artifacts}
            if len(page_names) != len(page.artifacts) or names & page_names:
                raise ValueError("Duplicate image artifact")
            names.update(page_names)
            for number, region in enumerate(page.regions, 1):
                if region.region_id != f"{page.page_id}:{number}" or (region.crop and region.crop not in page_names):
                    raise ValueError("Invalid region provenance")
        if self.render_batches is not None:
            next_page = 1
            retained = 0
            for batch in self.render_batches:
                if (batch.first_page != next_page or not next_page <= batch.last_page <= len(self.pages)
                        or batch.last_page - batch.first_page >= RENDER_BATCH_PAGES):
                    raise ValueError("Invalid render batch page census")
                actual = sum(asset.size_bytes for page in self.pages[next_page-1:batch.last_page]
                             for asset in page.artifacts)
                if batch.size_bytes != actual or actual > self.options.max_artifact_bytes:
                    raise ValueError("Render batch artifact budget or byte census exceeded")
                retained += actual
                next_page = batch.last_page + 1
            if (next_page != len(self.pages) + 1
                    or retained > (self.options.max_retained_artifact_bytes or DEFAULT_RETAINED_ARTIFACT_BYTES)):
                raise ValueError("Render batch coverage or retained artifact budget exceeded")
        return self
