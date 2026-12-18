"""Paddle environment entry point for lightweight PDF analysis."""

import errno
import json
import os
import sys
from contextlib import nullcontext
from hashlib import sha256
from math import ceil, degrees, atan2
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import psutil
import pymupdf as fitz

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.extraction.image_geometry import pixel_bounds
from app.core.exceptions import SecurityError, StorageError
from app.preprocessing.render_batches import (
    RenderJournal, RenderStoragePause, batch_summary, render_stage_lock, require_disk_space,
)
from app.preprocessing.visual_geometry import rotated_grid_angle
from app.schemas.pdf_analysis import (
    DEFAULT_RETAINED_ARTIFACT_BYTES, REGION_PADDING, RENDER_BATCH_PAGES, RENDER_LAYOUT_REVISION,
    AnalysisOptions, PdfAnalysis,
)

MAX_ACCOUNTED_PAGES = 10_000
DEFAULT_MAX_OBSERVATIONS = 16_384
DEFAULT_MAX_REGIONS = 4096
PAGE_MANIFEST_BUDGET = 31 * 1024**2


def plan(kind, sparse=False):
    choices = {
        "native_text": ("PyMuPDF", "Tesseract", "visible native text", ["native_text"]),
        "raster": ("PaddleOCR", "Tesseract", "image-based text candidate", ["ocr"]),
        "mixed": ("PaddleOCR", "PyMuPDF", "both native text and raster are present", ["ocr", "native_text"]),
        "table": ("PP-StructureV3", "Docling", "candidate grid or aligned table", ["ocr", "table_structure"]),
        "chart_or_figure": ("PaddleOCR-VL", None, "visual relationships may require multimodal extraction", ["visual_reasoning"]),
        "unknown": (None, None, "classification uncertain; review before routing", ["region_review"]),
        "blank": (None, None, "no substantial visible content detected", []),
    }
    primary, alternative, reason, capabilities = choices[kind]
    if sparse and kind == "native_text":
        reason = "sparse visible text; verify coverage before relying on native extraction"
    availability = (
        "blocked" if kind in {"chart_or_figure", "unknown"} else
        "not_required" if primary is None else "verified_synthetic"
    )
    return dict(primary=primary, alternative=alternative, reason=reason,
                capabilities=capabilities, availability=availability)


def visual_regions(drawings, bounds, text_boxes):
    """Group nearby drawings before looking for grid lines or chart marks."""
    groups = {}
    bins = {}

    def cells(box):
        x0, x1 = (min(31, max(0, int((x-bounds.x0) / bounds.width * 32))) for x in (box.x0, box.x1))
        y0, y1 = (min(31, max(0, int((y-bounds.y0) / bounds.height * 32))) for y in (box.y0, box.y1))
        return ((x, y) for x in range(x0, x1+1) for y in range(y0, y1+1))

    text_bins = {}
    for index, label in enumerate(text_boxes):
        for cell in cells(label):
            text_bins.setdefault(cell, set()).add(index)

    for index, drawing in enumerate(drawings):
        rect = fitz.Rect(drawing["rect"])
        if rect.is_infinite or not rect.is_valid:
            continue
        # Group closely ruled paths so grid classification can inspect a complete table.
        padded = fitz.Rect(rect.x0-12, rect.y0-12, rect.x1+12, rect.y1+12) & bounds
        if padded.is_empty:
            continue
        candidates = set().union(*(bins.get(cell, ()) for cell in cells(padded)))
        found = [key for key in sorted(candidates) if groups[key][0].intersects(padded)]
        members = None
        for key in found:
            box, items = groups.pop(key)
            for cell in cells(box):
                bins[cell].remove(key)
            padded |= box
            if members is None:
                members = items
            else:
                members.extend(items)
        if members is None:
            members = []
        members.append(drawing)
        groups[index] = padded, members
        for cell in cells(padded):
            bins.setdefault(cell, set()).add(index)

    for box, items in groups.values():
        nearby = fitz.Rect(box.x0-24, box.y0-24, box.x1+24, box.y1+24) & bounds
        candidates = set().union(*(text_bins.get(cell, ()) for cell in cells(nearby)))
        labels = [text_boxes[i] for i in candidates if text_boxes[i].intersects(nearby)]
        kind, reason, classification = classify_vectors(box, bounds, items, labels)
        angle = None
        if kind == "unknown":
            scope = fitz.Rect(box.x0-24, box.y0-24, box.x1+24, box.y1+24) & bounds
            related = [drawing for drawing in drawings
                       if fitz.Rect(drawing["rect"]).intersects(scope)]
            angle = rotated_grid_angle(box, related)
            if angle is not None:
                kind, reason = "table", "rotated_vector_grid_candidate"
        yield kind, box, reason, classification, angle


def classify_vectors(box, bounds, drawings, labels):
    horizontal, vertical, lines, marks = [], [], [], []
    for drawing in drawings:
        items = drawing["items"]
        if drawing.get("fill") is not None and len(items) == 1 and items[0][0] == "re":
            marks.append(items[0][1])
        for item in items:
            if item[0] != "l":
                continue
            a, b = item[1:]
            lines.append((a, b))
            if abs(a.y-b.y) < 1 and abs(a.x-b.x) >= box.width*.5:
                horizontal.append(round(a.y))
            if abs(a.x-b.x) < 1 and abs(a.y-b.y) >= box.height*.5:
                vertical.append(round(a.x))
    # Include stroked rectangular borders as potential table ruling.
    # Filled rectangles without a stroke are not grid boundaries.
    grid_segments = list(lines)

    for drawing in drawings:
        if drawing.get("color") is None:
            continue
        if drawing.get("type") not in {"s", "fs"}:
            continue

        for item in drawing["items"]:
            if item[0] != "re":
                continue

            rect = fitz.Rect(item[1])
            if not rect.is_valid or rect.is_empty:
                continue

            grid_segments.extend([
                (rect.tl, rect.tr),
                (rect.tr, rect.br),
                (rect.br, rect.bl),
                (rect.bl, rect.tl),
            ])

    grid_h, grid_v = [], []

    for a, b in grid_segments:
        if abs(a.y-b.y) < 1 and abs(a.x-b.x) >= box.width*.5:
            grid_h.append((round(a.y), min(a.x, b.x), max(a.x, b.x)))

        if abs(a.x-b.x) < 1 and abs(a.y-b.y) >= box.height*.5:
            grid_v.append((round(a.x), min(a.y, b.y), max(a.y, b.y)))

    h_positions = {y for y, _, _ in grid_h}
    v_positions = {x for x, _, _ in grid_v}

    if len(h_positions) >= 3 and len(v_positions) >= 3:
        crossings = set()
        for y, x0, x1 in grid_h:
            for x, y0, y1 in grid_v:
                if x0-1 <= x <= x1+1 and y0-1 <= y <= y1+1:
                    crossings.add((x, y))
                    if len(crossings) >= 9:
                        return "table", "intersecting_vector_grid_candidate", None
    if len(marks) >= 2:
        # Equal baselines and differing extents are evidence of plotted bars only
        # when accompanied by an axis or nearby native labels.
        for vertical_bars in (True, False):
            columns = sorted((m.x0, m.x1, m.y1, m.height) if vertical_bars
                             else (m.y0, m.y1, m.x0, m.width) for m in marks)
            baseline = [item[2] for item in columns]
            heights = [item[3] for item in columns]
            separated = all(left[1] <= right[0]+1 for left, right in zip(columns, columns[1:]))
            axis = horizontal if vertical_bars else vertical
            if (separated and max(baseline)-min(baseline) <= 2 and max(heights)-min(heights) >= 3
                    and (any(abs(line-baseline[0]) <= 4 for line in axis) or len(labels) >= 2)):
                return "chart_or_figure", "aligned_vector_bars_with_axis_or_labels", "chart"
        if len(marks) <= 128 and len(lines) <= 512:
            nodes = [fitz.Rect(mark.x0-2, mark.y0-2, mark.x1+2, mark.y1+2)
                     for mark in marks if any(mark.contains(label) for label in labels)]
            if len(nodes) >= 2 and any(
                any(node.contains(a) for node in nodes) and any(node.contains(b) for node in nodes)
                and not any(node.contains(a) and node.contains(b) for node in nodes) for a, b in lines
            ):
                return "chart_or_figure", "labelled_vector_nodes_with_connector", "diagram"
    if horizontal and vertical and len(labels) >= 2 and sum(
        abs(a.x-b.x) > 2 and abs(a.y-b.y) > 2 for a, b in lines
    ) >= 2:
        return "chart_or_figure", "vector_axes_with_labelled_plot_lines", "chart"
    # Only narrow, unlabelled page-edge rules have enough evidence to treat as
    # decorative. Preserve all other vector groups as ambiguous source evidence.
    edge_rule = (box.width >= bounds.width*.5 and box.height <= 12
                 and min(box.y0-bounds.y0, bounds.y1-box.y1) <= bounds.height*.05)
    if edge_rule and not labels and (marks and len(marks) == len(drawings) or horizontal and not vertical
                                     and len(horizontal) == len(lines)):
        return "unknown", "unlabelled_page_edge_rule", "decorative"
    return "unknown", "unclassified_vector_graphics", "ambiguous"


class CensusLimitError(Exception):
    pass


def observation(row, kind, count, limit):
    row["observation_counts"][kind] = count
    if count > limit:
        row["uncertainty"].append(f"{kind}_limit_exceeded")
        raise CensusLimitError


def text_observations(page, row, limit):
    boxes = []
    rotations = []
    chars = 0
    for block in page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)["blocks"]:
        for line in block.get("lines", []):
            count = sum(
                len(span["text"].strip()) for span in line["spans"]
                if span.get("alpha", 255) and span.get("char_flags", 24) & 24
            )
            if count:
                chars += count
                dx, dy = line["dir"]
                if abs(dy) > .2 or dx < 0:
                    rotations.append((fitz.Rect(line["bbox"]), degrees(atan2(dy, dx))))
                boxes.append(fitz.Rect(line["bbox"]))
                if len(boxes) > limit:
                    observation(row, "text_lines", len(boxes), limit)
    observation(row, "text_lines", len(boxes), limit)
    observation(row, "rotated_lines", len(rotations), limit)
    return chars, boxes, rotations


def columns(boxes, bounds):
    """An interior gutter separates multiple vertically overlapping text lines."""
    for fraction in (.35, .45, .5, .55, .65):
        x = bounds.width * fraction
        left = [b for b in boxes if b.x1 < x-5]
        right = [b for b in boxes if b.x0 > x+5]
        crossing = sum(b.x0 < x < b.x1 for b in boxes)
        if len(left) >= 3 and len(right) >= 3 and crossing <= 1:
            if min(max(b.y1 for b in left), max(b.y1 for b in right)) > max(
                min(b.y0 for b in left), min(b.y0 for b in right)
            ):
                return True
    return False


def image_coverage(boxes, bounds):
    mask = np.zeros((128, 128), dtype=np.uint8)
    for box in boxes:
        a, b, c, d = (round(value) for value in (
            box.x0/bounds.width*128, box.y0/bounds.height*128,
            box.x1/bounds.width*128, box.y1/bounds.height*128,
        ))
        mask[b:d, a:c] = 1
    return float(mask.mean())


def skew_angle(gray, options):
    edges = cv2.Canny(gray, 60, 160)
    minimum = max(20, gray.shape[1] // 14)
    segments = cv2.HoughLinesP(edges, 1, np.pi/360, 25, minLineLength=minimum, maxLineGap=12)
    angles = []
    if segments is not None:
        for x0, y0, x1, y1 in segments[:, 0]:
            angle = (degrees(atan2(int(y1)-int(y0), int(x1)-int(x0))) + 90) % 180 - 90
            if abs(angle) <= options.max_skew_degrees:
                angles.append(angle)
    if len(angles) < 3:
        return None
    median = float(np.median(angles))
    if options.min_skew_degrees <= abs(median) and np.median(np.abs(np.asarray(angles)-median)) <= 1.5:
        return median
    return None


def raster_grids(gray, row, limit):
    height, width = gray.shape
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((1, max(18, width//12)), np.uint8))
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((max(18, height//12), 1), np.uint8))
    intersections = cv2.bitwise_and(horizontal, vertical)
    contours, _ = cv2.findContours(cv2.bitwise_or(horizontal, vertical), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    observation(row, "raster_contours", len(contours), limit)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w >= width*.15 and h >= height*.08:
            crossings = intersections[y:y+h, x:x+w]
            if cv2.connectedComponents(crossings)[0] >= 10:
                yield fitz.Rect(x, y, x+w, y+h)


def matrix_tuple(matrix):
    return tuple(float(x) for x in matrix)


def invert(mapping):
    a, b, c, d, e, f = matrix_tuple(mapping)
    determinant = a*d-b*c
    if abs(determinant) < 1e-12:
        raise RenderFailure
    return (d/determinant, -b/determinant, -c/determinant, a/determinant,
            (c*f-d*e)/determinant, (b*e-a*f)/determinant)


class RenderBudgetError(Exception):
    pass


class RenderFailure(Exception):
    pass


class Images:
    def __init__(self, root, options, metrics=None):
        self.root = root
        self.options = options
        self.total = 0
        self.page_total = 0
        self.before_save = None
        self.metrics = metrics

    def save(self, name, pixels, mapping, operations):
        started = perf_counter() if self.metrics is not None else None
        ok, encoded = cv2.imencode(".png", pixels)
        if not ok:
            raise RenderFailure
        data = encoded.tobytes()
        if self.page_total + len(data) > self.options.max_artifact_bytes:
            raise RenderBudgetError
        if self.total + len(data) > (self.options.max_retained_artifact_bytes or DEFAULT_RETAINED_ARTIFACT_BYTES):
            raise RenderStoragePause("pdf_analysis_retained_budget_exceeded")
        if self.before_save is not None:
            self.before_save(self.page_total + len(data))
        require_disk_space(self.root, len(data))
        if self.metrics is not None:
            self.metrics["png_encode_ms"] += (perf_counter()-started)*1000
            started = perf_counter()
        with (self.root / name).open("xb") as output:
            if output.write(data) != len(data):
                raise OSError("Analysis artifact write was incomplete")
            output.flush()
            os.fsync(output.fileno())
        self.page_total += len(data)
        self.total += len(data)
        if self.metrics is not None:
            self.metrics["png_write_ms"] += (perf_counter()-started)*1000
            self.metrics["png_write_bytes"] += len(data)
            self.metrics["png_artifacts"] += 1
        height, width = pixels.shape[:2]
        return dict(name=name, width=width, height=height, size_bytes=len(data), sha256=sha256(data).hexdigest(),
                    source_to_image=matrix_tuple(mapping), image_to_source=invert(mapping),
                    operations=operations)



def render_review_crop(page, bbox, root, name, scale=4):
    """Render a bounded source region with reversible coordinates."""
    if scale not in (3, 4, 6):
        raise ValueError("Unsupported review scale")

    if Path(name).name != name or not name.endswith(".png"):
        raise ValueError("Invalid review artifact name")

    if page.rotation != 0:
        raise ValueError("Rotated review requires explicit mapping")

    box = fitz.Rect(bbox)
    bounds = page.rect * page.derotation_matrix

    if box.is_empty or box.is_infinite or not bounds.contains(box):
        raise ValueError("Invalid review region")

    if ceil(box.width * scale + 2) * ceil(box.height * scale + 2) > 4000000:
        raise RenderBudgetError

    pix = page.get_pixmap(
        matrix=fitz.Matrix(scale, scale),
        clip=box,
        colorspace=fitz.csRGB,
        alpha=False,
    )

    mapping = fitz.Matrix(
        scale, 0, 0, scale, -pix.x, -pix.y
    )

    data = pix.tobytes("png")
    require_disk_space(root, len(data))

    with (root / name).open("xb") as output:
        if output.write(data) != len(data):
            raise OSError("Incomplete review artifact")
        output.flush()
        os.fsync(output.fileno())

    return dict(
        name=name,
        width=pix.width,
        height=pix.height,
        size_bytes=len(data),
        sha256=sha256(data).hexdigest(),
        source_to_image=matrix_tuple(mapping),
        image_to_source=invert(mapping),
        operations=[
            "targeted_source_render",
            f"render_scale_{scale}",
        ],
    )


def prepare(page, bounds, row, images, options, add_region, observation_limit):
    factor = options.dpi / 72
    if ceil(page.rect.width*factor) * ceil(page.rect.height*factor) > options.max_pixels:
        raise RenderBudgetError
    started = perf_counter()
    try:
        pix = page.get_pixmap(dpi=options.dpi, colorspace=fitz.csRGB, alpha=False)
    except (RuntimeError, ValueError):
        raise RenderFailure from None
    row["render_ms"] = (perf_counter()-started)*1000
    scale = fitz.Matrix(factor, factor)
    raw_mapping = page.rotation_matrix * scale * fitz.Matrix(1, 0, 0, 1, -pix.x, -pix.y)
    raw = cv2.cvtColor(np.frombuffer(pix.samples_mv, dtype=np.uint8).reshape(pix.height, pix.width, 3),
                       cv2.COLOR_RGB2BGR)
    del pix
    prefix = f'p{row["page_number"]}'
    artifacts = row["artifacts"]
    artifacts.append(images.save(prefix+"-raw.png", raw, raw_mapping, [f"render_rgb_{options.dpi}_dpi"]))
    mapping = raw_mapping
    pixels = raw
    if page.rotation:
        rotation, inverse = {
            90: (cv2.ROTATE_90_COUNTERCLOCKWISE, (0, -1, 1, 0, 0, raw.shape[1]-1)),
            180: (cv2.ROTATE_180, (-1, 0, 0, -1, raw.shape[1]-1, raw.shape[0]-1)),
            270: (cv2.ROTATE_90_CLOCKWISE, (0, 1, -1, 0, raw.shape[0]-1, 0)),
        }[page.rotation]
        pixels = cv2.rotate(raw, rotation)
        # Coordinates describe pixel centers for OpenCV transforms.
        mapping = raw_mapping * fitz.Matrix(*inverse)
        artifacts.append(images.save(prefix+"-upright.png", pixels, mapping,
                                     [f"undo_pdf_rotation_{page.rotation}"]))
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    background = float(np.percentile(gray[::4, ::4], 90))
    row["ink_fraction"] = float(np.count_nonzero(gray < min(245, background-12)) / gray.size)
    if row["content"] == "raster" and row["ink_fraction"] < options.blank_ink_fraction:
        row["content"] = "blank"
        row["uncertainty"].append("near_blank_raster")
        row["regions"].clear()
        return
    if row["content"] in {"raster", "mixed"}:
        for grid in raster_grids(gray, row, observation_limit * 8):
            box = (grid * ~mapping) & bounds
            if not box.is_empty:
                native = next((region for region in row["regions"] if region["kind"] == "table"
                               and "intersecting_vector_grid_candidate" in region["uncertainty"]
                               and (native_box := fitz.Rect(region["bbox"])).contains(box)
                               and box.get_area() >= .9 * native_box.get_area()), None)
                if native is None:
                    add_region("table", box, True, "table", "raster_grid_intersection_candidate")
                elif "raster_grid_corroborated" not in native["uncertainty"]:
                    native["uncertainty"].append("raster_grid_corroborated")
    parent = artifacts[-1]
    if row["content"] != "raster":
        save_crops(row, bounds, images, prefix, (parent, pixels), (parent, pixels))
        return
    angle = skew_angle(gray, options)
    row["skew_degrees"] = angle
    changes = []
    prepared = gray if options.grayscale_raster else pixels
    if options.grayscale_raster:
        changes.append("convert_to_grayscale")
    if angle is not None:
        h, w = gray.shape
        affine = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, 1)
        deskew = fitz.Matrix(affine[0, 0], affine[1, 0], affine[0, 1], affine[1, 1],
                             affine[0, 2], affine[1, 2])
        extent = fitz.Rect(0, 0, w, h) * deskew
        width, height = ceil(extent.width)+1, ceil(extent.height)+1
        if width*height > options.max_pixels:
            row["uncertainty"].append("deskew_canvas_limit")
        else:
            affine[:, 2] -= [extent.x0, extent.y0]
            prepared = cv2.warpAffine(prepared, affine, (width, height), borderValue=(255, 255, 255))
            mapping = mapping * deskew * fitz.Matrix(1, 0, 0, 1, -extent.x0, -extent.y0)
            changes.append(f"deskew_{angle:.5f}_degrees")
    sample = gray[::4, ::4]
    if options.enhance_low_contrast and np.percentile(sample, 95)-np.percentile(sample, 2) < 55:
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        if prepared.ndim == 2:
            prepared = clahe.apply(prepared)
        else:
            lab = cv2.cvtColor(prepared, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            prepared = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        changes.append("local_contrast_enhancement")
    if changes:
        artifacts.append(images.save(prefix+"-prepared.png", prepared, mapping, changes))
    save_crops(row, bounds, images, prefix, (parent, pixels),
               (artifacts[-1], prepared) if changes else (parent, pixels))


def save_crops(row, bounds, images, prefix, table_source, image_source):
    windows = {}
    reused = skipped = 0
    for number, region in enumerate(row["regions"], 1):
        kind = region["kind"]
        if kind not in {"image", "table", "chart_or_figure"} and region.get("visual_classification") != "ambiguous":
            continue
        parent, pixels = table_source if kind == "table" else image_source
        padding = REGION_PADDING.get(kind, 0)
        x0, y0, x1, y1 = region["bbox"]
        scope = (max(bounds.x0, x0-padding), max(bounds.y0, y0-padding),
                 min(bounds.x1, x1+padding), min(bounds.y1, y1+padding))
        x0, y0, x1, y1 = pixel_bounds(scope, parent)
        if not (x0 < x1 and y0 < y1 and (x1-x0)*(y1-y0) < .85*parent["width"]*parent["height"]):
            continue
        window = parent["name"], x0, y0, x1, y1
        if window in windows:
            region["crop"] = windows[window]
            reused += 1
            continue
        name = f"{prefix}-r{number}-crop.png"
        transform = fitz.Matrix(*parent["source_to_image"]) * fitz.Matrix(1, 0, 0, 1, -x0, -y0)
        try:
            artifact = images.save(name, pixels[y0:y1, x0:x1], transform, [*parent["operations"], "crop"])
        except (RenderBudgetError, RenderStoragePause):
            # The full parent remains available for the same region and coordinates.
            skipped += 1
            continue
        row["artifacts"].append(artifact)
        windows[window] = region["crop"] = name
    if reused or skipped:
        row["observation_counts"].update(reused_crops=reused, budget_fallback_crops=skipped)


def analyze_page(page, row, images, options):
    bounds = page.rect * page.derotation_matrix
    if bounds.is_empty or bounds.is_infinite:
        raise ValueError("Invalid visible page box")
    rotation = page.rotation
    # MuPDF's rotated transformation_matrix omits CropBox offsets. Query the
    # unrotated matrix from the in-memory document and restore display rotation.
    if rotation:
        page.set_rotation(0)
    try:
        pdf_to_source = matrix_tuple(page.transformation_matrix)
    finally:
        if rotation:
            page.set_rotation(rotation)
    row.update(source_box=tuple(bounds), media_box=tuple(page.mediabox), crop_box=tuple(page.cropbox),
               rotation=rotation, pdf_to_source=pdf_to_source)
    limit = options.max_page_observations or DEFAULT_MAX_OBSERVATIONS
    row["observation_counts"] = {}
    chars, text_boxes, rotated_lines = text_observations(page, row, limit)
    page_images = page.get_image_info()
    observation(row, "images", len(page_images), limit)
    raster_boxes = [fitz.Rect(img["bbox"]) & bounds for img in page_images]
    raster_boxes = [b for b in raster_boxes if not b.is_empty]
    coverage = image_coverage(raster_boxes, bounds)
    drawings = page.get_drawings()
    observation(row, "drawings", len(drawings), limit)
    observation(row, "drawing_items", sum(len(item["items"]) for item in drawings), limit * 32)
    uncertainty = row["uncertainty"]
    if 0 < chars < options.min_native_chars or (coverage >= options.substantial_raster and chars):
        uncertainty.append("possible_incomplete_text_layer")
    if chars:
        content = "mixed" if raster_boxes else "native_text"
    elif raster_boxes:
        content = "raster"
    elif drawings or page.first_annot or page.first_widget:
        content = "unknown"
        uncertainty.append("visual_content_requires_review")
    else:
        content = "blank"
    row.update(native_characters=chars, raster_coverage=coverage, rotated_text=bool(rotated_lines),
               multi_column=columns(text_boxes, bounds), content=content)

    def add(kind, box, inferred, route, reason=None, rotation=None, classification=None):
        observation(row, "regions", len(row["regions"]) + 1, options.max_page_regions or DEFAULT_MAX_REGIONS)
        row["regions"].append(dict(region_id=f'{row["page_id"]}:{len(row["regions"])+1}',
                                   kind=kind, bbox=tuple(box), inferred=inferred,
                                   uncertainty=[reason] if reason else [], plan=plan(route),
                                   rotation_degrees=rotation, visual_classification=classification))

    for kind, box, reason, classification, rotation in visual_regions(drawings, bounds, text_boxes):
        add(kind, box, True, kind, reason, rotation=rotation, classification=classification)
    for box in raster_boxes:
        add("image", box, False, "raster", "image_content_not_yet_recognized")
    if text_boxes:
        for block in page.get_text("blocks", flags=fitz.TEXTFLAGS_BLOCKS & ~fitz.TEXT_PRESERVE_IMAGES):
            box = fitz.Rect(block[:4]) & bounds
            if not box.is_empty and block[4].strip():
                angles = [angle for region, angle in rotated_lines if region.intersects(box)]
                add("text", box, False, "native_text",
                    "mixed_text_directions" if len(set(angles)) > 1 else None,
                    angles[0] if len(set(angles)) == 1 else None)
    if content == "unknown" and not row["regions"]:
        add("unknown", bounds, True, "unknown", "unsupported_visible_content")
    if raster_boxes or drawings or page.rotation or rotated_lines or content == "unknown":
        prepare(page, bounds, row, images, options, add, limit)
    kinds = {r["kind"] for r in row["regions"]}
    route = (
        "chart_or_figure" if "chart_or_figure" in kinds else
        "table" if "table" in kinds else row["content"]
    )
    row["plan"] = plan(route, sparse=chars < options.min_native_chars)


def analyze(source, request, root, metrics=None, *, page_completed=None, journal=None):
    started = perf_counter()
    options = AnalysisOptions.model_validate(request["options"])
    report = dict(run_id=request["run_id"], document_id=request["document_id"], sha256=request["sha256"],
                  status="failed", options=options, pages=[], render_batches=[])
    document_id = request["document_id"].replace("-", "")
    images = Images(root, options, metrics)
    try:
        document = fitz.open(stream=source, filetype="pdf")
    except (RuntimeError, ValueError):
        report["error"] = "invalid_pdf_structure"
    else:
        with document:
            count = document.page_count
            if document.needs_pass and count == 0:
                count = None  # Some encrypted files conceal the page tree.
            encrypted = bool(document.needs_pass or document.is_encrypted or (document.metadata or {}).get("encryption"))
            report.update(page_count=count, repaired=bool(document.is_repaired),
                          encrypted=encrypted, password_required=bool(document.needs_pass))
            if encrypted:
                report.update(status="held", error="pdf_encryption_unsupported")
            elif count is not None and count > min(request["max_pages"], MAX_ACCOUNTED_PAGES):
                report.update(status="held", error="pdf_page_limit")
            elif not count:
                report["error"] = "pdf_has_no_accessible_pages"
            if count is not None and count <= MAX_ACCOUNTED_PAGES:
                if journal is not None:
                    pages, batches, images.total = journal.load(count, options.max_artifact_bytes,
                        options.max_retained_artifact_bytes or DEFAULT_RETAINED_ARTIFACT_BYTES)
                    report.update(pages=pages, render_batches=batches)
                    if pages and page_completed is not None:
                        page_completed(len(pages))
                manifest_bytes = sum(len(json.dumps(p).encode("utf-8")) for p in report["pages"])
                pending = []
                batch_bytes = 0

                def commit_pending():
                    nonlocal batch_bytes
                    if not pending:
                        return
                    if journal is not None:
                        journal.save(len(report["render_batches"]) + 1, pending)
                    report["render_batches"].append(batch_summary(pending))
                    pending.clear()
                    batch_bytes = 0

                def reserve_batch_bytes(active_page_bytes):
                    if batch_bytes + active_page_bytes > options.max_artifact_bytes:
                        commit_pending()

                images.before_save = reserve_batch_bytes

                for index in range(len(report["pages"]), count):
                    then = perf_counter()
                    images.page_total = 0
                    row = dict(page_index=index, page_number=index+1, page_id=f"{document_id}:{index+1}",
                               status="analyzed", regions=[], artifacts=[], uncertainty=[])
                    if report.get("error"):
                        row.update(status="inaccessible", error=report["error"])
                    else:
                        try:
                            analyze_page(document.load_page(index), row, images, options)
                        except RenderBudgetError:
                            row.update(status="failed", error="render_budget_exceeded")
                        except CensusLimitError:
                            row.update(status="failed", error="analysis_census_budget_exceeded")
                        except RenderStoragePause:
                            commit_pending()
                            raise
                        except (RenderFailure, cv2.error):
                            row.update(status="failed", error="render_failed")
                        except (RuntimeError, ValueError, IndexError):
                            row.update(status="failed", error="page_inaccessible")
                    row["duration_ms"] = (perf_counter()-then)*1000
                    manifest_bytes += len(json.dumps(row).encode("utf-8"))
                    if manifest_bytes > PAGE_MANIFEST_BUDGET:
                        commit_pending()
                        raise RenderStoragePause("pdf_analysis_manifest_budget_exceeded")
                    if batch_bytes + images.page_total > options.max_artifact_bytes:
                        commit_pending()
                    pending.append(row)
                    batch_bytes += images.page_total
                    report["pages"].append(row)
                    if len(pending) == RENDER_BATCH_PAGES:
                        commit_pending()
                    if page_completed is not None:
                        page_completed(index + 1)
                commit_pending()
                report["coverage_complete"] = True
            if count and "error" not in report:
                partial = report["repaired"] or any(p["status"] != "analyzed" for p in report["pages"])
                report["status"] = "partial" if partial else "analyzed"
                if report["repaired"]:
                    report["error"] = "pdf_structure_repaired"
    report["duration_ms"] = (perf_counter()-started)*1000
    report["peak_working_set_bytes"] = getattr(psutil.Process().memory_info(), "peak_wset", None)
    return PdfAnalysis.model_validate(report)


def run_analysis(root, request, journal):
    source = (root / "source.pdf").read_bytes()
    if sha256(source).hexdigest() != request["sha256"]:
        return 2
    metrics = (dict(png_encode_ms=0, png_write_ms=0, png_write_bytes=0, png_artifacts=0)
               if os.environ.get("DOCINTEL_PERFORMANCE_TRACE") == "1" else None)
    def page_completed(count):
        try:
            (root / "worker-progress").write_text(str(count), encoding="ascii")
        except PermissionError:
            pass  # A concurrent Windows reader can briefly prevent opening the file for writing.

    result = analyze(source, request, root, metrics, page_completed=page_completed, journal=journal)
    (root / "worker.json").write_text(result.model_dump_json(), encoding="utf-8")
    if metrics is not None:
        try:
            (root / "worker-performance.json").write_text(json.dumps(metrics), encoding="ascii")
        except OSError:
            pass
    return 0


def main():
    cv2.setNumThreads(1)
    root = Path.cwd()
    try:
        request = json.loads(sys.stdin.buffer.read(8192))
        if request["version"] != 1:
            return 2
        checkpointed = request.get("region_crop_revision") == RENDER_LAYOUT_REVISION
        with (render_stage_lock(root) if checkpointed else nullcontext()):
            journal = RenderJournal(root, request) if checkpointed else None
            return run_analysis(root, request, journal)
    except RenderStoragePause as exc:
        return {"pdf_analysis_disk_headroom": 3, "pdf_analysis_retained_budget_exceeded": 4,
                "pdf_analysis_manifest_budget_exceeded": 5, "pdf_analysis_stage_busy": 7}[str(exc)]
    except OSError as exc:
        return 3 if exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) == 112 else 1
    except (StorageError, SecurityError, ValueError, KeyError, TypeError):
        return 6


if __name__ == "__main__":
    sys.exit(main())
