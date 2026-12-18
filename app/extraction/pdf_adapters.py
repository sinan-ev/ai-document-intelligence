"""Local engine adapters. Raw readings remain separate from Step 05 interpretation."""

from io import BytesIO
import gc
from pathlib import Path

import cv2
import numpy as np

from app.extraction.image_geometry import bounding_box, pixel_bounds, rectangle, transformed
from app.core.compute import is_cuda_runtime_error


def element(kind, points=(), text=None, label=None, **attributes):
    polygon = [tuple(map(float, point)) for point in points]
    return dict(kind=kind, bbox=bounding_box(polygon) if polygon else None,
                polygon=polygon, raw_text=text, label=label, attributes=attributes)


def native_reader(document):
    import pymupdf as fitz

    def read(job):
        page = document.load_page(job["page_number"]-1)
        blocks = page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)["blocks"]
        readings = []
        for block in blocks:
            for line in block.get("lines", ()):
                spans = line["spans"]
                if not spans:
                    continue
                text = "".join(span["text"] for span in spans)
                if not text.strip():
                    continue
                hidden = all(not s.get("alpha", 255) or not s.get("char_flags", 24) & 24 for s in spans)
                reading = element("text", rectangle(line["bbox"]), text, "native_line",
                                  block=block["number"], direction=line["dir"], spans=spans,
                                  hidden_layer=hidden)
                reading["supporting"] = hidden
                readings.append(reading)
        drawings = page.get_drawings() if job.get("figure_boxes") or job.get("native_regions") else []
        if job.get("figure_boxes"):
            for drawing in drawings:
                if drawing.get("fill") is None or len(drawing["items"]) != 1 or drawing["items"][0][0] != "re":
                    continue
                box = drawing["rect"]
                if box.width < 4 or box.height < 4 or not any(
                    fitz.Rect(bounds).contains(box) for bounds in job["figure_boxes"]
                ):
                    continue
                readings.append(element("chart_or_figure", rectangle(box), None, "vector_bar_candidate"))
        if job.get("native_regions"):
            from app.extraction.native_geometry import native_regions

            readings.extend(native_regions(page, job["native_regions"], readings, drawings))
        return readings

    return read


def image_scope(job, decoded_cache=None, verified_bytes=None):
    artifact = job["artifact"]
    name = artifact["name"]
    expected_hash = artifact["sha256"]
    image = None
    if decoded_cache is not None and decoded_cache.get("name") == name and decoded_cache.get("sha256") == expected_hash:
        image = decoded_cache.get("image")
    if image is None:
        if verified_bytes is None:
            raise ValueError("Missing verified image bytes")
        encoded = np.frombuffer(verified_bytes, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is not None and decoded_cache is not None:
            decoded_cache.clear()
            decoded_cache.update(name=name, sha256=expected_hash, image=image)
    if image is None or image.shape[:2] != (artifact["height"], artifact["width"]):
        raise ValueError("Verified image dimensions differ")
    parent = job.get("parent_artifact") or artifact
    x0, y0, x1, y1 = pixel_bounds(job["bbox"], parent)
    dx, dy = (round(original - cropped) for original, cropped in
              zip(parent["source_to_image"][4:], artifact["source_to_image"][4:], strict=True))
    if not (0 <= x0-dx < x1-dx <= artifact["width"] and 0 <= y0-dy < y1-dy <= artifact["height"]):
        raise ValueError("Extraction region is outside its image")

    def to_source(points):
        return transformed([(x+x0, y+y0) for x, y in points], parent["image_to_source"])

    scoped = image[y0-dy:y1-dy, x0-dx:x1-dx].copy()
    if (polygon := job.get("cell_polygon")) is not None:
        points = np.asarray(transformed(polygon, artifact["source_to_image"]), dtype=np.float32)
        if (points.shape != (4, 2) or not np.isfinite(points).all()
                or not cv2.isContourConvex(points) or cv2.contourArea(points, oriented=True) <= 0
                or np.any(points < 0) or np.any(points > (artifact["width"], artifact["height"]))):
            raise ValueError("Invalid source cell quadrilateral")
        width = round(max(np.linalg.norm(points[1]-points[0]), np.linalg.norm(points[2]-points[3])))
        height = round(max(np.linalg.norm(points[3]-points[0]), np.linalg.norm(points[2]-points[1])))
        if not (2 <= width <= artifact["width"] and 2 <= height <= artifact["height"]):
            raise ValueError("Invalid cell raster dimensions")
        # Keep the grid border outside the OCR crop while retaining the cell interior.
        corners = np.array([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]], np.float32)
        matrix = cv2.getPerspectiveTransform(points, corners)
        rectified = cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        mx, my = max(0, min(3, width//30)), max(0, min(3, height//30))
        interior = rectified[my:height-my, mx:width-mx]
        scale = 2 if width * height <= 1_000_000 else 1
        if scale == 2:
            interior = cv2.resize(interior, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        padding = 8
        scoped = cv2.copyMakeBorder(interior, padding, padding, padding, padding, cv2.BORDER_CONSTANT,
                                   value=(255, 255, 255))

        def cell_to_source(reading):
            pixels = np.asarray([[((x-padding)/scale+mx, (y-padding)/scale+my) for x, y in reading]],
                                dtype=np.float32)
            restored = cv2.perspectiveTransform(pixels, np.linalg.inv(matrix))[0]
            return transformed(restored, artifact["image_to_source"])

        return scoped, cell_to_source
    correction = job.get("orientation_correction_degrees")
    if correction is not None:
        if not np.isfinite(correction) or abs(correction) > 360:
            raise ValueError("Invalid region orientation correction")
        correction = ((float(correction) + 180) % 360) - 180
        height, width = scoped.shape[:2]
        affine = cv2.getRotationMatrix2D(((width-1)/2, (height-1)/2), correction, 1)
        cos_angle, sin_angle = abs(affine[0, 0]), abs(affine[0, 1])
        out_width = max(1, int(np.ceil(height*sin_angle+width*cos_angle)))
        out_height = max(1, int(np.ceil(height*cos_angle+width*sin_angle)))
        affine[0, 2] += (out_width-width)/2
        affine[1, 2] += (out_height-height)/2
        inverse_affine = cv2.invertAffineTransform(affine)
        scoped = cv2.warpAffine(scoped, affine, (out_width, out_height),
                                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(255, 255, 255))

        def rotated_to_source(points):
            restored = []
            for x, y in points:
                original_x = inverse_affine[0, 0]*x + inverse_affine[0, 1]*y + inverse_affine[0, 2]
                original_y = inverse_affine[1, 0]*x + inverse_affine[1, 1]*y + inverse_affine[1, 2]
                restored.append((original_x+x0, original_y+y0))
            return transformed(restored, parent["image_to_source"])
        to_source = rotated_to_source
    if job.get("review_upscale") == 2 and scoped.shape[0] * scoped.shape[1] <= 1_000_000:
        source_mapping = to_source
        scoped = cv2.resize(scoped, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

        def to_source(points):
            return source_mapping([((x + .5) / 2 - .5, (y + .5) / 2 - .5) for x, y in points])
    return scoped, to_source


def paddle_reader(cache: Path, tables: bool, *, device: str = "cpu"):
    from paddleocr import PaddleOCR, PPStructureV3
    import paddle

    choices = {
        "text_detection": "PP-OCRv5_mobile_det",
        "text_recognition": "PP-OCRv5_mobile_rec",
    }
    if tables:
        choices.update(
            layout_detection="PP-DocLayout_plus-L", table_classification="PP-LCNet_x1_0_table_cls",
            wired_table_structure_recognition="SLANet_plus", wireless_table_structure_recognition="SLANet_plus",
            wired_table_cells_detection="RT-DETR-L_wired_table_cell_det",
            wireless_table_cells_detection="RT-DETR-L_wireless_table_cell_det",
            textline_orientation="PP-LCNet_x1_0_textline_ori",
            table_orientation_classify="PP-LCNet_x1_0_doc_ori",
        )
    arguments = {}
    for role, name in choices.items():
        directory = cache / name
        for filename in ("inference.yml", "inference.json", "inference.pdiparams"):
            if not (directory / filename).is_file():
                raise FileNotFoundError("Approved local model is incomplete")
        arguments.update({f"{role}_model_name": name, f"{role}_model_dir": str(directory)})
    actual_device = ("cuda" if device == "cuda" and paddle.is_compiled_with_cuda()
                     and paddle.device.cuda.device_count() > 0 else "cpu")

    def create_engine(selected):
        common = dict(device="gpu:0" if selected == "cuda" else "cpu", cpu_threads=2,
                      enable_mkldnn=False, use_doc_orientation_classify=False,
                      use_doc_unwarping=False, use_textline_orientation=False, **arguments)
        if tables:
            return PPStructureV3(use_region_detection=False, use_formula_recognition=False,
                                 use_chart_recognition=False, use_seal_recognition=False,
                                 use_table_recognition=True, **common)
        return PaddleOCR(**common)

    try:
        engine = create_engine(actual_device)
    except Exception:
        if actual_device != "cuda":
            raise
        actual_device = "cpu"
        engine = create_engine(actual_device)

    def infer(selected_engine, image, to_source):
        if tables:
            return paddle_tables(selected_engine, image, to_source)
        result, = selected_engine.predict(image)
        return [
            element("text", to_source(polygon), text, "ocr_line", confidence=float(score))
            for text, polygon, score in zip(
                result["rec_texts"], result["rec_polys"], result["rec_scores"], strict=True,
            ) if text.strip()
        ]

    def read(image, to_source):
        nonlocal engine, actual_device
        try:
            value = infer(engine, image, to_source)
        except Exception as exc:
            if actual_device != "cuda" or not is_cuda_runtime_error(exc):
                raise
            del engine
            gc.collect()
            paddle.device.cuda.empty_cache()
            engine = create_engine("cpu")
            actual_device = "cpu"
            value = infer(engine, image, to_source)
        read.compute_device = actual_device
        return value

    read.compute_device = actual_device
    return read


def paddle_tables(engine, image, to_source):
    from bs4 import BeautifulSoup
    from app.extraction.ruled_table import map_ocr_to_grid, reconcile_grid_cell_boxes, ruled_grid_cells

    try:
        result, = engine.predict(image, use_table_orientation_classify=False)
    except AttributeError as error:
        # PaddleX can try to split a page OCR line with an uninitialized
        # cell recognizer. Its supported alternate uses the overall OCR.
        if error.name != "text_rec_model" or error.obj is not None:
            raise
        result, = engine.predict(image, use_table_orientation_classify=False,
                                 use_ocr_results_with_table_cells=False)
    result = result.json
    result = result.get("res", result)
    ocr = result.get("overall_ocr_res", {})
    ocr_texts = list(ocr.get("rec_texts", ()))
    ocr_polys = list(ocr.get("rec_polys", ()))
    observed = []
    table_results = result.get("table_res_list", ())
    grid = ruled_grid_cells(image) if len(table_results) == 1 else None
    for index, table in enumerate(table_results):
        html = table["pred_html"]
        soup = BeautifulSoup(html, "html.parser")
        tags = soup.select("tr")
        boxes = table["cell_box_list"]
        markup_count = sum(len(row.find_all(["td", "th"], recursive=False)) for row in tags)
        if grid:
            ocr_mapping = map_ocr_to_grid(grid, ocr_texts, ocr_polys)
            box_mapping = reconcile_grid_cell_boxes(grid, boxes)
            cells = []
            mapped_cells = ({(cell["row"], cell["column"]): cell for cell in ocr_mapping["cells"]}
                            if ocr_mapping is not None else {})
            for cell in grid["cells"]:
                reading = mapped_cells.get((cell["row"], cell["column"]), {})
                points = to_source(rectangle(cell["bbox"]))
                cells.append(element(
                    "text", points, reading.get("raw_text", ""), "td", row=cell["row"], column=cell["column"],
                    row_span=cell["row_span"], column_span=cell["column_span"], header=False,
                    geometry_source="opencv_ruled_grid",
                    spatial_ocr_readings=reading.get("reading_count", 0),
                    cell_text_unresolved=ocr_mapping is None,
                ))
            table_boxes = [cell["bbox"] for cell in grid["cells"]]
            points = [point for box in table_boxes for point in to_source(rectangle(box))]
            blocks = [block for block in result.get("parsing_res_list", ()) if block.get("block_label") == "table"]
            reading_order = blocks[index].get("block_order") if index < len(blocks) else None
            reading = element(
                "table", rectangle(bounding_box(points)) if points else (), label="table",
                raw_html=html, cell_coordinates_complete=True,
                block_order=reading_order,
                geometry_source="opencv_ruled_grid",
                grid_row_count=grid["row_count"], grid_column_count=grid["column_count"],
                model_markup_cell_count=markup_count, model_cell_box_count=len(boxes),
                model_markup_geometry_mismatch=(markup_count != len(grid["cells"])),
                model_geometry_outliers=(box_mapping["outside_boxes"] if box_mapping else []),
                model_geometry_conflict=(box_mapping is None),
                ruled_grid_ocr_conflict=(ocr_mapping is None),
                outside_ocr_reading_indexes=(ocr_mapping["outside_reading_indexes"] if ocr_mapping else []),
            )
            reading["cells"] = cells
            observed.append(reading)
            continue

        # Without independently detected grid lines, bind markup cells only
        # when OCR text and a cell box identify one unique spatial pairing.
        cells = []
        occupied = set()
        box_bounds = [bounding_box(rectangle(box)) for box in boxes]
        used_box_indexes = set()
        for row, tag in enumerate(tags):
            col = 0
            for cell in tag.find_all(["td", "th"], recursive=False):
                while (row, col) in occupied:
                    col += 1
                rows, cols = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
                if not 1 <= rows <= 500 or not 1 <= cols <= 500:
                    raise ValueError("Invalid table span")
                expected = " ".join(cell.get_text().split()).casefold()
                candidates = []
                if expected:
                    for box_index, box in enumerate(box_bounds):
                        if box_index in used_box_indexes or not box:
                            continue
                        x0,y0,x1,y1=box
                        in_box = []
                        for text, polygon in zip(ocr_texts, ocr_polys, strict=True):
                            ocr_box=bounding_box(polygon)
                            if ocr_box and x0-1 <= (ocr_box[0]+ocr_box[2])/2 <= x1+1 \
                                    and y0-1 <= (ocr_box[1]+ocr_box[3])/2 <= y1+1:
                                in_box.append(" ".join(str(text).split()).casefold())
                        if expected == " ".join(" ".join(in_box).split()):
                            candidates.append(box_index)
                points = ()
                if len(candidates) == 1:
                    chosen = candidates[0]
                    used_box_indexes.add(chosen)
                    points = to_source(rectangle(boxes[chosen]))
                cells.append(element("text", points, cell.get_text(), cell.name, row=row, column=col,
                                     row_span=rows, column_span=cols, header=cell.name == "th"))
                occupied.update((y, x) for y in range(row, row+rows) for x in range(col, col+cols))
                col += cols
        coordinates = bool(cells) and all(cell["bbox"] for cell in cells)
        if cells:
            table_boxes = [cell["polygon"] for cell in cells if cell["polygon"]]
            points = [point for polygon in table_boxes for point in polygon]
            blocks = [block for block in result.get("parsing_res_list", ()) if block.get("block_label") == "table"]
            reading_order = blocks[index].get("block_order") if index < len(blocks) else None
            reading = element("table", rectangle(bounding_box(points)) if points else (), label="table",
                              raw_html=html, cell_coordinates_complete=coordinates,
                              block_order=reading_order, ruled_grid_conflict=(grid == []))
            reading["cells"] = cells
            observed.append(reading)
    observed.extend(
        element("text", to_source(polygon), text, "table_crop_ocr", confidence=float(score))
        for text, polygon, score in zip(
            ocr.get("rec_texts", ()), ocr.get("rec_polys", ()), ocr.get("rec_scores", ()), strict=True,
        ) if text.strip()
    )
    return observed


def docling_reader(cache: Path, *, device: str = "cpu", gpu_memory_fraction: float = 0.75):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        AcceleratorDevice, AcceleratorOptions, PdfPipelineOptions, RapidOcrOptions, TableFormerMode,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.types.io import DocumentStream
    from PIL import Image
    import rapidocr
    import torch

    from app.extraction.ruled_table import ruled_cells, split_merged_numeric_boxes, split_mixed_period_headers

    files = (
        "docling-project--docling-layout-heron/model.safetensors",
        "docling-project--docling-layout-heron/config.json",
        "docling-project--docling-layout-heron/preprocessor_config.json",
        "docling-project--docling-models/model_artifacts/tableformer/fast/tableformer_fast.safetensors",
        "docling-project--docling-models/model_artifacts/tableformer/fast/tm_config.json",
    )
    if not all((cache / name).is_file() for name in files):
        raise FileNotFoundError("Approved Docling models are incomplete")
    models = Path(rapidocr.__file__).parent / "models"
    recognition = RapidOcrOptions(
        force_full_page_ocr=True, det_model_path=str(models / "PP-OCRv6_det_small.onnx"),
        cls_model_path=str(models / "ch_ppocr_mobile_v2.0_cls_mobile.onnx"),
        rec_model_path=str(models / "PP-OCRv6_rec_small.onnx"),
    )
    actual_device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"

    def create_converter(selected):
        accelerator = AcceleratorDevice.CUDA if selected == "cuda" else AcceleratorDevice.CPU
        options = PdfPipelineOptions(
            artifacts_path=cache,
            accelerator_options=AcceleratorOptions(num_threads=2, device=accelerator),
            ocr_options=recognition,
        )
        options.table_structure_options.mode = TableFormerMode.FAST
        return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})

    try:
        if actual_device == "cuda":
            torch.cuda.memory.set_per_process_memory_fraction(gpu_memory_fraction, 0)
        converter = create_converter(actual_device)
    except Exception:
        if actual_device != "cuda":
            raise
        actual_device = "cpu"
        converter = create_converter(actual_device)

    def read(image, to_source, *, rotated=False):
        nonlocal converter, actual_device
        # A one-page, in-memory PDF envelope keeps Docling scoped to the verified crop.
        buffer = BytesIO()
        Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(buffer, "PDF", resolution=72)
        buffer.seek(0)
        try:
            conversion = converter.convert(DocumentStream(name="region.pdf", stream=buffer))
        except Exception as exc:
            if actual_device != "cuda" or not is_cuda_runtime_error(exc):
                raise
            del converter
            gc.collect()
            torch.cuda.empty_cache()
            converter = create_converter("cpu")
            actual_device = "cpu"
            buffer.seek(0)
            conversion = converter.convert(DocumentStream(name="region.pdf", stream=buffer))
        if conversion.status.value != "success":
            raise RuntimeError("Docling did not complete the region")
        document = conversion.document
        page_size = document.pages[1].size
        h, w = image.shape[:2]

        def pixel_box(box):
            if box is None:
                return None
            top = box.to_top_left_origin(page_size.height)
            return (top.l*w/page_size.width, top.t*h/page_size.height,
                    top.r*w/page_size.width, top.b*h/page_size.height)

        def points(box):
            return to_source(rectangle(pixels)) if (pixels := pixel_box(box)) is not None else ()

        readings = []
        for table in document.tables:
            reading = element("table", points(table.prov[0].bbox) if table.prov else (),
                              label=table.label.value, reference=table.self_ref,
                              captions=[reference.cref for reference in table.captions],
                              parent=table.parent.cref if table.parent else None)
            reading["cells"] = [
                element("text", points(cell.bbox), cell.text, "table_cell",
                        row=cell.start_row_offset_idx, column=cell.start_col_offset_idx,
                        row_span=cell.row_span, column_span=cell.col_span,
                        column_header=cell.column_header, row_header=cell.row_header,
                        row_section=cell.row_section)
                for cell in table.data.table_cells
            ]
            if reading["cells"] and len(document.tables) == 1:
                grid = ruled_cells(image, [pixel_box(cell.bbox) for cell in table.data.table_cells])
                if grid == []:
                    reading["attributes"]["ruled_grid_conflict"] = True
                elif grid:
                    for cell, (row, column, row_span, column_span, box) in zip(reading["cells"], grid, strict=True):
                        polygon = to_source(rectangle(box))
                        cell["attributes"].update(ocr_bbox=cell["bbox"], row=row, column=column,
                                                  row_span=row_span, column_span=column_span)
                        cell.update(polygon=polygon, bbox=bounding_box(polygon))
                    vertices = [point for cell in reading["cells"] for point in cell["polygon"]]
                    reading["bbox"] = bounding_box(vertices)
                    reading["polygon"] = rectangle(reading["bbox"])
                    reading["attributes"]["ruled_grid_verified"] = True
                elif rotated:
                    observations = [dict(row=cell.start_row_offset_idx, column=cell.start_col_offset_idx,
                                         row_span=cell.row_span, column_span=cell.col_span,
                                         bbox=pixel_box(cell.bbox), text=cell.text)
                                    for cell in table.data.table_cells]
                    splits = split_merged_numeric_boxes(image, observations)
                    header_splits = split_mixed_period_headers(image, observations)
                    for index in sorted(splits.keys() | header_splits.keys(), reverse=True):
                        original = reading["cells"][index]
                        readings.append({**original, "label": "merged_cell_observation", "supporting": True})
                        row = observations[index]["row"]
                        if index in header_splits:
                            replacement = [element("text", to_source(rectangle(box)), "", "table_cell",
                                                   row=row, column=column, row_span=observations[index]["row_span"],
                                                   column_span=span, column_header=True,
                                                   geometry_source="mixed_period_header_gutter")
                                           for column, span, box in header_splits[index]]
                        else:
                            replacement = [element("text", to_source(rectangle(box)), text, "table_cell",
                                                   row=row, column=column, row_span=1, column_span=1,
                                                   geometry_source="aligned_numeric_gutters")
                                           for column, text, box in splits[index]]
                        reading["cells"][index:index+1] = replacement
            if reading["cells"]:
                readings.append(reading)
        readings.extend(
            element("text", points(item.prov[0].bbox), item.text, item.label.value, reference=item.self_ref,
                    parent=item.parent.cref if item.parent else None)
            for item in document.texts if item.prov and item.text
        )
        read.compute_device = actual_device
        return readings

    read.compute_device = actual_device
    return read


def tesseract_reader(install: Path, *, psm: int = 6):
    if psm not in (6, 7, 11, 13):
        raise ValueError("Unsupported Tesseract segmentation mode")
    import os
    import pytesseract

    executable = install / "tesseract.exe"
    if not executable.is_file() or not (install / "tessdata/eng.traineddata").is_file():
        raise FileNotFoundError("Verified local Tesseract installation is unavailable")
    pytesseract.pytesseract.tesseract_cmd = str(executable)
    os.environ["TESSDATA_PREFIX"] = str(install / "tessdata")

    def read(image, to_source):
        raw = pytesseract.image_to_data(image, lang="eng", config=f"--psm {psm}",
                                        output_type=pytesseract.Output.DICT, timeout=45)
        words = []
        for index, text in enumerate(raw["text"]):
            if not text.strip():
                continue
            x, y, w, h = (raw[key][index] for key in ("left", "top", "width", "height"))
            words.append(element("text", to_source(rectangle((x, y, x+w, y+h))), text, "ocr_word",
                                 confidence=float(raw["conf"][index]), line=raw["line_num"][index],
                                 block=raw["block_num"][index], paragraph=raw["par_num"][index]))
        return words

    return read
