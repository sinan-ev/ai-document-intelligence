"""Local engine adapters. Raw readings remain separate from Step 05 interpretation."""

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np

from app.extraction.image_geometry import bounding_box, pixel_bounds, rectangle, transformed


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

    return image[y0-dy:y1-dy, x0-dx:x1-dx].copy(), to_source


def paddle_reader(cache: Path, tables: bool):
    from paddleocr import PaddleOCR, PPStructureV3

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
    common = dict(device="cpu", cpu_threads=2, enable_mkldnn=False,
                  use_doc_orientation_classify=False, use_doc_unwarping=False,
                  use_textline_orientation=False, **arguments)
    if tables:
        engine = PPStructureV3(use_region_detection=False, use_formula_recognition=False,
                              use_chart_recognition=False, use_seal_recognition=False,
                              use_table_recognition=True, **common)
        return lambda image, to_source: paddle_tables(engine, image, to_source)
    engine = PaddleOCR(**common)

    def read(image, to_source):
        result, = engine.predict(image)
        return [
            element("text", to_source(polygon), text, "ocr_line", confidence=float(score))
            for text, polygon, score in zip(
                result["rec_texts"], result["rec_polys"], result["rec_scores"], strict=True,
            ) if text.strip()
        ]

    return read


def paddle_tables(engine, image, to_source):
    from bs4 import BeautifulSoup

    result, = engine.predict(image, use_table_orientation_classify=False)
    result = result.json
    result = result.get("res", result)
    observed = []
    for index, table in enumerate(result.get("table_res_list", ())):
        html = table["pred_html"]
        soup = BeautifulSoup(html, "html.parser")
        tags = soup.select("tr")
        boxes = table["cell_box_list"]
        coordinates = len(boxes) == sum(len(row.find_all(["td", "th"], recursive=False)) for row in tags)
        cells = []
        occupied = set()
        for row, tag in enumerate(tags):
            col = 0
            for cell in tag.find_all(["td", "th"], recursive=False):
                while (row, col) in occupied:
                    col += 1
                rows, cols = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
                if not 1 <= rows <= 500 or not 1 <= cols <= 500:
                    raise ValueError("Invalid table span")
                points = to_source(rectangle(boxes[len(cells)])) if coordinates else ()
                cells.append(element("text", points, cell.get_text(), cell.name, row=row, column=col,
                                     row_span=rows, column_span=cols, header=cell.name == "th"))
                occupied.update((y, x) for y in range(row, row+rows) for x in range(col, col+cols))
                col += cols
        if cells:
            table_boxes = [cell["polygon"] for cell in cells if cell["polygon"]]
            points = [point for polygon in table_boxes for point in polygon]
            blocks = [block for block in result.get("parsing_res_list", ()) if block.get("block_label") == "table"]
            reading_order = blocks[index].get("block_order") if index < len(blocks) else None
            reading = element("table", rectangle(bounding_box(points)) if points else (), label="table",
                              raw_html=html, cell_coordinates_complete=coordinates,
                              block_order=reading_order)
            reading["cells"] = cells
            observed.append(reading)
    ocr = result.get("overall_ocr_res", {})
    observed.extend(
        element("text", to_source(polygon), text, "table_crop_ocr", confidence=float(score))
        for text, polygon, score in zip(
            ocr.get("rec_texts", ()), ocr.get("rec_polys", ()), ocr.get("rec_scores", ()), strict=True,
        ) if text.strip()
    )
    return observed


def docling_reader(cache: Path):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        AcceleratorDevice, AcceleratorOptions, PdfPipelineOptions, RapidOcrOptions, TableFormerMode,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.types.io import DocumentStream
    from PIL import Image
    import rapidocr

    from app.extraction.ruled_table import ruled_cells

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
    options = PdfPipelineOptions(
        artifacts_path=cache, accelerator_options=AcceleratorOptions(num_threads=2, device=AcceleratorDevice.CPU),
        ocr_options=recognition,
    )
    options.table_structure_options.mode = TableFormerMode.FAST
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})

    def read(image, to_source):
        # A one-page, in-memory PDF envelope keeps Docling scoped to the verified crop.
        buffer = BytesIO()
        Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(buffer, "PDF", resolution=72)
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
            if reading["cells"]:
                readings.append(reading)
        readings.extend(
            element("text", points(item.prov[0].bbox), item.text, item.label.value, reference=item.self_ref,
                    parent=item.parent.cref if item.parent else None)
            for item in document.texts if item.prov and item.text
        )
        return readings

    return read


def tesseract_reader(install: Path):
    import os
    import pytesseract

    executable = install / "tesseract.exe"
    if not executable.is_file() or not (install / "tessdata/eng.traineddata").is_file():
        raise FileNotFoundError("Verified local Tesseract installation is unavailable")
    pytesseract.pytesseract.tesseract_cmd = str(executable)
    os.environ["TESSDATA_PREFIX"] = str(install / "tessdata")

    def read(image, to_source):
        raw = pytesseract.image_to_data(image, lang="eng", config="--psm 6",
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
