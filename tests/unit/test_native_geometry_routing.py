import json
from pathlib import Path
import subprocess
from time import perf_counter

import pytest

from app.extraction.service import plan_jobs, resolve_native_jobs
from app.schemas.pdf_analysis import PdfAnalysis


def test_native_proofs_prune_only_covered_jobs(tmp_path):
    python = Path(".venv-paddle/Scripts/python.exe")
    if not python.is_file():
        pytest.skip("Requires the existing PyMuPDF worker.")
    author = """
import json, sys
from hashlib import sha256
from pathlib import Path
from uuid import UUID
import pymupdf as fitz
from tests.fixture_generators.generate_scale_benchmark import make_pdf
from app.preprocessing.pdf_worker import analyze
root = Path(sys.argv[1])
raw, truth = make_pdf(6)
with fitz.open(stream=raw, filetype="pdf") as pdf:
    pixmap = pdf[3].get_pixmap(matrix=fitz.Matrix(.5,.5))
    pdf[5].insert_image(fitz.Rect(48,250,400,660), pixmap=pixmap)
    raw = pdf.tobytes()
digest = sha256(raw).hexdigest()
(root / "source.pdf").write_bytes(raw)
analysis = analyze(raw, dict(run_id=str(UUID(int=1)), document_id=str(UUID(int=2)),
                            sha256=digest, options={}, max_pages=6), root)
print(json.dumps([analysis.model_dump(mode="json"), truth]))
"""
    analysis, reference = json.loads(subprocess.check_output(
        [str(python), "-B", "-c", author, str(tmp_path)], timeout=30,
    ))
    analysis = PdfAnalysis.model_validate(analysis)
    pages, jobs = plan_jobs(analysis, enable_visual=True)
    records = {key: value for page in pages.values() for key, value in page.items()}
    prior = {key: len(value) for key, value in jobs.items() if key != "PyMuPDF"}
    start = perf_counter()
    resolve_native_jobs(tmp_path, jobs, records, analysis.sha256, 30)
    elapsed = perf_counter() - start
    assert prior["PP-StructureV3"] == 2 and prior["PaddleOCR-VL"] == 1
    assert not jobs["PP-StructureV3"] and not jobs["PaddleOCR-VL"]
    assert {job["page_number"] for job in jobs["PaddleOCR"]} >= {4, 6}
    assert analysis.pages[4].rotation == 90
    for index in (0, 1):
        table, = [e for r in pages[analysis.pages[index].page_id].values() for e in r.elements if e.kind == "table"]
        for cell in table.cells:
            row, col = cell.attributes["row"], cell.attributes["column"]
            assert cell.raw_text == reference[index]["table_rows"][row][col]
            zone, = [f["zone"] for f in reference[index]["fields"] if f["text"] == cell.raw_text]
            assert zone == cell.attributes["grid_cell_bbox"]
            assert zone[0] <= cell.bbox[0] < cell.bbox[2] <= zone[2]
            assert zone[1] <= cell.bbox[1] < cell.bbox[3] <= zone[3]
    native = pages[analysis.pages[2].page_id]
    chart, = [e for r in native.values() for e in r.elements if e.label == "visual_candidate"]
    lines = {e.element_id: e.raw_text for r in native.values() for e in r.elements}
    for found, expected in zip(chart.attributes["verified_bar_rows"], reference[2]["chart_marks"], strict=True):
        assert lines[found["label"]] == expected["category"]
        assert int(lines[found["value"]]) == expected["value"]
        assert found["mark_bbox"] == pytest.approx(expected["mark_bbox"], abs=.01)
    print(f"Routing: {prior} -> { {k: len(v) for k,v in jobs.items()} }; native worker {elapsed:.3f}s")
