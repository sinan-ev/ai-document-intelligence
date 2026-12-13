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
    visual_region, = [r for r in native.values() if r.visual_outcome == "extracted"]
    chart, = [e for r in native.values() for e in r.elements if e.label == "visual_candidate"]
    assert chart in visual_region.elements
    lines = {e.element_id: e.raw_text for r in native.values() for e in r.elements}
    for found, expected in zip(chart.attributes["verified_bar_rows"], reference[2]["chart_marks"], strict=True):
        assert lines[found["label"]] == expected["category"]
        assert int(lines[found["value"]]) == expected["value"]
        assert found["mark_bbox"] == pytest.approx(expected["mark_bbox"], abs=.01)
    print(f"Routing: {prior} -> { {k: len(v) for k,v in jobs.items()} }; native worker {elapsed:.3f}s")

def test_vector_series_and_diagram_bind_only_observed_geometry(tmp_path):
    import json
    import subprocess
    from pathlib import Path

    python = Path(".venv-paddle/Scripts/python.exe")
    if not python.exists():
        pytest.skip("Paddle worker is unavailable")
    code = """
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path('tests/fixture_generators').resolve()))
from generate_visual_scale_cases import visual_pages
from app.extraction.pdf_adapters import native_reader
import pymupdf as fitz
with fitz.open() as pdf:
    visual_pages(pdf)
    read = native_reader(pdf)
    found = []
    for n, bbox in [(1, [51,152,518,298]), (3,[49,105,506,163])]:
        job = {'page_number':n,'figure_boxes':[bbox],
               'native_regions':[{'id':'region','bbox':bbox,'kind':'chart_or_figure'}]}
        found.append(read(job))
    print(json.dumps(found))
"""
    found = json.loads(subprocess.check_output([str(python), "-B", "-c", code], timeout=60))
    from app.extraction.service import corroborate_visual_text, grounded_visual
    from app.schemas.extracted_pdf import SourceElement

    candidates = []
    for readings in found:
        elements = [SourceElement.model_validate(dict(value, element_id=str(i))) for i, value in enumerate(readings)]
        candidate, = [item for item in elements if item.label == "visual_candidate"]
        corroborate_visual_text(candidate, elements, "page")
        assert grounded_visual(candidate)
        candidates.append(candidate)
        # Missing provenance on a single claimed edge/mark invalidates the entire proof.
        proof = candidate.attributes.get("native_series_geometry") or candidate.attributes["native_arrow_geometry"]
        missing = proof[0].get("label_box") or proof[0]["source_box"]
        corroborate_visual_text(candidate, [x for x in elements if list(x.bbox or ()) != missing], "page")
        assert not grounded_visual(candidate)
    chart, diagram = candidates
    assert chart.attributes["chart"]["columns"][1:] == ["Actual", "Plan"]
    assert chart.attributes["chart"]["rows"] == [["North", "18", "15"], ["Central", "26", "24"], ["South", "21", "28"]]
    assert diagram.attributes["directed_edges"] == [["Received", "Verified"], ["Verified", "Released"]]
