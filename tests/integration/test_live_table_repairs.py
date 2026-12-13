"""Installed table models against public, authored, scan-cleared table coordinates."""

import os
import json
import subprocess
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from time import perf_counter
from uuid import UUID

import pytest

from app.extraction import service
from app.core.config import Settings
from app.ingestion.service import IntakeService
from app.preprocessing.service import PdfAnalysisService
from app.storage.document import admit_snapshot
from tests.integration.test_pdf_render_batches import PADDLE


TABLE_VALUES = (("Operations", "1,234.50", "1,580.75"), ("Other costs", "-24.50", "-18.25"))
GENERATE = """
import sys
import pymupdf as fitz

with fitz.open() as source, fitz.open() as scanned:
    for number in range(3):
        complex_table = number > 0
        p = source.new_page(width=612, height=435)
        p.insert_text((52,75), 'GBP millions', fontsize=16)
        xs = (48, 252, 402, 552)
        ys = (105, 153, 201, 249, 297) if complex_table else (105, 153, 201, 249)
        for i, y in enumerate(ys):
            p.draw_line((xs[1] if complex_table and i == 1 else xs[0],y),(xs[-1],y), width=1.4)
        for i, x in enumerate(xs):
            p.draw_line((x,ys[1] if complex_table and i == 2 else ys[0]),(x,ys[-1]), width=1.4)
        p.insert_text((65,157 if complex_table else 135), 'Metric', fontsize=16)
        if complex_table:
            p.insert_text((337,135), 'GBP millions', fontsize=16)
        for x, year in zip(xs[1:], ('FY 2024','FY 2025')):
            p.insert_text((x+34,183 if complex_table else 135),year,fontsize=16)
        for row, values in enumerate((('Operations','1,234.50','1,580.75'),('Other costs','-24.50','-18.25'))):
            for column, value in enumerate(values):
                p.insert_text((xs[column]+17, (183 if complex_table else 135)+48*(row+1)), value,fontsize=16)
        raster = p.get_pixmap(matrix=fitz.Matrix(2,2), alpha=False)
        embedded = scanned.new_page(width=p.rect.width,height=p.rect.height)
        embedded.insert_image(embedded.rect,pixmap=raster)
        if number == 2:
            embedded.set_rotation(90)
    scanned.save(sys.argv[1],deflate=True)
"""


def admit_tables(settings, mail, path):
    subprocess.run([str(PADDLE), "-B", "-I", "-c", GENERATE, str(path)], check=True, timeout=90)
    receipt = IntakeService(settings).ingest(BytesIO(mail([(path.read_bytes(), path.name)]).as_bytes()), "table-control.eml")
    attachment, = receipt.attachments
    assert receipt.status == "accepted" and attachment.scan.verdict == "clean"
    return receipt.run_id, attachment.attachment_id


def test_table_worker_retains_ocr_without_serializing_exception_details():
    program = """
import json, sys
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
from app.extraction.pdf_adapters import paddle_tables
from app.extraction.pdf_worker import inference_diagnostic

class NoTable:
    def predict(self, image, **kwargs):
        return [SimpleNamespace(json={'res': {'overall_ocr_res': {
            'rec_texts': ['GBP millions'], 'rec_polys': [[[0,0],[90,0],[90,10],[0,10]]], 'rec_scores': [.9],
        }}})]

assert [item['raw_text'] for item in paddle_tables(NoTable(), None, lambda coords: coords)] == ['GBP millions']
try:
    raise KeyError('synthetic secret and path')
except KeyError as error:
    summary = inference_diagnostic(error, 'inference')
assert summary['category'] == 'key' and 'field' not in summary
assert len(summary['sites']) <= 4 and 'secret' not in json.dumps(summary)
"""
    if not PADDLE.is_file():
        pytest.skip("requires the installed Paddle worker")
    subprocess.run([str(PADDLE), "-B", "-I", "-c", program, str(PADDLE.parents[2])], timeout=30, check=True)


@pytest.mark.skipif(os.environ.get("RUN_CLAMAV_RUNTIME_TESTS") != "1" and not os.environ.get("LIVE_TABLE_REPLAY_ROOT"),
                    reason="requires scan-cleared local model tests")
def test_scanned_merged_and_rotated_tables(settings, mail, tmp_path, monkeypatch):
    if replay := os.environ.get("LIVE_TABLE_REPLAY_ROOT"):
        root = Path(replay).resolve()
        identity = json.loads((root / "run.json").read_text(encoding="utf-8"))
        run, document = UUID(identity["run"]), UUID(identity["doc"])
        settings = Settings(_env_file=None, data_dir=root / "runtime", processed_dir="processed-verification",
                            intake_api_key="synthetic-intake-token")
    else:
        run, document = admit_tables(settings, mail, tmp_path / "scanned-tables.pdf")
    analysis = PdfAnalysisService(settings).analyze(run, document)
    _, jobs = service.plan_jobs(analysis)
    assert len(jobs["PP-StructureV3"]) == 3 and analysis.pages[2].rotation == 90
    real_plan = service.plan_jobs

    def narrow_one_scope(*args, **kwargs):
        pages, planned = real_plan(*args, **kwargs)
        for job in planned["PP-StructureV3"]:
            if job["page_number"] == 2:
                # A clipped first pass sees the printed unit declaration but none of the ruled cells.
                job.update(bbox=(45, 50, 156, 89), artifact=job["full_page"]["artifact"])
        return pages, planned

    monkeypatch.setattr(service, "plan_jobs", narrow_one_scope)
    started = perf_counter()
    result = service.PdfExtractionService(settings).extract(run, document)
    assert result.page_count == 3
    elapsed = perf_counter() - started
    for page in result.pages:
        region, = [region for region in page.regions if region.planned_tool == "PP-StructureV3"]
        table, = [e for e in region.elements if e.kind == "table" and not e.supporting]
        assert region.status == "extracted"
        if page.page_number == 2:
            assert region.attempts[0].error == "structured_table_missing"
            assert len(region.attempts) == 2 and region.attempts[-1].tool == "Docling"
            assert table.attributes["ruled_grid_verified"]
        detailed = [(0, 0, 1, 1, "Metric"), (0, 1, 1, 1, "FY 2024"), (0, 2, 1, 1, "FY 2025")]
        start = 1
        if page.page_number > 1:
            detailed = [(0, 0, 2, 1, "Metric"), (0, 1, 1, 2, "GBP millions"),
                        (1, 1, 1, 1, "FY 2024"), (1, 2, 1, 1, "FY 2025")]
            start = 2
        detailed += [(row, col, 1, 1, value) for row, values in enumerate(TABLE_VALUES, start)
                     for col, value in enumerate(values)]
        expected = {(row, col): (rs, cs, value) for row, col, rs, cs, value in detailed}
        assert len(table.cells) == len(expected)
        for cell in table.cells:
            attr = cell.attributes
            row, col = attr["row"], attr["column"]
            rs, cs, value = expected[row, col]
            assert (attr["row_span"], attr["column_span"]) == (rs, cs)
            assert "".join(cell.raw_text.split()) == "".join(value.split())
            a, b, c, d = cell.bbox
            horizontal_edges = (48, 252, 402, 552)
            assert horizontal_edges[col] < (a+c)/2 < horizontal_edges[col+cs]
            assert 105 + 48*row < (b+d)/2 < 105 + 48*(row+rs)
        print("table", page.page_number, len(table.cells),
              [(a.tool, a.status, a.error, round(a.duration_ms), a.peak_working_set_bytes) for a in region.attempts])
    snapshot = admit_snapshot(settings, run, document)
    facts = [record for record in snapshot.records if record["kind"] == "reported_fact"]
    assert len(facts) == 12
    for page in (1, 2, 3):
        readings = [record for record in facts if record["page"] == page]
        assert {record["numeric_value"] for record in readings} == {Decimal(v.replace(",", "")) for row in TABLE_VALUES for v in row[1:]}
        for record in readings:
            attrs = record["payload"]["attributes"]
            assert attrs["currency"] == "GBP" and attrs["reported_scale"] == "millions"
            assert attrs["periods"] == ["FY 2024" if record["payload"]["column"] == 1 else "FY 2025"]
            assert all(record["payload"]["links"][key] for key in ("row_headers", "column_headers", "unit_context"))
    print(f"Table extraction {elapsed:.2f}s and {len(facts)} reported facts with linked units and periods")
