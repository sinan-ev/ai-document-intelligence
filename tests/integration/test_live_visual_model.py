"""Local visual model verification with authored chart geometry and a scan receipt."""

import json
import os
import subprocess
from io import BytesIO
from pathlib import Path
from uuid import UUID

import pytest

from app.core.config import Settings
from app.extraction.service import PdfExtractionService
from app.ingestion.service import IntakeService
from tests.integration.test_pdf_render_batches import PADDLE

CHARTS = (
    (("Oak", "18"), ("Pine", "32"), ("Birch", "46")),
    (("Amber", "15"), ("Mint", "29"), ("Slate", "43")),
)
GENERATE = """
import json, sys
import pymupdf as fitz

with fitz.open() as doc:
    page = doc.new_page(width=802, height=380)
    for offset, rows in zip((45, 422), json.loads(sys.argv[2])):
        y = 267
        page.draw_line((offset, y), (offset+318, y), width=1)
        for index, (label, value) in enumerate(rows):
            left = offset + 22 + 99*index
            top = y - int(value)*3
            page.draw_rect((left, top, left+58, y), color=None, fill=(.19, .45, .73))
            for text, baseline in ((value, top-5), (label,y+18)):
                width = fitz.get_text_length(text, fontname='hebo', fontsize=17)
                page.insert_text((left+(58-width)/2, baseline), text, fontname='hebo', fontsize=17)
    doc.save(sys.argv[1], deflate=True)
"""


def admit_chart_control(settings, mail, path):
    subprocess.run([str(PADDLE), "-B", "-I", "-c", GENERATE, str(path), json.dumps(CHARTS)],
                   check=True, timeout=90)
    receipt = IntakeService(settings).ingest(BytesIO(mail([(path.read_bytes(), path.name)]).as_bytes()), "visual-model.eml")
    document, = receipt.attachments
    assert receipt.status == "accepted" and document.scan.verdict == "clean"
    return receipt.run_id, document.attachment_id


def test_live_two_charts_with_source_relationships():
    if not (folder := os.environ.get("LIVE_VISUAL_REPLAY_ROOT")):
        pytest.skip("requires an authorized scan-cleared synthetic chart control")
    root = Path(folder).resolve()
    run, doc = map(UUID, json.loads((root / "ids.json").read_text(encoding="utf-8")))
    settings = Settings(_env_file=None, data_dir=root / "runtime", paddle_vl_enabled=True)
    result = PdfExtractionService(settings).extract(run, doc)
    page, = result.pages
    charts = sorted((r for r in page.regions if r.planned_tool == "PaddleOCR-VL"), key=lambda r: r.bbox[0])
    assert len(charts) == len(CHARTS)
    for region, expected in zip(charts, CHARTS, strict=True):
        assert region.visual_outcome == "extracted", [(a.status, a.error) for a in region.attempts]
        candidate, = [e for e in region.elements if e.attributes.get("verified_bar_rows")]
        assert candidate.bbox == region.bbox
        assert {tuple(row) for row in candidate.attributes["chart"]["rows"]} == set(expected)
        assert len(candidate.attributes["verified_bar_rows"]) == len(expected)
        assert all(region.bbox[0] <= p["mark_bbox"][0] < p["mark_bbox"][2] <= region.bbox[2]
                   for p in candidate.attributes["verified_bar_rows"])
