"""Compare Phase 5 crop routing against the previous route on a generated PDF."""

import argparse
import json
import os
import subprocess
from functools import partial
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from app.core.config import PROJECT_ROOT, Settings
from app.core.performance import trace_attempt
from app.extraction import service
from app.ingestion.service import IntakeService
from app.preprocessing.service import PdfAnalysisService
from tests.fixture_generators.prepare_step04_cases import mail, raster_table

# Author and render only fresh synthetic content in the existing PDF environment.
AUTHOR = """
import sys
import pymupdf as fitz
from tests.fixture_generators.generate_pdf_analysis_cases import add_page, raster
from tests.fixture_generators.generate_scale_benchmark import make_pdf

with fitz.open() as pdf:
    mixed = pdf.new_page(width=900, height=1200)
    mixed.insert_text((50, 65), "Warehouse inventory attachment", fontsize=16)
    mixed.insert_image(fitz.Rect(85, 180, 385, 540), stream=raster())
    mixed.set_cropbox(fitz.Rect(20, 40, 870, 1150))
    mixed.set_rotation(90)
    with fitz.open(stream=sys.stdin.buffer.read(), filetype="pdf") as table:
        table[0].set_rotation(270)
        pdf.insert_pdf(table)
    with fitz.open(stream=make_pdf(3)[0], filetype="pdf") as charts:
        pdf.insert_pdf(charts, from_page=2, to_page=2)
    add_page(pdf, "scan")
    sys.stdout.buffer.write(pdf.tobytes(deflate=True, garbage=4, no_new_id=True))
"""


def run(root, *, crops):
    raw = subprocess.check_output(
        [str(PROJECT_ROOT / ".venv-paddle/Scripts/python.exe"), "-B", "-c", AUTHOR], input=raster_table(), timeout=60,
    )
    root.mkdir(parents=True, exist_ok=False)
    settings = Settings(_env_file=None, data_dir=root, intake_api_key="synthetic", paddle_vl_enabled=False)
    intake = IntakeService(settings).ingest(BytesIO(mail("region-benchmark", raw)), "synthetic.eml")
    if intake.status != "accepted":
        raise RuntimeError(f"ClamAV admission did not succeed: {intake.status} / {intake.reason}")
    attachment, = intake.attachments
    ids = intake.run_id, attachment.attachment_id
    os.environ["DOCINTEL_PERFORMANCE_TRACE"] = "1"
    with trace_attempt(settings.processed_dir, "synthetic_region_benchmark"):
        with patch.object(service, "plan_jobs", partial(service.plan_jobs, region_crops=crops)):
            result = service.PdfExtractionService(settings).extract(*ids)
    analysis = PdfAnalysisService(settings).analyze(*ids)
    (root / "extraction.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    (root / "analysis.json").write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
    trace_path, = (settings.processed_dir / "performance").glob("*.json")
    trace = json.loads(trace_path.read_bytes())
    metrics = trace["stages"]["04"]["metrics"]
    print(json.dumps({
        "hash": result.sha256, "pages": [page.status for page in result.pages],
        "wall_s": trace["wall_ms"] / 1000, "peak_tree_mib": trace["memory"]["peak_sampled_tree_rss_bytes"] / 2**20,
        "worker_peak_mib": max((a.peak_working_set_bytes or 0 for p in result.pages
                                for r in p.regions for a in r.attempts), default=0) / 2**20,
        "stage04_metrics": {key: data["sum"] for key, data in metrics.items()
                            if key.endswith(("inference_ms", "decode_ms", "verify_ms", "fallback_jobs"))},
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("baseline", "regions"))
    args = parser.parse_args()
    run(args.output.resolve(), crops=args.mode == "regions")
