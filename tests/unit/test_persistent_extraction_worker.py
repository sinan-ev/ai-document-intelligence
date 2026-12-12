import json
from pathlib import Path
import subprocess

import pytest

from app.core.performance import trace_attempt
from app.extraction import service
from app.extraction.service import PersistentWorkerSession, run_extraction_worker, run_jobs


def _prepare_synthetic_stage(tmp_path: Path, page_count: int = 15):
    python = Path(".venv-paddle/Scripts/python.exe")
    if not python.is_file():
        pytest.skip("Requires the existing PyMuPDF worker.")
    program = f"""
import json, sys
from hashlib import sha256
from pathlib import Path
from uuid import UUID
from tests.fixture_generators.generate_scale_benchmark import make_pdf
from app.preprocessing.pdf_worker import analyze
root = Path(sys.argv[1])
raw, _ = make_pdf({page_count})
digest = sha256(raw).hexdigest()
(root / "source.pdf").write_bytes(raw)
analysis = analyze(raw, dict(run_id=str(UUID(int=1)), document_id=str(UUID(int=2)),
                            sha256=digest, options={{}}, max_pages={page_count}), root)
print(analysis.model_dump_json())
"""
    raw_analysis = subprocess.check_output([str(python), "-B", "-c", program, str(tmp_path)], timeout=60)
    return json.loads(raw_analysis)


def test_persistent_worker_reuses_single_init_and_matches_oneshot(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCINTEL_PERFORMANCE_TRACE", "1")
    analysis = _prepare_synthetic_stage(tmp_path, page_count=15)
    source_hash = analysis["sha256"]
    jobs = [
        dict(key=page["page_id"], region=page["page_id"], page_number=page["page_number"],
             figure_boxes=[], native_regions=[])
        for page in analysis["pages"]
    ]
    baseline = run_extraction_worker("PyMuPDF", tmp_path, jobs, source_hash, 30)

    with trace_attempt(tmp_path, "workflow") as trace:
        reports = run_jobs(tmp_path, {"PyMuPDF": jobs}, source_hash, 30)
    assert len(reports) == 15
    for job in jobs:
        key = job["key"]
        attempt, elements = reports[key]
        expected = baseline["results"][key]
        assert attempt.status == expected["status"]
        assert [e["raw_text"] for e in elements] == [e["raw_text"] for e in expected["elements"]]

    report = json.loads(next((tmp_path / "performance").glob("*.json")).read_text(encoding="utf-8"))
    metrics = report["stages"]["00"]["metrics"]
    assert metrics["persistent_worker_spawns"]["count"] == 1
    assert metrics["PyMuPDF_init_ms"]["count"] == 1
    assert metrics["PyMuPDF_worker_reuses"]["count"] == 1
    assert metrics["worker_launch_attempts"]["count"] == 1


def test_persistent_worker_recycles_on_memory_pressure(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCINTEL_PERFORMANCE_TRACE", "1")
    analysis = _prepare_synthetic_stage(tmp_path, page_count=3)
    source_hash = analysis["sha256"]
    jobs = [
        dict(key=page["page_id"], region=page["page_id"], page_number=page["page_number"],
             figure_boxes=[], native_regions=[])
        for page in analysis["pages"]
    ]

    with trace_attempt(tmp_path, "workflow"):
        # Force recycle after first batch by requiring an impossible available-RAM floor.
        with PersistentWorkerSession("PyMuPDF", tmp_path, source_hash, 30, min_available_bytes=10**14) as worker:
            first = worker.execute(jobs[:1])
            assert worker.process is None
            second = worker.execute(jobs[1:2])
            assert not first["worker_reused"] and first["recycle"]
            assert not second["worker_reused"] and second["recycle"]
            assert worker.process is None

    report = json.loads(next((tmp_path / "performance").glob("*.json")).read_text(encoding="utf-8"))
    metrics = report["stages"]["00"]["metrics"]
    assert metrics["persistent_worker_spawns"]["count"] == 2
    assert metrics["worker_memory_recycles"]["count"] == 2


def test_persistent_worker_isolates_timeout_and_recovers(tmp_path):
    analysis = _prepare_synthetic_stage(tmp_path, page_count=2)
    source_hash = analysis["sha256"]
    jobs = [
        dict(key=page["page_id"], region=page["page_id"], page_number=page["page_number"],
             figure_boxes=[], native_regions=[])
        for page in analysis["pages"]
    ]
    with PersistentWorkerSession("PyMuPDF", tmp_path, source_hash, 30) as worker:
        # Force first batch to time out at 1 ns, then recover on second batch with 30s timeout.
        worker.timeout = 1e-6
        with pytest.raises(service.ExtractionError, match="^extraction_worker_timeout$"):
            worker.execute(jobs[:1])
        assert worker.process is None
        worker.timeout = 30
        recovered = worker.execute(jobs[1:2])
        assert recovered["results"][jobs[1]["key"]]["status"] == "extracted"
