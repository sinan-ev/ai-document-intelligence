import json
from pathlib import Path
import subprocess

import pytest

from app.core.config import PROJECT_ROOT
from app.core.performance import trace_attempt
from app.extraction import service
from app.extraction.checkpoints import BatchCheckpointStore
from app.extraction.service import PersistentWorkerSession, adaptive_batch_size, run_extraction_worker, run_jobs
from app.reconstruction.service import FinancialReviewCheckpoint, PreparedDocumentService


def test_dispatch_round_trips_financial_review_checkpoint(tmp_path, monkeypatch):
    class Worker:
        process = None

        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def run(tool, stage, batch, source_hash, timeout):
        signed_cell = {"kind": "text", "raw_text": "(450)", "bbox": [0, 0, 1, 1]}
        return {"results": {"cell": {"status": "extracted", "duration_ms": 1, "elements": [signed_cell]}},
                "version": "synthetic", "peak_working_set_bytes": 1}

    def unexpected_dispatch(*args):
        pytest.fail("Authenticated financial review should be reused")

    monkeypatch.setattr(service, "PersistentWorkerSession", Worker)
    monkeypatch.setattr(service, "run_extraction_worker", run)
    digest = "a" * 64
    job = {"key": "cell", "bbox": (0, 0, 1, 1), "artifact": {"sha256": digest}}
    options = dict(checkpoint=FinancialReviewCheckpoint(tmp_path, digest), phase="financial-review",
                   model_fps={"Tesseract": "engine"}, model_fp_components={"Tesseract": {"source": digest}})
    first = run_jobs(tmp_path, {"Tesseract": [job]}, digest, 30, **options)
    assert first["cell"][0].status == "extracted"
    assert first["cell"][1][0]["raw_text"] == "(450)"
    monkeypatch.setattr(service, "run_extraction_worker", unexpected_dispatch)
    assert run_jobs(tmp_path, {"Tesseract": [job]}, digest, 30, **options) == first
    moved = {**job, "bbox": (0, 0, 1, 2)}
    assert not options["checkpoint"].load_completed("financial-review", {"Tesseract": [moved]},
                                                    options["model_fps"])["Tesseract"]


def test_reordered_review_crop_reuses_exact_legacy_checkpoint(tmp_path):
    from app.schemas.extracted_pdf import Attempt

    digest = "a" * 64
    bbox = (0, 0, 1, 1)
    legacy = FinancialReviewCheckpoint(tmp_path, digest)
    current = FinancialReviewCheckpoint(tmp_path, digest, derived_crop_keys={"unit"})
    job = {"key": "unit", "bbox": bbox,
           "artifact": {"name": "p1-r3-crop.png", "sha256": digest, "source_to_image": (1, 0, 0, 1, 0, 0)}}
    attempt = Attempt(tool="Tesseract", status="extracted", scope_id="unit", scope_bbox=bbox,
                      input_artifact_sha256=digest, version="synthetic")
    readings = [{"kind": "text", "raw_text": "(450)", "bbox": list(bbox)}]
    legacy.save_batch("review", "Tesseract", [job], {"unit": (attempt, readings)}, "engine")
    reordered = {**job, "artifact": {**job["artifact"], "name": "p1-r1-crop.png"}}
    assert current.fingerprint("review", "Tesseract", job, "engine") == current.fingerprint(
        "review", "Tesseract", reordered, "engine")
    assert current.load_completed("review", {"Tesseract": [reordered]}, {"Tesseract": "engine"}) == {
        "Tesseract": {"unit": (attempt, readings)},
    }
    for artifact in ({**reordered["artifact"], "sha256": "b" * 64},
                     {**reordered["artifact"], "source_to_image": (1, 0, 0, 1, 1, 0)}):
        assert not current.load_completed(
            "review", {"Tesseract": [{**reordered, "artifact": artifact}]}, {"Tesseract": "engine"},
        )["Tesseract"]
    assert not current.load_completed("review", {"Tesseract": [reordered]}, {"Tesseract": "changed"})["Tesseract"]


def test_financial_grid_prioritizes_missing_summary_label_review_with_its_value(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from app.schemas.prepared_document import Unit
    import app.reconstruction.service as reconstruction_service

    def check(kind, index, **extra):
        return {"result": kind, "page": 1, "row_index": index, "unit_id": f"{kind}:{index}", **extra}

    label_box = (0, 20, 100, 35)
    source = Unit(id="source", kind="text", page=1, text="Total net assets", bbox=(10, 22, 72, 32),
                  evidence=["page:region:scope:PaddleOCR:1"])
    fragment = Unit(id="fragment", kind="text", page=1, text="assets", bbox=(52, 22, 72, 32),
                    evidence=["page:region:scope:Tesseract:1"])
    ordinary = check("financial_row_label_review", 1, bbox=(0, 6, 100, 16), candidate_label="Reserves")
    total = check("financial_row_label_review", 2, bbox=label_box)
    value = check("financial_numeric_review", 2, bbox=(101, 20, 130, 35))
    result = SimpleNamespace(units=[source, fragment], checks=[
        {"result": "financial_geometry_candidate", "page": 1}, ordinary, total, value])
    analysis = SimpleNamespace(pages=[object()])
    monkeypatch.setattr(reconstruction_service, "choose_artifact", lambda *a, **kw: SimpleNamespace(
        model_dump=lambda **kwargs: {"name": "page.png"}))
    prepared = PreparedDocumentService(None)
    dispatched = []
    monkeypatch.setattr(prepared, "_review_window", lambda result, analysis, directory, root, work, *args:
                        dispatched.extend(job["key"] for job in work) or {})
    prepared.recheck(result, analysis, tmp_path, tmp_path)
    assert dispatched == [total["unit_id"], value["unit_id"], ordinary["unit_id"]]
    assert "candidate_label" not in total

    dispatched.clear()
    result.units.append(source.model_copy(update={"id": "conflict", "text": "Total liabilities"}))
    prepared.recheck(result, analysis, tmp_path, tmp_path)
    assert dispatched == [ordinary["unit_id"], total["unit_id"], value["unit_id"]]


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


def test_adaptive_batch_sizing_bounds_docling_and_slow_batches():
    assert adaptive_batch_size("Docling", 5, 180, cold=True, last_per_job_ms=None, last_failed=False, available_bytes=None) == 1
    assert adaptive_batch_size("Docling", 5, 240, cold=False, last_per_job_ms=38000, last_failed=False, available_bytes=3 * 1024**3) == 2
    assert adaptive_batch_size("Docling", 5, 240, cold=False, last_per_job_ms=90000, last_failed=False, available_bytes=3 * 1024**3) == 1
    assert adaptive_batch_size("Docling", 5, 240, cold=False, last_per_job_ms=20000, last_failed=False, available_bytes=900 * 1024**2) == 1
    assert adaptive_batch_size("Docling", 5, 240, cold=False, last_per_job_ms=20000, last_failed=True, available_bytes=3 * 1024**3) == 1
    assert adaptive_batch_size("PP-StructureV3", 5, 180, cold=True, last_per_job_ms=None, last_failed=False, available_bytes=None) == 2
    assert adaptive_batch_size("PaddleOCR-VL", 5, 240, cold=False, last_per_job_ms=10000, last_failed=False, available_bytes=8 * 1024**3) == 1


@pytest.mark.parametrize("cap", [1, 3])
def test_dispatch_checkpoints_healthy_ocr_jobs_around_timeout(tmp_path, monkeypatch, cap):
    monkeypatch.setenv("DOCINTEL_PERFORMANCE_TRACE", "1")
    calls = []
    jobs = [{"key": key, "bbox": (0, 0, 1, 1), "artifact": {"sha256": "a" * 64}}
            for key in ("before", "slow", "after", "last")]
    store = BatchCheckpointStore(tmp_path, "revision", "config", {})
    store.prepare()
    fingerprints = {"PaddleOCR": "verified-engine"}
    timeout = True

    class Worker:
        process = None

        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def run(tool, stage, batch, source_hash, deadline):
        active = service._ACTIVE_WORKER_SESSION.get()
        keys = [job["key"] for job in batch]
        warm = active.process is not None
        calls.append((keys, warm))
        if timeout and "slow" in keys:
            active.process = None
            raise service.ExtractionError("extraction_worker_timeout")
        active.process = True
        return {"results": {key: {"status": "blank", "duration_ms": 2.0, "elements": []} for key in keys},
                "version": "synthetic", "peak_working_set_bytes": 1, "worker_reused": warm,
                "initialization_ms": 0.0 if warm else 5.0, "performance": {"inference_ms": 0.0}}

    monkeypatch.setattr(service, "PersistentWorkerSession", Worker)
    monkeypatch.setattr(service, "run_extraction_worker", run)
    options = dict(checkpoint=store, model_fps=fingerprints, ocr_batch_size=cap)
    with trace_attempt(tmp_path, "workflow") as trace:
        reports = run_jobs(tmp_path, {"PaddleOCR": jobs}, "source", 30, **options)
    assert [keys for keys, _ in calls] == (
        [["before"], ["slow"], ["after"], ["last"]] if cap == 1 else
        [["before", "slow", "after"], ["before"], ["slow"], ["after"], ["last"]]
    )
    assert calls[-1] == (["last"], True)
    assert reports["slow"][0].error == "extraction_worker_timeout"
    timings = trace["extraction_job_timings"]
    assert any("timeout_ms" in item for item in timings)
    assert sum(item.get("checkpointed", False) for item in timings) == 3
    assert any(item.get("inference_ms") == 0.0 and item.get("warm") for item in timings)
    assert any(item["retry"] for item in timings) == (cap == 3)
    timeout = False
    calls.clear()
    recovered = run_jobs(tmp_path, {"PaddleOCR": jobs}, "source", 30, **options)
    assert calls == [(["slow"], False)]
    assert {key: result[0].status for key, result in recovered.items()} == {job["key"]: "blank" for job in jobs}
    assert all(recovered[key] == reports[key] for key in ("before", "after", "last"))


def test_persistent_worker_rejects_artifact_tampering_between_batches(tmp_path):
    analysis = _prepare_synthetic_stage(tmp_path, page_count=4)
    # Page 4 in make_pdf(4) is a raster scan with PNG artifacts.
    scan_page = analysis["pages"][3]
    art = next(a for a in scan_page["artifacts"] if a["name"].endswith(("-prepared.png", "-upright.png", "-raw.png")))
    art_copy = dict(art, name="copy-" + art["name"])
    copy_path = tmp_path / art_copy["name"]
    copy_bytes = (tmp_path / art["name"]).read_bytes()
    copy_path.write_bytes(copy_bytes)

    job1 = dict(key="j1", region="r1", page_number=4, bbox=scan_page["source_box"], artifact=art)
    job2 = dict(key="j2", region="r2", page_number=4, bbox=scan_page["source_box"], artifact=art_copy)
    job3 = dict(key="j3", region="r3", page_number=4, bbox=scan_page["source_box"], artifact=art_copy)

    with PersistentWorkerSession("Tesseract", tmp_path, analysis["sha256"], 60) as worker:
        # Batch 1 caches job1, then evicts it from single-entry decoded_cache via job2 (different filename).
        first = worker.execute([job1, job2])
        assert first["results"]["j1"]["status"] in {"extracted", "empty"}
        assert first["results"]["j2"]["status"] in {"extracted", "empty"}

        # Tamper with the most recently cached disk PNG between batches.
        copy_path.write_bytes(bytes([copy_bytes[0] ^ 1]) + copy_bytes[1:])
        tampered = worker.execute([job3])
        assert tampered["results"]["j3"]["status"] == "failed"
        assert tampered["results"]["j3"]["error"] == "region_inference_failed"


def test_paddle_vl_ram_guard_preserved_in_persistent_worker(tmp_path):
    from app.core.config import PROJECT_ROOT

    # Exercise the same worker initialization path at one byte below the guard,
    # regardless of the current host state. The real approved assets are verified.
    program = """
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
from app.extraction import pdf_worker
from app.extraction.visual_vl import MIN_AVAILABLE_BYTES
assert MIN_AVAILABLE_BYTES == 3072 * 1024**2
with patch('psutil.virtual_memory', return_value=SimpleNamespace(available=MIN_AVAILABLE_BYTES-1)):
    with ExitStack() as stack:
        reader, build, _, error, _ = pdf_worker.init_engine(
            {'tool': 'PaddleOCR-VL', 'cache': sys.argv[1]}, stack,
        )
assert reader is None and build is None and error == 'visual_insufficient_available_ram', error
"""
    python = PROJECT_ROOT / ".venv-paddle/Scripts/python.exe"
    cache = PROJECT_ROOT / ".cache/paddle-vl-scale"
    subprocess.run([str(python), "-B", "-c", program, str(cache)], check=True, timeout=60)


def test_persistent_worker_timeout_cleans_up_child_processes(tmp_path, monkeypatch):
    import sys
    import time
    import psutil

    child_pid_file = tmp_path / "grandchild.pid"
    fake_worker = tmp_path / "fake_worker.py"
    fake_worker.write_text(
        "import json, subprocess, sys, time\n"
        "from pathlib import Path\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"Path({str(child_pid_file)!r}).write_text(str(p.pid), encoding='ascii')\n"
        "json.loads(sys.stdin.buffer.readline())\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    session = PersistentWorkerSession("PyMuPDF", tmp_path, "0" * 64, timeout=0.5)
    session.executable = Path(sys.executable)

    def spawn_fake():
        session.process = subprocess.Popen(
            [sys.executable, str(fake_worker)],
            cwd=tmp_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
        )
        from queue import Queue
        from threading import Thread
        session.queue = Queue()
        Thread(target=session._pump_stdout, args=(session.process.stdout, session.queue), daemon=True).start()
        # Exercise timeout cleanup only after the test's process tree exists.
        deadline = time.monotonic() + 10
        while not child_pid_file.exists():
            assert session.process.poll() is None and time.monotonic() < deadline, "Test worker did not start"
            time.sleep(.02)

    monkeypatch.setattr(session, "_spawn", spawn_fake)
    with session:
        with pytest.raises(service.ExtractionError, match="^extraction_worker_timeout$"):
            session.execute([{"key": "k1"}])
        assert session.process is None
        time.sleep(0.2)
        grandchild_pid = int(child_pid_file.read_text(encoding="ascii"))
        assert not psutil.pid_exists(grandchild_pid)


def test_loaded_visual_worker_defers_inference_under_ram_pressure(tmp_path):
    program = """
import json, sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
from app.extraction import pdf_worker

def forbidden(*args):
    raise AssertionError('Inference ran while the worker was under pressure')

with patch.object(pdf_worker, 'process_memory_bytes', return_value=(100, 0)):
    out, _, _, recycle = pdf_worker.execute_batch(
        {'tool': 'PaddleOCR-VL', 'jobs': [{'key':'one'}]}, forbidden, 'test', 0, None,
        decoded_cache={}, worker_reused=True,
    )
assert recycle and out['results']['one']['error'] == 'visual_insufficient_available_ram', out
"""
    python = PROJECT_ROOT / ".venv-paddle/Scripts/python.exe"
    subprocess.run([str(python), "-B", "-I", "-c", program, str(PROJECT_ROOT)], cwd=tmp_path, check=True, timeout=60)
