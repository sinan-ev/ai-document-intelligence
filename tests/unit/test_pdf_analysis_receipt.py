import subprocess
from hashlib import sha256
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.core.exceptions import ExtractionError, SecurityError
from app.core.worker_process import _wait_for_progress
from app.extraction.service import bounded_image_count, stage_job_images
from app.preprocessing.render_batches import RenderJournal
from app.preprocessing.service import run_worker
from app.schemas.pdf_analysis import AnalysisOptions, Artifact, PdfAnalysis


def test_missing_physical_page_is_invalid():
    with pytest.raises(ValidationError, match="coverage is incomplete"):
        PdfAnalysis(
            run_id=uuid4(), document_id=uuid4(), sha256="0"*64, status="partial",
            page_count=2, coverage_complete=True, pages=[], duration_ms=0, options=AnalysisOptions(),
        )


def test_invalid_coordinate_mapping_is_rejected():
    with pytest.raises(ValidationError, match="not reversible"):
        Artifact(
            name="p1-raw.png", sha256="0"*64, size_bytes=1, width=20, height=20,
            source_to_image=(1, 0, 0, 1, 5, 0), image_to_source=(1, 0, 0, 1, 0, 0),
            operations=["render"],
        )


def test_staging_only_removes_finished_batch_copies(tmp_path):
    analysis, worker = tmp_path / "analysis", tmp_path / "worker"
    analysis.mkdir()
    worker.mkdir()
    name = "p2-r1-crop.png"
    data = b"synthetic checked crop data"
    src = analysis / name
    src.write_bytes(data)
    image = {"name": name, "size_bytes": len(data), "sha256": sha256(data).hexdigest()}
    jobs = [{"artifact": image}, {"artifact": image}, {"artifact": {**image, "name": "p3-raw.png"}}]
    assert bounded_image_count(jobs, len(data)) == 2
    with pytest.raises(RuntimeError, match="worker stopped"):
        with stage_job_images(worker, analysis, jobs[:2]):
            assert [path.name for path in worker.iterdir()] == [name]
            assert (worker / name).read_bytes() == data
            raise RuntimeError("worker stopped")
    assert not list(worker.iterdir())
    assert src.read_bytes() == data


def test_corrupt_batch_artifact_blocks_recovery_before_orphan_cleanup(tmp_path):
    document = uuid4()
    request = {"document_id": str(document), "sha256": "0" * 64}
    journal = RenderJournal(tmp_path, request)
    name = "p1-raw.png"
    data = b"checked worker artifact"
    first = tmp_path / name
    first.write_bytes(data)
    page = {"page_index": 0, "page_number": 1, "page_id": f"{document.hex}:1", "status": "analyzed",
            "duration_ms": 1, "artifacts": [
                {"name": name, "size_bytes": len(data), "sha256": sha256(data).hexdigest(), "width": 1, "height": 1,
                 "source_to_image": [1, 0, 0, 1, 0, 0], "image_to_source": [1, 0, 0, 1, 0, 0],
                 "operations": ["test"]},
            ]}
    journal.save(1, [page])
    orphan = tmp_path / "p2-raw.png"
    orphan.write_bytes(b"uncommitted")
    first.write_bytes(b"tampered")
    with pytest.raises(SecurityError):
        journal.load(2, 1024, 2048)
    assert orphan.exists()
    first.write_bytes(data)
    verified, batches, retained = journal.load(2, 1024, 2048)
    assert verified[0]["page_number"] == batches[0]["first_page"] == 1
    assert retained == len(data) and first.exists() and not orphan.exists()


def test_pdf_worker_timeout_is_sanitized(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "private-test-value")

    def timeout(command, env, stage, request, timeout, **options):
        assert "GROQ_API_KEY" not in env
        assert stage == tmp_path and timeout == 1
        assert options["total_timeout"] == 1800
        raise subprocess.TimeoutExpired(command, 1, stderr=b"private PDF diagnostics")

    monkeypatch.setattr("app.preprocessing.service.run_worker_process", timeout)
    with pytest.raises(ExtractionError, match="^pdf_worker_timeout$"):
        run_worker(tmp_path, {}, 1)


@pytest.mark.parametrize("pages, total, finishes", [
    ([0, 1, 2, 3], 10, True),
    ([0, 0, 0, 0], 10, False),
    ([0, 1, 2, 3], 3, False),
])
def test_pdf_watchdog_requires_progress_and_keeps_a_total_deadline(pages, total, finishes):
    tick = 0

    class Worker:
        def communicate(self, request, timeout):
            nonlocal tick
            assert request == (b"request" if tick == 0 else None)
            tick += timeout
            if tick < 4:
                raise subprocess.TimeoutExpired("worker", timeout)

    def wait():
        _wait_for_progress(Worker(), "worker", b"request", 2, total,
                           lambda: pages[int(tick)], lambda: tick)

    if finishes:
        wait()
        assert tick == 4
    else:
        with pytest.raises(subprocess.TimeoutExpired):
            wait()
