import subprocess
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.core.exceptions import ExtractionError
from app.core.worker_process import _wait_for_progress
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
