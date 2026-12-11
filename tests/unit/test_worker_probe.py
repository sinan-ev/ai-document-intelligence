import subprocess

import pytest

from app.extraction.worker_client import WorkerProbeError, probe_worker


@pytest.mark.parametrize("outcome, reason", [
    (subprocess.TimeoutExpired("synthetic", 1), "worker_timeout"),
    (subprocess.CompletedProcess([], 2, b"", b"private diagnostic"), "worker_nonzero_exit"),
    (subprocess.CompletedProcess([], 0, b"invalid JSON", b"private diagnostic"), "worker_invalid_response"),
    (subprocess.CompletedProcess([], 0, b"{}", b""), "worker_invalid_response"),
])
def test_worker_errors_are_sanitized(monkeypatch, outcome, reason):
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-secret")

    def simulate(command, **options):
        assert ".venv-paddle" in command[0]
        assert "GROQ_API_KEY" not in options["env"]
        assert options["timeout"] == 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(subprocess, "run", simulate)
    with pytest.raises(WorkerProbeError, match=f"^{reason}$"):
        probe_worker("paddle", timeout=1)
