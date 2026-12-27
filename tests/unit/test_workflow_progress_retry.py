from pathlib import Path
from uuid import uuid4

import pytest

from app.api import workflow_progress as wp


@pytest.mark.parametrize("failures", [1, 3, 6])
def test_transient_permission_error(tmp_path, monkeypatch, failures):
    run_id = uuid4()
    tracker = wp.WorkflowProgress(tmp_path, run_id, recovery=False)

    original_replace = Path.replace
    attempts = []
    delays = []

    def temporary_failure(self, target):
        attempts.append(self)
        if len(attempts) <= failures:
            raise PermissionError(13, "Simulated temporary file lock")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", temporary_failure)
    monkeypatch.setattr(wp, "sleep", delays.append)

    tracker.activity("extraction")

    saved = wp.read_progress(tmp_path, run_id)

    assert saved["stage"] == "extraction"
    assert len(attempts) == failures + 1
    assert len(delays) == failures
    assert len(set(attempts)) == 1
    assert not list(tracker.directory.glob("*.pending"))


def test_persistent_permission_error(tmp_path, monkeypatch):
    run_id = uuid4()
    tracker = wp.WorkflowProgress(tmp_path, run_id, recovery=False)

    previous = tracker.path.read_bytes()
    attempts = []
    delays = []

    def permanent_failure(self, target):
        attempts.append(self)
        raise PermissionError(13, "Simulated persistent denial")

    monkeypatch.setattr(Path, "replace", permanent_failure)
    monkeypatch.setattr(wp, "sleep", delays.append)

    with pytest.raises(PermissionError):
        tracker.activity("extraction")

    assert len(attempts) == 7
    assert len(delays) == 6
    assert sum(delays) == pytest.approx(2.55)
    assert tracker.path.read_bytes() == previous
    assert len(list(tracker.directory.glob("*.pending"))) == 1


def test_unrelated_os_error_not_retried(tmp_path, monkeypatch):
    run_id = uuid4()
    tracker = wp.WorkflowProgress(tmp_path, run_id, recovery=False)

    previous = tracker.path.read_bytes()
    attempts = []
    delays = []

    def unrelated_failure(self, target):
        attempts.append(self)
        raise OSError(28, "Simulated disk full")

    monkeypatch.setattr(Path, "replace", unrelated_failure)
    monkeypatch.setattr(wp, "sleep", delays.append)

    with pytest.raises(OSError) as error:
        tracker.activity("extraction")

    assert error.value.errno == 28
    assert len(attempts) == 1
    assert not delays
    assert tracker.path.read_bytes() == previous
