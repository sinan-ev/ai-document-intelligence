import threading
from concurrent.futures import CancelledError
from hashlib import sha256
from types import SimpleNamespace

import pytest

from app.core.exceptions import SecurityError, StorageError
from app.preprocessing import service
from app.schemas.pdf_analysis import AnalysisOptions


def make_artifacts(root, count=5):
    data = b"synthetic" * (512 * 1024)
    images = []
    digest = sha256(data).hexdigest()
    for index in range(count):
        name = f"p{index+1}-raw.png"
        (root / name).write_bytes(data)
        images.append(SimpleNamespace(name=name, size_bytes=len(data), sha256=digest))
    return SimpleNamespace(options=AnalysisOptions(), pages=[SimpleNamespace(artifacts=images)])


def readers():
    return [thread for thread in threading.enumerate() if thread.name.startswith("artifact-verify")]


def test_ram_drop_drains_parallel_wave_and_falls_back_in_source_order(tmp_path, monkeypatch):
    result = make_artifacts(tmp_path)
    admission = iter([True, False])
    monkeypatch.setattr(service, "verification_headroom", lambda: next(admission))
    real_verify = service.verify_image
    called = []
    barrier = threading.Barrier(2, timeout=5)

    def verify(root, image):
        worker = threading.current_thread().name.startswith("artifact-verify")
        called.append((image.name, worker))
        if worker:
            barrier.wait()
        real_verify(root, image)

    monkeypatch.setattr(service, "verify_image", verify)
    service.verify_images(tmp_path, result, parallel=True)
    assert set(called[:2]) == {("p1-raw.png", True), ("p2-raw.png", True)}
    assert called[2:] == [(f"p{i}-raw.png", False) for i in (3, 4, 5)]
    assert not readers()


@pytest.mark.parametrize("error", [CancelledError, SecurityError])
def test_failed_wave_reaps_threads_and_does_not_schedule_more(tmp_path, monkeypatch, error):
    result = make_artifacts(tmp_path)
    monkeypatch.setattr(service, "verification_headroom", lambda: True)
    real_verify = service.verify_image
    finished = threading.Event()
    called = []
    if error is SecurityError:
        bad = tmp_path / "p1-raw.png"
        with bad.open("r+b") as stream:
            stream.write(b"corrupt!!")

    def verify(root, image):
        called.append(image.name)
        if image.name == "p1-raw.png" and error is CancelledError:
            raise CancelledError()
        if image.name == "p2-raw.png":
            real_verify(root, image)
            finished.set()
        else:
            real_verify(root, image)

    monkeypatch.setattr(service, "verify_image", verify)
    with pytest.raises(error):
        service.verify_images(tmp_path, result, parallel=True)
    assert set(called) <= {"p1-raw.png", "p2-raw.png"}
    assert finished.is_set() == ("p2-raw.png" in called)
    assert not readers()
    monkeypatch.setattr(service, "verify_image", real_verify)
    if error is SecurityError:
        (tmp_path / "p1-raw.png").write_bytes((tmp_path / "p2-raw.png").read_bytes())
    service.verify_images(tmp_path, result, parallel=True)
    assert not readers()


def test_cached_path_does_not_request_parallel_admission(tmp_path, monkeypatch):
    result = make_artifacts(tmp_path, count=2)
    monkeypatch.setattr(service, "verification_headroom", lambda: pytest.fail("unexpected parallel admission"))
    service.verify_images(tmp_path, result)
    assert not readers()


def test_receipt_budget_checked_before_any_parallel_io(tmp_path, monkeypatch):
    result = make_artifacts(tmp_path, count=2)
    result.options = AnalysisOptions(max_artifact_bytes=1024)
    monkeypatch.setattr(service, "verify_image", lambda *_: pytest.fail("out-of-budget artifact opened"))
    with pytest.raises(StorageError, match="budget"):
        service.verify_images(tmp_path, result, parallel=True)
