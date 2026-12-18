from types import SimpleNamespace

import numpy as np
import psutil

from app.core.compute import (
    TORCH_GPU_MIN_FREE_BYTES, TORCH_GPU_MIN_HOST_BYTES, is_cuda_runtime_error, torch_batch_headroom,
    torch_model_device,
)
from app.core.config import Settings
from app.extraction import service
from app.extraction.pdf_adapters import paddle_reader
from app.indexing.embedding_identity import GPU_MODEL_FINGERPRINT, MODEL_FINGERPRINT, fingerprint_for
from app.indexing.vector_index import model_device


def test_cpu_remains_default_and_compute_fingerprints_are_distinct():
    assert Settings(_env_file=None).compute_device == "cpu"
    assert MODEL_FINGERPRINT == fingerprint_for("cpu")
    assert GPU_MODEL_FINGERPRINT == fingerprint_for("cuda")
    assert GPU_MODEL_FINGERPRINT != MODEL_FINGERPRINT


def test_extraction_uses_only_configured_supported_gpu_worker(tmp_path, monkeypatch):
    paddle_python = tmp_path / "paddle" / "Scripts" / "python.exe"
    paddle_python.parent.mkdir(parents=True)
    paddle_python.write_bytes(b"test executable path")
    settings = Settings(data_dir=tmp_path / "data", compute_device="cuda", paddle_gpu_python=paddle_python)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=4 * 1024**3))

    selected, root, device = service.extraction_worker_runtime(settings, "PP-StructureV3")
    assert selected == paddle_python and root == paddle_python.parent.parent and device == "cuda"
    dll = root / "Lib" / "site-packages" / "paddle" / "libs"
    dll.mkdir(parents=True)
    env = service.worker_environment(selected, device=device, gpu_memory_fraction=0.6)
    assert env["DOCINTEL_COMPUTE_DEVICE"] == "cuda"
    assert env["FLAGS_fraction_of_gpu_memory_to_use"] == "0.6"
    assert str(dll) in env["PATH"] and "GROQ_API_KEY" not in env
    _, _, native_device = service.extraction_worker_runtime(settings, "PyMuPDF")
    assert native_device == "cpu"

    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=1 * 1024**3))
    _, _, guarded_device = service.extraction_worker_runtime(settings, "PP-StructureV3")
    assert guarded_device == "cpu"


def test_paddle_cuda_oom_retries_same_region_on_cpu(tmp_path, monkeypatch):
    import sys

    model_names = ("PP-OCRv5_mobile_det", "PP-OCRv5_mobile_rec")
    for name in model_names:
        directory = tmp_path / name
        directory.mkdir()
        for filename in ("inference.yml", "inference.json", "inference.pdiparams"):
            (directory / filename).write_text("synthetic", encoding="utf-8")

    paddle = SimpleNamespace(is_compiled_with_cuda=lambda: True)
    paddle.device = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1, empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "paddle", paddle)

    class Engine:
        def __init__(self, **options):
            self.device = options["device"]

        def predict(self, image):
            if self.device != "cpu":
                raise RuntimeError("Out of memory error on GPU 0")
            return [{"rec_texts": ["verified"], "rec_polys": [[(0, 0), (4, 0), (4, 4), (0, 4)]],
                     "rec_scores": [0.99]}]

    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=Engine, PPStructureV3=Engine))
    reader = paddle_reader(tmp_path, tables=False, device="cuda")
    result = reader(np.ones((4, 4, 3), dtype=np.uint8), lambda polygon: polygon)
    assert [row["raw_text"] for row in result] == ["verified"]
    assert reader.compute_device == "cpu"


def test_pdf_worker_passes_selected_device_to_paddle_adapter(tmp_path, monkeypatch):
    from app.extraction import pdf_worker

    captured = {}

    def adapter(cache, *, tables, device):
        captured.update(tables=tables, device=device)
        return lambda image, mapping: []

    monkeypatch.setattr(pdf_worker.adapters, "paddle_reader", adapter)
    monkeypatch.setattr(pdf_worker, "version", lambda package: "synthetic")
    _, version = pdf_worker.run({"tool": "PaddleOCR", "cache": str(tmp_path), "compute_device": "cuda"},
                                __import__("contextlib").ExitStack())
    assert version == "synthetic"
    assert captured == {"tables": False, "device": "cuda"}


def test_cuda_runtime_error_classifier_is_specific():
    assert is_cuda_runtime_error(RuntimeError("CUDA out of memory"))
    assert is_cuda_runtime_error(RuntimeError("CUDNN_STATUS_ALLOC_FAILED"))
    assert not is_cuda_runtime_error(RuntimeError("table markup has conflicting cells"))


def test_torch_gpu_guards_and_padded_batch_headroom(monkeypatch):
    free = TORCH_GPU_MIN_FREE_BYTES - 1
    limits = []
    cuda = SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _: (free, 4 * 1024**3),
                           memory=SimpleNamespace(set_per_process_memory_fraction=lambda fraction, index:
                                                  limits.append((fraction, index))),
                           memory_reserved=lambda _: 1024, memory_allocated=lambda _: 512)
    torch = SimpleNamespace(cuda=cuda)
    assert torch_model_device(torch, TORCH_GPU_MIN_HOST_BYTES - 1, "cuda", .75) == (
        "cpu", "worker_host_ram_below_floor", None)
    monkeypatch.setattr("app.core.compute.windows_commit_bytes", lambda: (1, TORCH_GPU_MIN_HOST_BYTES))
    assert torch_model_device(torch, TORCH_GPU_MIN_HOST_BYTES, "cuda", .75) == (
        "cpu", "worker_system_commit_below_floor", None)
    monkeypatch.setattr("app.core.compute.windows_commit_bytes", lambda: (1, TORCH_GPU_MIN_HOST_BYTES + 1))
    assert torch_model_device(torch, TORCH_GPU_MIN_HOST_BYTES, "cuda", .75) == (
        "cpu", "free_vram_below_floor", free)
    assert not limits
    free += 1
    assert torch_model_device(torch, TORCH_GPU_MIN_HOST_BYTES, "cuda", .75) == ("cuda", None, free)
    assert limits == [(.75, 0)]
    assert torch_batch_headroom(torch, TORCH_GPU_MIN_HOST_BYTES, "cuda") == free + 512
    assert torch_batch_headroom(torch, 1000, "cpu") == 1000


def test_indexing_cuda_requires_isolated_worker_and_ram_budget(tmp_path, monkeypatch):
    import psutil

    worker = tmp_path / "gpu" / "Scripts" / "python.exe"
    worker.parent.mkdir(parents=True)
    worker.write_bytes(b"test executable path")
    settings = Settings(data_dir=tmp_path / "data", compute_device="cuda", torch_gpu_python=worker)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=5 * 1024**3))
    assert model_device(settings) == "cuda"
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=3 * 1024**3))
    assert model_device(settings) == "cpu"
