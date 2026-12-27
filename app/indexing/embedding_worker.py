"""One sequential, offline FlagEmbedding worker using the exact BGE-M3 source."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter, process_time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.indexing.model_batches import infer_batches
from app.core.compute import (
    is_cuda_runtime_error, request_native_cpu_worker, torch_batch_headroom, torch_host_pressure,
    torch_model_device, torch_model_resources,
)
from app.indexing.embedding_identity import fingerprint_for
from scripts.fetch_bge_m3_model import WEIGHTS
from scripts.fetch_bge_m3_tokenizer import FILES, REVISION, verify

def bulk_cpu_threads(request, resources):
    capacity = resources.cpu_count(logical=False) or 1
    try:
        affinity = getattr(resources.Process(), "cpu_affinity", None)
        if affinity is not None:
            capacity = min(capacity, len(affinity()))
        ample_ram = resources.virtual_memory().available >= 3 * 1024**3
    except (resources.Error, OSError):
        return min(2, capacity)
    if (capacity >= 4 and ample_ram and len(request["chunks"]) >= 32
            and request.get("batch_size", 4) >= 8):
        return 4
    return min(2, capacity)


def main():
    import psutil

    request = json.loads(sys.stdin.buffer.read(32*1024**2))
    cpu_threads = bulk_cpu_threads(request, psutil)
    import torch

    requested_device = request.get("compute_device", "cpu")
    if requested_device not in {"cpu", "cuda"}:
        raise ValueError("Invalid embedding device")
    gpu_memory_fraction = float(request.get("gpu_memory_fraction", 0.75))
    device, fallback, free_vram = torch_model_device(
        torch, psutil.virtual_memory().available, requested_device, gpu_memory_fraction)
    request_native_cpu_worker(request, fallback)
    from FlagEmbedding import BGEM3FlagModel
    root = Path(request["model"])
    if root.name != REVISION:
        raise ValueError("Incorrect model revision")
    started = perf_counter()
    for name in FILES:
        verify(name, (root / name).read_bytes())
    for name, (size, fingerprint) in WEIGHTS.items():
        path = root / name
        with path.open("rb") as asset:
            if path.stat().st_size != size or hashlib.file_digest(asset, "sha256").hexdigest() != fingerprint:
                raise ValueError("BGE-M3 asset verification failed")
    asset_verify_ms = (perf_counter() - started) * 1000
    torch.set_num_threads(cpu_threads)
    torch.set_num_interop_threads(1)
    if device == "cuda":
        fallback = torch_host_pressure(psutil.virtual_memory().available)
        if fallback is not None:
            request_native_cpu_worker(request, fallback)
            device = "cpu"
    rows = request["chunks"]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate embedding input ID")
    window_size = request.get("window_size")
    if window_size is not None and not (type(window_size) is int and 1 <= window_size <= 32
                                        and type(request["batch_size"]) is int
                                        and request["batch_size"] in ({1, 2, 4} if requested_device == "cpu" else {1})):
        raise ValueError("Invalid indexing window")
    started = perf_counter()
    def load_model(selected):
        loaded = BGEM3FlagModel(str(root), devices="cuda:0" if selected == "cuda" else "cpu",
                                use_fp16=False, normalize_embeddings=True, trust_remote_code=False)
        if selected == "cuda":
            loaded.model.to("cuda:0")
        loaded.model.eval()
        return loaded

    try:
        model = load_model(device)
    except Exception as exc:
        if device != "cuda" or not is_cuda_runtime_error(exc):
            raise
        model = None
    if model is None:
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        device = "cpu"
        fallback = "cuda_model_load_failed"
        model = load_model(device)
    tokenizer = model.tokenizer
    initialized = perf_counter()

    def encode(texts):
        # FlagEmbedding's convenience API probes the first batch with a discarded
        # forward pass. Use the same normalized dense forward on verified tokens.
        batch = tokenizer(texts, add_special_tokens=True, truncation=False, padding=True, return_tensors="pt")
        if device == "cuda":
            batch = {name: tensor.to("cuda:0") for name, tensor in batch.items()}
        with torch.inference_mode():
            result = model.model(batch, return_dense=True, return_sparse=False, return_colbert_vecs=False)
            return result["dense_vecs"].cpu().numpy()

    def available():
        return torch_batch_headroom(torch, psutil.virtual_memory().available, device)

    step = window_size or max(1, len(rows))
    for number, offset in enumerate(range(0, max(1, len(rows)), step)):
        window = rows[offset:offset + step]
        lengths = {}
        for row in window:
            body = row["body"]
            if window_size is not None and hashlib.sha256(body.encode()).hexdigest() != row["body_sha256"]:
                raise ValueError("Embedding input hash differs")
            if body not in lengths:
                lengths[body] = len(tokenizer.encode(body, add_special_tokens=True, truncation=False, verbose=False))
            count = lengths[body]
            if count != row.get("tokens", count) or not 1 <= count <= 8192:
                raise ValueError("Stored token count does not match the embedding input")
        inference_started, cpu_start = perf_counter(), process_time()
        cap = min(8, max(1, request.get("batch_size", 4)))
        try:
            vectors, batches, retries = infer_batches(
                encode, lengths, available, cap,
            )
        except Exception as exc:
            if device != "cuda" or not is_cuda_runtime_error(exc):
                raise
            vectors = None
        if vectors is None:
            import gc
            model.model.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
            device = "cpu"
            fallback = "cuda_inference_failed"
            vectors, batches, retries = infer_batches(
                encode, lengths, available, cap,
            )
        response = {
            "model_revision": REVISION,
            **torch_model_resources(torch, psutil, requested_device, device, fallback, free_vram),
            "duration_ms": (perf_counter()-inference_started)*1000,
            "performance": {"model_init_ms": (initialized-started)*1000 if number == 0 else 0,
                            "inference_ms": (perf_counter()-inference_started)*1000,
                            "inference_cpu_ms": (process_time()-cpu_start)*1000,
                            "batches": batches, "batch_retries": retries, "cpu_threads": cpu_threads,
                            "items": len(window), "unique_items": len(lengths), "model_initializations": int(number == 0),
                            "asset_verify_ms": asset_verify_ms if number == 0 else 0},
            "vectors": [dict(id=row["id"], value=vectors[row["body"]].tolist()) for row in window],
        }
        if window_size is None:
            response["duration_ms"] = (perf_counter()-started)*1000
            Path("embeddings.json").write_text(json.dumps(response, allow_nan=False), encoding="utf-8")
            continue
        response["model_fingerprint"] = fingerprint_for(device)
        for item, row in zip(response["vectors"], window, strict=True):
            item["input_sha256"] = row["body_sha256"]
        draft = Path(f"window-{number}.pending")
        draft.write_text(json.dumps(response, allow_nan=False), encoding="utf-8")
        draft.rename(Path(f"window-{number}.json"))


if __name__ == "__main__":
    main()
