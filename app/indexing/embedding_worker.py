"""One sequential, offline FlagEmbedding worker using the exact BGE-M3 source."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter, process_time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.indexing.model_batches import infer_batches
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
    from FlagEmbedding import BGEM3FlagModel
    from transformers import AutoTokenizer
    import torch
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
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    rows = request["chunks"]
    lengths = {}
    ids = set()
    for row in rows:
        if row["id"] in ids:
            raise ValueError("Duplicate embedding input ID")
        ids.add(row["id"])
        body = row["body"]
        if body not in lengths:
            lengths[body] = len(tokenizer.encode(body, add_special_tokens=True, truncation=False, verbose=False))
        count = lengths[body]
        if count != row.get("tokens", count) or not 1 <= count <= 8192:
            raise ValueError("Stored token count does not match the embedding input")
    started = perf_counter()
    model = BGEM3FlagModel(str(root), devices="cpu", use_fp16=False, normalize_embeddings=True)
    model.model.eval()
    initialized = perf_counter()
    cpu_start = process_time()

    def encode(texts):
        # FlagEmbedding's convenience API probes the first batch with a discarded
        # forward pass. Use the same normalized dense forward on verified tokens.
        batch = tokenizer(texts, add_special_tokens=True, truncation=False, padding=True, return_tensors="pt")
        with torch.inference_mode():
            result = model.model(batch, return_dense=True, return_sparse=False, return_colbert_vecs=False)
            return result["dense_vecs"].cpu().numpy()

    vectors, batches, retries = infer_batches(
        encode, lengths, lambda: psutil.virtual_memory().available, min(8, max(1, request.get("batch_size", 4))),
    )
    response = {
        "model_revision": REVISION, "duration_ms": (perf_counter()-started)*1000,
        "performance": {"model_init_ms": (initialized-started)*1000, "inference_ms": (perf_counter()-initialized)*1000, "inference_cpu_ms": (process_time()-cpu_start)*1000,
                        "batches": batches, "batch_retries": retries, "cpu_threads": cpu_threads, "items": len(rows), "unique_items": len(lengths), "model_initializations": 1,
                        "asset_verify_ms": asset_verify_ms},
        "peak_working_set_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None),
        "vectors": [dict(id=row["id"], value=vectors[row["body"]].tolist()) for row in rows],
    }
    Path("embeddings.json").write_text(json.dumps(response, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
