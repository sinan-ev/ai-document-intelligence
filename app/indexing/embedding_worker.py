"""One sequential, offline FlagEmbedding worker using the exact BGE-M3 source."""

import gc
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.fetch_bge_m3_model import WEIGHTS
from scripts.fetch_bge_m3_tokenizer import FILES, REVISION, verify


def batch_count(lengths, available, cap):
    # Keep longer inputs single and bound padded tokens as host headroom falls.
    token_budget = 2048 if available < 1536 * 1024**2 else 4096 if available < 2560 * 1024**2 else 8192
    return max(1, min(cap, len(lengths), token_budget // lengths[0]))


def encode_batches(encode, lengths, available, cap):
    pending = sorted(lengths, key=lengths.get, reverse=True)
    vectors = {}
    offset = batches = retries = 0
    while offset < len(pending):
        size = batch_count([lengths[text] for text in pending[offset:offset+cap]], available(), cap)
        texts = pending[offset:offset+size]
        try:
            values = encode(texts)
        except (MemoryError, RuntimeError) as exc:
            allocation_failure = isinstance(exc, MemoryError) or any(
                marker in str(exc).lower() for marker in ("out of memory", "can't allocate memory")
            )
            if not allocation_failure or size == 1:
                raise
        else:
            vectors.update(zip(texts, values, strict=True))
            offset += size
            batches += 1
            continue
        cap = max(1, size // 2)
        retries += 1
        gc.collect()
    return vectors, batches, retries


def main():
    from FlagEmbedding import BGEM3FlagModel
    from transformers import AutoTokenizer
    import psutil
    import torch

    request = json.loads(sys.stdin.buffer.read(32*1024**2))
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
    torch.set_num_threads(2)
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

    def encode(texts):
        # FlagEmbedding's convenience API probes the first batch with a discarded
        # forward pass. Use the same normalized dense forward on verified tokens.
        batch = tokenizer(texts, add_special_tokens=True, truncation=False, padding=True, return_tensors="pt")
        with torch.inference_mode():
            result = model.model(batch, return_dense=True, return_sparse=False, return_colbert_vecs=False)
            return result["dense_vecs"].cpu().numpy()

    vectors, batches, retries = encode_batches(
        encode, lengths, lambda: psutil.virtual_memory().available, min(8, max(1, request.get("batch_size", 4))),
    )
    response = {
        "model_revision": REVISION, "duration_ms": (perf_counter()-started)*1000,
        "performance": {"model_init_ms": (initialized-started)*1000, "inference_ms": (perf_counter()-initialized)*1000,
                        "batches": batches, "batch_retries": retries, "items": len(rows), "unique_items": len(lengths), "model_initializations": 1,
                        "asset_verify_ms": asset_verify_ms},
        "peak_working_set_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None),
        "vectors": [dict(id=row["id"], value=vectors[row["body"]].tolist()) for row in rows],
    }
    Path("embeddings.json").write_text(json.dumps(response, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
