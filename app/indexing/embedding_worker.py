"""One sequential, offline FlagEmbedding worker using the exact BGE-M3 source."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.fetch_bge_m3_model import WEIGHTS
from scripts.fetch_bge_m3_tokenizer import FILES, REVISION, verify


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
    lengths = []
    for row in rows:
        encoded = tokenizer.encode(row["body"], add_special_tokens=True, truncation=False, verbose=False)
        if len(encoded) != row.get("tokens", len(encoded)) or not 1 <= len(encoded) <= 8192:
            raise ValueError("Stored token count does not match the embedding input")
        lengths.append(len(encoded))
    started = perf_counter()
    model = BGEM3FlagModel(str(root), devices="cpu", use_fp16=False, normalize_embeddings=True)
    initialized = perf_counter()
    batch_size = 2
    vectors = model.encode([row["body"] for row in rows], batch_size=batch_size, max_length=max(lengths),
                           return_dense=True, return_sparse=False, return_colbert_vecs=False)
    response = {
        "model_revision": REVISION, "duration_ms": (perf_counter()-started)*1000,
        "performance": {"model_init_ms": (initialized-started)*1000, "inference_ms": (perf_counter()-initialized)*1000,
                        "batches": (len(rows)+batch_size-1)//batch_size, "items": len(rows),
                        "asset_verify_ms": asset_verify_ms},
        "peak_working_set_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None),
        "vectors": [dict(id=row["id"], value=vector.tolist()) for row, vector in zip(rows, vectors["dense_vecs"], strict=True)],
    }
    Path("embeddings.json").write_text(json.dumps(response, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
