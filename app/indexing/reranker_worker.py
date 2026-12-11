"""Offline BGE Reranker v2 M3 scoring with explicit refusal of oversized pairs."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.fetch_bge_reranker import ASSETS, REVISION


def main():
    import psutil
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    request = json.loads(sys.stdin.buffer.read(32 * 1024**2))
    root = Path(request["model"])
    for name, (size, expected) in ASSETS.items():
        path = root / name
        with path.open("rb") as stream:
            if path.stat().st_size != size or hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Reranker asset integrity failed")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        root, local_files_only=True, trust_remote_code=False, use_safetensors=True).eval()
    ceiling = model.config.max_position_embeddings - model.config.pad_token_id - 1
    batches = []
    with torch.inference_mode():
        for batch in request["batches"]:
            scores, unscored = {}, []
            for row in batch["chunks"]:
                features = tokenizer(batch["query"], row["body"], truncation=False, return_tensors="pt")
                if features.input_ids.shape[1] > ceiling:
                    unscored.append(row["id"])
                    continue
                scores[row["id"]] = model(**features).logits.item()
            batches.append({"scores": scores, "unscored": unscored})
    Path("reranking.json").write_text(json.dumps({
        "revision": REVISION, "batches": batches,
        "duration_ms": (perf_counter() - started) * 1000,
        "peak_working_set_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None),
    }, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
