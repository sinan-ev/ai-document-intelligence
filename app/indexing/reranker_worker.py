"""Offline BGE Reranker v2 M3 scoring with explicit refusal of oversized pairs."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter, process_time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.indexing.model_batches import infer_batches

from scripts.fetch_bge_reranker import ASSETS, REVISION


def score_pairs(batches, tokenize, infer, ceiling, available, cap):
    """Score identical query/body pairs once and map results back in candidate order."""
    pairs = {}
    for batch in batches:
        for row in batch["chunks"]:
            pairs.setdefault((batch["query"], row["body"]), None)

    keys = list(pairs)
    forwards = retries = 0
    # Bound expanded tokenizer features independently of the request size.
    for start in range(0, len(keys), 32):
        features = {}
        for pair in keys[start:start+32]:
            tokens = tokenize(*pair)
            if len(tokens["input_ids"]) <= ceiling:
                features[pair] = tokens
        scores, count, failed = infer_batches(
            lambda items: infer([features[key] for key in items]),
            {key: len(value["input_ids"]) for key, value in features.items()}, available, cap,
        )
        pairs.update(scores)
        forwards += count
        retries += failed

    # Float32 padding can perturb close logits. Score those pairs in the original
    # singleton shape so true ties retain the prior candidate order.
    close = {}
    for batch in batches:
        candidates = [(batch["query"], row["body"]) for row in batch["chunks"]]
        scored = sorted((pairs[key], key) for key in candidates if pairs[key] is not None)
        for (left, first), (right, second) in zip(scored, scored[1:]):
            if first != second and right-left <= 1e-4:
                close[first] = close[second] = None
    for key in close:
        pairs[key], = infer([tokenize(*key)])
        forwards += 1

    output = []
    for batch in batches:
        scores, unscored = {}, []
        for row in batch["chunks"]:
            value = pairs[batch["query"], row["body"]]
            if value is None:
                unscored.append(row["id"])
            else:
                scores[row["id"]] = value
        output.append({"scores": scores, "unscored": unscored})
    return output, forwards, retries, len(pairs)


def main():
    import psutil
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    request = json.loads(sys.stdin.buffer.read(32 * 1024**2))
    root = Path(request["model"])
    started = perf_counter()
    for name, (size, expected) in ASSETS.items():
        path = root / name
        with path.open("rb") as stream:
            if path.stat().st_size != size or hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Reranker asset integrity failed")
    asset_verify_ms = (perf_counter() - started) * 1000
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        root, local_files_only=True, trust_remote_code=False, use_safetensors=True).eval()
    initialized = perf_counter()
    ceiling = model.config.max_position_embeddings - model.config.pad_token_id - 1
    inference_ms = inference_cpu_ms = 0.0

    def tokenize(query, body):
        return tokenizer(query, body, truncation=False, verbose=False)

    def infer(features):
        nonlocal inference_ms, inference_cpu_ms
        inputs = tokenizer.pad(features, padding=True, return_tensors="pt")
        then, cpu = perf_counter(), process_time()
        with torch.inference_mode():
            values = model(**inputs).logits.reshape(-1).tolist()
        inference_ms += (perf_counter() - then) * 1000
        inference_cpu_ms += (process_time() - cpu) * 1000
        return values

    batches, forward_passes, retries, unique = score_pairs(
        request["batches"], tokenize, infer, ceiling, lambda: psutil.virtual_memory().available,
        min(8, max(1, request.get("batch_size", 8))),
    )
    Path("reranking.json").write_text(json.dumps({
        "revision": REVISION, "batches": batches,
        "duration_ms": (perf_counter() - started) * 1000,
        "performance": {"model_init_ms": (initialized-started)*1000, "inference_ms": inference_ms,
                        "inference_cpu_ms": inference_cpu_ms,
                        "batches": forward_passes, "batch_retries": retries, "unique_items": unique,
                        "items": sum(len(batch["chunks"]) for batch in request["batches"]),
                        "model_initializations": 1, "asset_verify_ms": asset_verify_ms},
        "peak_working_set_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None),
    }, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
