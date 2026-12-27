"""Offline BGE Reranker v2 M3 scoring with explicit refusal of oversized pairs."""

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

from scripts.fetch_bge_reranker import ASSETS, REVISION

def report_progress(**data):
    data["timestamp"] = __import__("time").time()
    with Path("reranker-progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(data, allow_nan=False) + "\n")
        stream.flush()


def score_pairs(batches, tokenize, infer, ceiling, available, cap):
    """Score identical query/body pairs once and map results back in candidate order."""
    pairs = {}
    for batch in batches:
        for row in batch["chunks"]:
            pairs.setdefault((batch["query"], row["body"]), None)

    keys = list(pairs)
    report_progress(
        stage="started",
        total_pairs=len(keys),
        tasks=len(batches),
        token_ceiling=ceiling
    )
    forwards = retries = 0
    singleton_scores = set()
    # Bound expanded tokenizer features independently of the request size.
    for start in range(0, len(keys), 32):
        group_started = perf_counter()
        features = {}
        lengths = []
        for pair in keys[start:start+32]:
            tokens = tokenize(*pair)
            lengths.append(len(tokens["input_ids"]))
            if len(tokens["input_ids"]) <= ceiling:
                features[pair] = tokens
        report_progress(
            stage="group_started",
            offset=start,
            total_pairs=len(keys),
            eligible_pairs=len(features),
            minimum_tokens=min(lengths, default=0),
            maximum_tokens=max(lengths, default=0),
            average_tokens=round(sum(lengths)/max(1,len(lengths)),2)
        )
        def score(items):
            scores = infer([features[key] for key in items])
            if len(items) == 1:
                singleton_scores.add(items[0])
            return scores

        scores, count, failed = infer_batches(
            score,
            {key: len(value["input_ids"]) for key, value in features.items()}, available, cap,
        )
        pairs.update(scores)
        forwards += count
        retries += failed
        report_progress(
            stage="group_completed",
            processed_pairs=min(start+32,len(keys)),
            total_pairs=len(keys),
            scored_pairs=sum(value is not None for value in pairs.values()),
            forward_passes=forwards,
            retries=retries,
            elapsed_seconds=round(perf_counter()-group_started,2)
        )

    # Float32 padding can perturb close logits. Score those pairs in the original
    # singleton shape so true ties retain the prior candidate order.
    close = {}
    for batch in batches:
        candidates = [(batch["query"], row["body"]) for row in batch["chunks"]]
        scored = sorted((pairs[key], key) for key in candidates if pairs[key] is not None)
        for (left, first), (right, second) in zip(scored, scored[1:]):
            if first != second and right-left <= 1e-4:
                for key in (first, second):
                    if key not in singleton_scores:
                        close[key] = None
    report_progress(stage="tie_verification", total_pairs=len(close))
    for position, key in enumerate(close, 1):
        pairs[key], = infer([tokenize(*key)])
        forwards += 1
        report_progress(
            stage="tie_progress",
            completed=position,
            total_pairs=len(close)
        )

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
    report_progress(
        stage="complete",
        total_pairs=len(pairs),
        scored_pairs=sum(value is not None for value in pairs.values())
    )
    return output, forwards, retries, len(pairs)


def main():
    import psutil

    request = json.loads(sys.stdin.buffer.read(32 * 1024**2))
    import torch

    requested_device = request.get("compute_device", "cpu")
    if requested_device not in {"cpu", "cuda"}:
        raise ValueError("Invalid reranker device")
    gpu_memory_fraction = float(request.get("gpu_memory_fraction", 0.75))
    device, fallback, free_vram = torch_model_device(
        torch, psutil.virtual_memory().available, requested_device, gpu_memory_fraction)
    request_native_cpu_worker(request, fallback)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    root = Path(request["model"])
    started = perf_counter()
    for name, (size, expected) in ASSETS.items():
        path = root / name
        with path.open("rb") as stream:
            if path.stat().st_size != size or hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Reranker asset integrity failed")
    asset_verify_ms = (perf_counter() - started) * 1000
    physical_cores = psutil.cpu_count(logical=False) or 4
    torch.set_num_threads(min(6, max(2, physical_cores)))
    torch.set_num_interop_threads(1)
    if device == "cuda":
        fallback = torch_host_pressure(psutil.virtual_memory().available)
        if fallback is not None:
            request_native_cpu_worker(request, fallback)
            device = "cpu"
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    def load_model(selected):
        loaded = AutoModelForSequenceClassification.from_pretrained(
            root, local_files_only=True, trust_remote_code=False, use_safetensors=True).eval()
        if selected == "cuda":
            loaded.to("cuda:0")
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
    initialized = perf_counter()
    ceiling = model.config.max_position_embeddings - model.config.pad_token_id - 1
    inference_ms = inference_cpu_ms = 0.0

    def tokenize(query, body):
        return tokenizer(query, body, truncation=False, verbose=False)

    def infer(features):
        nonlocal inference_ms, inference_cpu_ms
        inputs = tokenizer.pad(features, padding=True, return_tensors="pt")
        if device == "cuda":
            inputs = {name: tensor.to("cuda:0") for name, tensor in inputs.items()}
        then, cpu = perf_counter(), process_time()
        with torch.inference_mode():
            values = model(**inputs).logits.reshape(-1).tolist()
        inference_ms += (perf_counter() - then) * 1000
        inference_cpu_ms += (process_time() - cpu) * 1000
        return values

    def available():
        return torch_batch_headroom(torch, psutil.virtual_memory().available, device)

    try:
        batches, forward_passes, retries, unique = score_pairs(
            request["batches"], tokenize, infer, ceiling, available,
            min(8, max(1, request.get("batch_size", 8))),
        )
    except Exception as exc:
        if device != "cuda" or not is_cuda_runtime_error(exc):
            raise
        batches = None
    if batches is None:
        import gc
        model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        device = "cpu"
        fallback = "cuda_inference_failed"
        batches, forward_passes, retries, unique = score_pairs(
            request["batches"], tokenize, infer, ceiling, available,
            min(8, max(1, request.get("batch_size", 8))),
        )
    Path("reranking.json").write_text(json.dumps({
        "revision": REVISION, "batches": batches,
        "duration_ms": (perf_counter() - started) * 1000,
        "performance": {"model_init_ms": (initialized-started)*1000, "inference_ms": inference_ms,
                        "inference_cpu_ms": inference_cpu_ms,
                        "compute_device": device,
                        "batches": forward_passes, "batch_retries": retries, "unique_items": unique,
                        "items": sum(len(batch["chunks"]) for batch in request["batches"]),
                        "model_initializations": 1, "asset_verify_ms": asset_verify_ms},
        **torch_model_resources(torch, psutil, requested_device, device, fallback, free_vram),
    }, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
