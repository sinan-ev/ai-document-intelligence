"""Fingerprint the pinned assets and indexing inference policy."""

from hashlib import sha256
import json

from scripts.fetch_bge_m3_model import WEIGHTS
from scripts.fetch_bge_m3_tokenizer import FILES, REVISION


def fingerprint_for(device: str) -> str:
    if device not in {"cpu", "cuda"}:
        raise ValueError("Unsupported embedding device")
    return sha256(json.dumps(
        [REVISION, FILES, WEIGHTS, f"dense-{device}-fp32-normalized-untruncated-batch1-v1"],
        sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()


MODEL_FINGERPRINT = fingerprint_for("cpu")
GPU_MODEL_FINGERPRINT = fingerprint_for("cuda")
