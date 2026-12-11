"""Stage verified official BGE Reranker v2 M3 assets on the workspace drive."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

if __package__:
    from scripts.fetch_bge_m3_model import fetch_assets
else:
    from fetch_bge_m3_model import fetch_assets

REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
ASSETS = {
    "config.json": (795, "13dcd6c31d9fec9d1d8e158702072f62d7fa7d312a64b9fe057bec9a08cfe41a"),
    "tokenizer_config.json": (1173, "7e4c1cc848840aeccdd763458c18dd525eb0f795c992e00ebe9c28554e7db2d4"),
    "special_tokens_map.json": (964, "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835"),
    "tokenizer.json": (17098273, "69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15"),
    "model.safetensors": (2271071852, "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"),
}

def fetch_weights(root):
    fetch_ranged(root, "BAAI/bge-reranker-v2-m3", REVISION, "model.safetensors", ASSETS["model.safetensors"])


def fetch_ranged(root, repository, revision, name, identity):
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    size, expected = identity
    if path.is_file():
        with path.open("rb") as source:
            if path.stat().st_size != size or file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError("Model weight integrity failed")
        return
    window = 64 * 1024**2
    url = f"https://huggingface.co/{repository}/resolve/{revision}/{name}?download=true"

    def fetch_range(start):
        end = min(start + window, size) - 1
        partial = root / f"range-{start:012d}"
        if partial.exists() and partial.stat().st_size > end - start + 1:
            partial.unlink()
        for _ in range(4):
            offset = start + (partial.stat().st_size if partial.exists() else 0)
            if offset == end + 1:
                return partial
            if offset > end:
                raise ValueError("Invalid reranker partial size")
            request = Request(f"{url}&range={offset}", headers={"Range": f"bytes={offset}-{end}"})
            try:
                with urlopen(request, timeout=45) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                        raise ValueError("Unexpected reranker content range")
                    with partial.open("ab") as output:
                        while block := response.read(1024**2):
                            offset += len(block)
                            if offset > end + 1:
                                raise ValueError("Reranker transfer exceeds requested range")
                            output.write(block)
                if offset == end + 1:
                    print(f"Verified range length at {start}", flush=True)
                    return partial
            except (OSError, HTTPException):
                continue
        raise OSError("Reranker range transfer incomplete. Rerun to resume.")

    with ThreadPoolExecutor(max_workers=12) as pool:
        ranges = list(pool.map(fetch_range, range(0, size, window)))
    staged = root / "model.assembly"
    fingerprint = sha256()
    with staged.open("wb") as output:
        for part in ranges:
            with part.open("rb") as source:
                while block := source.read(1024**2):
                    fingerprint.update(block)
                    output.write(block)
    if fingerprint.hexdigest() != expected:
        raise ValueError("Reranker transfer did not match the pinned checksum")
    staged.replace(path)
    for part in ranges:
        part.unlink()
    print(name, size, flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / ".cache/bge-reranker" / REVISION
    fetch_assets(root, "BAAI/bge-reranker-v2-m3", REVISION,
                 {name: identity for name, identity in ASSETS.items() if name != "model.safetensors"})
    fetch_weights(root)
