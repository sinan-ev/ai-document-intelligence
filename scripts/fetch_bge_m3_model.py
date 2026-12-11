"""Stage the exact approved BGE-M3 model on the workspace drive."""

import hashlib
import shutil
import urllib.request
from pathlib import Path

if __package__:
    from scripts.fetch_bge_m3_tokenizer import FILES, REVISION, verify
else:
    from fetch_bge_m3_tokenizer import FILES, REVISION, verify

WEIGHTS = {
    "pytorch_model.bin": (2271145830, "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"),
    "colbert_linear.pt": (2100674, "19bfbae397c2b7524158c919d0e9b19393c5639d098f0a66932c91ed8f5f9abb"),
    "sparse_linear.pt": (3516, "45c93804d2142b8f6d7ec6914ae23a1eee9c6a1d27d83d908a20d2afb3595ad9"),
    "sentencepiece.bpe.model": (5069051, "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"),
}


def fetch(root):
    tokenizer = root / ".cache/bge-m3-tokenizer" / REVISION
    cache = root / ".cache/bge-m3-model" / REVISION
    cache.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        verify(name, (tokenizer / name).read_bytes())
        shutil.copyfile(tokenizer / name, cache / name)
    fetch_assets(cache, "BAAI/bge-m3", REVISION, WEIGHTS)


def fetch_assets(cache, repository, revision, assets):
    cache.mkdir(parents=True, exist_ok=True)
    for name, (size, expected) in assets.items():
        path = cache / name
        pending = path.with_suffix(path.suffix + ".pending")
        if path.exists():
            with path.open("rb") as stream:
                assert path.stat().st_size == size and hashlib.file_digest(stream, "sha256").hexdigest() == expected
            continue
        link = f"https://huggingface.co/{repository}/resolve/{revision}/{name}"
        offset = pending.stat().st_size if pending.exists() else 0
        if offset > size:
            raise ValueError("Invalid partial download size")
        digest = hashlib.sha256()
        if offset:
            with pending.open("rb") as stream:
                while block := stream.read(1024**2):
                    digest.update(block)
        if offset < size:
            request = urllib.request.Request(link, headers={"Range": f"bytes={offset}-"} if offset else {})
            with urllib.request.urlopen(request, timeout=45) as response:
                if offset and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")):
                    raise ValueError("Provider did not honor resume offset")
                with pending.open("ab") as output:
                    while block := response.read(1024**2):
                        offset += len(block)
                        if offset > size:
                            raise ValueError("Model asset exceeds its pinned size")
                        output.write(block)
                        digest.update(block)
        if offset != size or digest.hexdigest() != expected:
            raise ValueError("Pinned model asset integrity check failed")
        pending.replace(path)
        print(name, size, flush=True)


if __name__ == "__main__":
    fetch(Path(__file__).resolve().parents[1])
