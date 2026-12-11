"""Fetch only the pinned official BGE-M3 tokenizer assets, with integrity checks."""

import hashlib
import urllib.request
from pathlib import Path

REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
FILES = {
    "tokenizer.json": "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08",
    "config.json": "e6eda1c72da8f9dc30fdd9b69c73d35af3b7a7ad",
    "tokenizer_config.json": "dc69ac559dcba2694012009aaa108c614541789a",
    "special_tokens_map.json": "b1879d702821e753ffe4245048eee415d54a9385",
}


def verify(name, data):
    expected = FILES[name]
    if len(expected) == 64:
        actual = hashlib.sha256(data).hexdigest()
    else:
        actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if actual != expected:
        raise ValueError(f"Tokenizer integrity failure for {name}")


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = root / name
        if path.is_file():
            verify(name, path.read_bytes())
            continue
        url = f"https://huggingface.co/BAAI/bge-m3/resolve/{REVISION}/{name}"
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read(18_000_000)
        verify(name, data)
        pending = path.with_suffix(".pending")
        pending.write_bytes(data)
        pending.replace(path)
        print(name, len(data))


if __name__ == "__main__":
    fetch(Path(__file__).resolve().parents[1] / ".cache/bge-m3-tokenizer" / REVISION)
