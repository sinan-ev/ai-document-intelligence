"""Publish bounded, checksummed retrieval parts as one atomic checkpoint."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from app.core.exceptions import StorageError
from app.preprocessing.service import read_checked_manifest, stage_manifest


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def write_checkpoint(folder, key, result, part_limit=4 * 1024**2):
    with TemporaryDirectory(prefix=".pending-", dir=folder.parent) as name:
        root = Path(name)
        results = []
        for index, task in enumerate(result["results"]):
            metadata = dict(task)
            for field in ("evidence", "links"):
                items = metadata.pop(field)
                parts, batch, size = [], [], 2

                def save():
                    part = root / f"{index}-{field}-{len(parts)}"
                    part.mkdir()
                    data = b"[" + b",".join(batch) + b"]"
                    stage_manifest(part, data)
                    parts.append(sha256(data).hexdigest())

                for item in items:
                    data = encode(item)
                    if len(data) + 2 > part_limit:
                        raise StorageError("Retrieval item exceeds checkpoint part capacity")
                    extra = len(data) + bool(batch)
                    if size + extra > part_limit:
                        save()
                        batch, size, extra = [], 2, len(data)
                    batch.append(data)
                    size += extra
                if batch:
                    save()
                metadata[field] = parts
            results.append(metadata)
        stage_manifest(root, encode({"key": key, "format": 2, "result": {**result, "results": results}}))
        root.rename(folder)


def read_checkpoint(folder, key, revision):
    checked = json.loads(read_checked_manifest(folder))
    result = checked["result"]
    if checked["key"] != key or result["revision_id"] != revision:
        raise StorageError("Retrieval checkpoint identity mismatch")
    if checked.get("format") == 2:
        for index, task in enumerate(result["results"]):
            for field in ("evidence", "links"):
                items = []
                for part, digest in enumerate(task[field]):
                    data = read_checked_manifest(folder / f"{index}-{field}-{part}")
                    if sha256(data).hexdigest() != digest:
                        raise StorageError("Retrieval part identity mismatch")
                    items.extend(json.loads(data))
                task[field] = items
    return result
