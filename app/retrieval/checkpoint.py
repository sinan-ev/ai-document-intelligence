"""Publish bounded, checksummed retrieval parts as one atomic checkpoint."""

from copy import deepcopy
import json
import os
import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from app.core.exceptions import StorageError
from app.preprocessing.service import read_checked_manifest, stage_manifest


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def checkpoint_path(folder):
    path = Path(folder)
    # Published content-addressed part paths can exceed MAX_PATH on Windows.
    if os.name == "nt" and path.is_absolute() and re.fullmatch(r"[A-Za-z]:", path.drive):
        return Path("\\\\?\\" + str(path))
    return path


def write_checkpoint(folder, key, result, part_limit=4 * 1024**2):
    folder = checkpoint_path(folder)
    with TemporaryDirectory(prefix=".pending-", dir=folder.parent) as name:
        root = Path(name)
        results = []
        saved = set()
        for task in result["results"]:
            metadata = dict(task)
            for field in ("evidence", "links"):
                items = metadata.pop(field)
                parts, batch, size = [], [], 2

                def save():
                    data = b"[" + b",".join(batch) + b"]"
                    digest = sha256(data).hexdigest()
                    if digest not in saved:
                        part = root / digest
                        part.mkdir()
                        stage_manifest(part, data)
                        saved.add(digest)
                    parts.append(digest)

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
        stage_manifest(root, encode({"key": key, "format": 3, "result": {**result, "results": results}}))
        root.rename(folder)


def read_checkpoint(folder, key, revision):
    folder = checkpoint_path(folder)
    checked = json.loads(read_checked_manifest(folder))
    result = checked["result"]
    if checked["key"] != key or result["revision_id"] != revision:
        raise StorageError("Retrieval checkpoint identity mismatch")
    version = checked.get("format", 1)
    if version not in (1, 2, 3):
        raise StorageError("Unsupported retrieval checkpoint format")
    if version in (2, 3):
        verified = {}
        for index, task in enumerate(result["results"]):
            for field in ("evidence", "links"):
                items = []
                for part, digest in enumerate(task[field]):
                    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                        raise StorageError("Invalid retrieval part identity")
                    if version == 2:
                        items.extend(json.loads(read_checked_manifest(folder / f"{index}-{field}-{part}", digest)))
                    else:
                        if digest in verified:
                            # Return independent task payloads from the verified request snapshot.
                            items.extend(deepcopy(verified[digest]))
                        else:
                            decoded = json.loads(read_checked_manifest(folder / digest, digest))
                            if not isinstance(decoded, list):
                                raise StorageError("Invalid retrieval part content")
                            verified[digest] = decoded
                            items.extend(decoded)
                task[field] = items
    return result
