"""Keep MIME artifacts quarantined until a whole intake can be published atomically."""

import os
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

from pydantic import ValidationError

from app.core.exceptions import SecurityError, StorageError
from app.core.performance import measured, record, span
from app.schemas.intake import Attachment, Integrity, IntakeManifest, IntakeStatus, ScanVerdict

CHUNK_SIZE = 64 * 1024


def check_path(path: Path) -> None:
    if path.resolve() != path:
        raise StorageError("Artifact path is redirected")


@contextmanager
def intake_lock(path: Path):
    """An OS lock is released even if the intake process terminates."""
    check_path(path)
    with path.open("a+b") as handle:
        handle.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@measured(None, "artifact_write_and_verify")
def write_artifact(path: Path, blocks: Iterable[bytes]) -> Integrity:
    check_path(path)
    digest = sha256()
    size = 0
    with path.open("xb") as output:
        for block in blocks:
            if output.write(block) != len(block):
                raise StorageError("Artifact write was incomplete")
            digest.update(block)
            size += len(block)
        output.flush()
        os.fsync(output.fileno())
    record("artifact_write_bytes", size)
    integrity = Integrity(sha256=digest.hexdigest(), size_bytes=size)
    with verified_artifact(path, integrity):
        pass
    return integrity


@contextmanager
def verified_artifact(path: Path, integrity: Integrity) -> Iterator[BinaryIO]:
    check_path(path)
    with path.open("rb") as source:
        with span(None, "artifact_read_and_verify"):
            if os.fstat(source.fileno()).st_size != integrity.size_bytes:
                raise SecurityError("Artifact size differs from its receipt")
            digest = sha256()
            while block := source.read(CHUNK_SIZE):
                digest.update(block)
            record("artifact_verified_bytes", integrity.size_bytes)
            if digest.hexdigest() != integrity.sha256:
                raise SecurityError("Artifact digest differs from its receipt")
            source.seek(0)
        yield source


def write_manifest(directory: Path, manifest: IntakeManifest) -> None:
    check_path(directory)
    temporary = directory / "manifest.tmp"
    with temporary.open("x", encoding="utf-8") as output:
        output.write(manifest.model_dump_json())
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(directory / "manifest.json")


@contextmanager
def open_clean_attachment(
    originals: Path, run_id: UUID, attachment_id: UUID,
) -> Iterator[BinaryIO]:
    """Only a committed, scan-cleared artifact may cross this boundary."""
    with open_clean_attachment_receipt(originals, run_id, attachment_id) as (source, _):
        yield source


@contextmanager
def open_clean_attachment_receipt(
    originals: Path, run_id: UUID, attachment_id: UUID,
) -> Iterator[tuple[BinaryIO, Attachment]]:
    """Provide the receipt from the same manifest used to verify the opened bytes."""
    run = originals / run_id.hex
    path = run / "manifest.json"
    try:
        check_path(path)
        manifest = IntakeManifest.model_validate_json(path.read_bytes())
    except (OSError, ValidationError, StorageError):
        raise SecurityError("No published intake receipt") from None
    if manifest.run_id != run_id or manifest.status != IntakeStatus.ACCEPTED:
        raise SecurityError("Intake is not scan-cleared")
    if any(
        item.scan.verdict != ScanVerdict.CLEAN or item.scan.scanner is None or not item.retained_as_file
        for item in manifest.attachments
    ):
        raise SecurityError("Intake has an unverified attachment")
    selected = next((item for item in manifest.attachments if item.attachment_id == attachment_id), None)
    if selected is None:
        raise SecurityError("Attachment is not in the published receipt")
    with verified_artifact(run / f"{attachment_id.hex}.bin", selected.integrity) as source:
        yield source, selected
