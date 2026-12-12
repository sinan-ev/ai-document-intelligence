"""Coordinate preservation, attachment scanning and publication."""

import logging
from datetime import datetime, timezone
from email.errors import MessageError
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import monotonic
from typing import BinaryIO
from uuid import NAMESPACE_OID, UUID, uuid4, uuid5

from app.core.config import Settings
from app.core.exceptions import SecurityError, StorageError
from app.core.logging import Event, Stage, log_event
from app.core.performance import measured, record, trace_attempt
from app.ingestion.eml import InvalidEmail, parse_into, valid_filename
from app.ingestion.file_types import mime_detector
from app.schemas.intake import (
    Attachment, Integrity, IntakeManifest, IntakeReceipt, IntakeStatus, ScanResult, ScanVerdict,
)
from app.security.clamav import ClamAV
from app.storage.intake import CHUNK_SIZE, check_path, intake_lock, verified_artifact, write_artifact, write_manifest

logger = logging.getLogger("document_intelligence")


class IntakeService:
    def __init__(self, settings: Settings, scanner: ClamAV | None = None):
        self.settings = settings
        self.scanner = scanner if scanner is not None else ClamAV(
            settings.clamav_host, settings.clamav_port, settings.clamav_timeout_seconds,
            settings.clamav_max_signature_age_hours,
        )

    def quarantine_root(self) -> Path:
        root = self.settings.quarantine_dir
        check_path(root)
        root.mkdir(parents=True, exist_ok=True)
        check_path(root)
        return root

    def ingest(self, source: BinaryIO, filename: str) -> IntakeReceipt:
        with trace_attempt(self.settings.processed_dir, "intake"):
            return self._ingest(source, filename)

    @measured(1, "stage")
    def _ingest(self, source: BinaryIO, filename: str) -> IntakeReceipt:
        if not valid_filename(filename) or not filename.lower().endswith(".eml"):
            raise InvalidEmail("unsafe_eml_filename")
        start = monotonic()
        digest = sha256()
        size = 0
        for block in self._bounded_blocks(source):
            digest.update(block)
            size += len(block)
        source.seek(0)
        run_id = uuid5(NAMESPACE_OID, "eml:" + digest.hexdigest())
        run = self.quarantine_root() / run_id.hex
        try:
            with intake_lock(run.with_suffix(".lock")):
                return self._process(source, filename, run_id, run, Integrity(sha256=digest.hexdigest(), size_bytes=size), start)
        except OSError:
            raise StorageError("Intake is busy or its lock is unavailable") from None

    def _process(self, source, filename, run_id, run, expected, start):
        try:
            existing = self.status(run_id)
            if existing is not None:
                record("checkpoint_hits")
                if existing.email != expected:
                    raise SecurityError("Intake receipt digest mismatch")
                return existing
            integrity = self._stage_original(run, source, expected)
            original = run / "original.eml"
            if integrity != expected:
                raise SecurityError("Upload changed during intake")
            manifest = IntakeManifest(
                run_id=run_id, submitted_name=filename, email=integrity, status=IntakeStatus.HELD,
            )
            self._parse(original, run, manifest)
            if manifest.reason is None:
                self._scan(run, manifest)
            manifest.recorded_at = datetime.now(timezone.utc)

            if manifest.status == IntakeStatus.ACCEPTED:
                destination = self.settings.originals_dir
                check_path(destination)
                destination.mkdir(parents=True, exist_ok=True)
                check_path(destination)
                final = destination / run_id.hex
                write_manifest(run, manifest)
                try:
                    run.rename(final)
                except OSError:
                    manifest.status = IntakeStatus.HELD
                    manifest.reason = "publication_failed"
                    write_manifest(run, manifest)
            else:
                write_manifest(run, manifest)
        except (OSError, StorageError, SecurityError):
            log_event(
                logger, logging.ERROR, event=Event.STAGE_FAILED, stage=Stage.STORAGE,
                run_id=run_id, status=IntakeStatus.HELD, error=StorageError(),
            )
            raise StorageError("Could not complete intake storage") from None

        log_event(
            logger, logging.INFO, event=Event.STAGE_COMPLETED, stage=Stage.INGESTION,
            run_id=run_id, duration_ms=(monotonic() - start) * 1000,
            status=manifest.status, integrity=manifest.email,
        )
        return manifest.receipt()

    def _stage_original(self, run: Path, source: BinaryIO, expected: Integrity) -> Integrity:
        check_path(run)
        if not run.exists():
            run.mkdir()
            return write_artifact(run / "original.eml", self._bounded_blocks(source))

        # An unpublished run has no reusable scan decisions. Retain its artifacts
        # for inspection, then replay only the verified original under the run ID.
        archived = run.with_name(f"{run.name}.interrupted-{uuid4().hex}")
        with verified_artifact(run / "original.eml", expected):
            pass
        run.rename(archived)
        run.mkdir()
        with verified_artifact(archived / "original.eml", expected) as original:
            return write_artifact(run / "original.eml", self._bounded_blocks(original))

    def status(self, run_id: UUID) -> IntakeReceipt | None:
        for root in (self.settings.originals_dir, self.settings.quarantine_dir):
            path = root / run_id.hex / "manifest.json"
            check_path(path)
            try:
                manifest = IntakeManifest.model_validate_json(path.read_bytes())
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                raise StorageError("Intake receipt could not be read") from None
            if manifest.run_id != run_id:
                raise StorageError("Intake receipt identity mismatch")
            receipt = manifest.receipt()
            if root == self.settings.quarantine_dir and receipt.status == IntakeStatus.ACCEPTED:
                continue
            return receipt
        return None

    def history(self, *, offset: int, limit: int) -> dict:
        """List published receipts without opening any original message bytes."""
        candidates = {}
        for root in (self.settings.quarantine_dir, self.settings.originals_dir):
            check_path(root)
            if not root.exists():
                continue
            for directory in root.iterdir():
                try:
                    run_id = UUID(hex=directory.name)
                except ValueError:
                    continue
                if run_id.hex != directory.name:
                    continue
                manifest = directory / "manifest.json"
                check_path(manifest)
                try:
                    candidates[run_id] = manifest.stat().st_mtime
                except (FileNotFoundError, NotADirectoryError):
                    continue
        ordered = sorted(candidates, key=lambda run_id: (candidates[run_id], run_id.hex), reverse=True)
        items = []
        for run_id in ordered[offset:offset + limit]:
            receipt = self.status(run_id)
            if receipt is not None:
                items.append({"run_id": str(run_id), "status": receipt.status,
                              "subject": next(iter(receipt.email_metadata.get("subject", [])), ""),
                              "recorded_at": datetime.fromtimestamp(candidates[run_id], timezone.utc).isoformat()})
        return {"items": items, "more": offset + limit < len(ordered)}

    def _bounded_blocks(self, source: BinaryIO):
        size = 0
        while block := source.read(CHUNK_SIZE):
            size += len(block)
            if size > self.settings.max_email_bytes:
                raise InvalidEmail("email_size_exceeded")
            yield block

    def _parse(self, original: Path, run: Path, manifest: IntakeManifest) -> None:
        def save(data: bytes, name: str | None, path: tuple[int, ...], kind: str) -> Attachment:
            attachment_id = uuid5(manifest.run_id, ".".join(map(str, path)))
            try:
                integrity = write_artifact(run / f"{attachment_id.hex}.bin", [data])
            except OSError as exc:
                # Keep the exact original MIME in quarantine and never retry a denied write.
                reason = (
                    "host_storage_blocked" if getattr(exc, "winerror", None) in {225, 226}
                    else "attachment_storage_failed"
                )
                integrity = Integrity(sha256=sha256(data).hexdigest(), size_bytes=len(data))
                started = monotonic()
                scan = self.scanner.scan(BytesIO(data), integrity)
                scan.duration_ms = (monotonic() - started) * 1000
                return Attachment(
                    attachment_id=attachment_id, integrity=integrity, display_name=name,
                    mime_path=path, declared_type=kind, retained_as_file=False,
                    retention_error=reason,
                    scan=scan,
                )
            return Attachment(
                attachment_id=attachment_id, integrity=integrity, display_name=name,
                mime_path=path, declared_type=kind,
            )

        try:
            with verified_artifact(original, manifest.email) as source:
                parse_into(source, manifest, self.settings, save)
        except InvalidEmail as exc:
            manifest.status = IntakeStatus.REJECTED
            manifest.reason = exc.reason
        except (MessageError, RecursionError, ValueError, AttributeError, IndexError, TypeError):
            manifest.status = IntakeStatus.REJECTED
            manifest.reason = "malformed_eml"

    @measured(2, "stage")
    def _scan(self, run: Path, manifest: IntakeManifest) -> None:
        if not manifest.attachments:
            manifest.reason = "no_attachments"
            return
        for attachment in manifest.attachments:
            start = monotonic()
            file = run / f"{attachment.attachment_id.hex}.bin"
            if attachment.retained_as_file:
                with verified_artifact(file, attachment.integrity) as source:
                    if attachment.integrity.size_bytes:
                        attachment.scan = self.scanner.scan(source, attachment.integrity)
                    else:
                        attachment.scan = ScanResult(
                            verdict=ScanVerdict.UNVERIFIED, reason="empty_attachment",
                        )
            if attachment.scan.verdict == ScanVerdict.CLEAN and attachment.scan.scanner is None:
                attachment.scan = ScanResult(
                    verdict=ScanVerdict.UNVERIFIED, reason="missing_scanner_identity",
                )
            attachment.scan.checked_at = datetime.now(timezone.utc)
            if attachment.scan.duration_ms is None:
                attachment.scan.duration_ms = (monotonic() - start) * 1000
            log_event(
                logger, logging.INFO, event=Event.STAGE_COMPLETED, stage=Stage.SECURITY,
                run_id=manifest.run_id, duration_ms=(monotonic() - start) * 1000,
                status=attachment.scan.verdict, integrity=attachment.integrity,
                attachment_id=attachment.attachment_id,
            )

        failed = next((item.scan for item in manifest.attachments if item.scan.verdict != ScanVerdict.CLEAN), None)
        if failed is not None:
            manifest.reason = failed.reason or "scan_unverified"
            return
        not_retained = next((item for item in manifest.attachments if not item.retained_as_file), None)
        if not_retained is not None:
            manifest.reason = not_retained.retention_error or "attachment_storage_failed"
            return
        for attachment in manifest.attachments:
            with verified_artifact(run / f"{attachment.attachment_id.hex}.bin", attachment.integrity) as source:
                try:
                    detector = mime_detector()
                    attachment.detected_type = detector.from_buffer(source.read(8192))
                except Exception:
                    # libmagic failure admits no bytes and does not expose its diagnostic strings.
                    manifest.reason = "asset_verification_failed"
                    return
        # A run containing unverified bytes cannot be opened via the downstream gate.
        manifest.status = IntakeStatus.ACCEPTED
