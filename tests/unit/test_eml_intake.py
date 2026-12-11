from email.message import EmailMessage
from hashlib import sha256
from io import BytesIO
from uuid import UUID

import pytest

import app.ingestion.service as intake_service
from app.core.exceptions import SecurityError
from app.ingestion.service import IntakeService
from app.schemas.intake import IntakeManifest, IntakeStatus, ScanResult, ScanVerdict
from app.storage.intake import open_clean_attachment


def intake(service, message):
    return service.ingest(BytesIO(message.as_bytes()), "submission.eml")


def test_repeat_delivery_reads_existing_receipt(settings, mail, clear_scanner):
    message = mail([(b"safe", "asset.bin")])
    first = intake(IntakeService(settings, clear_scanner), message)
    restarted = IntakeService(settings, clear_scanner)
    assert intake(restarted, message) == first == restarted.status(first.run_id)
    assert clear_scanner.seen == [b"safe"]


def test_declared_type_does_not_override_magic(settings, mail, clear_scanner):
    message = mail([(b"plain synthetic content", "claimed.pdf")])
    attachment, = message.iter_attachments()
    attachment.replace_header("Content-Type", "application/pdf")
    result = intake(IntakeService(settings, clear_scanner), message)
    assert result.attachments[0].detected_type == "text/plain"
    assert manifest_for(settings, result).attachments[0].declared_type == "application/pdf"


def test_forwarded_boundary_preserved_without_inferred_timestamp(settings, mail, clear_scanner):
    message = mail()
    message.set_content("Current\n----- Forwarded message -----\nEarlier text")
    message.add_attachment(b"safe", maintype="application", subtype="octet-stream", filename="asset.bin")
    receipt = intake(IntakeService(settings, clear_scanner), message)
    segments = manifest_for(settings, receipt).conversation_segments
    assert [part["kind"] for part in segments] == ["current", "forwarded_history"]
    assert segments[1]["message_boundary"] == "uncertain"
    assert "Earlier text" in segments[1]["text"]


def test_manifest_write_failure_prevents_publication(settings, mail, clear_scanner, monkeypatch):
    from app.core.exceptions import StorageError

    def fail(*args):
        raise OSError("synthetic write failure")

    monkeypatch.setattr(intake_service, "write_manifest", fail)
    with pytest.raises(StorageError):
        intake(IntakeService(settings, clear_scanner), mail([(b"safe", "asset.bin")]))
    assert not list(settings.originals_dir.glob("*/manifest.json"))


def manifest_for(settings, receipt):
    root = settings.originals_dir if receipt.status == IntakeStatus.ACCEPTED else settings.quarantine_dir
    return IntakeManifest.model_validate_json((root / receipt.run_id.hex / "manifest.json").read_bytes())


def test_valid_intake_preserves_eml_headers_body_and_attachment_bytes(settings, mail, clear_scanner):
    attachment = b"\x00\x80\xffbinary\r\nLF\n\x00"
    message = mail([(attachment, "binary.bin")])
    result = intake(IntakeService(settings, clear_scanner), message)
    assert result.status == IntakeStatus.ACCEPTED
    assert result.email.sha256 == sha256(message.as_bytes()).hexdigest()
    assert result.email.size_bytes == len(message.as_bytes())
    assert (settings.originals_dir / result.run_id.hex / "original.eml").read_bytes() == message.as_bytes()
    assert result.attachments[0].integrity.sha256 == sha256(attachment).hexdigest()
    assert result.attachments[0].scan.verdict == ScanVerdict.CLEAN
    assert result.attachments[0].scan.checked_at is not None
    assert clear_scanner.seen == [attachment]
    with open_clean_attachment(settings.originals_dir, result.run_id, result.attachments[0].attachment_id) as source:
        assert source.read() == attachment
    private = manifest_for(settings, result)
    assert dict(private.headers)["Subject"] == "Synthetic intake test"
    assert "Synthetic email body." in private.mime_parts[1].body_text
    assert private.attachments[0].mime_path == (2,)
    assert "headers" not in result.model_dump() and "display_name" not in result.attachments[0].model_dump()


def test_nested_multipart_and_duplicate_names_keep_separate_assets(settings, mail, clear_scanner):
    message = mail()
    message.add_alternative("<p>Synthetic HTML body.</p>", subtype="html")
    nested = EmailMessage()
    nested.make_related()
    for data in (b"first", b"second"):
        item = EmailMessage()
        item.set_content(data, maintype="application", subtype="octet-stream")
        item.add_header("Content-Disposition", "inline", filename="same.bin")
        nested.attach(item)
    message.make_mixed()
    message.attach(nested)
    result = intake(IntakeService(settings, clear_scanner), message)
    assert result.status == IntakeStatus.ACCEPTED
    private = manifest_for(settings, result)
    assert [item.display_name for item in private.attachments] == ["same.bin", "same.bin"]
    assert [item.mime_path for item in private.attachments] == [(2, 1), (2, 2)]
    assert len({item.attachment_id for item in private.attachments}) == 2
    assert any(item.body_text == "<p>Synthetic HTML body.</p>\r\n" for item in private.mime_parts)
    for item, data in zip(result.attachments, (b"first", b"second"), strict=True):
        with open_clean_attachment(settings.originals_dir, result.run_id, item.attachment_id) as source:
            assert source.read() == data


@pytest.mark.parametrize("raw", [
    b"not a mail file",
    b"From: a@example.test\r\nDate: invalid\r\n\r\nBody",
    b"From: a@example.test\r\nDate: Tue, 10 Mar 2026 11:00:00 +0000\r\n"
    b"Content-Type: multipart/mixed; boundary=missing\r\n\r\nno boundary here",
    b"From: a@example.test\r\nDate: Tue, 10 Mar 2026 11:00:00 +0000\r\n"
    b"Content-Type: application/octet-stream\r\nContent-Transfer-Encoding: base64\r\n\r\na%==",
])
def test_malformed_eml_rejected_and_original_retained(settings, clear_scanner, raw):
    result = IntakeService(settings, clear_scanner).ingest(BytesIO(raw), "bad.eml")
    assert result.status == IntakeStatus.REJECTED
    assert (settings.quarantine_dir / result.run_id.hex / "original.eml").read_bytes() == raw
    assert not settings.originals_dir.exists()
    assert not clear_scanner.seen


@pytest.mark.parametrize("filename", ["../../escape.pdf", "..\\escape.pdf", "C:\\escape.pdf", "file.pdf:ads", "CON.txt"])
def test_unsafe_attachment_names_never_become_paths(settings, mail, clear_scanner, filename):
    result = intake(IntakeService(settings, clear_scanner), mail([(b"private", filename)]))
    assert result.status == IntakeStatus.REJECTED
    assert result.reason == "unsafe_attachment_filename"
    assert not result.attachments and not clear_scanner.seen
    assert {file.name for file in (settings.quarantine_dir / result.run_id.hex).iterdir()} == {
        "original.eml", "manifest.json",
    }


def test_empty_attachment_is_preserved_and_held(settings, mail, clear_scanner):
    result = intake(IntakeService(settings, clear_scanner), mail([(b"", "empty.bin")]))
    item, = result.attachments
    assert result.status == IntakeStatus.HELD and result.reason == "empty_attachment"
    assert item.integrity.size_bytes == 0 and item.integrity.sha256 == sha256(b"").hexdigest()
    assert (settings.quarantine_dir / result.run_id.hex / f"{item.attachment_id.hex}.bin").read_bytes() == b""
    assert not clear_scanner.seen
    with pytest.raises(SecurityError):
        with open_clean_attachment(settings.originals_dir, result.run_id, item.attachment_id):
            pytest.fail("Quarantined attachment crossed the gate")


def test_attached_compound_message_is_held_from_processing(settings, mail, clear_scanner):
    message = mail()
    message.add_attachment(mail(), filename="nested.eml")
    result = intake(IntakeService(settings, clear_scanner), message)
    assert result.status == IntakeStatus.REJECTED
    assert result.reason == "unsupported_compound_attachment"
    assert not clear_scanner.seen


def test_attachment_limit_rejected_before_scan(settings, mail, clear_scanner):
    settings.max_attachment_bytes = 4
    result = intake(IntakeService(settings, clear_scanner), mail([(b"12345", "five.bin")]))
    assert result.status == IntakeStatus.REJECTED and result.reason == "attachment_size_exceeded"
    assert not clear_scanner.seen


@pytest.mark.parametrize(("encoding", "wire", "decoded"), [
    ("binary", b"\x80\xff\r\nraw\n", b"\x80\xff\r\nraw\n"),
    ("8bit", b"\xe9\r\nsecond\n", b"\xe9\r\nsecond\n"),
    ("quoted-printable", b"=00=FF\r\na=\r\nb", b"\x00\xff\r\nab"),
])
def test_wire_encodings_preserve_exact_decoded_bytes(settings, clear_scanner, encoding, wire, decoded):
    raw = (
        b"From: a@example.test\r\nDate: Tue, 10 Mar 2026 11:00:00 +0000\r\n"
        b"Content-Type: application/octet-stream\r\n"
        b"Content-Disposition: attachment; filename=example.bin\r\n"
        b"Content-Transfer-Encoding: " + encoding.encode() + b"\r\n\r\n" + wire
    )
    result = IntakeService(settings, clear_scanner).ingest(BytesIO(raw), "wire.eml")
    assert result.status == IntakeStatus.ACCEPTED
    assert clear_scanner.seen == [decoded]
    assert result.attachments[0].integrity.sha256 == sha256(decoded).hexdigest()


def test_mime_nesting_limit_rejected(settings, mail, clear_scanner):
    settings.max_mime_depth = 1
    result = intake(IntakeService(settings, clear_scanner), mail([(b"12345", "five.bin")]))
    assert result.status == IntakeStatus.REJECTED and result.reason == "mime_limits_exceeded"
    assert not clear_scanner.seen


def test_storage_gate_blocks_pending_and_tampered_bytes(settings, mail, clear_scanner):
    class InspectWhilePending:
        def scan(self, handle, integrity):
            pending, = (entry for entry in settings.quarantine_dir.iterdir() if entry.is_dir())
            asset, = pending.glob("*.bin")
            with pytest.raises(SecurityError):
                with open_clean_attachment(settings.originals_dir, UUID(pending.name), UUID(asset.stem)):
                    pytest.fail("Pending attachment crossed the gate")
            return clear_scanner.scan(handle, integrity)

    result = intake(IntakeService(settings, InspectWhilePending()), mail([(b"GOOD", "asset.bin")]))
    attachment, = result.attachments
    path = settings.originals_dir / result.run_id.hex / f"{attachment.attachment_id.hex}.bin"
    path.write_bytes(b"EVIL")
    with pytest.raises(SecurityError, match="digest"):
        with open_clean_attachment(settings.originals_dir, result.run_id, attachment.attachment_id):
            pytest.fail("Tampered attachment crossed the gate")


def test_clean_status_without_scanner_evidence_cannot_publish(settings, mail):
    class IncompleteScanner:
        def scan(self, _source, _integrity):
            return ScanResult(verdict=ScanVerdict.CLEAN)

    result = intake(IntakeService(settings, IncompleteScanner()), mail([(b"safe", "asset.bin")]))
    assert result.status == IntakeStatus.HELD
    assert result.reason == "missing_scanner_identity"
    assert not settings.originals_dir.exists()


def test_storage_refusal_holds_even_a_scan_cleared_attachment(settings, mail, clear_scanner, monkeypatch):
    real_write = intake_service.write_artifact

    def blocked_write(path, blocks):
        if path.suffix == ".bin":
            raise OSError(22, "Synthetic filesystem refusal")
        return real_write(path, blocks)

    monkeypatch.setattr(intake_service, "write_artifact", blocked_write)
    message = mail([(b"synthetic safe bytes", "safe.bin")])
    result = intake(IntakeService(settings, clear_scanner), message)
    item, = result.attachments
    assert result.status == IntakeStatus.HELD and result.reason == "attachment_storage_failed"
    assert item.scan.verdict == ScanVerdict.CLEAN and not item.retained_as_file
    assert not settings.originals_dir.exists()
    assert (settings.quarantine_dir / result.run_id.hex / "original.eml").read_bytes() == message.as_bytes()
