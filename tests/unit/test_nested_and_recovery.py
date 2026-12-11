from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from base64 import encodebytes
from hashlib import sha256
from io import BytesIO

import pytest

import app.ingestion.service as intake_service
from app.core.exceptions import SecurityError, StorageError
from app.ingestion.service import IntakeService
from app.schemas.intake import IntakeManifest, IntakeStatus
from app.storage.intake import open_clean_attachment


@pytest.fixture
def nested_message(mail):
    inner = mail([(b"first asset", "first.txt"), (b"second asset", "second.txt")]).as_bytes()
    middle = mail()
    middle.add_attachment(inner, maintype="application", subtype="octet-stream", filename="inner.eml")
    middle_wire = middle.as_bytes()
    outer = mail()
    outer.add_attachment(BytesParser(policy=policy.SMTP).parsebytes(middle_wire), filename="forward.eml")
    return outer.as_bytes(), middle_wire, inner


def test_nested_container_and_leaf_bytes(settings, clear_scanner, nested_message):
    outer, middle, inner = nested_message
    receipt = IntakeService(settings, clear_scanner).ingest(BytesIO(outer), "nested.eml")
    assert receipt.status == IntakeStatus.ACCEPTED
    manifest = IntakeManifest.model_validate_json(
        (settings.originals_dir / receipt.run_id.hex / "manifest.json").read_bytes()
    )
    assert [item.mime_path for item in manifest.attachments] == [
        (2,), (2, 1, 2), (2, 1, 2, 1, 2), (2, 1, 2, 1, 3),
    ]
    assert clear_scanner.seen == [middle, inner, b"first asset", b"second asset"]
    assert any(part.message_headers for part in manifest.mime_parts if part.path == (2, 1))
    for item, expected in zip(manifest.attachments, clear_scanner.seen, strict=True):
        assert item.integrity.sha256 == sha256(expected).hexdigest()
        with open_clean_attachment(settings.originals_dir, receipt.run_id, item.attachment_id) as handle:
            assert handle.read() == expected


def test_base64_rfc822_preserves_decoded_container(settings, clear_scanner, mail):
    original = mail([(b"synthetic", "inner.txt")]).as_bytes()
    part = EmailMessage(policy=policy.SMTP)
    part["Content-Type"] = "message/rfc822"
    part["Content-Disposition"] = 'attachment; filename="encoded.eml"'
    part["Content-Transfer-Encoding"] = "base64"
    part.set_payload(encodebytes(original).decode("ascii"))
    outer = mail()
    outer.make_mixed()
    outer.attach(part)
    receipt = IntakeService(settings, clear_scanner).ingest(BytesIO(outer.as_bytes()), "encoded.eml")
    assert receipt.status == IntakeStatus.ACCEPTED
    assert clear_scanner.seen == [original, b"synthetic"]


def test_interrupted_manifest_replays_original_and_rescans(settings, clear_scanner, mail, monkeypatch):
    raw = mail([(b"verified payload", "asset.txt")]).as_bytes()
    original_write = intake_service.write_manifest

    def interrupted(directory, manifest):
        (directory / "manifest.tmp").write_bytes(b'{"status":"accepted"')
        raise OSError("simulated interruption")

    with monkeypatch.context() as patch:
        patch.setattr(intake_service, "write_manifest", interrupted)
        with pytest.raises(StorageError):
            IntakeService(settings, clear_scanner).ingest(BytesIO(raw), "synthetic.eml")
    run, = (item for item in settings.quarantine_dir.iterdir() if item.is_dir())
    from uuid import UUID
    run_id = UUID(run.name)
    assert IntakeService(settings).status(run_id) is None
    with pytest.raises(SecurityError):
        with open_clean_attachment(settings.originals_dir, run_id, run_id):
            pytest.fail("Incomplete run became readable")
    receipt = IntakeService(settings, clear_scanner).ingest(BytesIO(raw), "synthetic.eml")
    assert intake_service.write_manifest is original_write
    assert receipt.run_id == run_id and receipt.status == IntakeStatus.ACCEPTED
    assert clear_scanner.seen == [b"verified payload", b"verified payload"]
    assert IntakeService(settings).status(run_id) == receipt


def test_nested_attachments_share_count_limit(settings, clear_scanner, nested_message):
    settings.max_attachments = 3
    result = IntakeService(settings, clear_scanner).ingest(BytesIO(nested_message[0]), "nested.eml")
    assert result.status == IntakeStatus.REJECTED
    assert result.reason == "attachment_count_exceeded"
    assert not clear_scanner.seen


def test_interrupted_original_must_match_repeat_delivery(settings, clear_scanner, mail):
    from uuid import NAMESPACE_OID, uuid5

    raw = mail([(b"payload", "asset.txt")]).as_bytes()
    run_id = uuid5(NAMESPACE_OID, "eml:" + sha256(raw).hexdigest())
    directory = settings.quarantine_dir / run_id.hex
    directory.mkdir(parents=True)
    (directory / "original.eml").write_bytes(b"x" * len(raw))
    with pytest.raises(StorageError):
        IntakeService(settings, clear_scanner).ingest(BytesIO(raw), "synthetic.eml")
    assert not clear_scanner.seen
    assert not settings.originals_dir.exists()
