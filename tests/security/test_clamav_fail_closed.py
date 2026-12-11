import socket
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
from threading import Event, Thread

import pytest

from app.core.exceptions import SecurityError
from app.ingestion.service import IntakeService
from app.schemas.intake import Integrity, IntakeStatus, ScanVerdict
from app.security.clamav import ClamAV
from app.storage.intake import open_clean_attachment


@contextmanager
def daemon(reply, *, stale=False):
    release = Event()
    failures = []
    now = datetime.now(timezone.utc)
    if stale:
        now -= timedelta(days=8)
    version = now.strftime("ClamAV 1.4.7/1234/%a %b %d %H:%M:%S %Y").encode()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(1)

        def serve():
            try:
                commands = [
                    (b"zPING\0", b"PONG\0"),
                    (b"zVERSION\0", version + b"\0"),
                ]
                if not stale:
                    commands.append((b"zINSTREAM\0", reply))
                for command, answer in commands:
                    with listener.accept()[0] as connection:
                        connection.settimeout(1)
                        with connection.makefile("rb") as source:
                            assert source.read(len(command)) == command
                            if command == b"zINSTREAM\0":
                                while size := int.from_bytes(source.read(4), "big"):
                                    assert len(source.read(size)) == size
                            if answer is None:
                                release.wait(1)
                            else:
                                connection.sendall(answer)
            except Exception as error:
                failures.append(error)

        thread = Thread(target=serve, daemon=True)
        thread.start()
        try:
            yield listener.getsockname()[1]
        finally:
            release.set()
            thread.join(timeout=2)
            assert not thread.is_alive()
            assert not failures, failures


@pytest.mark.parametrize(("reply", "expected_reason"), [
    (None, "scan_timeout"),
    (b"stream: Can't scan file ERROR\0", "scan_error"),
    (b"INSTREAM size limit exceeded. ERROR\0", "scanner_limit"),
    (b"stream: Heuristics.Limits.Exceeded.MaxFileSize FOUND\0", "scanner_limit"),
    (b"stream: Heuristics.Encrypted.Zip FOUND\0", "encrypted_content"),
    (b"stream: OK", "invalid_scan_response"),
    (b"fake asset: OK\0", "scan_error"),
])
def test_daemon_nonclean_responses_leave_no_published_attachment(settings, mail, reply, expected_reason):
    with daemon(reply) as port:
        scanner = ClamAV("127.0.0.1", port, 0.4, 72)
        raw = mail([(b"synthetic bytes", "file.bin")]).as_bytes()
        result = IntakeService(settings, scanner).ingest(BytesIO(raw), "synthetic.eml")
    assert result.status == IntakeStatus.HELD
    assert result.reason == expected_reason
    assert result.attachments[0].scan.verdict == ScanVerdict.UNVERIFIED
    assert not settings.originals_dir.exists()
    with pytest.raises(SecurityError):
        with open_clean_attachment(settings.originals_dir, result.run_id, result.attachments[0].attachment_id):
            pytest.fail("Unverified bytes crossed the gate")


def test_service_unavailable_holds_preserved_bytes(settings, mail):
    with socket.socket() as unavailable:
        unavailable.bind(("127.0.0.1", 0))
        port = unavailable.getsockname()[1]
    scanner = ClamAV("127.0.0.1", port, 4, 72)
    raw = mail([(b"safe content", "file.bin")]).as_bytes()
    result = IntakeService(settings, scanner).ingest(BytesIO(raw), "synthetic.eml")
    item, = result.attachments
    assert result.status == IntakeStatus.HELD and result.reason == "scanner_unavailable"
    assert (settings.quarantine_dir / result.run_id.hex / f"{item.attachment_id.hex}.bin").read_bytes() == b"safe content"
    assert not settings.originals_dir.exists()


def test_stale_signatures_cannot_start_a_scan():
    with daemon(b"stream: OK\0", stale=True) as port:
        scanner = ClamAV("127.0.0.1", port, 1, 72)
        result = scanner.scan(BytesIO(b"a"), Integrity(sha256=sha256(b"a").hexdigest(), size_bytes=1))
    assert result.verdict == ScanVerdict.UNVERIFIED
    assert result.reason == "scanner_not_ready"
