from datetime import datetime, timezone
from email import policy
from email.message import EmailMessage
from hashlib import sha256

import pytest

from app.core.config import Settings
from app.schemas.intake import ScannerIdentity, ScanResult, ScanVerdict


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, data_dir=tmp_path / "managed", intake_api_key="synthetic-intake-token")


@pytest.fixture
def mail():
    def make(attachments=()):
        message = EmailMessage(policy=policy.SMTP)
        message["From"] = "Synthetic Author <author@example.test>"
        message["To"] = "reader@example.test"
        message["Subject"] = "Synthetic intake test"
        message["Date"] = "Tue, 10 Mar 2026 11:00:00 +0000"
        message["Message-ID"] = "<synthetic@example.test>"
        message.set_content("Synthetic email body.")
        for data, filename in attachments:
            message.add_attachment(
                data, maintype="application", subtype="octet-stream", filename=filename,
            )
        return message
    return make


@pytest.fixture
def clear_scanner():
    class VerifiedClean:
        seen = []

        def scan(self, handle, integrity):
            data = handle.read()
            assert sha256(data).hexdigest() == integrity.sha256
            assert len(data) == integrity.size_bytes
            self.seen.append(data)
            return ScanResult(
                verdict=ScanVerdict.CLEAN,
                scanner=ScannerIdentity(
                    engine_version="test", database_version=1,
                    database_timestamp=datetime.now(timezone.utc),
                ),
            )
    return VerifiedClean()
