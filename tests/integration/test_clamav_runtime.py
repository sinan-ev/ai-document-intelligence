import asyncio
import os
from email import policy
from email.parser import BytesParser
from hashlib import sha256
from io import BytesIO
from uuid import UUID

import httpx
import pytest

from app.core.config import PROJECT_ROOT
from app.core.exceptions import SecurityError
from app.ingestion.service import IntakeService
from app.main import create_app
from app.schemas.intake import IntakeManifest, IntakeStatus, ScanVerdict
from app.security.clamav import ClamAV
from app.storage.intake import open_clean_attachment

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_CLAMAV_RUNTIME_TESTS") != "1",
    reason="requires the local ClamAV and FreshClam service",
)


def test_real_clamav_scans_the_synthetic_eml_upload(settings):
    raw = (PROJECT_ROOT / "tests" / "fixtures" / "synthetic" / "business_review.eml").read_bytes()
    expected_attachment, = BytesParser(policy=policy.default).parsebytes(raw).iter_attachments()
    expected_body = expected_attachment.get_payload(decode=True)

    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(settings)), base_url="http://test",
        ) as client:
            response = await client.post("/intake/eml", content=raw, headers={
                "Authorization": "Bearer synthetic-intake-token",
                "Content-Type": "message/rfc822",
                "X-EML-Filename": "business_review.eml",
            })
            if response.status_code == 201:
                run_id = response.json()["run_id"]
                status = await client.get(f"/intake/{run_id}", headers={
                    "Authorization": "Bearer synthetic-intake-token",
                })
                assert status.json() == response.json()
                assert (await client.get(f"/intake/{run_id}")).status_code == 401
            return response

    response = asyncio.run(request())
    assert response.status_code == 201, response.json()
    receipt = response.json()
    run = UUID(receipt["run_id"])
    item, = receipt["attachments"]
    assert (settings.originals_dir / run.hex / "original.eml").read_bytes() == raw
    manifest = IntakeManifest.model_validate_json(
        (settings.originals_dir / run.hex / "manifest.json").read_bytes()
    )
    assert any(
        segment["observed_date_relative_to_envelope"] == "earlier"
        and segment["message_boundary"] == "uncertain"
        for segment in manifest.conversation_segments
    )
    assert receipt["email"]["sha256"] == sha256(raw).hexdigest()
    assert item["detected_type"] == "application/pdf"
    assert item["scan"]["verdict"] == "clean"
    assert item["scan"]["scanner"]["database_version"] > 0
    assert item["integrity"]["sha256"] == sha256(expected_body).hexdigest()
    with open_clean_attachment(settings.originals_dir, run, UUID(item["attachment_id"])) as source:
        assert source.read() == expected_body


def test_real_clamav_detects_eicar_and_holds_clean_sibling(settings, mail):
    scanner = ClamAV(settings.clamav_host, settings.clamav_port, 20, 72)
    assert scanner.readiness().database_version > 0
    eicar = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$" + b"EICAR-STANDARD-ANTIVIRUS-TEST-FILE!" + b"$H+H*"
    assert len(eicar) == 68
    assert sha256(eicar).hexdigest() == "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f"
    raw = mail([(b"synthetic safe sibling", "safe.txt"), (eicar, "eicar-test.bin")]).as_bytes()
    result = IntakeService(settings, scanner).ingest(BytesIO(raw), "synthetic-eicar.eml")
    assert result.status == IntakeStatus.HELD, result
    assert result.reason == "malware_detected"
    safe, infected = result.attachments
    assert safe.scan.verdict == ScanVerdict.CLEAN
    assert infected.scan.verdict == ScanVerdict.INFECTED
    assert "eicar" in infected.scan.signature.lower()
    assert infected.integrity.sha256 == sha256(eicar).hexdigest()
    assert not settings.originals_dir.exists()
    quarantine = settings.quarantine_dir / result.run_id.hex
    assert (quarantine / "original.eml").read_bytes() == raw
    if infected.retained_as_file:
        assert (quarantine / f"{infected.attachment_id.hex}.bin").read_bytes() == eicar
    else:
        assert infected.retention_error in {"host_storage_blocked", "attachment_storage_failed"}
        preserved = BytesParser(policy=policy.default).parsebytes((quarantine / "original.eml").read_bytes())
        assert list(preserved.iter_attachments())[1].get_payload(decode=True) == eicar
    for item in (safe, infected):
        with pytest.raises(SecurityError):
            with open_clean_attachment(settings.originals_dir, result.run_id, item.attachment_id):
                pytest.fail("The quarantined run became downstream-readable")
