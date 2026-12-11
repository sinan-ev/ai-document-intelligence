import asyncio
from hashlib import sha256

import httpx
from fastapi import FastAPI

from app.api.intake import intake_router
from app.ingestion.service import IntakeService


def post(settings, scanner, body, *, filename="synthetic.eml", authorized=True, extra=None):
    application = FastAPI()
    application.include_router(intake_router(settings, IntakeService(settings, scanner)))
    headers = {"Content-Type": "message/rfc822", "X-EML-Filename": filename}
    if authorized:
        headers["Authorization"] = "Bearer synthetic-intake-token"
    if extra:
        headers.update(extra)

    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=application), base_url="http://test",
        ) as client:
            return await client.post("/intake/eml", content=body, headers=headers)

    return asyncio.run(request())


def test_authorized_eml_upload_has_safe_receipt(settings, mail, clear_scanner):
    raw = mail([(b"test asset", "asset.bin")]).as_bytes()
    response = post(settings, clear_scanner, raw)
    assert response.status_code == 201
    receipt = response.json()
    assert receipt["status"] == "accepted"
    assert receipt["email"]["sha256"] == sha256(raw).hexdigest()
    assert receipt["attachments"][0]["scan"]["verdict"] == "clean"
    assert receipt["email_metadata"]["subject"] == ["Synthetic intake test"]
    assert "Synthetic email body." not in response.text
    assert "asset.bin" not in response.text


def test_authorization_required_before_body_is_read(settings, clear_scanner):
    async def unreadable():
        raise AssertionError("Unauthorized request consumed the body")
        yield b""

    response = post(settings, clear_scanner, unreadable(), authorized=False)
    assert response.status_code == 401
    assert not settings.quarantine_dir.exists()


def test_unconfigured_endpoint_fails_closed(settings, clear_scanner):
    settings.intake_api_key = None
    response = post(settings, clear_scanner, b"unread")
    assert response.status_code == 503
    assert not settings.quarantine_dir.exists()


def test_upload_filename_rejects_percent_encoded_traversal(settings, clear_scanner):
    response = post(settings, clear_scanner, b"unread", filename="%2E%2E%2Foutside.eml")
    assert response.status_code == 422
    assert not settings.quarantine_dir.exists()


def test_oversized_content_length_rejected_without_spooling(settings, clear_scanner):
    settings.max_email_bytes = 4
    response = post(settings, clear_scanner, b"12345")
    assert response.status_code == 413
    assert not settings.quarantine_dir.exists()


def test_streaming_upload_rejects_over_limit_without_content_length(settings, clear_scanner):
    settings.max_email_bytes = 4

    async def blocks():
        yield b"123"
        yield b"456"

    response = post(settings, clear_scanner, blocks())
    assert response.status_code == 413
    assert not list(settings.quarantine_dir.iterdir())


def test_wrong_upload_media_type_is_rejected(settings, clear_scanner):
    response = post(settings, clear_scanner, b"unread", extra={"Content-Type": "application/pdf"})
    assert response.status_code == 415
    assert not settings.quarantine_dir.exists()
