import asyncio

import httpx
from streamlit.testing.v1 import AppTest

from app.core.config import PROJECT_ROOT, Settings
from app.main import create_app


def test_health_reports_application_scope_only():
    async def request():
        app = create_app(Settings(_env_file=None))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test",
            ) as client:
                return await client.get("/health")

    response = asyncio.run(request())
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "scope": "application"}


def test_streamlit_fails_closed_without_explicit_loopback():
    page = AppTest.from_file(str(PROJECT_ROOT / "frontend" / "streamlit_app.py")).run()

    assert not page.exception
    assert page.title[0].value == "Autonomous Business Document Intelligence System"
    assert not page.get("file_uploader") and not page.text_input
    assert any("private loopback" in item.value for item in page.error)
