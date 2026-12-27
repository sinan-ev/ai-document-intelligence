"""Focused UI/API tests. The opt-in replay only reads an existing synthetic run."""

from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from threading import Event
from uuid import UUID, uuid4

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageChops
import pytest
from streamlit.testing.v1 import AppTest

from app.api.intake import intake_router
from app.api.workflow_progress import WorkflowProgress
from app.core.browser_access import approve
from app.core.config import load_settings
from app.core.exceptions import ExtractionError, StorageError
from app.core.performance import measured, record
from app.ingestion.service import IntakeService
from app.main import create_app
from app.schemas.intake import ScanResult, ScanVerdict
from frontend.access import ApiSession, browser_is_direct_loopback


FIXTURE = Path("tests/fixtures/synthetic/business_review.eml")
FRONTEND = Path("frontend/streamlit_app.py").resolve()
TOKEN = "synthetic-intake-token"


def open_ui(monkeypatch, settings, *, approve_local=False):
    import streamlit as st

    if "DOCINTEL_FRONTEND_MODE" not in os.environ:
        monkeypatch.setenv("DOCINTEL_FRONTEND_MODE", "trusted")
    get_option = st.get_option
    monkeypatch.setattr(st, "get_option", lambda name: "127.0.0.1" if name == "server.address" else get_option(name))
    monkeypatch.setattr(st, "context", SimpleNamespace(
        headers={"Host": "127.0.0.1:8501", "Origin": "http://127.0.0.1:8501"},
        ip_address="127.0.0.1", is_embedded=False,
    ))
    monkeypatch.setattr("app.core.config.load_settings", lambda: settings)

    ui = AppTest.from_file(FRONTEND, default_timeout=30).run()

    if os.getenv("DOCINTEL_FRONTEND_MODE") == "local" and approve_local:
        import re

        from app.core.browser_access import approve

        assert any(item.value == "Approve this browser" for item in ui.subheader)
        assert not ui.sidebar.radio and not ui.get("file_uploader")
        match = re.search(r"browser_access approve ([0-9a-f]{32})", " ".join(item.value for item in ui.code))
        assert match
        approve(settings.data_dir, settings.intake_api_key.get_secret_value(), match[1], now=time.time())
        next(item for item in ui.button if item.label == "Confirm local approval").click().run()

    assert not ui.exception
    assert not ui.error
    assert ui.sidebar.radio
    assert not any(item.value == "Approve this browser" for item in ui.subheader)
    assert not any(item.label == "Confirm local approval" for item in ui.button)

    key = settings.intake_api_key.get_secret_value()
    assert all(key not in item.value for item in ui.code)
    return ui


def test_local_workspace_opens_without_browser_approval(monkeypatch, settings):
    monkeypatch.setenv("DOCINTEL_FRONTEND_MODE", "trusted")

    client = httpx.Client

    def respond(request):
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        return httpx.Response(200, json={"items": [], "more": False})

    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: client(
        *a, **kw, transport=httpx.MockTransport(respond),
    ))

    ui = open_ui(monkeypatch, settings)

    assert list(ui.sidebar.radio[0].options) == [
        "Home", "Process Email", "AI Analysis", "Ask AI", "Document History", "Evaluation",
    ]
    assert not any(item.label == "Sign out" for item in ui.sidebar.button)

    ui.run()
    assert not ui.exception
    assert ui.sidebar.radio
    assert not any(item.value == "Approve this browser" for item in ui.subheader)


def test_local_mode_requires_and_redeems_operator_approval(monkeypatch, settings):
    monkeypatch.setenv("DOCINTEL_FRONTEND_MODE", "local")
    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *args, **kwargs: client(
        *args, **kwargs, transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"items": [], "more": False})),
    ))
    ui = open_ui(monkeypatch, settings, approve_local=True)
    assert ui.sidebar.radio
    assert any(item.label == "Sign out" for item in ui.sidebar.button)
    assert not any(item.value == "Approve this browser" for item in ui.subheader)


@pytest.mark.parametrize("mode", ["local", "trusted"])
def test_local_workspace_rejects_remote_browser(monkeypatch, settings, mode):
    import streamlit as st

    monkeypatch.setenv("DOCINTEL_FRONTEND_MODE", mode)

    get_option = st.get_option
    monkeypatch.setattr(st, "get_option", lambda name: "127.0.0.1" if name == "server.address" else get_option(name))
    monkeypatch.setattr(st, "context", SimpleNamespace(
        headers={"Host": "127.0.0.1:8501", "Origin": "http://127.0.0.1:8501"},
        ip_address="192.0.2.1", is_embedded=False,
    ))
    monkeypatch.setattr("app.core.config.load_settings", lambda: settings)

    def forbidden_request(*args, **kwargs):
        pytest.fail("Rejected browser must not access the API")

    monkeypatch.setattr(httpx, "Client", forbidden_request)

    ui = AppTest.from_file(FRONTEND, default_timeout=30).run()

    assert not ui.exception
    assert not ui.sidebar.radio
    assert not ui.get("file_uploader")
    if mode == "local":
        assert any(item.value == "Approve this browser" for item in ui.subheader)
        assert any(item.label == "Confirm local approval" for item in ui.button)
    else:
        assert ui.error


@pytest.mark.parametrize("address,headers,ip,expected", [
    ("127.0.0.1", {"Host": "127.0.0.1:8501", "Origin": "http://127.0.0.1:8501"}, None, True),
    ("0.0.0.0", {"Host": "127.0.0.1:8501", "Origin": "http://127.0.0.1:8501"}, None, False),
    ("127.0.0.1", {"Host": "example.test", "Origin": "https://example.test"}, None, False),
    ("127.0.0.1", {"Host": "127.0.0.1:8501", "Origin": "http://127.0.0.1:8501", "Forwarded": "for=test"},
     None, False),
    ("127.0.0.1", {"Host": "127.0.0.1:8501", "Origin": "https://example.test"}, None, False),
    ("127.0.0.1", {"Host": "127.0.0.1:8501", "Origin": "http://127.0.0.1:8501"}, "192.0.2.1", False),
])
def test_demo_requires_direct_loopback(address, headers, ip, expected):
    assert browser_is_direct_loopback(address, 8501, headers, remote_ip=ip, embedded=False) is expected


def test_demo_opens_home_and_only_uses_authorized_synthetic_reads(monkeypatch, settings):
    import streamlit as st

    run = "00000000-0000-4000-8000-000000000001"
    digest = "a" * 64
    monkeypatch.setenv("DOCINTEL_FRONTEND_MODE", "demo")
    monkeypatch.setenv("DOCINTEL_DEMO_RUN_ID", run)
    monkeypatch.setenv("DOCINTEL_DEMO_EMAIL_SHA256", digest)
    get_option = st.get_option
    monkeypatch.setattr(st, "get_option", lambda name: "127.0.0.1" if name == "server.address" else get_option(name))
    monkeypatch.setattr(st, "context", SimpleNamespace(
        headers={"Host": "127.0.0.1:8501", "Origin": "http://127.0.0.1:8501"},
        ip_address=None, is_embedded=False,
    ))
    monkeypatch.setattr("app.core.config.load_settings", lambda: settings)
    calls = []
    client = httpx.Client

    def respond(request):
        assert request.method == "GET" and request.headers["Authorization"] == f"Bearer {TOKEN}"
        calls.append(request.url.path)
        if request.url.path == f"/intake/{run}":
            return httpx.Response(200, json={"run_id": run, "status": "accepted", "email": {"sha256": digest},
                                             "email_metadata": {"subject": ["Synthetic review"]}, "attachments": []})
        assert request.url.path == f"/workflow/{run}"
        return httpx.Response(200, json={"verdict_id": "demo-verdict", "documents": []})

    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: client(*a, **kw, transport=httpx.MockTransport(respond)))
    ui = AppTest.from_file(FRONTEND).run()
    assert not ui.exception and not ui.error and ui.sidebar.radio[0].value == "Home"
    assert not ui.code and not ui.text_input
    assert any(metric.label == "Saved demo reviews" and metric.value == "1" for metric in ui.metric)
    ui.sidebar.radio[0].set_value("Process Email").run()
    assert not ui.get("file_uploader") and not ui.checkbox
    ui.sidebar.radio[0].set_value("Ask AI").run()
    assert not ui.exception and not ui.chat_input and not ui.checkbox
    assert set(calls) == {f"/intake/{run}", f"/workflow/{run}"}
    scoped = ApiSession(TOKEN, demo_run=run)
    assert not scoped.permits("GET", "/intake/history")
    assert not scoped.permits("GET", "/workflow/another-run")
    assert not scoped.permits("POST", f"/workflow/{run}/questions")
    monkeypatch.setenv("DOCINTEL_DEMO_EMAIL_SHA256", "b" * 64)
    rejected = AppTest.from_file(FRONTEND).run()
    assert not rejected.exception and not rejected.sidebar.radio
    assert any("did not match" in error.value for error in rejected.error)


def test_dashboard_metrics_and_attachment_search_use_authorized_receipts(monkeypatch, settings):
    run = "00000000-0000-4000-8000-000000000001"
    entry = {"run_id": run, "status": "held", "subject": "Daily review", "recorded_at": "2026-01-01T00:00:00Z"}
    calls = []
    client = httpx.Client

    def respond(request):
        assert request.method == "GET" and request.headers["Authorization"] == f"Bearer {TOKEN}"
        calls.append(request.url.path)
        if request.url.path == "/intake/history":
            return httpx.Response(200, json={"items": [entry], "more": False})
        assert request.url.path == f"/intake/{run}"
        return httpx.Response(200, json={"run_id": run, "status": "held", "attachments": [
            {"display_name": "records.pdf", "scan": {"verdict": "infected"}},
        ]})

    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: client(*a, **kw, transport=httpx.MockTransport(respond)))
    ui = open_ui(monkeypatch, settings)
    assert {m.label: m.value for m in ui.metric} == {"Saved intakes": "1", "Scan cleared": "0", "Quarantined": "1"}
    ui.sidebar.radio[0].set_value("Document History").run()
    ui.text_input[0].set_value("records.pdf")
    next(button for button in ui.button if button.label == "Search this page").click().run()
    assert not ui.exception and any("1 matching" in c.value for c in ui.caption)
    assert any("records.pdf" in text.value for text in ui.text)
    assert set(calls) == {"/intake/history", f"/intake/{run}"}


def test_hosted_mode_fails_closed_without_run_authorization(monkeypatch):
    monkeypatch.setenv("DOCINTEL_FRONTEND_MODE", "hosted")
    monkeypatch.setattr("streamlit.secrets", {"frontend": {"api_origin": "https://api.example.test"},
                                             "auth": {"redirect_uri": "https://review.example.test/oauth2callback"}})

    class User(dict):
        is_logged_in = True
        tokens = {"access": "synthetic-user-token"}

    monkeypatch.setattr("streamlit.user", User(iss="https://identity.example.test", sub="reviewer"))
    seen = []
    client = httpx.Client

    def respond(request):
        seen.append((request.method, request.url.host, request.url.path))
        assert request.headers["Authorization"] == "Bearer synthetic-user-token"
        return httpx.Response(200, json={"issuer": "https://identity.example.test",
                                        "subject": "another-user", "authorization": "run-owner-v1"})

    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: client(*a, **kw, transport=httpx.MockTransport(respond)))
    ui = AppTest.from_file(FRONTEND).run()
    assert not ui.exception and not ui.sidebar.radio and not ui.get("file_uploader")
    assert any("run-level authorization" in item.value for item in ui.error)
    assert seen == [("GET", "api.example.test", "/v1/session")]


@pytest.mark.parametrize("mode", ["local", "trusted"])
def test_streamlit_upload_preserves_original_eml_bytes(monkeypatch, settings, mode):
    original = FIXTURE.read_bytes()
    upload = BytesIO(original)
    upload.name, upload.size = FIXTURE.name, len(original)
    run_id = "00000000-0000-4000-8000-000000000001"
    seen = []
    complete = False

    def respond(request):
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        seen.append((request.method, request.url.path))
        if request.url.path == "/intake/history":
            return httpx.Response(200, json={"items": [], "more": False})
        if request.url.path == "/workflow/eml":
            assert request.read() == original
            assert request.headers["Content-Type"] == "message/rfc822"
            assert dict(request.url.params) == {"cloud_authorized": "true", "background": "true"}
            return httpx.Response(202, json={"run_id": run_id, "status": "running"})
        if request.url.path == f"/workflow/{run_id}":
            return httpx.Response(200, json={
                "verdict_id": "synthetic", "objective": "Synthetic report", "status": "completed",
                "findings": [], "limitations": [], "instructions": [], "documents": [],
                "planning_uncertainties": [], "ai_audit": [],
            })
        assert request.url.path == f"/workflow/{run_id}/progress"
        if complete:
            return httpx.Response(200, json={"run_id": run_id, "status": "complete", "stage": "verdict_committed"})
        return httpx.Response(200, json={"run_id": run_id, "status": "running", "stage": "verification",
                                         "elapsed_ms": 2450, "pages": {"doc": {"total": 2, "accounted": 2,
                                                                                 "extracted": 2}}})

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: client(*a, **kw, transport=httpx.MockTransport(respond)))
    monkeypatch.setattr("streamlit.file_uploader", lambda *a, **kw: upload)
    if mode == "local":
        ui = open_ui(monkeypatch, settings, approve_local=True)
    else:
        import streamlit as st

        monkeypatch.setenv("DOCINTEL_FRONTEND_MODE", "trusted")
        get_option = st.get_option
        monkeypatch.setattr(st, "get_option", lambda name: "127.0.0.1" if name == "server.address" else get_option(name))
        origin = {"Host": "127.0.0.1:8501", "Origin": "http://127.0.0.1:8501"}
        monkeypatch.setattr(st, "context", SimpleNamespace(headers=origin, ip_address=None, is_embedded=False))
        monkeypatch.setattr("app.core.config.load_settings", lambda: settings)
        origin["X-Forwarded-For"] = "127.0.0.1"
        denied = AppTest.from_file(FRONTEND).run()
        assert not denied.sidebar.radio and not seen
        del origin["X-Forwarded-For"]
        origin["Origin"] = "http://untrusted.example"
        denied = AppTest.from_file(FRONTEND).run()
        assert not denied.sidebar.radio and not seen
        origin["Origin"] = "http://127.0.0.1:8501"
        ui = AppTest.from_file(FRONTEND).run()
        assert not ui.exception and not ui.code and ui.sidebar.radio[0].value == "Home"
    assert seen == [("GET", "/intake/history")]
    seen.clear()
    ui.sidebar.radio[0].set_value("Process Email").run()
    assert seen == []
    assert not ui.checkbox
    assert any("authorize sending email content" in item.value for item in ui.caption)
    next(item for item in ui.button if item.label == "Process Email").click().run()
    assert not ui.exception and not ui.error
    assert seen == [("POST", "/workflow/eml"), ("GET", f"/workflow/{run_id}/progress")]
    assert any(item.value == "Verification and report publication" for item in ui.info)
    assert any("PDF pages discovered: 2" in item.value for item in ui.caption)
    if mode == "trusted":
        seen.clear()
        refreshed = AppTest.from_file(FRONTEND)
        refreshed.query_params["run"] = run_id
        refreshed.run()
        assert not refreshed.exception and not refreshed.error
        assert seen == [("GET", f"/workflow/{run_id}/progress")]
        complete = True
        refreshed.run()
        assert not refreshed.exception and not refreshed.error
        assert refreshed.sidebar.radio[0].value == "AI Analysis"
        assert any(item.value == "Business verdict" for item in refreshed.subheader)


def test_verdict_cards_show_verified_questions_calculations_and_citation(monkeypatch):
    from frontend import streamlit_app

    question = "What was the inventory change?"
    citation = {"page": 2, "quote": "125", "source_id": "unit:balance", "revision_id": "source",
                "original_sha256": "a" * 64, "bbox": [1, 2, 3, 4]}
    full_email = "Hello. " + question + " This is an unrelated request."
    email = {"status": "applicable", "request": question,
             "citation": {"quote": full_email, "email_metadata": {}, "source_id": "unit:email"}}
    finding = {"status": "calculated", "objective": "Calculate inventory.", "answer": "The change was 25 GBP million.",
               "instruction_request": {"source_id": "unit:email", "quote": question},
               "citations": [citation], "calculations": [{
                   "id": "calc", "operation": "absolute_change", "value": "25", "currency": "GBP", "scale": "million",
                   "inputs": [{"source_id": "unit:balance", "revision_id": "source", "metric": "Inventory",
                               "value": "125", "currency": "GBP", "scale": "million", "periods": ["FY 2025"]}],
               }]}
    reports = {"verdict_id": "verdict", "objective": "Inventory review", "status": "completed_with_limitations",
               "instructions": [email], "findings": [finding, {
                   "status": "partial", "objective": "Report stock levels", "citations": [], "calculations": [],
               }, {"status": "abstained", "objective": "Confirm approval", "citations": [], "calculations": [],
                   "approval": {"status": "not_established"}}],
               "documents": [{"revision_id": "source", "attachment_id": "attachment"}],
               "limitations": [], "planning_uncertainties": [], "ai_audit": []}
    calls = []
    matching = True
    preview = BytesIO()
    Image.new("RGB", (8, 8)).save(preview, format="PNG")

    def respond(token, method, path, *, params):
        calls.append(params)
        if params["view"] == "preview":
            return httpx.Response(200, content=preview.getvalue())
        return httpx.Response(200, json={**citation, "bbox": citation["bbox"] if matching else None,
                                        "highlight_scope": "source_box",
                                        "table_position": {"row": 1, "column": 2},
                                        "context": {"row_headers": [{"text": "Inventory"}],
                                                    "column_headers": [{"text": "FY 2025"}],
                                                    "footnotes": [{"page": 2, "text": "Restated"}]},
                                        "attributes": {}, "raw_readings": []})

    def render(report):
        from frontend.streamlit_app import display_verdict
        display_verdict(report, None, "run")

    monkeypatch.setattr(streamlit_app, "request", respond)
    ui = AppTest.from_function(render, args=(reports,)).run()
    assert not ui.exception
    assert [heading.value for heading in ui.subheader][-3:] == ["1. Question", "2. Question", "3. Question"]
    assert sum("Verified original email excerpt" == item.value for item in ui.caption) == 1
    assert sum("verbatim question link is unavailable" in item.value for item in ui.caption) == 2
    assert question in [item.value for item in ui.text]
    assert not {full_email, reports["objective"]}.intersection(item.value for item in ui.text)
    assert any("Formal approval could not be established" in item.value for item in ui.warning)
    assert any("Last operand − first operand" in item.value for item in ui.caption)
    assert any(item.value == "£25 million" for item in ui.metric)
    assert any("Inventory · FY 2025 · £125 million" in item.value for item in ui.text)
    assert any("<strong>25</strong>" in item.value for item in ui.markdown)
    assert any("Consolidated verdict" in item.value for item in ui.markdown)
    assert {item.value for item in ui.markdown if "-badge[" in item.value} == {
        ":green-badge[Verified]", ":orange-badge[Partial]", ":red-badge[Insufficient evidence]",
    }
    assert not calls
    next(button for button in ui.button if "Open PDF" in button.label).click().run()
    assert not ui.exception
    assert [call["view"] for call in calls] == ["citation", "preview"]
    assert all(call["page"] == 2 and call["source_id"] == citation["source_id"] for call in calls)
    assert any("Restated" in item.value for item in ui.text)
    matching = False
    calls.clear()
    ui.run()
    assert [call["view"] for call in calls] == ["citation"]
    assert any("No region is highlighted" in item.value for item in ui.warning)


def test_frontend_offers_explicit_resume_for_interrupted_reupload(monkeypatch, settings):
    run_id = str(uuid4())
    calls = []

    def respond(request):
        calls.append((request.method, request.url.path))
        if request.url.path.endswith("/progress"):
            return httpx.Response(200, json={"run_id": run_id, "status": "interrupted",
                                             "stage": "workflow_interrupted", "resumable_extraction_jobs": 136,
                                             "failure_diagnostic": {"error_code": "storage_error",
                                                                     "error_type": "StorageError",
                                                                     "component": "service.py",
                                                                     "function": "extract", "line": 300}})
        if request.url.path.endswith("/start"):
            assert request.url.params["cloud_authorized"] == "true"
            return httpx.Response(202, json={"run_id": run_id, "status": "running"})
        if request.url.path == f"/intake/{run_id}":
            return httpx.Response(200, json={"run_id": run_id, "status": "accepted"})
        return httpx.Response(200, json={"items": [], "total": 0})

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: client(*a, **kw, transport=httpx.MockTransport(respond)))
    ui = open_ui(monkeypatch, settings)
    ui.query_params["run"] = run_id
    ui.sidebar.radio[0].set_value("Process Email").run()
    assert not ui.exception
    assert any("ready to resume: 136" in item.value for item in ui.caption)
    assert any("storage_error (StorageError) at service.py:300 (extract)" in item.value
               for item in ui.caption)
    assert ("POST", f"/workflow/{run_id}/start") not in calls
    next(item for item in ui.button if item.label == "Resume Processing").click().run()
    assert calls.count(("POST", f"/workflow/{run_id}/start")) == 1


def test_upload_and_background_progress_are_authorized(settings, clear_scanner, monkeypatch):
    api = FastAPI()
    service = IntakeService(settings, clear_scanner)
    api.include_router(intake_router(settings, service))
    monkeypatch.setattr("app.storage.postgres.open_engine", lambda settings: SimpleNamespace(dispose=lambda: None))
    monkeypatch.setattr("app.generation.workflow.read_verdict", lambda *args, **kwargs: None)
    visited = []

    def run(engine, config, receipt, *, cloud_authorized, progress, task_ids=None, retry_id=None):
        assert cloud_authorized and receipt.attachments[0].scan.verdict == ScanVerdict.CLEAN
        progress("retrieving_evidence")
        with TestClient(api) as observer:
            response = observer.get(f"/workflow/{receipt.run_id}/progress",
                                    headers={"Authorization": f"Bearer {TOKEN}"})
            visited.append(response.json()["stage"])
        return {"status": "completed"}

    monkeypatch.setattr("app.generation.workflow.execute_workflow", run)
    with TestClient(api) as client:
        client.headers["Authorization"] = f"Bearer {TOKEN}"
        receipt = client.post("/intake/eml", content=FIXTURE.read_bytes(), headers={
            "Content-Type": "message/rfc822", "X-EML-Filename": FIXTURE.name,
        })
        assert receipt.status_code == 201
        assert client.get("/intake/history", headers={"Authorization": ""}).status_code == 401
        history = client.get("/intake/history")
        assert history.headers["Cache-Control"] == "no-store"
        assert history.json()["items"][0]["run_id"] == receipt.json()["run_id"]
        assert client.get("/intake/history", params={"offset": 1}).json()["items"] == []
        url = f"/workflow/{receipt.json()['run_id']}"
        assert client.post(url + "/start").status_code == 403
        assert client.post(url + "/start", params={"cloud_authorized": "true"}).status_code == 202
        assert visited == ["retrieving_evidence"]
        assert client.get(url + "/progress").json()["stage"] == "verdict_committed"


def test_background_workflow_failure_exposes_only_sanitized_diagnostics(settings, clear_scanner, monkeypatch):
    api = FastAPI()
    api.include_router(intake_router(settings, IntakeService(settings, clear_scanner)))
    monkeypatch.setattr("app.storage.postgres.open_engine", lambda _: SimpleNamespace(dispose=lambda: None))
    monkeypatch.setattr("app.generation.workflow.read_verdict", lambda *args, **kwargs: None)
    monkeypatch.setenv("DOCINTEL_HISTORICAL_RECOVERY", "1")

    def fail(*args, **kwargs):
        raise StorageError("private document text and database credential")

    monkeypatch.setattr("app.generation.workflow.execute_workflow", fail)
    with TestClient(api) as client:
        client.headers["Authorization"] = f"Bearer {TOKEN}"
        receipt = client.post("/intake/eml", content=FIXTURE.read_bytes(), headers={
            "Content-Type": "message/rfc822", "X-EML-Filename": FIXTURE.name,
        })
        run_id = receipt.json()["run_id"]
        response = client.post(f"/workflow/{run_id}/start", params={"cloud_authorized": "true"})
        assert response.status_code == 202
        progress = client.get(f"/workflow/{run_id}/progress").json()
        assert progress["status"] == "failed"
        assert progress["failure_diagnostic"]["error_code"] == "storage_error"
        assert progress["failure_diagnostic"]["error_type"] == "StorageError"
        assert progress["failure_diagnostic"]["function"] == "fail"
        assert "private document text" not in str(progress)
        assert "database credential" not in str(progress)


def test_single_action_progress_persists_and_recovers_without_duplicate_jobs(settings, clear_scanner, monkeypatch):
    service = IntakeService(settings, clear_scanner)

    def application():
        api = FastAPI()
        api.include_router(intake_router(settings, service))
        return api

    entered, released = Event(), Event()
    calls = []
    monkeypatch.setattr("app.storage.postgres.open_engine", lambda _: SimpleNamespace(dispose=lambda: None))
    monkeypatch.setattr("app.generation.workflow.read_verdict", lambda *args, **kwargs: None)

    @measured(4, "stage")
    def extract(receipt):
        record("extraction_checkpoint_jobs_saved", 2)
        entered.set()
        assert released.wait(10)
        if len(calls) == 1:
            @measured(3, "stage")
            def analyze():
                raise ExtractionError("pdf_worker_timeout")

            analyze()
        record("checkpoint_hits")
        return SimpleNamespace(document_id=receipt.attachments[0].attachment_id,
                               page_count=2, pages=[SimpleNamespace(status="extracted")] * 2)

    def workflow(engine, configuration, receipt, *, cloud_authorized, progress, task_ids=None, retry_id=None):
        assert cloud_authorized and receipt.attachments[0].scan.verdict == ScanVerdict.CLEAN
        calls.append(receipt.run_id)
        extract(receipt)
        return {"status": "completed"}

    monkeypatch.setattr("app.generation.workflow.execute_workflow", workflow)
    headers = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "message/rfc822",
               "X-EML-Filename": FIXTURE.name}
    url = "/workflow/eml?background=true"
    original = FIXTURE.read_bytes()
    with TestClient(application(), headers=headers) as client, ThreadPoolExecutor() as pool:
        assert client.post(url, content=original).status_code == 403
        pending = pool.submit(client.post, url + "&cloud_authorized=true", content=original)
        try:
            assert entered.wait(10)
            run = calls[0]
            route = f"/workflow/{run}/progress"
            state = client.get(route).json()
            assert state["stage"] == "extraction" and state["extraction_jobs"] == 2
            assert state["stages"]["intake"]["status"] == state["stages"]["security"]["status"] == "complete"
            assert state["stages"]["evaluation"]["status"] == "independent"
            assert client.get(route, headers={"Authorization": ""}).status_code == 401
            assert client.post(url + "&cloud_authorized=true", content=original).status_code == 202
            assert client.post(url + "&cloud_authorized=true", content=original + b"\r\n").status_code == 409
            assert calls == [run]
        finally:
            released.set()
        assert pending.result(10).status_code == 202
    with TestClient(application(), headers=headers) as fresh:
        failure = fresh.get(route).json()
        assert failure["status"] == failure["stages"]["preprocessing"]["status"] == "failed"
        assert failure["stages"]["extraction"]["status"] == "blocked"
        assert failure["stages"]["reconstruction"]["status"] == failure["stages"]["chunking"]["status"] == "blocked"
        assert "PDF analysis stopped" in failure["detail"]
        crashed = WorkflowProgress(settings.processed_dir, run, recovery=True)
        crashed.enter(4)
        interrupted = fresh.get(route).json()
        assert interrupted["status"] == interrupted["stages"]["extraction"]["status"] == "interrupted"
        assert fresh.post(f"/workflow/{run}/start?cloud_authorized=true").status_code == 202
        recovered = fresh.get(route).json()
        assert recovered["status"] == "complete" and recovered["recovery"]
        assert recovered["stages"]["extraction"]["checkpoint_hits"] == 1
        assert recovered["pages"][str(service.status(run).attachments[0].attachment_id)]["extracted"] == 2


def test_reupload_automatically_enters_workflow_despite_older_verdict(settings, clear_scanner, monkeypatch):
    api = FastAPI()
    api.include_router(intake_router(settings, IntakeService(settings, clear_scanner)))
    calls = []
    entered, released = Event(), Event()
    monkeypatch.setattr("app.storage.postgres.open_engine", lambda _: SimpleNamespace(dispose=lambda: None))
    monkeypatch.setattr("app.generation.workflow.read_verdict", lambda *args, **kwargs: {"status": "older"})

    def execute(engine, config, receipt, **kwargs):
        calls.append(receipt.run_id)
        entered.set()
        assert released.wait(10)
        return {"status": "completed"}

    monkeypatch.setattr("app.generation.workflow.execute_workflow", execute)
    headers = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "message/rfc822",
               "X-EML-Filename": FIXTURE.name}
    upload = "/workflow/eml?background=true&cloud_authorized=true"
    with TestClient(api, headers=headers) as client, ThreadPoolExecutor() as pool:
        pending = pool.submit(client.post, upload, content=FIXTURE.read_bytes())
        try:
            assert entered.wait(10)
            duplicated = client.post(upload, content=FIXTURE.read_bytes())
            assert duplicated.status_code == 202
            path = f"/workflow/{duplicated.json()['run_id']}"
            assert client.get(path + "/progress").json()["status"] == "running"
            assert len(calls) == 1
        finally:
            released.set()
        assert pending.result(10).status_code == 202
        assert client.get(path + "/progress").json()["status"] == "complete"
        assert client.post(upload, content=FIXTURE.read_bytes()).status_code == 202
        assert client.get(path + "/progress").json()["status"] == "complete"
        assert len(calls) == 2


@pytest.mark.parametrize("committed", [True, False])
def test_progress_shows_failed_attempt_even_with_older_committed_verdict(
        settings, clear_scanner, monkeypatch, committed):
    api = FastAPI()
    service = IntakeService(settings, clear_scanner)
    api.include_router(intake_router(settings, service))
    monkeypatch.setattr("app.storage.postgres.open_engine", lambda _: SimpleNamespace(dispose=lambda: None))
    monkeypatch.setattr("app.generation.workflow.read_verdict",
                        lambda *args, **kwargs: {"status": "completed_with_limitations"} if committed else None)
    headers = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "message/rfc822",
               "X-EML-Filename": FIXTURE.name}
    with TestClient(api, headers=headers) as client:
        response = client.post("/intake/eml", content=FIXTURE.read_bytes())
        assert response.status_code == 201
        run = UUID(response.json()["run_id"])
        tracker = WorkflowProgress(settings.processed_dir, run, recovery=False)
        tracker.data.update(status="failed", stage="workflow_interrupted", failed_stage="planning",
                            detail="A workflow stage is unavailable. Committed checkpoints are retained.")
        tracker.save()

        result = client.get(f"/workflow/{run}/progress").json()
        assert result["status"] == "failed" and result["failed_stage"] == "planning"


def test_start_retries_only_unfinished_findings_from_committed_verdict(settings, clear_scanner, monkeypatch):
    api = FastAPI()
    api.include_router(intake_router(settings, IntakeService(settings, clear_scanner)))
    monkeypatch.setattr("app.extraction.service.PdfExtractionService.resumable_jobs", lambda *args: 136)
    monkeypatch.setattr("app.storage.postgres.open_engine", lambda _: SimpleNamespace(dispose=lambda: None))
    monkeypatch.setattr("app.generation.workflow.read_verdict", lambda *args, **kwargs: {
        "findings": [{"task": "T1", "status": "abstained", "reason": "insufficient_verified_evidence"},
                     {"task": "T8", "status": "reported", "reason": None}],
    })
    calls = []
    monkeypatch.setattr("app.generation.workflow.execute_workflow",
                        lambda engine, configuration, receipt, **kwargs: calls.append(receipt.run_id)
                        or {"status": "completed_with_limitations"})
    headers = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "message/rfc822",
               "X-EML-Filename": FIXTURE.name}
    with TestClient(api, headers=headers) as client:
        response = client.post("/workflow/eml?background=true&cloud_authorized=true",
                               content=FIXTURE.read_bytes())
        assert response.status_code == 202
        assert calls == [UUID(response.json()["run_id"])]


def test_held_intake_cannot_start_or_expose_document(settings):
    scanner = SimpleNamespace(scan=lambda *args: ScanResult(verdict=ScanVerdict.UNVERIFIED))
    api = FastAPI()
    api.include_router(intake_router(settings, IntakeService(settings, scanner)))
    with TestClient(api) as client:
        client.headers["Authorization"] = f"Bearer {TOKEN}"
        response = client.post("/intake/eml", content=FIXTURE.read_bytes(), headers={
            "Content-Type": "message/rfc822", "X-EML-Filename": FIXTURE.name,
        })
        assert response.status_code == 423
        held = response.json()
        root = f"/workflow/{held['run_id']}"
        doc = f"{root}/documents/{held['attachments'][0]['attachment_id']}/{'0' * 64}"
        assert client.post(root + "/start", params={"cloud_authorized": "true"}).status_code == 423
        queued = client.post("/workflow/eml?background=true&cloud_authorized=true",
                             content=FIXTURE.read_bytes(), headers={
                                 "Content-Type": "message/rfc822", "X-EML-Filename": FIXTURE.name,
                             })
        assert queued.status_code == 202
        assert client.get(root + "/progress").json()["status"] == "held"
        assert client.get(doc, params={"view": "preview", "page": 1}).status_code == 423
        assert client.get(doc, params={"view": "export"}).status_code == 423


def test_saved_synthetic_api_and_streamlit_replay(monkeypatch, settings):
    run = os.getenv("FRONTEND_SAVED_SYNTHETIC_RUN")
    if not run:
        pytest.skip("requires an existing authorized synthetic run in configured storage")
    run = str(UUID(run))
    runtime_settings = load_settings()
    token = runtime_settings.intake_api_key.get_secret_value()
    with TestClient(create_app(runtime_settings)) as api:
        root = f"/workflow/{run}"
        assert api.get(root + "/progress").status_code == 401
        auth = {"Authorization": f"Bearer {token}"}
        assert api.get(root + "/progress", headers=auth).json()["stage"] == "verdict_committed"
        verdict = api.get(root, headers=auth).json()
        doc, = verdict["documents"]
        evidence = f"{root}/documents/{doc['attachment_id']}/{doc['revision_id']}"
        assert api.get(evidence).status_code == 401
        assert api.get(evidence, headers=auth).json()["page_count"] == 2
        retrieval_params = {"view": "retrieval", "verdict_id": verdict["verdict_id"]}
        retrieval = api.get(evidence, headers=auth, params=retrieval_params)
        if retrieval.status_code == 503 and (export_path := os.getenv("FRONTEND_SAVED_RETRIEVAL_EXPORT")):
            # An evaluator shell may read the approved export but not the runtime's checkpoint.
            from app.retrieval.checkpoint import read_checkpoint
            from app.storage.document import digest

            revision = doc["revision_id"]
            key = digest(["retrieval-v4", revision, verdict["plan_id"]])
            with pytest.raises(PermissionError):
                read_checkpoint(runtime_settings.processed_dir / "verdict-retrieval" / key, key, revision)
            saved_retrieval = json.loads(Path(export_path).read_bytes())
            assert saved_retrieval["revision_id"] == revision
            monkeypatch.setattr("app.retrieval.checkpoint.read_checkpoint", lambda *args: saved_retrieval)
            retrieval = api.get(evidence, headers=auth, params=retrieval_params)
        assert retrieval.status_code == 200, retrieval.text
        assert retrieval.json()["reranker_status"] == "complete"
        p1 = api.get(evidence, headers=auth, params={"page": 1}).json()
        assert any(unit["kind"] == "cell" for unit in p1["units"])
        p2 = api.get(evidence, headers=auth, params={"page": 2}).json()
        assert any(region["uncertainty"] for region in p2["extraction"]["regions"])
        export = api.get(evidence, headers=auth, params={"view": "export"})
        assert export.headers["content-disposition"].startswith("attachment")
        assert export.json()["pdf_sha256"] == doc["pdf_sha256"]
        cite = next(cite for finding in verdict["findings"] for cite in finding["citations"]
                    if cite["page"] == 1 and cite["bbox"])
        preview = {"view": "preview", "page": 1}
        details = api.get(evidence, headers=auth, params={"view": "citation", "page": 1,
                                                         "source_id": cite["source_id"]}).json()
        assert details["highlight_scope"] == "source_box"
        assert details["quote"] == cite["quote"] and details["bbox"] == cite["bbox"]
        assert details["table_position"]["row"] is not None and details["table_position"]["column"] is not None
        assert details["context"]["row_headers"] and details["context"]["column_headers"]
        whole = api.get(evidence, headers=auth, params=preview)
        marked = api.get(evidence, headers=auth, params={**preview, "source_id": cite["source_id"]})
        assert whole.headers["content-type"] == marked.headers["content-type"] == "image/png"
        plain, outlined = [Image.open(BytesIO(response.content)).convert("RGB") for response in (whole, marked)]
        assert plain.size == outlined.size
        box = ImageChops.difference(plain, outlined).getbbox()
        assert box is not None
        assert p1["analysis"]["rotation"] == 0
        x0, y0, x1, y1 = p1["analysis"]["source_box"]
        sx, sy = plain.width / (x1-x0), plain.height / (y1-y0)
        a, b, c, d = cite["bbox"]
        assert box == pytest.approx(((a-x0)*sx, (b-y0)*sy, (c-x0)*sx, (d-y0)*sy), abs=2)
        assert api.get(evidence, headers=auth, params={
            **preview, "page": 2, "source_id": cite["source_id"],
        }).status_code == 404

        original_client = httpx.Client
        question_requests = []
        previews = []

        def frontend_client(*args, **kwargs):
            def forward(request):
                assert request.headers["Authorization"] == f"Bearer {TOKEN}"
                if request.method == "POST" and request.url.path == root + "/questions":
                    # Replay a known answer at the UI boundary with no provider calls.
                    data = json.loads(request.read())
                    question_requests.append(data)
                    return httpx.Response(200, json={
                        "findings": [next(item for item in verdict["findings"] if item["calculations"])],
                        "uncertainties": [], "limitations": [], "retrieval": None, "context": "synthetic-context",
                    })
                assert request.method == "GET"
                response = api.request(request.method, request.url.raw_path.decode(), headers=auth)
                if request.url.params.get("view") in {"citation", "preview"}:
                    previews.append((request.url.params["view"], response.status_code))
                return response

            return original_client(*args, **kwargs, transport=httpx.MockTransport(forward))

        monkeypatch.setattr(httpx, "Client", frontend_client)
        ui = open_ui(monkeypatch, settings)
        ui.session_state["active_review"] = run
        ui.sidebar.radio[0].set_value("Document History").run()
        assert not ui.exception and not ui.error
        assert not ui.checkbox and not ui.get("file_uploader")
        assert {"Intake and scan", "Business verdict", "Autonomous answers"} <= {item.value for item in ui.subheader}
        messages = " ".join(item.value for item in ui.metric)
        assert "200 GBP" in messages
        assert "20 percent" in messages and "5 percentage points" in messages
        assert any("Could not establish" in warning.value for warning in ui.warning)
        assert any(item.label == "Calculation operand evidence" for item in ui.expander)
        next(item for item in ui.button if "Open PDF" in item.label).click().run()
        assert not ui.exception and previews[-2:] == [("citation", 200), ("preview", 200)], (
            previews, [item.value for item in ui.warning])
        ui.sidebar.radio[0].set_value("AI Analysis").run()
        assert not ui.exception and not ui.error
        assert any("2 of 2 physical pages" in item.value for item in ui.text)
        assert any("Reconstructed table" in item.value for item in ui.markdown)
        assert ui.get("download_button")
        next(item for item in ui.selectbox if item.label == "Physical page").select(2).run()
        assert not ui.exception and any("Region" in warning.value for warning in ui.warning)
        ui.sidebar.radio[0].set_value("Ask AI").run()
        assert not ui.exception and ui.chat_input[0].proto.disabled
        assert not ui.checkbox[0].value
        ui.checkbox[0].check().run()
        ui.chat_input[0].set_value("What was the annual revenue change?").run()
        assert not ui.exception and not ui.error and ui.get("chat_message")
        assert question_requests[0]["cloud_authorized"] and question_requests[0]["revision_id"] == doc["revision_id"]
        assert question_requests[0]["context"] is None
        ui.chat_input[0].set_value("Can you show the operands?").run()
        assert question_requests[-1]["context"] == "synthetic-context"
        before_preview = len(previews)
        next(item for item in ui.button if "Open PDF" in item.label).click().run()
        assert not ui.exception and previews[before_preview:] == [("citation", 200), ("preview", 200)], (
            previews, [item.value for item in ui.warning])
        ui.sidebar.radio[0].set_value("Evaluation").run()
        assert not ui.exception and not ui.error and ui.get("download_button")
        assert any(item.label == "Committed chunks" for item in ui.metric)


def test_saved_chart_renders_raw_values_and_coordinate_uncertainty(tmp_path):
    from app.preprocessing.service import read_checked_manifest, stage_manifest
    from app.schemas.extracted_pdf import ExtractedPdf

    folder = os.getenv("FRONTEND_SAVED_CHART_RECEIPT")
    if not folder:
        doc = UUID(int=2)
        page_id = f"{doc.hex}:1"
        bbox, checksum = [30, 40, 170, 150], "a" * 64
        source_box = [35, 130, 51, 141]
        source_id = f"{page_id}:1:label"
        control = ExtractedPdf.model_validate(dict(
            run_id=UUID(int=1), document_id=doc, sha256="b" * 64, analysis_sha256="c" * 64,
            page_count=1, status="partial", duration_ms=1, pages=[dict(
                page_id=page_id, page_number=1, status="partial", regions=[dict(
                    region_id=f"{page_id}:1", status="blocked", visual_outcome="failed",
                    reason="visual_candidate_needs_grounded_relationships",
                    attempts=[dict(tool="PaddleOCR-VL", status="failed", error="visual_relationships_unverified",
                                   input_artifact_sha256=checksum)],
                    elements=[dict(element_id=source_id, kind="text", bbox=source_box, raw_text="North"), dict(
                        element_id=f"{page_id}:1:reading", kind="chart_or_figure", bbox=bbox, supporting=True,
                        attributes=dict(chart={"columns": ["Area", "Count"], "rows": [["North", "12"]]},
                                        coordinate_precision="figure_scope_only", relationship_coordinates="unverified",
                                        input_artifact_sha256=checksum, text_anchors={"North": {
                                            "status": "matched_native_text", "source_element_id": source_id,
                                            "bbox": source_box,
                                        }}),
                    )],
                )],
            )],
        ))
        stage_manifest(tmp_path, control.model_dump_json().encode())
        folder = str(tmp_path)

    receipt = json.loads(read_checked_manifest(Path(folder).resolve()))
    page, region, candidate = next(
        (page, region, element) for page in receipt["pages"] for region in page["regions"]
        for element in region["elements"] if element["attributes"].get("chart")
        and element["attributes"].get("relationship_coordinates") == "unverified"
    )
    attributes = candidate["attributes"]
    assert candidate["supporting"] and candidate["bbox"]
    assert attributes["input_artifact_sha256"] in {attempt["input_artifact_sha256"] for attempt in region["attempts"]}
    assert attributes["relationship_coordinates"] == "unverified"
    sources = {element["element_id"]: element for region in page["regions"] for element in region["elements"]}
    matched = [(text, anchor) for text, anchor in attributes["text_anchors"].items()
               if anchor["status"] == "matched_native_text"]
    assert matched
    for text, anchor in matched:
        original = sources[anchor["source_element_id"]]
        assert original["bbox"] == anchor["bbox"]
        assert original["raw_text"].strip() == text
    ui = AppTest.from_string(
        "import json\nfrom frontend.streamlit_app import display_extraction\n"
        f"display_extraction(json.loads({json.dumps(page)!r}))\n"
    ).run()
    assert not ui.exception
    assert any("Individual marks or relationships are unverified" in item.value for item in ui.warning)
    displayed = [json.loads(item.value) for item in ui.json]
    assert candidate in displayed
