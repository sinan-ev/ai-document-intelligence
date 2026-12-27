"""Synthetic Streamlit uploads through the real FastAPI workflow and durable stores."""

import json
import os
from email import policy
from email.message import EmailMessage
from hashlib import sha256
from time import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from streamlit.testing.v1 import AppTest

from app.core.config import Settings
from app.core.logging import Stage
from app.generation import verdict, workflow
from app.main import create_app
from app.planning import service as planning
from app.storage.postgres import migrate, open_engine
from app.storage.schema_v1 import embeddings, records
from frontend import streamlit_app


def synthetic_email():
    import pymupdf

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((70, 90), "Synthetic catalog")
        page = pdf.new_page()
        page.insert_text((70, 90), "Correspondence email: catalog@example.test")
        source = pdf.tobytes(no_new_id=True)
    message = EmailMessage(policy=policy.SMTP)
    message["From"] = "editor@example.test"
    message["To"] = "reader@example.test"
    message["Subject"] = "Independent upload fixture"
    message["Message-ID"] = "<catalog-fixture@example.test>"
    message["Date"] = "Mon, 8 Jun 2026 09:00:00 +0000"
    message.set_content("Please find the correspondence email on the final physical PDF page.")
    message.add_attachment(source, maintype="application", subtype="pdf", filename="catalog.pdf")
    return message.as_bytes(), source


@pytest.fixture
def upload_database(tmp_path):
    port = os.getenv("DOCINTEL_UPLOAD_TEST_POSTGRES_PORT")
    if port is None:
        pytest.skip("requires a disposable pgvector instance and the local OCR, BGE and ClamAV stack")
    settings = Settings(
        _env_file=None, data_dir=tmp_path / "upload", intake_api_key="synthetic-upload-test",
        clamav_port=int(os.getenv("DOCINTEL_UPLOAD_TEST_CLAMAV_PORT", "3310")),
        postgres_port=int(port), postgres_user="docintel_ci", postgres_db="docintel_upload_ci",
        postgres_password="disposable-upload-fixture",
    )
    engine = open_engine(settings)
    migrate(engine)
    try:
        yield settings, engine
    finally:
        engine.dispose()


def test_frontend_upload_auto_commits_renders_and_reprocesses(upload_database, monkeypatch):
    settings, engine = upload_database
    eml, pdf = synthetic_email()
    provider_calls = []

    def plan_reply(settings, revision_id, stage, request, accept, **kwargs):
        assert stage == Stage.PLANNING
        provider_calls.append(stage)
        segments = json.loads(request["messages"][1]["content"])["segments"]
        source, = segments
        assert "final physical PDF page" in source["text"]
        return accept(json.dumps({
            "objective": "Find the catalog correspondence inbox",
            "requests": [{"source_id": source["source_id"], "request": source["text"], "status": "applicable"}],
            "tasks": [{
                "objective": "Identify the correspondence email on the final physical PDF page",
                "source_ids": [source["source_id"]], "source_requests": [source["text"]],
                "scope": "Attached catalog", "deadline": None,
                "evidence_requirements": ["Final physical page and original correspondence email"],
                "search_terms": ["correspondence email"], "periods": [], "calculation_intent": None,
                "formal_decision": False, "operations": [{"operation": "retrieve", "periods": []}],
            }],
            "unresolved": [],
        }), {"outcome": "complete"})

    def forbid_provider(*args, **kwargs):
        pytest.fail("This synthetic workflow must not make a network model request")

    def reasoning_reply(settings, revision_id, stage, request, accept, **kwargs):
        assert stage == Stage.GENERATION
        provider_calls.append(stage)
        prompt = json.loads(request["messages"][-1]["content"])
        candidates = [item for item in prompt["evidence"]
                      if item.get("page") == 2 and "catalog@example.test" in item.get("text", "")
                      and "T1" in item["allowed_tasks"]]
        assert candidates
        audit = {"outcome": "complete"}
        if kwargs.get("attempts") is not None:
            kwargs["attempts"].append(audit)
        return accept(json.dumps({"findings": [{
            "task": "T1", "mode": "quote", "citations": [candidates[0]["id"]],
            "decision": None, "calculations": [],
        }]}), audit)

    monkeypatch.setattr(planning, "structured_call", plan_reply)
    monkeypatch.setattr(planning, "scheduled_groq_request", forbid_provider)
    monkeypatch.setattr(verdict, "structured_call", reasoning_reply)
    monkeypatch.delenv("DOCINTEL_HISTORICAL_RECOVERY", raising=False)
    monkeypatch.delenv("DOCINTEL_PAUSE_NEW_EXTRACTION", raising=False)
    monkeypatch.setenv("DOCINTEL_FRONTEND_MODE", "local")
    credential = settings.intake_api_key.get_secret_value()
    monkeypatch.setattr(streamlit_app, "local_session", lambda: streamlit_app.ApiSession(credential))
    paths = []

    with TestClient(create_app(settings)) as api:
        def request(token, method, path, **kwargs):
            assert token.permits(method, path)
            paths.append((method, path, kwargs.get("params", {})))
            kwargs.pop("timeout", None)
            headers = {**kwargs.pop("headers", {}), "Authorization": "Bearer " + token.token}
            return api.request(method, path, headers=headers, **kwargs)

        monkeypatch.setattr(streamlit_app, "request", request)

        def main():
            from frontend.streamlit_app import main
            main()

        def upload():
            ui = AppTest.from_function(main, default_timeout=360)
            ui.session_state["access_until"] = time() + 600
            ui.session_state["navigation"] = "Process Email"
            ui.run()
            ui.file_uploader[0].upload("catalog.eml", eml, "message/rfc822")
            next(button for button in ui.button if button.label == "Process Email").click().run()
            assert not ui.exception
            assert ui.radio[0].value == "AI Analysis"
            assert any("Consolidated verdict" in item.value for item in ui.markdown)
            assert any("catalog@example.test" in item.value for item in ui.markdown)
            assert any(item.value == "Verified original email excerpt" for item in ui.caption)
            assert not any("verbatim question link is unavailable" in item.value for item in ui.caption)
            return ui

        ui = upload()
        run_id = ui.query_params["run"]
        headers = {"Authorization": "Bearer " + credential}
        receipt = api.get(f"/intake/{run_id}", headers=headers).json()
        assert receipt["email"]["sha256"] == sha256(eml).hexdigest()
        attachment, = receipt["attachments"]
        assert attachment["scan"]["verdict"] == "clean"
        first_response = api.get(f"/workflow/{run_id}", headers=headers)
        assert first_response.status_code == 200, first_response.text
        first = first_response.json()
        document, = first["documents"]
        assert document["pdf_sha256"] == sha256(pdf).hexdigest()
        assert document["pages"] == 2
        assert document["vector"]["complete"] and document["chunks"] > 0
        assert document["retrieval"]["reranker"] == "complete"
        evidence_url = f"/workflow/{run_id}/documents/{document['attachment_id']}/{document['revision_id']}"
        retrieval = api.get(evidence_url, headers=headers,
                            params={"view": "retrieval", "verdict_id": first["verdict_id"]})
        assert retrieval.status_code == 200, retrieval.text
        finding, = first["findings"]
        assert finding["status"] == "reported"
        cite = finding["citations"][0]
        assert cite["page"] == 2 and cite["bbox"] and cite["raw_reading_ids"]
        with engine.connect() as db:
            assert db.scalar(select(records.c.raw_text).where(
                records.c.revision_id == document["revision_id"], records.c.id == cite["source_id"]
            ))
            assert db.scalar(select(embeddings.c.revision_id)
                             .where(embeddings.c.revision_id == document["revision_id"]).limit(1))

        citation_button = f"citation-verdict-{first['verdict_id']}-0-0"
        next(button for button in ui.button if button.key == citation_button).click().run()
        assert not ui.exception
        assert any(method == "GET" and params.get("view") == "preview" and params.get("page") == 2
                   and params.get("source_id") == cite["source_id"]
                   for method, _, params in paths)
        assert ui.get("image")

        assert upload().query_params["run"] == run_id
        assert api.get(f"/workflow/{run_id}", headers=headers).json()["verdict_id"] == first["verdict_id"]
        monkeypatch.setattr(workflow, "VERDICT_REVISION", workflow.VERDICT_REVISION + 1)
        assert upload().query_params["run"] == run_id
        revised = api.get(f"/workflow/{run_id}", headers=headers).json()
        assert revised["verdict_id"] != first["verdict_id"]
        assert revised["previous_verdict_id"] == first["verdict_id"]
        assert revised["documents"][0]["revision_id"] == document["revision_id"]
        historical = api.get(f"/workflow/{run_id}", params={"verdict_id": first["verdict_id"]}, headers=headers)
        assert historical.json() == first
        assert provider_calls == [Stage.PLANNING, Stage.GENERATION, Stage.GENERATION]
        posts = [(path, params) for method, path, params in paths if method == "POST"]
        assert posts == [("/workflow/eml", {"background": "true", "cloud_authorized": "true"})] * 3
