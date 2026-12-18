"""Focused Decimal and live synthetic verdict checks."""

import asyncio
import json
import os
from time import monotonic, sleep, time
from io import BytesIO
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from app.calculations.decimal_ops import Operand, VerificationError, calculate, read_number
from app.core.config import Settings
from app.core.logging import configure_logging
from app.core.exceptions import SecurityError
from app.generation.workflow import _execute, execute_workflow, findings_need_retry
from app.main import create_app
from app.schemas.intake import IntakeStatus


def test_decimal_operations_reject_invalid_context():
    prior = Operand(Decimal("80.00"), ("prior",), ("FY 2023",), "entity", "Sales", "currency", "GBP", "whole")
    current = replace(prior, value=Decimal("100.50"), ids=("current",), periods=("FY 2024",))
    delta, rounded = calculate("absolute_change", [prior, current], annual=True)
    assert format(delta.value, "f") == "20.50" and not rounded
    assert calculate("percent_change", [prior, current], annual=True)[0].value == Decimal("25.625")
    assert read_number("(1,234.50)") == Decimal("-1234.50")
    for corrupted in (replace(current, metric="Profit"), replace(current, currency="EUR"),
                      replace(current, scope="other"), replace(current, periods=("FY 2025",)),
                      replace(current, scale="thousands")):
        with pytest.raises(VerificationError):
            calculate("percent_change", [prior, corrupted], annual=True)
    with pytest.raises(VerificationError, match="nonpositive_baseline"):
        calculate("percent_change", [replace(prior, value=Decimal(0)), current])
    with pytest.raises(VerificationError, match="zero_denominator"):
        calculate("ratio", [current, replace(current, value=Decimal(0), ids=("zero",))])


def test_only_abstained_or_partial_findings_are_selected_for_retry():
    assert findings_need_retry([{"status": "abstained", "reason": "insufficient_verified_evidence"}])
    assert findings_need_retry([{"status": "partial", "reason": None}])
    assert findings_need_retry([{"status": "abstained", "reason": "unknown_operand"}])
    assert not findings_need_retry([{"status": "reported", "reason": None}])
    assert not findings_need_retry([{"status": "calculated", "reason": None}])


def test_committed_retry_reuses_revision_before_snapshot_admission(monkeypatch, tmp_path):
    from app.generation import workflow

    run_id, attachment_id = "run", "attachment"
    receipt = SimpleNamespace(
        run_id=run_id, email=SimpleNamespace(sha256="email-hash"),
        attachments=[SimpleNamespace(attachment_id=attachment_id, detected_type="application/pdf",
                                     integrity=SimpleNamespace(sha256="pdf-hash"))])
    prior = {"email_sha256": "email-hash", "findings": [], "documents": [], "workflow_revision": "current"}
    identity = {"id": "revision", "email_sha256": "email-hash", "pdf_sha256": "pdf-hash"}
    monkeypatch.setattr(workflow, "read_verdict", lambda *args, **kwargs: prior)
    monkeypatch.setattr(workflow, "workflow_revision", lambda settings: "current")
    monkeypatch.setattr(workflow, "committed_revision_identities",
                        lambda *args, **kwargs: {"revision": identity})
    monkeypatch.setattr(workflow, "add_calculation_context", lambda *args: "reused")
    monkeypatch.setattr(workflow, "admit_snapshot", lambda *args, **kwargs: pytest.fail("snapshot admission reran"))
    result = _execute(object(), SimpleNamespace(processed_dir=tmp_path), receipt, run_id, 0, False, lambda _: None)
    assert result == "reused"


def test_committed_revision_reuse_requires_exact_intake_sources(monkeypatch):
    from contextlib import nullcontext
    from app.generation import workflow

    class DB:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def execute(self, _):
            return SimpleNamespace(mappings=lambda: SimpleNamespace(all=lambda: [row]))

    class Engine:
        def connect(self):
            return DB()

    run_id, attachment_id = "run", "attachment"
    row = {"id": "revision", "run_id": run_id, "document_id": attachment_id,
           "email_sha256": "email-hash", "pdf_sha256": "pdf-hash"}
    receipt = SimpleNamespace(
        run_id=run_id, email=SimpleNamespace(sha256="email-hash"),
        attachments=[SimpleNamespace(attachment_id=attachment_id, detected_type="application/pdf",
                                     integrity=SimpleNamespace(sha256="pdf-hash"))])
    verdict = {"email_sha256": "email-hash", "documents": [
        {"revision_id": "revision", "attachment_id": attachment_id, "pdf_sha256": "pdf-hash"}]}
    monkeypatch.setattr(workflow, "open_clean_attachment_receipt", lambda *args: nullcontext())
    identities = workflow.committed_revision_identities(Engine(), SimpleNamespace(originals_dir="clean"),
                                                        receipt, verdict)
    assert list(identities) == ["revision"]
    verdict["documents"][0]["pdf_sha256"] = "other-hash"
    assert workflow.committed_revision_identities(Engine(), SimpleNamespace(originals_dir="clean"),
                                                  receipt, verdict) is None


def test_held_intake_cannot_enter_verdict_workflow():
    with pytest.raises(SecurityError, match="accepted intake"):
        execute_workflow(None, None, SimpleNamespace(status=IntakeStatus.HELD), cloud_authorized=True)


def test_live_synthetic_verdict():
    if os.getenv("STEP12_TEST") != "1":
        pytest.skip("requires approved live synthetic input, Groq and local services")
    configure_logging("INFO")
    settings = Settings(data_dir=Path(os.getenv("STEP12_DATA", ".cache/step12-live")),
                        intake_api_key="synthetic-step12-intake", postgres_port=int(os.getenv("POSTGRES_PORT", 15432)))
    headers = {"Authorization": "Bearer synthetic-step12-intake", "Content-Type": "message/rfc822",
               "X-EML-Filename": "business_review.eml"}
    source = Path("tests/fixtures/synthetic/business_review.eml").read_bytes()

    async def verify():
        transport = httpx.ASGITransport(app=create_app(settings))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            url = "/workflow/eml"
            assert (await client.post(url, content=source)).status_code == 401
            assert (await client.post(url, content=source, headers=headers)).status_code == 403
            params = {"cloud_authorized": "true"}
            response = await client.post(url, content=source, headers=headers, params=params)
            assert response.status_code == 201, response.json().get("detail")
            result = response.json()
            verdict = result["verdict"]
            Path(".cache/step12-synthetic-verdict.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            readback = await client.get("/workflow/" + verdict["run_id"], headers=headers)
            assert readback.status_code == 200 and readback.json() == verdict
            if verdict["previous_verdict_id"]:
                previous = await client.get("/workflow/" + verdict["run_id"], headers=headers,
                                            params={"verdict_id": verdict["previous_verdict_id"]})
                assert previous.status_code == 200
                prior = previous.json()
                assert prior["ai_audit"] == verdict["ai_audit"][:len(prior["ai_audit"])]
                older = {item["task"]: item for item in prior["findings"]}
                for finding in verdict["findings"]:
                    original = older[finding["task"]]
                    if original["status"] != "abstained":
                        assert finding.get("amends_finding_id", finding["id"]) == original["id"]
                older_operations = {calc["id"] for item in prior["findings"] for calc in item["calculations"]}
                assert older_operations <= {calc["id"] for item in verdict["findings"] for calc in item["calculations"]}
            duplicate = await client.post(url, content=source, headers=headers, params=params)
            assert duplicate.status_code == 201 and duplicate.json()["verdict"] == verdict
            return result

    result = asyncio.run(verify())
    verdict = result["verdict"]
    assert all(item["scan"]["verdict"] == "clean" for item in result["intake"]["attachments"])
    assert sum(item["pages"] for item in verdict["documents"]) == 2
    assert {p["status"] for p in verdict["instructions"]} >= {"applicable", "superseded"}
    operations = {item["operation"]: item for finding in verdict["findings"] for item in finding["calculations"]}
    assert Decimal(operations["absolute_change"]["value"]) == Decimal("200")
    assert Decimal(operations["percent_change"]["value"]) == Decimal("20")
    assert Decimal(operations["percentage_point_difference"]["value"]) == Decimal("5")
    assert operations["percentage_point_difference"]["comparison"] == "above"
    approval, = [finding for finding in verdict["findings"] if "expansion" in finding["objective"].casefold()]
    assert approval["status"] == "abstained" and not approval["calculations"]
    assert all(cite["page"] and cite["bbox"] for finding in verdict["findings"]
               if finding["status"] == "calculated" for cite in finding["citations"])
    assert verdict["limitations"] and verdict["status"] == "completed_with_limitations"
    assert all(item["graph"]["complete"] and item["retrieval"]["reranker"] == "complete"
               for item in verdict["documents"])
    print("Verdict", verdict["verdict_id"], "workflow ms", verdict["duration_ms"],
          "status", verdict["status"], "AI", verdict["ai_audit"])


def test_live_streamlit_upload(monkeypatch, tmp_path):
    if os.getenv("STEP12_STREAMLIT") != "1":
        pytest.skip("requires the live synthetic FastAPI server on loopback port 8000")
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    from app.core.browser_access import approve

    fixture = Path("tests/fixtures/synthetic/business_review.eml")
    upload = BytesIO(fixture.read_bytes())
    upload.name = fixture.name
    upload.size = fixture.stat().st_size
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: upload)
    key = "synthetic-step12-intake"
    settings = Settings(_env_file=None, data_dir=tmp_path / "browser-test", intake_api_key=key)
    monkeypatch.setattr("app.core.config.load_settings", lambda: settings)
    get_option = st.get_option
    monkeypatch.setattr(st, "get_option", lambda name: "127.0.0.1" if name == "server.address" else get_option(name))
    app = AppTest.from_file(Path("frontend/streamlit_app.py").resolve(), default_timeout=1200).run()
    approve(settings.data_dir, key, app.session_state["request_id"], now=time())
    next(item for item in app.button if item.label == "Confirm local approval").click().run()
    app.sidebar.radio[0].set_value("Process Email").run()
    app.checkbox[0].check()
    next(item for item in app.button if item.label == "Process Email").click().run()
    deadline = monotonic() + 1200
    while "processing" in app.session_state and app.session_state["processing"] and monotonic() < deadline:
        sleep(2)
        app.run()
    assert not app.exception and not app.error, [error.value for error in app.error]
    run = next(item.value.split()[-1] for item in app.caption if item.value.startswith("Run ID "))
    app.sidebar.radio[0].set_value("Processing History").run()
    next(item for item in app.selectbox if item.label == "Saved review").select(run).run()
    response = httpx.get("http://127.0.0.1:8000/workflow/" + run,
                         headers={"Authorization": f"Bearer {key}"}, trust_env=False)
    response.raise_for_status()
    verdict = response.json()
    Path(".cache/step12-cold-verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")
    assert any(item.value == "Business verdict" for item in app.subheader)
    messages = " ".join(item.value for item in app.text)
    assert "200 GBP" in messages and "20 percent" in messages and "5 percentage points" in messages
    assert "Comparison: above" in messages
    assert any("Could not establish" in warning.value for warning in app.warning)
    assert verdict["documents"][0]["graph"]["complete"]
    assert verdict["documents"][0]["retrieval"]["reranker"] == "complete"
    print("Cold Streamlit verdict", verdict["verdict_id"], "workflow ms", verdict["duration_ms"],
          "AI", verdict["ai_audit"])


@pytest.mark.parametrize("cloud_authorized", [False, True])
def test_normal_workflow_preserves_latest_verified_findings(
        monkeypatch, tmp_path, cloud_authorized):
    from app.generation import workflow

    base = {
        "verdict_id": "base-verdict",
        "plan_id": "plan",
        "findings": [
            {"task": "task-a", "status": "abstained",
             "reason": "insufficient_verified_evidence"},
            {"task": "task-b", "status": "reported",
             "reason": None},
        ],
    }

    latest = {
        "verdict_id": "improved-verdict",
        "workflow_revision": "current",
        "plan_id": "plan",
        "findings": [
            {"task": "task-a", "status": "calculated",
             "reason": None},
            {"task": "task-b", "status": "reported",
             "reason": None},
        ],
    }

    def read_saved(*args, **kwargs):
        if kwargs.get("request_key"):
            return base
        return latest

    def forbidden(*args, **kwargs):
        pytest.fail("Verified findings must not be processed again")

    monkeypatch.setattr(workflow, "read_verdict", read_saved)
    monkeypatch.setattr(workflow, "workflow_revision", lambda settings: "current")

    monkeypatch.setattr(
        workflow, "committed_revision_identities",
        lambda *args: {"revision": {"id": "revision"}}
    )

    monkeypatch.setattr(
        workflow, "add_calculation_context",
        lambda engine, run_id, result, identities: result
    )

    monkeypatch.setattr(workflow, "reason", forbidden)
    monkeypatch.setattr(workflow, "retrieve_checkpoint", forbidden)
    monkeypatch.setattr(workflow, "admit_snapshot", forbidden)
    monkeypatch.setattr(workflow, "commit_verdict", forbidden)

    result = workflow._execute(
        object(),
        SimpleNamespace(processed_dir=tmp_path),
        SimpleNamespace(),
        "synthetic-run",
        0,
        cloud_authorized,
        lambda _: None,
    )

    assert result == latest
    assert result["findings"][0]["status"] == "calculated"


def test_retry_preserves_verified_sibling_findings(
        monkeypatch, tmp_path):
    from app.generation import workflow

    verified = {
        "task": "task-a",
        "id": "verified-finding",
        "status": "calculated",
        "reason": None,
    }

    pending = {
        "task": "task-b",
        "status": "abstained",
        "reason": "insufficient_verified_evidence",
    }

    base = {
        "verdict_id": "base",
        "findings": [
            {"task": "task-a", "status": "abstained",
             "reason": "insufficient_verified_evidence"},
            pending,
        ],
    }

    latest = {
        "verdict_id": "latest",
        "workflow_revision": "current",
        "plan_id": "plan",
        "findings": [verified, pending],
        "ai_audit": [],
    }

    def read_saved(*args, **kwargs):
        if kwargs.get("request_key"):
            return base if not checkpoint_reads else None
        return latest

    checkpoint_reads = []

    def read_checkpointed_verdict(*args, **kwargs):
        result = read_saved(*args, **kwargs)
        if kwargs.get("request_key"):
            checkpoint_reads.append(kwargs["request_key"])
        return result

    monkeypatch.setattr(
        workflow, "read_verdict", read_checkpointed_verdict
    )
    monkeypatch.setattr(workflow, "workflow_revision", lambda settings: "current")

    monkeypatch.setattr(
        workflow, "committed_revision_identities",
        lambda *args: {"revision": {"id": "revision"}}
    )

    monkeypatch.setattr(
        workflow, "read_plan",
        lambda *args: {"plan_id": "plan", "plan": {}}
    )

    monkeypatch.setattr(
        workflow, "has_current_operations",
        lambda *args: True
    )

    monkeypatch.setattr(
        workflow, "retrieve_checkpoint",
        lambda *args: {}
    )

    def reason(*args, retained, **kwargs):
        assert retained == [verified]
        return [
            *retained,
            {"task": "task-b", "status": "reported",
             "reason": None},
        ], []

    monkeypatch.setattr(workflow, "reason", reason)

    monkeypatch.setattr(
        workflow, "commit_verdict",
        lambda engine, run_id, key, plan, payload: payload
    )

    monkeypatch.setattr(
        workflow, "add_calculation_context",
        lambda engine, run_id, result, identities: result
    )

    result = workflow._execute(
        object(),
        SimpleNamespace(processed_dir=tmp_path),
        SimpleNamespace(),
        "synthetic-run",
        0,
        True,
        lambda _: None,
    )

    assert result["findings"][0] == verified
    assert result["previous_verdict_id"] == "latest"
    assert len(result["findings"]) == 2
    assert len(checkpoint_reads) == 2
