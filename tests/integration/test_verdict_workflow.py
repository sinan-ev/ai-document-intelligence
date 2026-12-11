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
from app.generation.workflow import execute_workflow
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
