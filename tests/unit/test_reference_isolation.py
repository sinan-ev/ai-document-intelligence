import json
from pathlib import Path
from email import policy
from email.parser import BytesParser
import subprocess
import sys
from uuid import UUID
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from scripts.check_reference_isolation import STAGES, evaluator_probe, gate, load_json_object, runtime_probe
from scripts.run_synthetic_isolation import FIXTURE, fresh_message
from scripts import run_synthetic_isolation as runner


def test_financial_schema_has_no_reference_data():
    schema = json.loads(Path("evaluation/financial-reference.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    assert not Draft202012Validator(schema).is_valid({})


def test_combined_gate_accepts_only_passing_formal_report_for_same_runtime_sid():
    runtime = {"path_sha256": "a" * 64, "read_access": "denied", "account_sid": "S-1-5-100"}
    evaluator = {"path_sha256": "a" * 64, "read_access": "verified", "account_sid": "S-1-5-101",
                 "marker_found": dict.fromkeys(STAGES, False)}
    formal = {"pass": True, "account_sid": runtime["account_sid"], "reference_probe": runtime}
    assert gate(formal, evaluator)
    assert not gate({**formal, "pass": False}, evaluator)
    assert not gate({**formal, "account_sid": evaluator["account_sid"]}, evaluator)
    assert not gate(formal, {**evaluator, "marker_found": dict.fromkeys(STAGES, 0)})


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-be"])
def test_load_json_accepts_supported_encodings(tmp_path, encoding):
    path = tmp_path / "report.json"
    payload = '{"result":{"pass":true}}'
    data = payload.encode(encoding)
    path.write_bytes(b"\xfe\xff" + data if encoding == "utf-16-be" else data)
    assert load_json_object(path) == {"result": {"pass": True}}


@pytest.mark.parametrize("data", [
    b'{"pass": true, "pass": false}', b'{"result": NaN}', b"[]", b"{} trailing",
    b"\xff", "{}".encode("utf-16-le"), "{}".encode("utf-32"),
])
def test_load_json_rejects_invalid_or_ambiguous_reports(tmp_path, data):
    path = tmp_path / "report.json"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        load_json_object(path)


def test_fresh_synthetic_delivery_preserves_original_mime_bytes():
    original = FIXTURE.read_bytes()
    first = fresh_message(original, UUID(int=1))
    second = fresh_message(original, UUID(int=2))
    assert first != second and first.partition(b"\n")[2] == original
    parser = BytesParser(policy=policy.default)
    before, after = [parser.parsebytes(value) for value in (original, first)]
    assert before.get_body().get_content() == after.get_body().get_content()
    assert [part.get_payload(decode=True) for part in before.iter_attachments()] == [
        part.get_payload(decode=True) for part in after.iter_attachments()]


@pytest.mark.parametrize("capture_reasoning", [False, True])
def test_export_publication_requires_both_model_stages(tmp_path, monkeypatch, capture_reasoning):
    verdict = {"verdict_id": "committed", "documents": [{"revision_id": "rev"}], "plan_id": "plan",
               "findings": [{"calculations": ["verified"]}], "ai_audit": [{"outcome": "complete"}] * 2}

    def execute(*args, **kwargs):
        observe = runner.request_observer.get()
        observe(runner.Stage.PLANNING, "rev", {"model": "synthetic"})
        if capture_reasoning:
            observe(runner.Stage.GENERATION, "rev", {"model": "synthetic"})
        return verdict

    monkeypatch.setattr(runner, "open_engine", lambda settings: SimpleNamespace(dispose=lambda: None))
    monkeypatch.setattr(runner, "execute_workflow", execute)
    monkeypatch.setattr(runner, "read_verdict", lambda *args, **kwargs: verdict)
    monkeypatch.setattr(runner, "committed_exports", lambda *args: dict.fromkeys(
        {"storage", "chunks", "index", "retrieval"}, ["verified"]))
    map_file = tmp_path / "export-map.json"
    if capture_reasoning:
        runner.run_and_export(tmp_path, None, SimpleNamespace(run_id="test"))
        paths = json.loads(map_file.read_text(encoding="utf-8"))
        assert paths.keys() == STAGES and all(Path(path).is_file() for path in paths.values())
    else:
        with pytest.raises(ValueError, match="Missing fresh outbound request"):
            runner.run_and_export(tmp_path, None, SimpleNamespace(run_id="test"))
        assert not map_file.exists()
    assert runner.request_observer.get() is None


def test_gate_rejects_same_identity_missing_file_and_leaked_marker(tmp_path, monkeypatch):
    sentinel = tmp_path / "synthetic-isolation-sentinel.txt"
    marker = b"ASSESSMENT_TEST_SENTINEL_" + b"a" * 64
    sentinel.write_bytes(marker)
    stages = {stage: tmp_path / f"{stage}.json" for stage in STAGES}
    for path in stages.values():
        path.write_text('{"synthetic":true}', encoding="utf-8")
    monkeypatch.setattr("scripts.check_reference_isolation.identity", lambda: "S-1-5-100")
    evaluator = evaluator_probe(sentinel, stages)
    readable = runtime_probe(sentinel)
    assert readable["read_access"] == "allowed" and not gate(readable, evaluator)
    with pytest.raises(ValueError):
        evaluator_probe(sentinel, {"storage": stages["storage"]})
    exported = stages["planning-request"]
    exported.write_bytes(b"x" * (1024 * 1024 - 11) + marker.decode().encode("utf-16-le"))
    assert evaluator_probe(sentinel, stages)["marker_found"]["planning-request"]
    assert not gate({**readable, "read_access": "denied"}, evaluator)
    sentinel.unlink()
    assert runtime_probe(sentinel)["read_access"] == "missing"


@pytest.mark.parametrize(("module", "flag"), [
    ("scripts.check_reference_isolation", "runtime"),
    ("scripts.check_reference_isolation", "evaluator"),
    ("scripts.check_runtime_identity", "--sentinel"),
])
def test_cli_reports_exact_required_sentinel_name_before_checks(module, flag, tmp_path):
    path = tmp_path / "sentinel.txt"
    args = [sys.executable, "-m", module, flag, str(path)]
    if flag == "evaluator":
        args.append(str(tmp_path / "unused.json"))
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode == 2
    assert "Use the disposable file named synthetic-isolation-sentinel.txt." in result.stderr
    assert not result.stdout
    assert "Traceback" not in result.stderr
