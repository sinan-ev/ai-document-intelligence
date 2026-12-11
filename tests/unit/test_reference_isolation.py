import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from scripts.check_reference_isolation import STAGES, evaluator_probe, gate, runtime_probe


def test_financial_schema_has_no_reference_data():
    schema = json.loads(Path("evaluation/financial-reference.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    assert not Draft202012Validator(schema).is_valid({})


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
