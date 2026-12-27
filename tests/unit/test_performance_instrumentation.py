import json
from hashlib import sha256
from pathlib import Path
import subprocess
from uuid import UUID

import pytest
from sqlalchemy import create_engine, text

from app.core.performance import instrument_database, record, span, trace_attempt
from app.storage.intake import write_artifact
from scripts.performance_benchmark import benchmark_input, center_in, covers_offsets, run_benchmark, save, score


def test_opt_in_trace_separates_attempts_and_does_not_log_payloads(tmp_path, monkeypatch):
    monkeypatch.delenv("DOCINTEL_PERFORMANCE_TRACE", raising=False)
    with trace_attempt(tmp_path, "intake"), span(1, "stage"):
        record("worker_launch_attempts")
    assert not (tmp_path / "performance").exists()

    monkeypatch.setenv("DOCINTEL_PERFORMANCE_TRACE", "1")
    engine = create_engine("sqlite:///:memory:")
    instrument_database(engine)
    with pytest.raises(ValueError, match="confidential exception"), trace_attempt(tmp_path, "intake"):
        with span(1, "stage"):
            write_artifact(tmp_path / "artifact.bin", [b"confidential bytes"])
            with span(2, "scan"):
                record("scan_calls")
        with span(7, "stage"), engine.connect() as connection:
            connection.execute(text("select :payload"), {"payload": "credential value"})
        raise ValueError("confidential exception")
    report_file, = (tmp_path / "performance").glob("*.json")
    encoded = report_file.read_text(encoding="utf-8")
    assert all(secret not in encoded for secret in ("confidential", "credential", str(tmp_path)))
    report = json.loads(encoded)
    stages = report["stages"]
    assert len(stages) == 14 and stages["13"]["name"] == "evaluation"
    assert report["outcome"] == "raised"
    assert stages["01"]["metrics"]["artifact_write_bytes"]["sum"] == len(b"confidential bytes")
    assert stages["02"]["metrics"]["scan_calls"]["count"] == 1
    assert stages["07"]["metrics"]["db_single_statements"]["count"] == 1
    assert stages["07"]["metrics"]["db_execution_ms"]["count"] == 1


def test_benchmark_miniature_is_reproducible_and_separates_reference(tmp_path):
    worker = Path(".venv-paddle/Scripts/python.exe")
    if not worker.is_file():
        pytest.skip("Requires the already-installed PyMuPDF worker.")
    program = (
        "from pathlib import Path; from uuid import UUID; "
        "from tests.fixture_generators.generate_scale_benchmark import prepare; "
        "import sys; "
        "prepare(Path(sys.argv[1]), Path(sys.argv[2]), UUID(int=1), page_count=6)"
    )
    inputs, references = [], []
    for index in range(2):
        input_dir, reference = tmp_path / f"input-{index}", tmp_path / f"evaluation-{index}"
        subprocess.run([str(worker), "-B", "-c", program, str(input_dir), str(reference)],
                       timeout=30, check=True)
        inputs.append(benchmark_input(input_dir, pages=6))
        references.append((reference / "expected.json").read_bytes())
        assert {f.name for f in input_dir.iterdir()} == {"benchmark.eml", "input-manifest.json"}
    assert inputs[0] == inputs[1] and references[0] == references[1]
    spec = json.loads(references[0])
    assert [item["kind"] for item in spec["page_population"]] == [
        "summary", "table", "chart", "scan", "rotation", "narrative",
    ]
    assert spec["expected_findings"]["percentage_point_difference"] == 4
    assert len(spec["page_population"][2]["chart_marks"]) == 3
    assert UUID(inputs[0][2])
    with pytest.raises(ValueError, match="matching prepared synthetic"):
        benchmark_input(tmp_path / "input-0")  # A miniature cannot be sent through the full runner.


def test_benchmark_requires_cloud_consent_and_scores_coverage_strictly(tmp_path):
    with pytest.raises(ValueError, match="explicit cloud authorization"):
        run_benchmark(tmp_path, tmp_path, "cold", False)
    assert covers_offsets([(2, 5), (0, 2)], 5)
    assert not covers_offsets([(0, 2), (3, 5)], 5)
    assert not covers_offsets([(0, 3), (2, 5)], 5)
    assert center_in([3, 3, 7, 7], [0, 0, 10, 10])
    assert not center_in(None, [0, 0, 10, 10])


def test_offline_scoring_reports_missing_fields_and_conflicting_answers(tmp_path):
    reference, run = tmp_path / "private", tmp_path / "exports"
    reference.mkdir()
    run.mkdir()
    page = {"page": 1, "fields": [{"text": "Inspections", "zone": [0, 0, 10, 10]},
                                  {"text": "missing", "zone": [10, 10, 20, 20]}]}
    save(reference / "expected.json", {"pages": 1, "page_population": [page], "eml_sha256": "eml",
         "pdf_sha256": "pdf", "latest_instruction": "new", "superseded_instruction": "old",
         "expected_findings": {"source_page": 1, "absolute_change": 2, "percent_change": 20,
                               "percentage_point_difference": 4, "comparison": "above"}})
    truth = (reference / "expected.json").read_bytes()
    (reference / "expected.sha256").write_text(sha256(truth).hexdigest(), encoding="ascii")
    save(run / "intake.json", {"status": "accepted", "email": {"sha256": "eml"}, "attachments": [
        {"integrity": {"sha256": "pdf"}, "scan": {"verdict": "clean"}},
    ]})
    save(run / "verdict.json", {"findings": [{"status": "calculated", "objective": "Quantify results",
         "citations": [{"page": 1, "bbox": [1, 1, 9, 9], "original_sha256": "pdf"}],
         "calculations": [{"operation": "absolute_change", "value": "2"},
                          {"operation": "absolute_change", "value": "3"}]}],
         "instructions": [{"request": "new", "status": "applicable"}, {"request": "old", "status": "superseded"}]})
    save(run / "document.json", {"pdf_sha256": "pdf", "manifests": {
        "extraction": {"pages": [{"page_number": 1, "status": "partial"}]},
        "reconstruction": {"units": [{"id": "u", "page": 1, "text": "Inspections", "bbox": [1, 1, 9, 9]}]},
        "chunking": {"chunks": [{"fragments": [{"unit_id": "u", "start": 0, "end": 11}]}]},
    }})
    save(run / "retrieval.json", {"results": [], "reranker_status": "no_candidates"})
    result = score(reference, run)
    assert result["integrity"] and result["chronology"]
    assert result["page_status"] == {1: "partial"}
    assert result["matched_fields"] == result["chunk_covered_fields"] == 1
    assert result["missing_fields"] == [{"page": 1, "field": "missing"}]
    assert not result["answer_checks"]["absolute_change"]

def test_wall_clock_gap_is_flagged_in_performance_trace(tmp_path, monkeypatch):
    from app.core.performance import TreeMemory, trace_attempt

    monkeypatch.setenv("DOCINTEL_PERFORMANCE_TRACE", "1")

    def simulated_gap(self):
        first = self.last_sample_at
        self.observe_tick(first + 14_378)

    monkeypatch.setattr(TreeMemory, "sample", simulated_gap)
    with trace_attempt(tmp_path, "synthetic_standby") as trace:
        pass
    assert trace["timing_interrupted"] is True
    assert trace["memory"]["max_sample_gap_ms"] == pytest.approx(14_378_000)


def test_exclusive_stage_timings_reconcile_when_a_nested_stage_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCINTEL_PERFORMANCE_TRACE", "1")
    with trace_attempt(tmp_path, "synthetic_nested") as trace:
        with span(3, "stage"):
            with pytest.raises(RuntimeError), span(4, "stage"):
                with span(4, "child"):
                    raise RuntimeError("synthetic")
    stages = trace["stages"]
    assert sum(stage["exclusive_wall_ms"] for stage in stages.values()) == pytest.approx(trace["wall_ms"])
    assert stages["03"]["exclusive_wall_ms"] > 0
    assert stages["04"]["exclusive_wall_ms"] > 0
    assert stages["03"]["exclusive_wall_ms"] < stages["03"]["metrics"]["stage_ms"]["sum"]
