import json
import os
from pathlib import Path

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import StorageError
from app.core.logging import Stage
from app.calculations.decimal_ops import VerificationError
from app.generation.verdict import ProposedFinding, bounded_evidence, verify_finding
from app.planning.budget import TOKEN_LIMIT, request_tokens
from app.planning.service import PlanningError, structured_call
from app.retrieval.checkpoint import read_checkpoint, write_checkpoint


def test_254_page_prompt_bound_preserves_full_protected_population():
    evidence = []
    aliases = {}
    eligible = {"T1": set()}
    for page in range(1, 255):
        for item in range(20):
            alias = f"E{page:03d}{item:02d}"
            identity = ("synthetic-revision", alias)
            aliases[alias] = identity
            eligible["T1"].add(identity)
            evidence.append({"id": alias, "numeric": str(item), "headers": ["Revenue", "GBP", "Fiscal year"],
                             "text": f"Reported revenue, page {page}, row {item}: {item} GBP", "page": page})
    tasks = {"T1": {"objective": "Compare reported revenue", "search_terms": ["Revenue", "GBP"]}}
    request = {"max_completion_tokens": 2200, "messages": [{"role": "user", "content": ""}],
               "response_format": {"type": "json_object"}}
    result = bounded_evidence(request, tasks, evidence, aliases, eligible, {})
    assert request_tokens(request) + 2200 <= TOKEN_LIMIT
    assert 0 < len(result["T1"]) < len(eligible["T1"]) == 5080
    assert len(evidence) == len(aliases) == 5080
    print("protected", len(eligible["T1"]), "presented", len(result["T1"]),
          "estimated input plus output reserve", request_tokens(request) + 2200)


def test_oversized_checkpoint_round_trip_and_corruption(tmp_path):
    payload = "visual reading " * 3000
    rows = [{"id": str(index), "raw_text": payload} for index in range(850)]
    result = {"revision_id": "synthetic-revision", "results": [
        {"evidence": rows, "links": [[str(index), str(index+1)] for index in range(849)]}]}
    assert len(json.dumps(result).encode()) > 32 * 1024**2
    root = tmp_path / "checkpoint"
    write_checkpoint(root, "key", result)
    assert read_checkpoint(root, "key", "synthetic-revision") == result
    part = next(root.glob("*/manifest.json"))
    part.write_bytes(b"[]")
    with pytest.raises(StorageError):
        read_checkpoint(root, "key", "synthetic-revision")
    aborted = tmp_path / "aborted"
    with pytest.raises(StorageError):
        write_checkpoint(aborted, "key", result, part_limit=100)
    assert not aborted.exists()
    write_checkpoint(aborted, "key", result)
    assert read_checkpoint(aborted, "key", "synthetic-revision") == result


def test_quota_denial_has_one_request_and_recoverable_audit(monkeypatch):
    request = {"max_completion_tokens": 10, "messages": [{"role": "user", "content": "synthetic"}],
               "response_format": {"type": "json_object"}}
    calls, audits = [], []
    for name, initial in (("_groq_next_request_at", 0.0), ("_groq_remaining_tokens", None),
                          ("_groq_token_limit", None), ("_groq_retry_at", 0.0)):
        monkeypatch.setattr(f"app.planning.service.{name}", initial)
    monkeypatch.setattr("app.planning.service.dotenv_values", lambda *a, **k: {"GROQ_API_KEY": "synthetic"})

    def denied(url, **kwargs):
        calls.append(url)
        return httpx.Response(429, request=httpx.Request("POST", url), headers={"Retry-After": "41"},
                              json={"error": {"code": "rate_limit_exceeded"}})

    monkeypatch.setattr("app.planning.service.httpx.post", denied)
    with pytest.raises(PlanningError, match="groq_rate_limited"):
        structured_call(Settings(), "synthetic", Stage.GENERATION, request, lambda *a: None, attempts=audits)
    assert len(calls) == len(audits) == 1
    assert audits[0]["http_status"] == 429 and audits[0]["rate_limits"]["retry-after"] == "41"


def test_protected_contradiction_outside_prompt_vetoes_decision():
    approved, rejected = ("doc", "a"), ("doc", "b")
    sources = {
        approved: {"page": 1, "raw_text": "Board resolution: project approved."},
        rejected: {"page": 2, "raw_text": "Board resolution: project rejected."},
    }
    proposal = ProposedFinding(task="T1", mode="decision", decision="approved", citations=["E1"])
    with pytest.raises(VerificationError, match="decision_authority_unverified_or_conflicting"):
        verify_finding(proposal, {"kind": "verify_decision"}, {approved}, sources, {},
                       {"E1": approved}, set(), {}, verification_scope={approved, rejected})


def test_live_provider_accepts_bounded_required_evidence():
    if os.getenv("STEP09_GROQ") != "1":
        pytest.skip("requires authorized synthetic Groq quota verification")
    from app.planning.service import MODEL

    protected = {
        "E5081": "Reported revenue 2024: 103 GBP",
        "E5082": "Reported revenue 2025: 149 GBP",
        "E5083": "Header: consolidated fiscal year, currency GBP",
        "E5084": "Footnote: excludes freight rebates",
        "E5085": "Conflicting reported revenue 2025: 151 GBP",
    }
    evidence = [{"id": f"E{index}", "text": f"Other unrelated archived record number {index} has no verified amount.",
                 "numeric": None, "headers": []} for index in range(1, 5081)]
    evidence.extend({"id": key, "text": value, "numeric": None, "headers": [], "exact": key == "E5082",
                     "dependencies": list(protected) if key == "E5082" else []} for key, value in protected.items())
    aliases = {item["id"]: ("synthetic", item["id"]) for item in evidence}
    tasks = {"T1": {"objective": "Compare reported revenue and flag the conflict",
                    "search_terms": ["revenue", "freight rebates"]}}
    request = {"model": MODEL, "max_completion_tokens": 2200, "temperature": 0,
               "reasoning_effort": "low", "reasoning_format": "hidden",
               "messages": [{"role": "system", "content": "Find the two reported fiscal-year revenue operands, their "
                             "header and freight rebate footnote, and the conflicting 2025 reading. "
                             "Reply with a JSON object whose only field is ids, an array of the five evidence IDs."},
                            {"role": "user", "content": ""}],
               "response_format": {"type": "json_object"}}
    sent = bounded_evidence(request, tasks, evidence, aliases, {"T1": set(aliases.values())}, {})
    assert {aliases[key] for key in protected} <= sent["T1"]
    audits = []
    result = structured_call(Settings(), "synthetic-quota", Stage.GENERATION, request,
                             lambda text, _: json.loads(text), attempts=audits)
    assert set(result["ids"]) == set(protected)
    assert request_tokens(request) + 2200 <= TOKEN_LIMIT
    assert audits[0]["usage"]["total_tokens"] <= TOKEN_LIMIT
    print("live quota", audits[0], "sent", len(sent["T1"]), "catalog", len(aliases))


def test_live_visual_candidates_and_independent_geometry():
    if os.getenv("PADDLE_VL_SYNTHETIC_TEST") != "1":
        pytest.skip("requires staged, scan-cleared synthetic inputs and pinned local visual assets")
    from app.extraction.service import PdfExtractionService
    from app.schemas.intake import IntakeReceipt

    root = Path(".cache/paddle-vl-scale")
    receipt = IntakeReceipt.model_validate_json((root / "visual-reference-control-scan.json").read_bytes())
    settings = Settings(data_dir=root / "run", paddle_vl_enabled=True)
    actual = PdfExtractionService(settings).extract(receipt.run_id, receipt.attachments[0].attachment_id)
    # The evaluator owns this read; the extraction call above only receives the admitted document IDs.
    reference = json.loads(Path("tests/references/visual_scale_expected.json").read_text(encoding="utf-8"))
    elements = {page.page_number: [element for region in page.regions for element in region.elements]
                for page in actual.pages}
    for label in ("chart", "diagram"):
        expected = reference[label]
        page = actual.pages[expected["page"]-1]
        region, = [region for region in page.regions if region.planned_tool == "PaddleOCR-VL"]
        assert region.status == "blocked", region
        candidate, = [item for item in region.elements if item.label == "visual_candidate"]
        assert candidate.supporting and candidate.bbox
        left, top, right, bottom = expected["box"]
        a, b, c, d = candidate.bbox
        assert left <= a < c <= right and top <= b < d <= bottom
        assert candidate.attributes["coordinate_precision"] == "figure_scope_only"
        assert candidate.attributes["relationship_coordinates"] == "unverified"
        assert candidate.attributes["input_artifact_sha256"] == region.attempts[0].input_artifact_sha256
        native = " ".join(item.raw_text or "" for item in elements[page.page_number]
                          if item.kind == "text")
        assert expected["title"] in native
        if label == "chart":
            chart = candidate.attributes["chart"]
            assert chart["columns"][1:] == expected["legend"]
            assert {row[0]: list(map(int, row[1:])) for row in chart["rows"]} == expected["values"]
            assert expected["unit"] in native
            required_anchors = [*expected["legend"], *expected["values"], "18", "28"]
        else:
            assert candidate.attributes["directed_edges"] == expected["directed_edges"]
            required_anchors = expected["labels"]
        anchors = candidate.attributes["text_anchors"]
        by_id = {item.element_id: item for item in elements[page.page_number]}
        for name in required_anchors:
            anchor = anchors[name]
            assert anchor["status"] == "matched_native_text"
            source = by_id[anchor["source_element_id"]]
            assert source.bbox == tuple(anchor["bbox"]) and source.raw_text.strip() == name
            box = source.bbox
            assert left <= (box[0] + box[2]) / 2 <= right and top <= (box[1] + box[3]) / 2 <= bottom
        print(label, region.attempts[0].duration_ms, candidate.attributes["worker_peak_bytes"], candidate.bbox)

    # PaddleOCR-VL table inference is cross-checked independently of the production table route.
    table = reference["table"]
    model = json.loads((root / "server-2.json").read_text(encoding="utf-8"))
    text = model["choices"][0]["message"]["content"]
    assert table["unit"] in text and table["header"] in text
    assert "<fcel>" + "<fcel>".join(table["columns"]) in text
    for name, values in table["values"].items():
        assert "<fcel>" + "<fcel>".join([name, *values]) + "<nl>" in text
    reference_table = [item for item in elements[2] if item.kind == "table" and item.bbox and not item.supporting]
    assert reference_table and all(cell.bbox for item in reference_table for cell in item.cells)
