import json
from types import SimpleNamespace

import pytest

from app.generation import verdict
from app.generation import prompt_evidence
from app.planning.budget import TOKEN_LIMIT, request_tokens


REVISION = "synthetic"
IDENTITY = {REVISION: {"pdf_sha256": "a" * 64}}


def source(identifier, text, *, page=1, kind="text", number=None, attributes=None, links=None, table=None):
    prefix = "unit" if number is None else "fact"
    return {
        "id": f"{prefix}:{identifier}", "revision_id": REVISION, "page": page, "raw_text": text,
        "kind": "unit" if number is None else "reported_fact", "numeric_value": number,
        "payload": {"id": identifier, "kind": kind, "bbox": [1, 2, 3, 4], "evidence": [identifier],
                    "parent_table": table, "links": links or {}, "attributes": attributes or {}},
    }


def result(evidence, chunks, *, reranked=None):
    links = [(chunk, unit, "owns_text_fragment", unit) for chunk, units in chunks.items() for unit in units]
    return {"evidence": evidence, "rrf": list(chunks), "links": links,
            **({"reranked": reranked} if reranked is not None else {})}


def task(objective, *, kind="retrieve", periods=()):
    return {"objective": objective, "kind": kind, "scope": "network", "search_terms": [objective],
            "periods": list(periods)}


def document(*results):
    return [{"revision_id": REVISION, "results": results, "reconstruction_unresolved": []}]


def test_reasoning_preserves_fused_pdf_hits_and_ranked_chunk_context(monkeypatch):
    rows = [source("scored", "Service volume increased."),
            source("fused", "Weekend attendance increased."),
            source("context", "Figures cover the county network.", kind="heading"),
            source("outside", "Unrelated service figures.")]
    retrieved = result(rows, {"scored": ["unit:scored"], "fused": ["unit:fused"]},
                       reranked=["scored"])
    retrieved["links"].append(("fused", "unit:context", "includes_context_reference", "unit:context"))

    def propose(settings, revision, stage, request, accept, **kwargs):
        prompt = json.loads(request["messages"][-1]["content"])
        by_alias = {row["id"]: row["text"] for row in prompt["evidence"]}
        assert [by_alias[alias] for alias in prompt["evidence_order"]["T1"]] == [
            rows[0]["raw_text"], rows[1]["raw_text"], rows[2]["raw_text"],
        ]
        return accept(json.dumps({"findings": [{"task": "T1", "mode": "quote",
                                               "citations": [prompt["evidence_order"]["T1"][1]]}]}), {})

    monkeypatch.setattr(verdict, "structured_call", propose)
    findings, _ = verdict.reason(SimpleNamespace(), {"tasks": [task("Report weekend attendance")]},
                                 document(retrieved), IDENTITY)
    assert findings[0]["status"] == "reported"


def test_initial_verdict_uses_each_tasks_reranker_or_rrf_without_shared_protected_noise(monkeypatch):
    rows = [source("wind", "Wind turbine availability was stable."),
            source("solar", "Solar panel availability increased."),
            source("battery", "Battery charging resumed.")]
    rows.extend(source(f"protected-{i}", "Unrelated unrelated warehouse storage availability.")
                for i in range(40))
    tasks = [task("Report turbine availability"), task("Report battery charging")]
    retrieved = document(
        result(rows, {"wind-chunk": ["unit:wind"], "solar-chunk": ["unit:solar"]},
               reranked=["solar-chunk", "wind-chunk"]),
        result(rows, {"battery-chunk": ["unit:battery"], "wind-chunk": ["unit:wind"]}),
    )

    def propose(settings, revision, stage, request, accept, **kwargs):
        assert request_tokens(request) + request["max_completion_tokens"] <= TOKEN_LIMIT
        prompt = json.loads(request["messages"][-1]["content"])
        rows = {item["id"]: item for item in prompt["evidence"]}
        assert len(prompt["evidence_order"]) == 1
        active = next(iter(prompt["evidence_order"]))
        assert active in {"T1", "T2"}
        assert len(rows) == 2
        assert all(set(item["allowed_tasks"]) == {active}
                   for item in rows.values())
        expected = {
            "T1": ["Solar", "Wind"],
            "T2": ["Battery", "Wind"],
        }
        assert [
            rows[alias]["text"].split()[0]
            for alias in prompt["evidence_order"][active]
        ] == expected[active]
        return accept(json.dumps({"findings": [
            {"task": key, "mode": "quote", "citations": [order[0]]}
            for key, order in prompt["evidence_order"].items()
        ]}), {})

    monkeypatch.setattr(verdict, "structured_call", propose)
    findings, _ = verdict.reason(SimpleNamespace(), {"tasks": tasks}, retrieved, IDENTITY)
    assert [finding["status"] for finding in findings] == ["reported", "reported"]
    for finding in findings:
        report = finding["evidence_admission"]
        assert report["verifier_catalog"] == 43 and report["admitted"] == 2
        assert report["omitted"]["outside_task_retrieval"] == 41
        assert len(report["admitted_root_sample"]) == 2


@pytest.mark.parametrize("conflict", [False, True])
def test_operands_keep_transitive_context_and_off_prompt_conflicts_still_veto(monkeypatch, conflict):
    rows = [
        source("scope", "Scope: clinic network"),
        source("measure", "Attendance", kind="cell"),
        source("p24", "FY 2024", kind="cell"),
        source("p25", "FY 2025", kind="cell"),
        source("units", "Reported in people", links={"footnotes": ["notice"]}),
        source("notice", "Counts exclude remote visits.", kind="footnote"),
    ]
    def fact(identifier, value, period):
        return source(identifier, value, number=value, kind="cell", table="attendance-table",
                      attributes={"numeric_literal": value, "sign": "unsigned", "unit": "people",
                                  "periods": [period]},
                      links={"row_headers": ["measure"], "column_headers": ["p24" if period == "FY 2024" else "p25"],
                             "unit_context": ["units"]})
    rows.extend([fact("value24", "80", "FY 2024"), fact("value25", "96", "FY 2025")])
    if conflict:
        rows.append(fact("zzz-disputed", "99", "FY 2025"))
    retrieved = document(result(rows, {"ranked": ["unit:value24"]}, reranked=["ranked"]))
    tasks = [task("Calculate absolute and percentage change in attendance", kind="calculate",
                  periods=("FY 2024", "FY 2025"))]

    def propose(settings, revision, stage, request, accept, **kwargs):
        prompt = json.loads(request["messages"][-1]["content"])
        by_text = {item["text"]: item for item in prompt["evidence"]}
        assert "99" not in by_text
        assert {"80", "96", "Attendance", "FY 2024", "FY 2025", "Reported in people",
                "Counts exclude remote visits.", "Scope: clinic network"} <= by_text.keys()
        assert by_text["80"]["parent_table"] == "attendance-table"
        assert by_text["80"]["bbox"] == [1, 2, 3, 4]
        operands = [by_text[value]["id"] for value in ("80", "96")]
        return accept(json.dumps({"findings": [{"task": "T1", "mode": "calculate", "calculations": [
            {"key": "R1", "operation": "absolute_change", "operands": operands},
            {"key": "R2", "operation": "percent_change", "operands": operands},
        ]}]}), {})

    monkeypatch.setattr(verdict, "structured_call", propose)
    (finding,), _ = verdict.reason(SimpleNamespace(), {"tasks": tasks}, retrieved, IDENTITY)
    if conflict:
        assert finding["status"] == "abstained"
        assert finding["reason"] == "conflicting_reported_values"
        assert finding["evidence_admission"]["omitted"]["outside_task_retrieval"] == 1
    else:
        assert finding["status"] == "calculated"
        assert [item["value"] for item in finding["calculations"]] == ["16", "20"]


def test_over_budget_or_incomplete_bundles_are_omitted_atomically(monkeypatch):
    def row(identifier, text, dependencies=()):
        return {"id": identifier, "text": text, "headers": [], "numeric": None, "dependencies": list(dependencies)}

    rows = [row("E1", "a " * 1200, ["E2"]), row("E2", "essential footnote"),
            row("E3", "first compact candidate"), row("E4", "second compact candidate"),
            row("E5", "missing an original header", ["E9"])]
    aliases = {item["id"]: (REVISION, item["id"]) for item in rows}
    tasks = {"T1": task("first"), "T2": task("second")}
    request = {"messages": [{"role": "user", "content": ""}], "max_completion_tokens": 100,
               "response_format": {"type": "json_object"}}
    monkeypatch.setattr(prompt_evidence, "TOKEN_LIMIT", 650)
    diagnostics = {}
    shown = verdict.bounded_evidence(
        request, tasks, rows, aliases, {key: set(aliases.values()) for key in tasks}, {},
        priority={"T1": {aliases["E1"]: (0, True), aliases["E3"]: (1, False), aliases["E5"]: (2, False)},
                  "T2": {aliases["E4"]: (0, False)}},
        diagnostics=diagnostics,
    )
    assert shown == {"T1": {aliases["E3"]}, "T2": {aliases["E4"]}}
    assert diagnostics["T1"]["omitted_root_sample"] == [
        {"alias": "E1", "reason": "token_budget"}, {"alias": "E5", "reason": "incomplete_bundle"},
    ]
    assert request_tokens(request) + request["max_completion_tokens"] <= 650
