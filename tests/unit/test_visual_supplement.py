from copy import deepcopy

import pytest

from app.generation.request_checks import verification_tasks
from app.retrieval.visual_supplement import enrich_visual_evidence, visual_terms


def fixture():
    catalog = {}
    def unit(identifier, label, page, kind="heading", raw_count=1):
        raw_ids = [identifier + ":" + str(i) for i in range(raw_count)]
        row = {"id": "unit:" + identifier, "kind": "unit", "page": page, "raw_text": label,
               "payload": {"id": identifier, "kind": kind, "bbox": [1, 2, 3, 4],
                           "evidence": raw_ids, "attributes": {}, "links": {}}}
        catalog[row["id"]] = row
        for raw in raw_ids:
            catalog["raw:" + raw] = {"id": "raw:" + raw, "kind": "raw_reading",
                                    "raw_text": label, "page": page}
        return row

    unit("toc", "Company at a glance", 2, "text")
    unit("heading", "At a glance", 12)
    unit("label", "Revenue growth in 2025", 12, "text")
    value = unit("value", "9%", 12, "cell", raw_count=2)
    value["payload"]["attributes"] = {
        "verification_state": "independent_ocr_match",
        "relationship_verification": "same_figure_geometry_and_cross_engine_value",
        "periods": ["2025"]
    }
    value["payload"]["links"] = {"row_headers": ["label"], "chart_category": ["label"]}
    catalog["fact:value"] = {**value, "id": "fact:value", "kind": "reported_fact",
                             "numeric_value": "9"}
    tasks = [{"kind": "retrieve", "objective": "Extract revenue growth for 2025 from the at-a-glance visual",
              "periods": ["2025"], "search_terms": ["revenue growth", "at-a-glance visual", "2025"]},
             {"kind": "retrieve", "objective": "Report the audit opinion", "periods": ["2025"]}]
    result = {"results": [{"evidence": [catalog["fact:value"]], "links": [], "rrf": ["first"]},
                          {"evidence": [], "links": []}]}
    return result, tasks, catalog


def test_visual_supplement_restores_heading_and_raw_context_without_cross_task_leakage():
    result, tasks, catalog = fixture()
    before = deepcopy(result["results"][1])
    enrich_visual_evidence(result, tasks, catalog, [])
    item = result["results"][0]
    ids = {row["id"] for row in item["evidence"]}
    assert {"unit:heading", "raw:heading:0", "unit:label", "raw:label:0",
            "fact:value", "unit:value", "raw:value:0", "raw:value:1"} <= ids
    assert "unit:toc" not in ids
    assert item["rrf"] == ["first"]
    assert result["results"][1] == before
    snapshot = deepcopy(result)
    enrich_visual_evidence(result, tasks, catalog, [])
    assert result == snapshot


def test_visual_supplement_does_not_invent_missing_heading_provenance():
    result, tasks, catalog = fixture()
    del catalog["raw:heading:0"]
    original = deepcopy(result)
    enrich_visual_evidence(result, tasks, catalog, [])
    assert result == original


def test_visual_supplement_retains_conflicting_candidates_for_independent_verification():
    result, tasks, catalog = fixture()
    catalog["fact:other"] = {**catalog["fact:value"], "id": "fact:other",
                              "raw_text": "8%", "numeric_value": "8"}
    enrich_visual_evidence(result, tasks, catalog, [])
    ids = {row["id"] for row in result["results"][0]["evidence"]}
    assert {"fact:value", "fact:other"} <= ids


def test_visual_supplement_rejects_nonmatching_metric_and_heading_reading():
    result, tasks, catalog = fixture()
    catalog["raw:heading:0"]["raw_text"] = "Different title"
    original = deepcopy(result)
    enrich_visual_evidence(result, tasks, catalog, [])
    assert result == original


def test_visual_metric_survives_query_prefix_and_period_suffix():
    result, tasks, catalog = fixture()
    tasks[0]["search_terms"] = ["at-a-glance chart revenue growth 2025"]
    enrich_visual_evidence(result, tasks, catalog, [])
    assert "fact:value" in result["results"][0]["supplemental_record_ids"]


def exact_visual_task(quote, *, periods=(), disposition="applicable"):
    task = {"kind": "retrieve", "objective": "Extract the at-a-glance visual",
            "periods": list(periods), "source_ids": ["email:1"], "source_requests": [quote],
            "search_terms": ['at-a-glance" "revenue" "costs" "margin']}
    return verification_tasks({"tasks": [task], "requests": [
        {"source_id": "email:1", "request": quote, "status": disposition}
    ]})[0]


@pytest.mark.parametrize("qualifier", [
    "Preserve the units and distinguish them from operating margin.",
    "Exclude operating margin.",
])
def test_bound_visual_request_recovers_labels_from_combined_planner_term(qualifier):
    quote = ("From the at-a-glance visual, identify revenue growth, cost inflation and net sales "
             "for 2024–25. " + qualifier)
    assert visual_terms(exact_visual_task(quote)) == ["revenue growth", "cost inflation", "net sales"]


@pytest.mark.parametrize("quote", [
    "From the at-a-glance visual, identify revenue growth or net sales for 2024–25.",
    "From the at-a-glance visual, identify revenue growth versus net sales for 2024–25.",
    "From the at-a-glance visual, identify net sales for 2024–25. Exclude net sales.",
    "From the at-a-glance visual, identify net sales for 2024–25. Use the overseas division only.",
    "From the at-a-glance visual, identify sales for 2023–24 and revenue for 2024–25.",
])
def test_bound_visual_request_abstains_on_ambiguous_population(quote):
    assert visual_terms(exact_visual_task(quote)) == []


def test_visual_rejects_conflicting_period_and_inapplicable_source():
    quote = "From the at-a-glance visual, identify net sales for 2024–25."
    assert visual_terms(exact_visual_task(quote, periods=["2024"])) == []
    assert visual_terms(exact_visual_task(quote, periods=["2024–25"], disposition="superseded")) == []


def test_bound_visual_supports_fiscal_prefix_and_rejects_invalid_years():
    quote = "From the at-a-glance visual, identify net sales for FY 2024–25."
    assert visual_terms(exact_visual_task(quote, periods=["FY 2024–25"])) == ["net sales"]
    invalid = quote.replace("2024–25", "0000–01")
    assert visual_terms(exact_visual_task(invalid, periods=["0000–01"])) == []
