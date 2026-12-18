"""Regression tests for evidence supplementation and bounded admission ordering."""
from app.retrieval.financial_supplement import enrich_financial_evidence
from app.generation.prompt_evidence import balanced_roots, task_retrieval_order


def make_record(identifier, kind, text, payload):
    return {"id": identifier, "kind": kind, "raw_text": text, "payload": payload}


def test_financial_selection_preserves_exact_group_operands_and_dependencies():
    catalog = {
        "unit:row": make_record("unit:row", "unit", "Total assets", {"links": {}, "evidence": []}),
        "unit:column": make_record("unit:column", "unit", "Group FY 2025", {"links": {}, "evidence": []}),
        "raw:num": make_record("raw:num", "raw_reading", "1200", {}),
    }
    for identifier, scope, period in [("group", "Departmental Group", "2024-25"),
                                      ("core", "Core Department", "2024-25"),
                                      ("other-period", "Departmental Group", "2022-23"),
                                      ("invalid-period", "Departmental Group", "0000-01")]:
        payload = {
            "id": identifier,
            "attributes": {"verification_state": "independently_verified",
                           "scope": scope, "periods": [period]},
            "links": {"row_headers": ["row"], "column_headers": ["column"]},
            "evidence": ["num"],
        }
        for prefix, kind in [("unit:", "unit"), ("fact:", "reported_fact")]:
            catalog[prefix + identifier] = make_record(prefix + identifier, kind, "1200", payload)
    result = {"results": [{"evidence": [], "links": [], "rrf": ["original-rank"]}]}
    tasks = [{"objective": "Compare Group total assets", "scope": "", "periods": ["2024-25", "2023-24"],
              "search_terms": ["total assets"]}]
    edges = [("fact:group", "unit:group", "reported_at", "unit:group"),
             ("unit:group", "unit:row", "row_headers", "unit:group"),
             ("unit:group", "raw:num", "supported_by", "raw:num")]
    enrich_financial_evidence(result, tasks, catalog, edges)
    item = result["results"][0]
    ids = {row["id"] for row in item["evidence"]}
    assert ids == {"fact:group", "unit:group", "unit:row", "unit:column", "raw:num"}
    assert set(item["supplemental_record_ids"]) == ids
    assert item["rrf"] == ["original-rank"]
    assert item["verified_financial_context_ids"] == ["fact:group"]
    priorities = task_retrieval_order([{**result, "revision_id": "revision"}])["T1"]
    assert priorities["revision", "fact:group"][0] < 0
    assert priorities["revision", "unit:column"][0] >= 0
    assert len(item["links"]) == 3
    enrich_financial_evidence(result, tasks, catalog, edges)
    assert len(item["evidence"]) == len(ids)
    assert len(item["links"]) == 3


def test_financial_selection_leaves_single_period_retrieval_unchanged():
    result = {"results": [{"evidence": [], "links": [], "rrf": ["original"]}]}
    original = {"results": [{"evidence": [], "links": [], "rrf": ["original"]}]}
    enrich_financial_evidence(result, [{"periods": ["2025"]}], {}, [])
    assert result == original


def test_financial_selection_prioritizes_metric_bundle_without_changing_root_population():
    roots = ["email", "irrelevant", "value", "caption"]
    indexed = {
        "email": {"kind": "email", "text": "Review"},
        "irrelevant": {"kind": "text", "text": "Unrelated"},
        "value": {"kind": "cell", "text": "1200", "numeric": "1200",
                  "headers": ["Total assets"], "dependencies": ["caption"], "page": 7},
        "caption": {"kind": "text", "text": "Figure 2", "page": 7},
    }
    aliases = {root: root for root in roots}
    priority = {"T": {root: (i, False) for i, root in enumerate(roots)}}
    result = balanced_roots("T", roots, indexed, aliases, priority, {"search_terms": ["Figure 2"]})
    assert result[:2] == ["email", "value"]
    assert set(result) == set(roots)
    assert len(result) == len(roots)
