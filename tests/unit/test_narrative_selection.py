"""Regression coverage for source-backed narrative context and ranking."""
from copy import deepcopy

from app.retrieval.narrative_supplement import enrich_narrative_evidence
from app.generation.prompt_evidence import balanced_roots, task_retrieval_order


def fixture():
    catalog, edges = {}, []

    def line(name, page, y, text, kind="text"):
        key = "unit:" + name
        raw = "raw:" + name
        catalog[key] = {
            "id": key, "kind": "unit", "page": page, "raw_text": text,
            "payload": {"id": name, "kind": kind, "bbox": [20, y, 200, y+8],
                        "evidence": [name], "links": {}},
        }
        catalog[raw] = {"id": raw, "kind": "raw_reading", "page": page,
                        "raw_text": text, "payload": {}}
        edges.append((key, raw, "supported_by", raw))

    line("note", 7, 100, "14 Prior periods have been restated to correct the inputs.", "footer")
    line("other_note", 9, 100, "15 Prior periods have been restated for another item.", "footnote")
    line("heading", 2, 50, "Opinion on financial statements", "heading")
    line("opinion", 2, 80, "In our opinion, the financial statements:")
    line("opinion_end", 2, 100, "give a true and fair view.")
    line("duplicate_opinion_other_section", 9, 150, "In our opinion, the financial statements:")
    line("definition", 3, 100, "Key audit matters are those matters")
    line("definition_end", 3, 112, "that require significant auditor attention.")
    line("additions", 4, 50, "The following additions to the risks identified were made")
    line("additions_period", 4, 65, "compared to the prior year:")
    line("additions_a", 4, 80, "valuation risk; and")
    line("additions_b", 4, 95, "recoverability risk.")
    catalog["fact:verified"] = {
        "id": "fact:verified", "kind": "reported_fact", "page": 7,
        "payload": {"id": "verified", "attributes": {
            "verification_state": "independently_verified", "periods": ["2025", "2024"]}},
    }
    tasks = [
        {"objective": "Explain the restatement footnote"},
        {"objective": "Report the opinion and new key audit matters"},
        {"objective": "Unrelated request"},
    ]
    result = {"revision_id": "revision", "results": [
        {"evidence": [catalog["fact:verified"]], "links": [],
         "supplemental_record_ids": ["fact:verified"], "rrf": ["unchanged"]},
        {"evidence": [], "links": [], "rrf": ["unchanged"]},
        {"evidence": [], "links": [], "rrf": ["unchanged"]},
    ]}
    return result, tasks, catalog, edges


def test_narrative_selection_complete_passages_and_task_isolation():
    result, tasks, catalog, edges = fixture()
    untouched = deepcopy(result["results"][2])
    enrich_narrative_evidence(result, tasks, catalog, edges)
    first, second, third = result["results"]
    assert first["narrative_context_ids"] == ["unit:note"]
    expected = ["opinion", "opinion_end", "definition", "definition_end",
                "additions", "additions_period", "additions_a", "additions_b"]
    assert second["narrative_context_ids"] == ["unit:" + name for name in expected]
    assert {row["id"] for row in second["evidence"]} == {
        prefix + name for name in expected for prefix in ("unit:", "raw:")}
    assert len(second["links"]) == len(expected)
    assert "narrative_supplement_issues" not in second
    assert third == untouched
    assert first["rrf"] == ["unchanged"]
    saved = deepcopy(result)
    enrich_narrative_evidence(result, tasks, catalog, edges)
    assert result == saved


def test_narrative_selection_does_not_choose_ambiguous_or_unsupported_passages():
    result, tasks, catalog, edges = fixture()
    second = deepcopy(catalog["unit:opinion"])
    second["id"] = "unit:conflict"
    second["raw_text"] = "In my opinion, the financial statements:"
    second["payload"]["bbox"] = [20, 90, 200, 98]
    catalog[second["id"]] = second
    del catalog["raw:note"]
    enrich_narrative_evidence(result, tasks, catalog, edges)
    first, second, _ = result["results"]
    assert not first.get("narrative_context_ids")
    assert first["narrative_supplement_issues"][0]["reason"] == "source_evidence_missing"
    assert "unit:opinion" not in second["narrative_context_ids"]
    assert "unit:conflict" not in second["narrative_context_ids"]
    assert any(issue["reason"] == "anchor_missing_or_ambiguous"
               for issue in second["narrative_supplement_issues"])


def test_narrative_bundle_retains_lines_without_duplicate_word_ocr():
    result, tasks, catalog, edges = fixture()
    catalog["unit:word"] = {
        "id": "unit:word", "kind": "unit", "page": 2, "raw_text": "financial",
        "payload": {"id": "word", "kind": "text", "bbox": [65, 81, 90, 87], "evidence": ["word"]},
    }
    enrich_narrative_evidence(result, tasks, catalog, edges)
    assert result["results"][1]["narrative_context_ids"][:2] == ["unit:opinion", "unit:opinion_end"]


def test_final_page_contact_requires_census_and_two_overlapping_engines():
    from app.generation.source_reporting import deterministic_final_page_contact
    from app.generation.verdict import evidence_catalog
    from app.retrieval.narrative_supplement import enrich_final_page_contact

    task = {"kind": "retrieve", "objective": "Find the e-mail address and physical page number on the final page"}
    catalog = {f"page:{i}": {"id": f"page:{i}", "kind": "page", "page": i} for i in (1, 2)}
    for engine in ("PaddleOCR", "Tesseract"):
        rid = f"contact:{engine}:1"
        for role, kind in (("unit", "unit"), ("raw", "raw_reading")):
            key = f"{role}:{rid}"
            catalog[key] = dict(id=key, revision_id="r", kind=kind, page=2,
                                raw_text="helpdesk@example.test",
                                payload=dict(id=rid, kind="text", bbox=[20, 60, 100, 70],
                                             evidence=[rid], attributes={}))
    def find(catalog):
        doc = {"revision_id": "r", "results": [{"evidence": [], "links": []}]}
        enrich_final_page_contact(doc, [task], catalog)
        sources, scopes, eligible, aliases = evidence_catalog([doc])
        return deterministic_final_page_contact("T1", task, sources, scopes, aliases, set(),
            {"r": {"pdf_sha256": "f" * 64}}, [doc], verification_scope=eligible.get("T1", set()))

    finding = find(catalog)
    assert finding["status"] == "reported" and len(finding["citations"]) == 2
    assert "physical PDF page 2" in finding["answer"]
    assert find({k: v for k, v in catalog.items() if not k.endswith("Tesseract:1")}) is None
    assert find({k: v for k, v in catalog.items() if k != "page:1"}) is None


def test_narrative_selection_priority_is_task_local_and_preserves_all_roots():
    result, tasks, catalog, edges = fixture()
    enrich_narrative_evidence(result, tasks, catalog, edges)
    order = task_retrieval_order([result])
    assert order["T2"]["revision", "unit:opinion"] == (-1000, True)
    assert ("revision", "unit:opinion") not in order["T1"]
    assert order["T2"]["revision", "unit:additions_b"][0] < 0
    roots = ["email", "numeric", "opinion"]
    indexed = {
        "email": {"kind": "email", "text": "Review"},
        "numeric": {"kind": "cell", "text": "1200", "headers": ["Total assets"], "numeric": "1200"},
        "opinion": {"kind": "text", "text": "give a true and fair view."},
    }
    aliases = {root: ("revision", "unit:" + root) for root in roots}
    rank = {"T": {aliases["email"]: (0, False), aliases["numeric"]: (1, False),
                  aliases["opinion"]: (-1000, True)}}
    assert balanced_roots("T", roots, indexed, aliases, rank, {"search_terms": ["total assets"]}) == [
        "email", "opinion", "numeric"]
