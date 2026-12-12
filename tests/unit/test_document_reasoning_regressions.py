import json
from types import SimpleNamespace

import pytest

from app.calculations.decimal_ops import VerificationError
from app.extraction.service import corroborate_visual_text, finish_pages, materialize, plan_jobs
from app.generation.verdict import (
    ProposedFinding, capture_rejected_proposal, evidence_catalog, expand_calculation_dependencies,
    verified_chart_extremum, verify_finding,
)
from app.reconstruction.document import BENCHMARK, attach_context, infer_raster_headers, numeric_attributes
from app.schemas.extracted_pdf import Attempt, ExtractionRegion, SourceElement
from app.schemas.prepared_document import Unit


def source(key, text, *, kind="unit", attrs=None, links=None, number=None):
    return dict(id=key, revision_id="r", raw_text=text, kind=kind, numeric_value=number, page=1,
                payload=dict(id=key, bbox=[0, 0, 1, 1], attributes=attrs or {}, links=links or {}))


def test_period_cells_and_explicit_benchmark_support_verified_decimal_chain():
    cells = [Unit(id=str(i), kind="cell", text=text, row=i//3, column=i%3, parent_table="t",
                  role="value", evidence=[], attributes=numeric_attributes(text))
             for i, text in enumerate(("Measure", "FY 2022", "FY 2023", "Visits (people)", "50", "60"))]
    infer_raster_headers(cells)
    assert cells[3].role == "row_header"
    assert [cell.role for cell in cells[1:3]] == ["column_header", "column_header"]
    for cell in cells[4:]:
        cell.links["row_headers"] = ["3"]
    attach_context([Unit(id="t", kind="table", evidence=[]), *cells])
    assert cells[4].attributes["unit"] == "people"
    benchmark = BENCHMARK.fullmatch("FY 2023 visit growth target: 12%.")
    assert benchmark["value"] == "12%"
    assert BENCHMARK.fullmatch("FY 2023 visit growth target: 12% or more") is None
    evidence = [
        source("scope", "The figures cover every clinic in the network."),
        source("unit:3", cells[3].text), source("unit:target", benchmark[0]),
        *[source(f"fact:{cell.id}", cell.text, kind="reported_fact", number=cell.text,
                 attrs={**cell.attributes, "periods": [f"FY {2022+i}"]}, links=cell.links)
          for i, cell in enumerate(cells[4:])],
        source("fact:target", "12%", kind="reported_fact", number="12",
               attrs={**numeric_attributes("12%"), "periods": ["FY 2023"],
                      "explicit_benchmark_metric": benchmark["metric"]},
               links={"unit_context": ["target"]}),
    ]
    sources, scopes, eligible, aliases = evidence_catalog([{"revision_id": "r", "results": [{"evidence": evidence}]}])
    by_id = {key[1]: alias for alias, key in aliases.items()}
    task = dict(kind="compare", objective="Compare visit growth against the target", search_terms=["visits"],
                periods=["FY 2022", "FY 2023"], scope="entire clinic network")
    steps = [{"key": "R1", "operation": "percent_change", "operands": [by_id["fact:4"], by_id["fact:5"]]},
             {"key": "R2", "operation": "percentage_point_difference", "operands": ["R1", by_id["fact:target"]]}]
    proposal = ProposedFinding(task="T1", mode="calculate", calculations=steps)
    identities = {"r": {"pdf_sha256": "sha"}}
    result = verify_finding(proposal, task, eligible["T1"], sources, scopes, aliases, set(), identities)
    assert [item["value"] for item in result["calculations"]] == ["20", "8"]
    assert "unit:target" in {cite["source_id"] for cite in result["citations"]}
    dependent = ProposedFinding(task="T2", mode="calculate", calculations=steps[1:])
    previous = proposal.calculations[:1]
    expanded = expand_calculation_dependencies(dependent, [previous])
    assert verify_finding(expanded, task, eligible["T1"], sources, scopes, aliases, set(), identities) == result
    with pytest.raises(VerificationError, match="ambiguous_calculation_dependency"):
        expand_calculation_dependencies(dependent, [previous, previous])
    restricted = eligible["T1"] - {("r", "fact:4")}
    with pytest.raises(VerificationError, match="unknown_operand"):
        verify_finding(expanded, task, restricted, sources, scopes, aliases, set(), identities)
    steps[1]["operands"] = ["R1", "E999"]
    with pytest.raises(VerificationError, match="unknown_operand"):
        verify_finding(ProposedFinding(task="T1", mode="calculate", calculations=steps), task,
                       eligible["T1"], sources, scopes, aliases, set(), identities)


def test_private_rejected_proposal_projects_alias_membership_without_free_text(tmp_path):
    settings = SimpleNamespace(processed_dir=tmp_path, reasoning_diagnostics_enabled=True)
    first, second, third = ("rev", "one"), ("rev", "two"), ("rev", "three")
    proposal = {"mode": "calculate", "citations": ["E1", "E2", "E3", "E4", "R1", "secret text"],
                "calculations": [{"key": "R1", "operation": "difference", "operands": ["E1", "E2"]}],
                "extra": "private source content"}
    capture_rejected_proposal(settings, "T1", 1, "invalid_finding_citation", proposal,
                              {"E1": first, "E2": second, "E3": third}, {first, second}, {first})
    receipt, = (tmp_path / "reasoning-diagnostics").iterdir()
    raw = receipt.read_text()
    assert "secret text" not in raw and "private source content" not in raw
    assert [c["kind"] for c in json.loads(raw)["citations"]] == [
        "sent", "eligible_not_sent", "other_task", "unknown_alias", "local_result", "invalid_reference",
    ]


def test_vector_bars_need_unique_geometry_and_complete_comparison_population():
    def element(key, label, box, text=None):
        return SourceElement(element_id=key, kind="text", bbox=box, raw_text=text, label=label)

    chart = element("chart", "visual_candidate", [0, 0, 100, 100])
    chart.attributes["chart"] = {"columns": ["Group", "Value"], "rows": [["A", "5"], ["B", "8"]]}
    bars = [element("b1", "vector_bar_candidate", [10, 35, 30, 60]),
            element("b2", "vector_bar_candidate", [50, 20, 70, 60])]
    labels = [element("a", "native_line", [12, 65, 20, 70], "A"),
              element("b", "native_line", [52, 65, 60, 70], "B"),
              element("a1", "native_line", [12, 28, 20, 34], "5"),
              element("b1-value", "native_line", [52, 13, 60, 19], "8")]
    corroborate_visual_text(chart, bars + labels, "page")
    assert chart.attributes["relationship_coordinates"] == "vector_bar_and_native_labels"
    corroborate_visual_text(chart, bars + labels, "page")
    rows = [source("unit:axis", "Visits (people)")]
    for row, value, category in zip(chart.attributes["verified_bar_rows"], ("5", "8"), ("A", "B")):
        rows.extend([source("unit:"+row["label"], category),
                     source("unit:"+row["value"], value,
                            attrs={"verified_bar": {"figure": "chart", "count": 2}},
                            links={"chart_category": [row["label"]], "chart_axis": ["axis"]})])
    evidence = {("r", row["id"]): row for row in rows}
    evidence["r", "chunk:1"] = {"payload": {"fragments": []}}
    evidence["r", "raw:1"] = {"payload": {"attributes": None}}
    objective = {"objective": "Which group had the highest visits?", "periods": []}
    winner = ("r", "unit:b1-value")
    answer, citations = verified_chart_extremum(objective, {winner}, evidence)
    assert answer == "B: 8 (Visits (people))" and len(citations) == 5
    evidence["r", "unit:b1-value"]["payload"]["links"]["chart_axis"] = []
    with pytest.raises(VerificationError, match="chart_relationship_context_missing"):
        verified_chart_extremum(objective, {winner}, evidence)
    evidence["r", "unit:b1-value"]["payload"]["links"]["chart_axis"] = ["axis"]
    del evidence["r", "unit:a1"]
    with pytest.raises(VerificationError, match="comparative_population_incomplete"):
        verified_chart_extremum(objective, {winner}, evidence)
    corroborate_visual_text(chart, bars[:1] + labels, "page")
    assert "verified_bar_rows" not in chart.attributes


def test_ticket_receipt_preserves_status_without_capturing_non_json_body():
    import httpx

    from scripts.run_document_ticket import response_payload

    payload, valid = response_payload(httpx.Response(500, text="<html>private traceback</html>"))
    assert payload == {"status": "error", "reason": "invalid_http_response_body", "http_status": 500}
    assert not valid
    assert not response_payload(httpx.Response(200, json=["unexpected shape"]))[1]
    assert response_payload(httpx.Response(409, json={"detail": "held"})) == ({"detail": "held"}, True)


@pytest.mark.parametrize("worker_status,extra,expected", [
    ("extracted", None, "extracted"),
    ("failed", None, "partial"),
    ("extracted", "unclassified_graphic", "partial"),
])
def test_native_vector_marks_survive_text_reassignment_without_masking_failures(worker_status, extra, expected):
    text = SourceElement(element_id="line", kind="text", bbox=(2, 2, 5, 5), raw_text="Source line")
    vector = SourceElement(element_id="bar", kind="chart_or_figure", bbox=(3, 3, 6, 6),
                           label="vector_bar_candidate")
    elements = [text, vector]
    if extra:
        elements.append(SourceElement(element_id="unknown", kind="unknown", bbox=(8, 8, 9, 9), label=extra))
    native = ExtractionRegion(region_id="page", planned_tool="PyMuPDF", status="failed", reason="pending", elements=elements,
                              attempts=[Attempt(tool="PyMuPDF", status=worker_status, scope_id="page")])
    region = SimpleNamespace(kind="text", region_id="body", bbox=(0, 0, 20, 20))
    page = SimpleNamespace(page_id="page", page_number=1, status="analyzed", content="native_text", regions=[region])
    body = ExtractionRegion(region_id="body", planned_tool="PyMuPDF", status="failed", reason="pending")
    result, = finish_pages(SimpleNamespace(pages=[page]), {"page": {"page": native, "body": body}})
    assert result.status == expected
    assert "bar" in {element.element_id for element in native.elements}
    assert [element.element_id for element in body.elements] == ["line"]


def test_compact_vector_grid_routes_to_paddle_and_keeps_docling_fallback():
    def region(key, kind, box):
        return SimpleNamespace(region_id=key, kind=kind, bbox=box, crop=None,
                               uncertainty=["intersecting_vector_grid_candidate"] if kind == "table" else [],
                               plan=SimpleNamespace(primary="PP-StructureV3", alternative="Docling",
                                                    availability="verified_synthetic"))

    artifact = SimpleNamespace(name="p1-raw.png", model_dump=lambda **_: {"name": "p1-raw.png"})
    page = SimpleNamespace(page_id="page", page_number=1, status="analyzed", native_characters=60,
                           source_box=(0, 0, 100, 100), content="native_text", artifacts=[artifact], uncertainty=[],
                           regions=[region("title", "text", (1, 2, 60, 10)),
                                    region("table", "table", (0, 20, 100, 90)),
                                    region("header", "text", (1, 22, 80, 32)),
                                    region("row", "text", (1, 46, 80, 56))])
    records, jobs = plan_jobs(SimpleNamespace(pages=[page]))
    assert "Docling" not in jobs
    job, = jobs["PP-StructureV3"]
    failure = Attempt(tool="PP-StructureV3", status="failed", error="test_error", scope_id=job["key"])
    assert materialize({job["key"]: (failure, [])}, records["page"],
                       {"PP-StructureV3": [job]}) == {"Docling": [job]}
    page.regions.append(region("second-row", "text", (1, 64, 80, 74)))
    assert "Docling" in plan_jobs(SimpleNamespace(pages=[page]))[1]
