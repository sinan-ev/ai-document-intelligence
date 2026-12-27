import pytest

from app.generation.general_evidence import derive, supplement
from app.generation.thread_evidence import thread_quotes


def record(p):
    return dict(id="unit:" + p["id"], revision_id="r", kind="unit", payload=p, page=5,
                raw_text=p["text"], numeric_value=None)


def catalog_for(payloads):
    catalog = {}
    for p in payloads:
        row = record(p)
        catalog[row["id"]] = row
        for i, raw in enumerate(p["evidence"]):
            a = {}
            if i:
                from hashlib import sha256

                artifact_hash = sha256(
                    ("synthetic-crop:" + p["id"]).encode()
                ).hexdigest()

                a = dict(
                    source_pdf_sha256="a" * 64,
                    ocr_attempt=dict(
                        status="extracted",
                        tool=["", "Tesseract", "PaddleOCR"][i],
                        scope_id=p["id"] + (
                            ":paddle" if i == 2 else ""
                        ),
                        scope_bbox=list(p["bbox"]),
                        input_artifact_sha256=artifact_hash,
                    ),
                )
            key = "raw:" + raw
            catalog[key] = dict(id=key, kind="raw_reading", page=row["page"], revision_id="r",
                                raw_text=p["text"], payload=dict(
                                    attributes=a,
                                    bbox=list(p.get("bbox") or [])
                                ))
    return catalog


def example():
    periods = ["June", "July"]
    task = dict(kind="compound", periods=periods, required_operations=[
        dict(operation=op, periods=periods) for op in ("retrieve", "absolute_change", "percent_change")],
        objective="Report June and July tickets and calculate absolute and percentage change using June as baseline.")
    cells = []
    for n, text in enumerate(("Month", "Tickets", "June", "80", "July", "60")):
        i, j = divmod(n, 2)
        links = dict(row_headers=[str(n-1)], column_headers=["1"]) if i and j else {}
        cells.append(dict(id=str(n), row=i, column=j, text=text, page=5, kind="cell", parent_table="t",
                          row_span=1, column_span=1, links=links, bbox=[j, i, j+1, i+1],
                          role="column_header" if not i else ("value" if j else "row_header"),
                          attributes=dict(dual_cell_review=True, numeric_literal=text if text.isdigit() else None),
                          evidence=[str(n), f"a{n}", f"b{n}"]))
    table = dict(id="t", kind="table", page=5, text="", links=dict(cells=[p["id"] for p in cells]), evidence=[])
    return task, catalog_for([table, *cells])


def evaluate(task, catalog):
    doc = dict(revision_id="r", results=[dict(evidence=[], links=[])])
    supplement(doc, [task], catalog)
    return derive("T1", task, [doc], {"r": dict(pdf_sha256="a" * 64)}, set())


def test_monthly_count_decrease():
    answer = evaluate(*example())
    assert [c["value"] for c in answer["calculations"]] == ["-20", "-25"]
    assert len(answer["citations"]) == 6
    assert "assumes" in answer["answer"]


@pytest.mark.parametrize("problem", ["missing", "wrong_link", "money", "zero", "wrong_pdf", "wrong_baseline"])
def test_refuse_invalid_counts(problem):
    task, catalog = example()
    p = catalog["unit:3"]["payload"]
    if problem == "missing":
        del catalog["raw:b3"]
    elif problem == "wrong_link":
        p["links"]["row_headers"] = ["4"]
    elif problem == "money":
        p["attributes"]["currency"] = "GBP"
    elif problem == "zero":
        p["text"] = p["attributes"]["numeric_literal"] = catalog["unit:3"]["raw_text"] = "0"
    elif problem == "wrong_pdf":
        catalog["raw:b3"]["payload"]["attributes"]["source_pdf_sha256"] = "other"
    else:
        task["objective"] = task["objective"].replace("June as", "July as")
    assert evaluate(task, catalog) is None


def test_statement_does_not_authenticate_signature():
    task = dict(kind="verify_decision", objective="Did the service manager approve the transfer?")
    p = dict(kind="text", id="a", text="The service manager approved the transfer on 3 May 2028.",
             evidence=["a"], bbox=[1, 2, 3, 4])
    assert evaluate(task, catalog_for([p]))["status"] == "reported"
    assert evaluate(dict(task, objective="Is formal approval signed?"), catalog_for([p])) is None
    assert evaluate(task, catalog_for([p, dict(p, id="b", text="Approval was revoked.")])) is None
    for text in ("The service manager did not approve the transfer.", "The director approved the transfer on 3 May 2028."):
        assert evaluate(task, catalog_for([dict(p, text=text)])) is None


def test_conditional_request_is_not_missing_evidence():
    row = dict(kind="unit", page=None, payload=dict(kind="email", attributes=dict(kind="current")),
               raw_text="The permit is missing. Cite sources and flag if evidence is missing.")
    assert thread_quotes(row, {"missing_item"}) == {"missing_item": ["The permit is missing."]}


def horizontal_example():
    task, _ = example()
    cells = []

    for n, text in enumerate(
        ("Measure", "June", "July", "Tickets", "240", "180")
    ):
        i, j = divmod(n, 3)

        links = (
            dict(row_headers=["3"], column_headers=[str(j)])
            if i and j else {}
        )

        cells.append(dict(
            id=str(n),
            row=i,
            column=j,
            text=text,
            page=5,
            kind="cell",
            parent_table="t",
            row_span=1,
            column_span=1,
            links=links,
            bbox=[j, i, j+1, i+1],
            role="column_header" if not i else (
                "value" if j else "row_header"
            ),
            attributes=dict(
                dual_cell_review=True,
                numeric_literal=text if text.isdigit() else None
            ),
            evidence=[str(n), f"a{n}", f"b{n}"]
        ))

    table = dict(
        id="t",
        kind="table",
        page=5,
        text="",
        links=dict(cells=[p["id"] for p in cells]),
        evidence=[]
    )

    return task, catalog_for([table, *cells])


def test_horizontal_monthly_count_decrease():
    answer = evaluate(*horizontal_example())

    assert answer is not None
    assert answer["status"] == "calculated"
    assert [c["value"] for c in answer["calculations"]] == [
        "-60", "-25"
    ]
    assert len(answer["citations"]) == 6
    assert "240" in answer["answer"]
    assert "180" in answer["answer"]


@pytest.mark.parametrize("problem", [
    "missing_evidence",
    "wrong_row_link",
    "wrong_column_link",
    "wrong_pdf",
    "missing_review",
    "duplicate_month",
    "wrong_role",
    "currency",
    "zero_baseline",
    "wrong_baseline"
])
def test_refuse_invalid_horizontal_counts(problem):
    task, catalog = horizontal_example()
    p = catalog["unit:4"]["payload"]

    if problem == "missing_evidence":
        del catalog["raw:b4"]

    elif problem == "wrong_row_link":
        p["links"]["row_headers"] = ["0"]

    elif problem == "wrong_column_link":
        p["links"]["column_headers"] = ["2"]

    elif problem == "wrong_pdf":
        catalog["raw:b4"]["payload"]["attributes"][
            "source_pdf_sha256"
        ] = "other"

    elif problem == "missing_review":
        p["attributes"]["dual_cell_review"] = False

    elif problem == "duplicate_month":
        catalog["unit:2"]["payload"]["text"] = "June"
        catalog["unit:2"]["raw_text"] = "June"

    elif problem == "wrong_role":
        p["role"] = "column_header"

    elif problem == "currency":
        p["attributes"]["currency"] = "GBP"

    elif problem == "zero_baseline":
        p["text"] = "0"
        p["attributes"]["numeric_literal"] = "0"
        catalog["unit:4"]["raw_text"] = "0"

        for raw in p["evidence"]:
            catalog["raw:" + raw]["raw_text"] = "0"

    elif problem == "wrong_baseline":
        task["objective"] = task["objective"].replace(
            "June as", "July as"
        )

    assert evaluate(task, catalog) is None


@pytest.mark.parametrize("wording", [
    "using June as baseline",
    "using June as the baseline",
    "relative to June",
    "with a baseline of June",
    "using June as the base month"
])
def test_equivalent_monthly_baselines(wording):
    task, catalog = horizontal_example()

    task["objective"] = (
        "Report June and July tickets and calculate "
        "absolute and percentage change " + wording + "."
    )

    answer = evaluate(task, catalog)

    assert answer is not None
    assert answer["status"] == "calculated"
    assert [c["value"] for c in answer["calculations"]] == [
        "-60", "-25"
    ]


@pytest.mark.parametrize("wording", [
    "relative to July",
    "using July as baseline",
    "using June as baseline and relative to July",
    "with a baseline of July",
    ""
])
def test_refuse_ambiguous_monthly_baselines(wording):
    task, catalog = horizontal_example()

    task["objective"] = (
        "Report June and July tickets and calculate "
        "absolute and percentage change " + wording + "."
    )

    assert evaluate(task, catalog) is None


def pending_decision_example():
    task = dict(
        kind="verify_decision",
        objective="Does the board record establish approval of the transfer?"
    )

    p = dict(
        kind="text",
        id="a",
        text="The board discussed the transfer. The proposal awaits a decision.",
        evidence=["a"],
        bbox=[1, 2, 3, 4]
    )

    return task, catalog_for([p])


def test_pending_decision_report():
    answer = evaluate(*pending_decision_example())

    assert answer is not None
    assert answer["status"] == "reported"
    assert answer["approval"]["status"] == "not_established"
    assert answer["approval"]["basis"] == "unit:a"
    assert answer["reasoning_method"] == "reported_pending_decision"
    assert len(answer["citations"]) == 1
    assert answer["calculations"] == []
    assert "pending" in answer["answer"].lower()
    assert "not established" in answer["answer"].lower()
    assert "decision" not in answer


@pytest.mark.parametrize("problem", [
    "wrong_actor",
    "wrong_subject",
    "missing_raw",
    "raw_mismatch",
    "payload_mismatch",
    "conflicting_approval",
    "conflicting_rejection",
    "discussion_only",
    "conditional_statement",
    "formal_authority_request",
    "unrelated_question",
    "wrong_revision"
])
def test_refuse_unsupported_pending_decision(problem):
    task, catalog = pending_decision_example()
    row = catalog["unit:a"]
    p = row["payload"]

    if problem == "wrong_actor":
        task["objective"] = task["objective"].replace(
            "board", "committee"
        )

    elif problem == "wrong_subject":
        task["objective"] = task["objective"].replace(
            "transfer", "expansion"
        )

    elif problem == "missing_raw":
        del catalog["raw:a"]

    elif problem == "raw_mismatch":
        catalog["raw:a"]["raw_text"] = "Different source text."

    elif problem == "payload_mismatch":
        p["text"] = "Different reconstructed text."

    elif problem in ("conflicting_approval", "conflicting_rejection"):
        action = (
            "approved" if problem == "conflicting_approval"
            else "rejected"
        )

        other = dict(
            kind="text",
            id="b",
            text=f"The board {action} the transfer.",
            evidence=["b"],
            bbox=[1, 5, 3, 7]
        )

        catalog.update(catalog_for([other]))

    elif problem in ("discussion_only", "conditional_statement"):
        text = (
            "The board discussed the transfer."
            if problem == "discussion_only"
            else "The board discussed the transfer. "
                 "The proposal awaits a decision if funding is available."
        )

        p["text"] = text
        row["raw_text"] = text
        catalog["raw:a"]["raw_text"] = text

    elif problem == "formal_authority_request":
        task["objective"] = (
            "Does the board record establish formal approval of the transfer?"
        )

    elif problem == "unrelated_question":
        task["kind"] = "retrieve"

    elif problem == "wrong_revision":
        catalog["raw:a"]["revision_id"] = "other"

    assert evaluate(task, catalog) is None


def test_pending_decision_with_section_heading():
    task, catalog = pending_decision_example()

    heading = dict(
        kind="heading",
        id="h",
        text="Responsibilities and decision record",
        evidence=["h"],
        bbox=[1, 0, 3, 1]
    )

    catalog.update(catalog_for([heading]))

    answer = evaluate(task, catalog)

    assert answer is not None
    assert answer["approval"]["status"] == "not_established"


def test_refuse_blocked_pending_decision():
    task, catalog = pending_decision_example()

    doc = dict(
        revision_id="r",
        results=[dict(evidence=[], links=[])]
    )

    supplement(doc, [task], catalog)

    answer = derive(
        "T1",
        task,
        [doc],
        {"r": dict(pdf_sha256="a" * 64)},
        {("r", "a"), ("r", "unit:a")}
    )

    assert answer is None



def test_compiled_monthly_visit_objective():
    task, catalog = horizontal_example()

    task["objective"] = (
        "Calculate the change in visit counts from June to July, "
        "providing both raw counts, the absolute difference, "
        "and the percentage change relative to June."
    )

    row = catalog["unit:3"]
    row["raw_text"] = "Visits"
    row["payload"]["text"] = "Visits"

    for raw in row["payload"]["evidence"]:
        catalog["raw:" + raw]["raw_text"] = "Visits"

    answer = evaluate(task, catalog)

    assert answer is not None
    assert answer["status"] == "calculated"
    assert [c["value"] for c in answer["calculations"]] == [
        "-60", "-25"
    ]
    assert len(answer["citations"]) == 6
    assert "240" in answer["answer"]
    assert "180" in answer["answer"]


def test_compiled_pending_approval_objective():
    task, catalog = pending_decision_example()

    task["objective"] = (
        "Determine whether the committee record included in "
        "the thread formally records approval of the pilot."
    )

    text = (
        "The committee discussed the pilot. "
        "The proposal awaits a decision."
    )

    catalog["unit:a"]["raw_text"] = text
    catalog["unit:a"]["payload"]["text"] = text
    catalog["raw:a"]["raw_text"] = text

    answer = evaluate(task, catalog)

    assert answer is not None
    assert answer["status"] == "reported"
    assert answer["approval"]["status"] == "not_established"
    assert answer["reasoning_method"] == "reported_pending_decision"
    assert len(answer["citations"]) == 1
    assert "pending" in answer["answer"].lower()


@pytest.mark.parametrize("question", [
    "Calculate visit counts and ticket counts from June to July relative to June.",
    "Calculate visit counts from June to July relative to July.",
    "Calculate visit counts by region from June to July relative to June.",
    "Calculate average visit counts from June to July relative to June.",
])
def test_refuse_unsupported_compiled_counts(question):
    from app.generation.general_evidence import request_kind

    task, _ = horizontal_example()
    task["objective"] = question

    assert request_kind(task) is None


@pytest.mark.parametrize("question", [
    "Determine whether the committee signed approval of the pilot.",
    "Determine whether the committee record establishes legal approval of the pilot.",
    "Determine whether the committee record establishes approval of the expansion.",
    "Determine whether the director record establishes approval of the pilot.",
])
def test_refuse_unsupported_compiled_approval(question):
    task, catalog = pending_decision_example()

    task["objective"] = question

    text = (
        "The committee discussed the pilot. "
        "The proposal awaits a decision."
    )

    catalog["unit:a"]["raw_text"] = text
    catalog["unit:a"]["payload"]["text"] = text
    catalog["raw:a"]["raw_text"] = text

    assert evaluate(task, catalog) is None


@pytest.mark.parametrize(
    "raw_id,incorrect",
    [
        ("raw:a4", "280"),
        ("raw:b4", "280"),
        ("raw:b5", "190"),
        ("raw:b1", "August"),
        ("raw:a3", "Orders"),
        ("raw:b4", ""),
        ("raw:b4", "-240"),
        ("raw:b4", "24.0"),
    ],
)
def test_independent_ocr_content_conflict_rejected(
    raw_id, incorrect
):
    task, catalog = horizontal_example()

    catalog[raw_id]["raw_text"] = incorrect

    assert evaluate(task, catalog) is None


def test_independent_ocr_attempt_error_rejected():
    task, catalog = horizontal_example()

    catalog["raw:b4"]["payload"]["attributes"][
        "ocr_attempt"
    ]["error"] = "OCR worker failed"

    assert evaluate(task, catalog) is None


def test_independent_ocr_matching_content_accepted():
    task, catalog = horizontal_example()

    answer = evaluate(task, catalog)

    assert answer is not None
    assert answer["status"] == "calculated"


@pytest.mark.parametrize("problem", [
    "missing_scope_box",
    "wrong_scope_box",
    "reversed_scope_box",
    "zero_area_scope_box",
    "nonfinite_scope_box",
    "invalid_coordinate_type",
    "boolean_coordinate",
    "missing_raw_box",
    "outside_raw_box",
    "reversed_raw_box",
    "zero_area_raw_box",
    "invalid_cell_box",
    "missing_artifact_hash",
    "malformed_artifact_hash",
    "different_artifact_hash",
    "wrong_engine_scope",
    "wrong_page",
    "wrong_pdf_hash",
])
def test_reject_invalid_independent_ocr_provenance(problem):
    task, catalog = horizontal_example()

    cell = catalog["unit:4"]["payload"]
    raw = catalog["raw:b4"]
    payload = raw["payload"]
    attrs = payload["attributes"]
    attempt = attrs["ocr_attempt"]

    if problem == "missing_scope_box":
        attempt.pop("scope_bbox")

    elif problem == "wrong_scope_box":
        attempt["scope_bbox"] = [100, 100, 120, 120]

    elif problem == "reversed_scope_box":
        attempt["scope_bbox"] = [3, 3, 1, 1]

    elif problem == "zero_area_scope_box":
        attempt["scope_bbox"] = [1, 1, 1, 2]

    elif problem == "nonfinite_scope_box":
        attempt["scope_bbox"] = [1, 1, float("inf"), 2]

    elif problem == "invalid_coordinate_type":
        attempt["scope_bbox"] = ["1", 1, 2, 2]

    elif problem == "boolean_coordinate":
        attempt["scope_bbox"] = [True, 1, 2, 2]

    elif problem == "missing_raw_box":
        payload.pop("bbox")

    elif problem == "outside_raw_box":
        payload["bbox"] = [100, 100, 120, 120]

    elif problem == "reversed_raw_box":
        payload["bbox"] = [2, 2, 1, 1]

    elif problem == "zero_area_raw_box":
        payload["bbox"] = [1, 1, 1, 2]

    elif problem == "invalid_cell_box":
        cell["bbox"] = [2, 2, 1, 1]

    elif problem == "missing_artifact_hash":
        attempt.pop("input_artifact_sha256")

    elif problem == "malformed_artifact_hash":
        attempt["input_artifact_sha256"] = "invalid"

    elif problem == "different_artifact_hash":
        attempt["input_artifact_sha256"] = "b" * 64

    elif problem == "wrong_engine_scope":
        attempt["scope_id"] = cell["id"]

    elif problem == "wrong_page":
        raw["page"] = 99

    elif problem == "wrong_pdf_hash":
        attrs["source_pdf_sha256"] = "c" * 64

    assert evaluate(task, catalog) is None, problem


def test_accept_valid_contained_ocr_geometry():
    task, catalog = horizontal_example()

    for raw_id in ("raw:a4", "raw:b4"):
        catalog[raw_id]["payload"]["bbox"] = [
            1.1, 1.1, 1.9, 1.9
        ]

    answer = evaluate(task, catalog)

    assert answer is not None
    assert answer["status"] == "calculated"
    assert [c["value"] for c in answer["calculations"]] == [
        "-60", "-25"
    ]


@pytest.mark.parametrize("metric", [
    "regional tickets",
    "paid tickets",
    "online tickets",
    "cancelled tickets",
    "international tickets",
    "domestic tickets",
    "refunded tickets",
    "corporate tickets",
])
def test_reject_unsupported_monthly_metric_scope(metric):
    task, catalog = horizontal_example()

    task["source_requests"] = [
        f"How did {metric} change from June to July? "
        "Give both counts, the difference and "
        "the percentage relative to June."
    ]

    task["objective"] = "Analyze ticket metrics."

    assert evaluate(task, catalog) is None


@pytest.mark.parametrize("restriction", [
    "Include weekends only.",
    "Exclude refunds.",
    "Include only approved transactions.",
    "Exclude international transactions.",
    "Use Region A only.",
    "Include online transactions only.",
])
def test_reject_additional_monthly_scope_restrictions(restriction):
    task, catalog = horizontal_example()

    task["source_requests"] = [
        "How did tickets change from June to July? "
        "Give both counts, the difference and "
        "the percentage relative to June. "
        + restriction
    ]

    task["objective"] = "Analyze ticket metrics."

    assert evaluate(task, catalog) is None


def test_accept_unqualified_grounded_monthly_request():
    task, catalog = horizontal_example()

    task["source_requests"] = [
        "How did tickets change from June to July? "
        "Give both counts, the difference and "
        "the percentage relative to June."
    ]

    task["objective"] = "Analyze ticket metrics."

    answer = evaluate(task, catalog)

    assert answer is not None
    assert answer["status"] == "calculated"

    assert [c["value"] for c in answer["calculations"]] == [
        "-60", "-25"
    ]


@pytest.mark.parametrize("key,value", [
    ("scope", "Region A"),
    ("currency", "GBP"),
    ("reported_scale", "thousands"),
    ("unit", "percentage"),
    ("periods", ["June 2027", "July 2028"]),
    ("unit_context_conflict", True),
])
def test_reject_unverified_parent_table_attributes(key, value):
    task, catalog = horizontal_example()

    catalog["unit:t"]["payload"].setdefault(
        "attributes", {}
    )[key] = value

    assert evaluate(task, catalog) is None


@pytest.mark.parametrize("relation", [
    "unit_context",
    "footnotes",
    "scope_context",
    "period_context",
])
def test_reject_unverified_parent_table_relationships(relation):
    task, catalog = horizontal_example()

    catalog["unit:t"]["payload"]["links"][
        relation
    ] = ["context-id"]

    assert evaluate(task, catalog) is None


def test_accept_parent_table_without_unverified_context():
    task, catalog = horizontal_example()

    answer = evaluate(task, catalog)

    assert answer is not None
    assert answer["status"] == "calculated"

    assert [
        c["value"] for c in answer["calculations"]
    ] == ["-60", "-25"]


@pytest.mark.parametrize("kind,text,allowed", [
    ("heading", "Tickets", True),
    ("heading", "Monthly ticket counts", True),
    ("heading", "Monthly report", True),
    ("text", "The table shows monthly ticket counts.", True),
    ("footer", "Page 5", True),
    ("footer", "Page 6", False),
    ("heading", "Region A only", False),
    ("heading", "Figures in thousands", False),
    ("text", "Excluding online transactions", False),
    ("text", "June 2027 and July 2028", False),
    ("heading", "Provisional figures subject to revision", False),
    ("footnote", "Cancelled tickets are excluded.", False),
    ("footer", "Figures are unaudited.", False),
    ("heading", "Monthly paid ticket counts", False),
    ("heading", "Monthly order counts", False),
])
def test_monthly_surrounding_context(kind, text, allowed):
    task, catalog = horizontal_example()

    context = dict(
        id="context-probe",
        kind=kind,
        text=text,
        page=5,
        evidence=["context-probe"],
        bbox=[0, 0, 3, 0.5],
        attributes={},
        links={}
    )

    catalog.update(catalog_for([context]))

    answer = evaluate(task, catalog)

    if allowed:
        assert answer is not None
        assert answer["status"] == "calculated"
        assert [
            c["value"] for c in answer["calculations"]
        ] == ["-60", "-25"]
    else:
        assert answer is None


def test_reject_unverified_compatible_context():
    task, catalog = horizontal_example()

    context = dict(
        id="context-probe",
        kind="heading",
        text="Monthly ticket counts",
        page=5,
        evidence=["context-probe"],
        bbox=[0, 0, 3, 0.5],
        attributes={},
        links={}
    )

    catalog.update(catalog_for([context]))

    catalog["raw:context-probe"]["raw_text"] = (
        "Monthly paid ticket counts"
    )

    assert evaluate(task, catalog) is None

@pytest.mark.parametrize("kind,text,order,allowed", [
    ("text", "SAMPLE / PROJECT BRIEF AB-42", 1, True),
    ("text", "TEST / REPORT XY-17", 1, True),
    ("text", "SAMPLE / PROJECT BRIEF AB-42", 3, False),
    ("text", "SAMPLE / PROJECT BRIEF AB-42 Region A only", 1, False),
    ("text", "SAMPLE / REPORT XY-17 excluding refunds", 1, False),
    ("footer", "Page 5 of 8", 6, True),
    ("footer", "Sample document / Page 5 of 8", 6, True),
    ("footer", "Test document / Page 5 of 5", 6, True),
    ("footer", "Page 4 of 8", 6, False),
    ("footer", "Page 5 of 3", 6, False),
    ("footer", "Page 5 of 8 - provisional figures", 6, False),
    ("footer", "Page 5 of 8 - figures in thousands", 6, False),
])
def test_bounded_document_metadata(kind, text, order, allowed):
    task, catalog = horizontal_example()

    context = dict(
        id="metadata-probe",
        kind=kind,
        text=text,
        page=5,
        evidence=["metadata-probe"],
        bbox=[0, 3, 3, 4],
        attributes={"reading_order": order},
        links={}
    )

    catalog.update(catalog_for([context]))

    answer = evaluate(task, catalog)

    if allowed:
        assert answer is not None
        assert answer["status"] == "calculated"
        assert [
            c["value"] for c in answer["calculations"]
        ] == ["-60", "-25"]
    else:
        assert answer is None

@pytest.mark.parametrize("heading,allowed", [
    ("Visitor counts", True),
    ("Visitors", True),
    ("Monthly visitor counts", True),
    ("Unique visitors", False),
    ("Paid visitor counts", False),
    ("Regional visitor counts", False),
    ("Visitor counts in thousands", False),
    ("Visitor counts excluding children", False),
    ("Order counts", False),
])
def test_explicit_visit_metric_discrepancy(heading, allowed):
    task, catalog = horizontal_example()

    task["source_requests"] = [
        "How did visits change from June to July? "
        "Give both counts, the difference and "
        "the percentage relative to June."
    ]

    task["objective"] = "Analyze monthly visits."

    row = catalog["unit:3"]
    row["raw_text"] = "Visits"
    row["payload"]["text"] = "Visits"

    for raw in row["payload"]["evidence"]:
        catalog["raw:" + raw]["raw_text"] = "Visits"

    context = dict(
        id="metric-heading",
        kind="heading",
        text=heading,
        page=5,
        evidence=["metric-heading"],
        bbox=[0, 3, 3, 4],
        attributes={},
        links={}
    )

    catalog.update(catalog_for([context]))

    answer = evaluate(task, catalog)

    if allowed:
        assert answer is not None
        assert answer["status"] == "calculated"
        assert heading in answer["answer"]
        assert "unique visitor counts" in answer["answer"]
        assert len(answer["citations"]) == 7
        assert [
            c["value"] for c in answer["calculations"]
        ] == ["-60", "-25"]
    else:
        assert answer is None

@pytest.mark.parametrize("problem", [
    None,
    "single_page",
    "different_title",
    "different_geometry",
    "wrong_reading_order",
    "raw_mismatch",
    "restricted_title",
    "scope_attribute",
    "wrong_revision",
    "missing_raw",
])
def test_repeated_project_title_context(problem):
    task, catalog = horizontal_example()

    for page in (5, 6):
        text = "Museum project"

        if problem == "restricted_title":
            text = "Paid project"

        if problem == "different_title" and page == 6:
            text = "Gallery project"

        p = dict(
            id=f"title-{page}",
            kind="heading",
            text=text,
            page=page,
            evidence=[f"title-{page}"],
            bbox=[10, 10, 30, 20],
            attributes=dict(
                reading_order=2,
                native_block=1,
                rotated=False
            ),
            links={}
        )

        if problem == "different_geometry" and page == 6:
            p["bbox"] = [50, 50, 80, 70]

        if problem == "wrong_reading_order" and page == 6:
            p["attributes"]["reading_order"] = 3

        if problem == "scope_attribute":
            p["attributes"]["scope"] = "Region A"

        if problem == "single_page" and page == 6:
            continue

        records = catalog_for([p])

        for row in records.values():
            row["page"] = page

        catalog.update(records)

    if problem == "raw_mismatch":
        catalog["raw:title-6"]["raw_text"] = "Different title"

    if problem == "wrong_revision":
        catalog["unit:title-6"]["revision_id"] = "other"

    if problem == "missing_raw":
        del catalog["raw:title-6"]

    answer = evaluate(task, catalog)

    if problem is None:
        assert answer is not None
        assert answer["status"] == "calculated"
        assert "Museum project" in answer["answer"]
        assert len(answer["citations"]) == 8
        assert [
            c["value"] for c in answer["calculations"]
        ] == ["-60", "-25"]
    else:
        assert answer is None
