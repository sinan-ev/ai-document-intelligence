import pytest

from app.schemas.extracted_pdf import SourceElement
from app.reconstruction.table_recovery import (
    candidate_rows,
    stable_columns,
    associate_period_headers,
)


def element(identifier, text, bbox, **kwargs):
    return SourceElement(
        element_id=identifier,
        kind="text",
        raw_text=text,
        bbox=bbox,
        **kwargs,
    )


def test_rotated_monetary_caption_requires_review_and_correct_side():
    from app.reconstruction.document import attach_context
    from app.schemas.prepared_document import Unit

    table = Unit(id="grid", kind="table", page=1, bbox=(100, 20, 350, 340), text="", evidence=[],
                 attributes={"recovery_method": "rotated_table_region_extraction",
                             "orientation_correction_degrees": -90})
    amount = Unit(id="amount", kind="cell", page=1, bbox=(230, 100, 240, 110), text="87", evidence=[],
                  role="value", parent_table="grid", attributes={"numeric_literal": "87"})
    caption = Unit(id="caption", kind="text", page=1, bbox=(70, 65, 85, 280), evidence=[],
                   text="Summary table, 2030-31, all figures presented in \u00a3000's")

    attach_context([table, amount, caption])
    assert "unit_context" not in amount.links

    caption.attributes["dual_cell_review"] = True
    caption.bbox = (360, 65, 375, 280)
    attach_context([table, amount, caption])
    assert "unit_context" not in amount.links

    caption.bbox = (70, 65, 85, 280)
    attach_context([table, amount, caption])
    assert amount.links["unit_context"] == ["caption"]
    assert amount.attributes["reported_scale"] == "thousands"
    assert amount.attributes["currency"] == "GBP"


@pytest.fixture
def body():
    elements = []

    for index in range(3):
        y = 100 + index * 30

        elements.extend([
            element(
                f"label-{index}",
                f"Metric {index}",
                (20, y, 120, y + 10),
            ),
            element(
                f"a-{index}",
                "1,200",
                (200, y, 250, y + 10),
            ),
            element(
                f"b-{index}",
                "1,000",
                (300, y, 350, y + 10),
            ),
        ])

    return elements


@pytest.fixture
def headers():
    return [
        element("year-a", "2024-25", (200, 70, 250, 80)),
        element("year-b", "2023-24", (300, 70, 350, 80)),
    ]


@pytest.fixture
def group(body):
    return stable_columns(candidate_rows(body))[0]


def test_candidate_rows(body):
    rows = candidate_rows(body)

    assert len(rows) == 3

    for row in rows:
        assert row["status"] == "unverified_candidate"
        assert len(row["values"]) == 2
        assert len(row["evidence_ids"]) == 3


def test_insufficient_rows(body):
    assert candidate_rows(body[:3]) == []


def test_ambiguous_label(body):
    extra = element(
        "extra-label", "Other label", (125, 100, 180, 110)
    )

    assert len(candidate_rows(body + [extra])) == 2


def test_overlapping_values(body):
    extra = element(
        "overlap", "999", (210, 100, 260, 110)
    )

    assert len(candidate_rows(body + [extra])) == 2


def test_supporting_duplicate(body):
    extra = element(
        "duplicate",
        "999",
        (210, 100, 260, 110),
        supporting=True,
    )

    assert len(candidate_rows(body + [extra])) == 3


def test_stable_columns(body):
    groups = stable_columns(candidate_rows(body))

    assert len(groups) == 1
    assert groups[0]["column_count"] == 2
    assert groups[0]["column_right_edges"] == [250, 350]
    assert groups[0]["status"] == "unverified_candidate"


def test_insufficient_stable_rows(body):
    assert stable_columns(candidate_rows(body)[:2]) == []


def test_period_association(group, body, headers):
    result = associate_period_headers(group, body + headers)

    assert result is not None
    assert result["periods"] == ["2024-25", "2023-24"]
    assert result["header_evidence_ids"] == ["year-a", "year-b"]
    assert result["status"] == "unverified_candidate"


def test_missing_headers(group, body):
    assert associate_period_headers(group, body) is None


def test_incomplete_headers(group, body, headers):
    assert associate_period_headers(
        group, body + headers[:1]
    ) is None


def test_ambiguous_headers(group, body, headers):
    extra = element(
        "extra-year", "2022-23", (200, 50, 250, 60)
    )

    assert associate_period_headers(
        group, body + headers + [extra]
    ) is None


def test_duplicate_period_without_scope(group, body, headers):
    duplicate = element(
        "duplicate-year", "2024-25", (300, 70, 350, 80)
    )

    assert associate_period_headers(
        group, body + [headers[0], duplicate]
    ) is None


def test_original_column_order(group, body):
    headers = [
        element("old", "2023-24", (200, 70, 250, 80)),
        element("new", "2024-25", (300, 70, 350, 80)),
    ]

    result = associate_period_headers(group, body + headers)

    assert result is not None
    assert result["periods"] == ["2023-24", "2024-25"]


from app.reconstruction.table_recovery import (
    associate_hierarchical_headers,
)


@pytest.fixture
def hierarchical_body():

    elements = []

    for row in range(3):

        y = 100 + row * 30

        elements.append(
            element(
                f"metric-{row}",
                f"Metric {row}",
                (20, y, 120, y + 10),
            )
        )

        for col in range(4):

            x = 200 + col * 100

            elements.append(
                element(
                    f"value-{row}-{col}",
                    str(100 + row * 10 + col),
                    (x, y, x + 50, y + 10),
                )
            )

    return elements


@pytest.fixture
def hierarchical_headers():

    return [
        element(
            "scope-core",
            "Core Department",
            (190, 45, 360, 55),
        ),
        element(
            "scope-group",
            "Departmental Group",
            (390, 45, 560, 55),
        ),
        *[
            element(
                f"period-{i}",
                period,
                (200 + i * 100, 70,
                 250 + i * 100, 80),
            )
            for i, period in enumerate([
                "2024-25", "2023-24",
                "2024-25", "2023-24",
            ])
        ],
    ]


def test_hierarchical_repeated_periods(
    hierarchical_body, hierarchical_headers
):

    group = stable_columns(
        candidate_rows(hierarchical_body)
    )[0]

    result = associate_hierarchical_headers(
        group,
        hierarchical_body + hierarchical_headers,
    )

    assert result is not None

    contexts = result["column_contexts"]

    assert [c["scope"] for c in contexts] == [
        "Core Department",
        "Core Department",
        "Departmental Group",
        "Departmental Group",
    ]

    assert [c["period"] for c in contexts] == [
        "2024-25", "2023-24",
        "2024-25", "2023-24",
    ]

    assert result["status"] == "unverified_candidate"


def test_hierarchical_missing_scope(
    hierarchical_body, hierarchical_headers
):

    group = stable_columns(
        candidate_rows(hierarchical_body)
    )[0]

    assert associate_hierarchical_headers(
        group,
        hierarchical_body + hierarchical_headers[1:],
    ) is None


def test_hierarchical_conflicting_scope(
    hierarchical_body, hierarchical_headers
):

    group = stable_columns(
        candidate_rows(hierarchical_body)
    )[0]

    conflict = element(
        "conflicting-scope",
        "Group",
        (190, 45, 360, 55),
    )

    assert associate_hierarchical_headers(
        group,
        hierarchical_body
        + hierarchical_headers
        + [conflict],
    ) is None


def test_hierarchical_missing_period(
    hierarchical_body, hierarchical_headers
):

    group = stable_columns(
        candidate_rows(hierarchical_body)
    )[0]

    assert associate_hierarchical_headers(
        group,
        hierarchical_body + hierarchical_headers[:-1],
    ) is None


def test_hierarchical_evidence_preserved(
    hierarchical_body, hierarchical_headers
):

    group = stable_columns(
        candidate_rows(hierarchical_body)
    )[0]

    result = associate_hierarchical_headers(
        group,
        hierarchical_body + hierarchical_headers,
    )

    assert result is not None

    contexts = result["column_contexts"]

    assert contexts[0]["scope_evidence_id"] == "scope-core"
    assert contexts[2]["scope_evidence_id"] == "scope-group"
    assert contexts[3]["period_evidence_id"] == "period-3"


from app.reconstruction.table_recovery import (
    combined_period_candidates,
)


def test_combined_period_candidate(group, body):

    header = element(
        "combined-year",
        "2024-25  2023-24",
        (190, 70, 360, 80),
    )

    result = combined_period_candidates(
        group, body + [header]
    )

    assert len(result) == 1

    candidate = result[0]

    assert candidate["period_tokens"] == [
        "2024-25", "2023-24"
    ]

    assert candidate["candidate_column_indices"] == [0, 1]

    assert candidate["source_evidence_id"] == "combined-year"

    assert candidate["source_bbox"] == header.bbox

    assert candidate["status"] == (
        "requires_positional_verification"
    )


def test_combined_header_unrelated_text(group, body):

    header = element(
        "narrative",
        "Revenue increased during 2024-25 2023-24",
        (190, 70, 360, 80),
    )

    assert combined_period_candidates(
        group, body + [header]
    ) == []


def test_combined_header_column_mismatch(group, body):

    header = element(
        "mismatch",
        "2024-25 2023-24 2022-23",
        (190, 70, 360, 80),
    )

    assert combined_period_candidates(
        group, body + [header]
    ) == []


def test_combined_header_wrong_position(group, body):

    header = element(
        "wrong-position",
        "2024-25 2023-24",
        (20, 70, 120, 80),
    )

    assert combined_period_candidates(
        group, body + [header]
    ) == []


def test_combined_header_supporting_duplicate(group, body):

    header = element(
        "supporting-header",
        "2024-25 2023-24",
        (190, 70, 360, 80),
        supporting=True,
    )

    assert combined_period_candidates(
        group, body + [header]
    ) == []


from app.reconstruction.table_recovery import (
    validate_combined_header_positions,
)


@pytest.fixture
def position_candidate(group, body):

    header = element(
        "combined-position",
        "2024-25 2023-24",
        (190, 70, 360, 80),
    )

    return combined_period_candidates(
        group, body + [header]
    )[0]


@pytest.fixture
def position_words():

    return [
        {
            "text": "2024-25",
            "bbox": (205, 72, 245, 78),
        },
        {
            "text": "2023-24",
            "bbox": (305, 72, 345, 78),
        },
    ]


def test_valid_cross_read_positions(
    group, position_candidate, position_words
):

    result = validate_combined_header_positions(
        group, position_candidate, position_words
    )

    assert result is not None

    assert result["status"] == "cross_read_position_candidate"

    assert [
        c["column_index"]
        for c in result["column_contexts"]
    ] == [0, 1]

    assert result["column_contexts"][0]["period_bbox"] == (
        205, 72, 245, 78
    )


def test_cross_read_text_conflict(
    group, position_candidate, position_words
):

    position_words[0]["text"] = "2022-23"

    assert validate_combined_header_positions(
        group, position_candidate, position_words
    ) is None


def test_cross_read_missing_word(
    group, position_candidate, position_words
):

    assert validate_combined_header_positions(
        group, position_candidate, position_words[:1]
    ) is None


def test_cross_read_overlapping_words(
    group, position_candidate, position_words
):

    position_words[0]["bbox"] = (205, 72, 320, 78)

    assert validate_combined_header_positions(
        group, position_candidate, position_words
    ) is None


def test_cross_read_ambiguous_column(
    group, position_candidate, position_words
):

    position_words[0]["bbox"] = (205, 72, 310, 75)
    position_words[1]["bbox"] = (315, 72, 345, 78)

    assert validate_combined_header_positions(
        group, position_candidate, position_words
    ) is None


def test_cross_read_outside_source(
    group, position_candidate, position_words
):

    position_words[0]["bbox"] = (205, 50, 245, 60)

    assert validate_combined_header_positions(
        group, position_candidate, position_words
    ) is None


def test_cross_read_preserves_evidence(
    group, position_candidate, position_words
):

    result = validate_combined_header_positions(
        group, position_candidate, position_words
    )

    assert result is not None

    assert result["source_evidence_id"] == "combined-position"

    assert all(
        c["source_evidence_id"] == "combined-position"
        for c in result["column_contexts"]
    )



from app.reconstruction.table_recovery import (
    associate_shared_period_headers,
)


def shared_period_fixture(period_count=2):

    elements = []

    for row in range(3):

        y = 100 + row * 25

        elements.append(
            element(
                f"shared-label-{row}",
                f"Metric {row}",
                (20, y, 120, y + 10),
            )
        )

        for col in range(period_count * 2):

            edge = 250 + col * 70

            elements.append(
                element(
                    f"shared-value-{row}-{col}",
                    str(100 + row * 10 + col),
                    (edge - 25, y, edge, y + 10),
                )
            )

    group = stable_columns(candidate_rows(elements))[0]

    headers = []

    for index in range(period_count):

        edge = 250 + index * 140

        headers.append(
            element(
                f"shared-period-{index}",
                f"{2024-index}-{25-index}",
                (edge - 15, 45, edge + 20, 55),
            )
        )

    return group, headers


def test_shared_period_four_columns():

    group, headers = shared_period_fixture()

    result = associate_shared_period_headers(
        group, headers
    )

    assert result is not None

    assert [
        c["period"]
        for c in result["column_contexts"]
    ] == [
        "2024-25", "2024-25",
        "2023-24", "2023-24",
    ]

    assert result["status"] == "unverified_candidate"


def test_shared_period_six_columns():

    group, headers = shared_period_fixture(3)

    result = associate_shared_period_headers(
        group, headers
    )

    assert result is not None

    assert [
        c["period"]
        for c in result["column_contexts"]
    ] == [
        "2024-25", "2024-25",
        "2023-24", "2023-24",
        "2022-23", "2022-23",
    ]


def test_shared_period_missing_header():

    group, headers = shared_period_fixture()

    assert associate_shared_period_headers(
        group, headers[:1]
    ) is None


def test_shared_period_duplicate_header():

    group, headers = shared_period_fixture()

    headers[1] = element(
        "duplicate-period",
        "2024-25",
        headers[1].bbox,
    )

    assert associate_shared_period_headers(
        group, headers
    ) is None


def test_shared_period_wrong_position():

    group, headers = shared_period_fixture()

    headers[0] = element(
        "misplaced-period",
        "2024-25",
        (20, 45, 60, 55),
    )

    assert associate_shared_period_headers(
        group, headers
    ) is None


def test_shared_period_unequal_groups():

    group, headers = shared_period_fixture()

    group = {
        **group,
        "column_count": 3,
        "column_right_edges": [250, 320, 390],
    }

    assert associate_shared_period_headers(
        group, headers
    ) is None


def test_shared_period_evidence_preserved():

    group, headers = shared_period_fixture()

    result = associate_shared_period_headers(
        group, headers
    )

    assert result is not None

    contexts = result["column_contexts"]

    assert [
        c["period_evidence_id"] for c in contexts
    ] == [
        "shared-period-0",
        "shared-period-0",
        "shared-period-1",
        "shared-period-1",
    ]

    assert contexts[0]["period_bbox"] == headers[0].bbox

    assert all(
        c["status"] == "unverified_candidate"
        for c in contexts
    )



from app.reconstruction.table_recovery import (
    associate_multiline_scopes,
)


def multiline_scope_fixture():

    group, periods = shared_period_fixture()

    group = associate_shared_period_headers(
        group, periods
    )

    assert group is not None

    headers = []

    for index, edge in enumerate(
        group["column_right_edges"]
    ):

        lines = (
            ["Core", "Department &", "Agencies"]
            if index % 2 == 0
            else ["Departmental", "Group"]
        )

        if index >= 2:
            lines.append("(Restated)")

        for line_index, text in enumerate(lines):

            y = 57 + line_index * 10

            headers.append(
                element(
                    f"scope-{index}-{line_index}",
                    text,
                    (edge - 50, y, edge, y + 8),
                )
            )

    return group, headers


def test_multiline_scope_recovery():

    group, headers = multiline_scope_fixture()

    result = associate_multiline_scopes(
        group, headers
    )

    assert result is not None

    assert [
        c["scope"] for c in result["column_contexts"]
    ] == [
        "Core Department & Agencies",
        "Departmental Group",
        "Core Department & Agencies",
        "Departmental Group",
    ]

    assert result["status"] == "unverified_candidate"


def test_multiline_scope_restatement():

    group, headers = multiline_scope_fixture()

    result = associate_multiline_scopes(
        group, headers
    )

    assert result is not None

    assert [
        c["restated"] for c in result["column_contexts"]
    ] == [False, False, True, True]


def test_multiline_scope_missing_fragment():

    group, headers = multiline_scope_fixture()

    headers = [
        h for h in headers
        if h.element_id != "scope-0-1"
    ]

    result = associate_multiline_scopes(
        group, headers
    )

    assert result is not None

    contexts = result["column_contexts"]

    assert [
        c["column_index"] for c in contexts
    ] == [1, 2, 3]

    assert all(
        c["status"] == "unverified_candidate"
        and c["scope_evidence_ids"]
        and c["period_evidence_id"]
        for c in contexts
    )


def test_multiline_scope_conflict():

    group, headers = multiline_scope_fixture()

    headers.append(
        element(
            "conflicting-scope",
            "Group",
            headers[0].bbox,
        )
    )

    result = associate_multiline_scopes(
        group, headers
    )

    assert result is not None

    contexts = result["column_contexts"]

    assert [
        c["column_index"] for c in contexts
    ] == [1, 2, 3]

    assert all(
        c["status"] == "unverified_candidate"
        and c["scope_evidence_ids"]
        and c["period_evidence_id"]
        for c in contexts
    )


def test_multiline_scope_evidence():

    group, headers = multiline_scope_fixture()

    result = associate_multiline_scopes(
        group, headers
    )

    assert result is not None

    context = result["column_contexts"][0]

    assert context["scope_evidence_ids"] == [
        "scope-0-0",
        "scope-0-1",
        "scope-0-2",
    ]

    assert len(context["scope_bboxes"]) == 3

    assert context["period_evidence_id"] == (
        "shared-period-0"
    )


def test_multiline_scope_cross_column():

    group, headers = multiline_scope_fixture()

    headers.append(
        element(
            "merged-scope",
            "Departmental Group",
            (240, 80, 320, 88),
        )
    )

    result = associate_multiline_scopes(
        group, headers
    )

    assert result is not None

    contexts = result["column_contexts"]

    assert [
        c["column_index"] for c in contexts
    ] == [2, 3]

    assert all(
        c["status"] == "unverified_candidate"
        and c["scope_evidence_ids"]
        and c["period_evidence_id"]
        for c in contexts
    )



from app.reconstruction.table_recovery import (
    separate_note_references,
)


def note_fixture():

    header = element(
        "note-header", "Note",
        (150, 70, 180, 80)
    )

    elements = [
        header,
        element(
            "staff-label", "Staff costs",
            (20, 100, 120, 110)
        ),
        element(
            "note-five", "5",
            (160, 100, 170, 110)
        ),
        element(
            "financial-a", "211",
            (225, 100, 250, 110)
        ),
        element(
            "financial-b", "313",
            (295, 100, 320, 110)
        ),
    ]

    return elements, header, [250, 320]


def test_note_reference_separation():

    elements, header, edges = note_fixture()

    result = separate_note_references(
        elements, header, edges
    )

    assert result is not None

    assert len(result["note_references"]) == 1

    assert result["note_references"][0]["raw_text"] == "5"

    assert "note-five" not in [
        e.element_id for e in result["elements"]
    ]


def test_small_financial_value_preserved():

    elements, header, edges = note_fixture()

    elements.append(
        element(
            "small-value", "5",
            (310, 130, 320, 140)
        )
    )

    result = separate_note_references(
        elements, header, edges
    )

    assert result is not None

    assert "small-value" in [
        e.element_id for e in result["elements"]
    ]


def test_optional_note_reference():

    elements, header, edges = note_fixture()

    elements = [
        e for e in elements
        if e.element_id != "note-five"
    ]

    result = separate_note_references(
        elements, header, edges
    )

    assert result is not None
    assert result["note_references"] == []


def test_note_header_required():

    elements, header, edges = note_fixture()

    invalid = element(
        "invalid-header", "Other",
        header.bbox
    )

    assert separate_note_references(
        elements, invalid, edges
    ) is None


def test_note_financial_overlap():

    elements, header, edges = note_fixture()

    invalid = element(
        "overlapping-header", "Note",
        (210, 70, 245, 80)
    )

    assert separate_note_references(
        elements, invalid, edges
    ) is None


def test_note_evidence_preserved():

    elements, header, edges = note_fixture()

    result = separate_note_references(
        elements, header, edges
    )

    assert result is not None

    note = result["note_references"][0]

    assert note["evidence_id"] == "note-five"
    assert note["header_evidence_id"] == "note-header"
    assert note["bbox"] == (160, 100, 170, 110)
    assert note["status"] == "unverified_candidate"


def test_ambiguous_note_boundary():

    elements, header, edges = note_fixture()

    elements.append(
        element(
            "ambiguous-value", "123",
            (170, 130, 200, 140)
        )
    )

    assert separate_note_references(
        elements, header, edges
    ) is None



from app.reconstruction.table_recovery import (
    recover_multiline_row_labels,
)


def multiline_row_fixture():

    rows = []
    labels = []

    for index in range(3):

        y = 100 + index * 40

        rows.append({
            "values": [
                element(
                    f"row-value-a-{index}",
                    "1200",
                    (225, y, 250, y + 10),
                ),
                element(
                    f"row-value-b-{index}",
                    "1000",
                    (295, y, 320, y + 10),
                ),
            ]
        })

        labels.extend([
            element(
                f"row-label-first-{index}",
                f"Financial metric {index}",
                (20, y - 5, 120, y + 3),
            ),
            element(
                f"row-label-second-{index}",
                "after adjustments",
                (20, y + 5, 120, y + 13),
            ),
        ])

    return rows, labels


def test_multiline_row_label_recovery():

    rows, labels = multiline_row_fixture()

    result = recover_multiline_row_labels(
        rows, labels, 150
    )

    assert result is not None
    assert len(result) == 3

    assert result[0]["label_text"] == (
        "Financial metric 0 after adjustments"
    )


def test_multiline_row_evidence_preserved():

    rows, labels = multiline_row_fixture()

    result = recover_multiline_row_labels(
        rows, labels, 150
    )

    assert result is not None

    assert result[0]["label_evidence_ids"] == [
        "row-label-first-0",
        "row-label-second-0",
    ]

    assert len(result[0]["label_bboxes"]) == 2

    assert "row-value-a-0" in result[0]["evidence_ids"]


def test_multiline_row_missing_label():

    rows, labels = multiline_row_fixture()

    result = recover_multiline_row_labels(rows, labels[2:], 150)
    assert result is not None
    assert len(result) == 3
    assert not result[0].get("label_text")
    assert not result[0].get("label_evidence_ids")
    assert result[1]["label_text"] == "Financial metric 1 after adjustments"
    assert result[2]["label_text"] == "Financial metric 2 after adjustments"


def test_multiline_row_boundary_conflict():

    rows, labels = multiline_row_fixture()

    labels.append(
        element(
            "ambiguous-label",
            "Uncertain row",
            (20, 120, 120, 130),
        )
    )

    result = recover_multiline_row_labels(rows, labels, 150)
    assert result is not None
    assert len(result) == 3
    assert not result[0].get("label_text")
    assert not result[0].get("label_evidence_ids")
    assert not result[1].get("label_text")
    assert not result[1].get("label_evidence_ids")
    assert result[2]["label_text"] == "Financial metric 2 after adjustments"


def test_multiline_row_overlapping_labels():

    rows, labels = multiline_row_fixture()

    labels.append(
        element(
            "overlapping-label",
            "Conflicting metric",
            labels[0].bbox,
        )
    )

    result = recover_multiline_row_labels(rows, labels, 150)
    assert result is not None
    assert len(result) == 3
    assert not result[0].get("label_text")
    assert not result[0].get("label_evidence_ids")
    assert result[1]["label_text"] == "Financial metric 1 after adjustments"
    assert result[2]["label_text"] == "Financial metric 2 after adjustments"


def test_multiline_row_excludes_other_columns():

    rows, labels = multiline_row_fixture()

    labels.append(
        element(
            "outside-label-column",
            "Other information",
            (180, 100, 220, 110),
        )
    )

    result = recover_multiline_row_labels(
        rows, labels, 150
    )

    assert result is not None

    assert "Other information" not in result[0]["label_text"]


def test_multiline_row_remains_unverified():

    rows, labels = multiline_row_fixture()

    result = recover_multiline_row_labels(
        rows, labels, 150
    )

    assert result is not None

    assert all(
        row["status"] == "unverified_candidate"
        for row in result
    )



from app.reconstruction.table_recovery import (
    detect_numeric_columns,
)


def dynamic_numeric_fixture():

    elements = []

    for row in range(4):

        y = 100 + row * 25

        elements.append(
            element(
                f"dynamic-note-{row}",
                str(row + 1),
                (155, y, 170, y + 10),
            )
        )

        for col in range(3):

            edge = 250 + col * 70

            text = ["1,200", "25", "(350)"][col]

            elements.append(
                element(
                    f"dynamic-{row}-{col}",
                    text,
                    (
                        edge - len(text) * 5,
                        y,
                        edge,
                        y + 10,
                    ),
                )
            )

    return elements


@pytest.mark.parametrize("case", ["isolated", "split_scope", "ambiguous", "failed_attempt", "outside_scope"])
def test_mixed_engine_page_discovers_only_a_single_scoped_financial_grid(case):
    from app.reconstruction.document import discover_financial_candidates, discover_page_financial_candidates
    from app.schemas.extracted_pdf import Attempt, ExtractedPage, ExtractionRegion

    bounds = (0, 0, 600, 400)

    def region(region_id):
        scope = region_id + ":1"
        primary = [element("note", "Note", (150, 60, 175, 72)), *dynamic_numeric_fixture()]
        readings = [item.model_copy(update={"label": "ocr_line", "element_id": f"{scope}:PaddleOCR:{i}"})
                    for i, item in enumerate(primary, 1)]
        readings.append(primary[0].model_copy(update={"element_id": f"{scope}:Tesseract:1", "label": "ocr_word"}))
        attempt = Attempt(tool="PaddleOCR", status="extracted", scope_id=scope,
                          scope_bbox=bounds, input_artifact_sha256="a" * 64)
        return ExtractionRegion(region_id=region_id, bbox=bounds, elements=readings, attempts=[attempt],
                                status="failed", reason="unknown_region_independent_conflict")

    primary = region("p:1:r1")
    if case == "split_scope":
        for item in primary.elements[1:-1]:
            item.element_id = item.element_id.replace(":1:PaddleOCR:", ":2:PaddleOCR:")
        primary.attempts.append(primary.attempts[0].model_copy(update={"scope_id": "p:1:r1:2"}))
    if case == "failed_attempt":
        primary.attempts[0].status = "failed"
    if case == "outside_scope":
        primary.attempts[0].scope_bbox = (0, 0, 100, 100)
    regions = [primary, region("p:1:r2")] if case == "ambiguous" else [primary]
    page = ExtractedPage(page_id="p:1", page_number=1, status="partial", regions=regions)

    assert not discover_financial_candidates([e for r in regions for e in r.elements], 1, bounds)
    checks = discover_page_financial_candidates(page, bounds, {})
    if case == "isolated":
        geometry, = [check for check in checks if check["result"] == "financial_geometry_candidate"]
        assert geometry["column_count"] == 3
        assert geometry["candidate_row_count"] == 4
        assert geometry["verified_facts_admitted"] == 0
        assert all(":PaddleOCR:" in source for source in geometry["evidence"])
    else:
        assert not checks


def test_dynamic_numeric_columns():

    result = detect_numeric_columns(
        dynamic_numeric_fixture(), 200
    )

    assert result is not None
    assert result["column_count"] == 3
    assert result["column_right_edges"] == [
        250, 320, 390
    ]

    assert len(result["rows"]) == 4


def test_dynamic_missing_cell():

    elements = [
        e for e in dynamic_numeric_fixture()
        if e.element_id != "dynamic-1-1"
    ]

    result = detect_numeric_columns(elements, 200)

    assert result is not None

    row = result["rows"][1]

    assert row["cells"][1] is None
    assert row["missing_columns"] == [1]
    assert len(row["values"]) == 2


def test_dynamic_note_exclusion():

    result = detect_numeric_columns(
        dynamic_numeric_fixture(), 200
    )

    assert result is not None

    assert all(
        "note" not in evidence_id
        for row in result["rows"]
        for evidence_id in row["evidence_ids"]
    )


def test_dynamic_negative_value_preserved():

    result = detect_numeric_columns(
        dynamic_numeric_fixture(), 200
    )

    assert result is not None

    assert result["rows"][0]["cells"][2].raw_text == (
        "(350)"
    )


def test_dynamic_duplicate_cell_rejected():

    elements = dynamic_numeric_fixture()

    elements.append(
        element(
            "duplicate-financial-cell",
            "999",
            (225, 100, 250, 110),
        )
    )

    assert detect_numeric_columns(
        elements, 200
    ) is None


def test_dynamic_insufficient_columns():

    elements = [
        e for e in dynamic_numeric_fixture()
        if e.element_id.endswith("-0")
    ]

    assert detect_numeric_columns(
        elements, 200
    ) is None


def test_dynamic_unresolved_value_preserved():

    elements = dynamic_numeric_fixture()

    elements.append(
        element(
            "unaligned-value",
            "999",
            (260, 100, 280, 110),
        )
    )

    result = detect_numeric_columns(elements, 200)

    assert result is not None

    assert len(result["unresolved_rows"]) == 1

    assert "unaligned-value" in (
        result["unresolved_rows"][0]["evidence_ids"]
    )


def test_dynamic_columns_remain_unverified():

    result = detect_numeric_columns(
        dynamic_numeric_fixture(), 200
    )

    assert result is not None

    assert result["status"] == "unverified_candidate"

    assert all(
        row["status"] == "unverified_candidate"
        for row in result["rows"]
    )



from app.reconstruction.table_recovery import (
    is_explicit_period_header,
)


@pytest.mark.parametrize("text", [
    "2024-25",
    "31 March 2025",
    "31 March 2024",
    "1April 2023",
    "1 April 2023",
    "29 February 2024",
])
def test_explicit_period_header_valid(text):
    assert is_explicit_period_header(text)


@pytest.mark.parametrize("text", [
    "31 February 2025",
    "29 February 2023",
    "32 March 2025",
    "0 April 2023",
    "Revenue at 31 March 2025",
    "31 Unknown 2025",
])
def test_explicit_period_header_invalid(text):
    assert not is_explicit_period_header(text)


def test_shared_full_date_headers():

    group, headers = shared_period_fixture(3)

    dates = [
        "31 March 2025",
        "31 March 2024",
        "1April 2023",
    ]

    headers = [
        element(
            f"date-header-{index}",
            dates[index],
            header.bbox,
        )
        for index, header in enumerate(headers)
    ]

    result = associate_shared_period_headers(
        group, headers
    )

    assert result is not None

    assert [
        c["period"]
        for c in result["column_contexts"]
    ] == [
        "31 March 2025",
        "31 March 2025",
        "31 March 2024",
        "31 March 2024",
        "1April 2023",
        "1April 2023",
    ]

    assert result["status"] == "unverified_candidate"
