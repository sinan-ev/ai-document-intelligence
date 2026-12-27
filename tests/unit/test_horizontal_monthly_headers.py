from types import SimpleNamespace

import pytest

from app.reconstruction.document import infer_horizontal_monthly_headers


def make_cells():
    cells = []

    for n, text in enumerate(
        ("Measure", "June", "July", "Visits", "240", "180")
    ):
        row, column = divmod(n, 3)

        attrs = {"dual_cell_review": True}

        if text.isdigit():
            attrs["numeric_literal"] = text

        cells.append(SimpleNamespace(
            id=str(n),
            row=row,
            column=column,
            row_span=1,
            column_span=1,
            text=text,
            role="value",
            attributes=attrs,
            links={}
        ))

    return cells


def test_horizontal_monthly_headers():
    cells = make_cells()

    assert infer_horizontal_monthly_headers(cells) is True

    assert [c.role for c in cells] == [
        "column_header",
        "column_header",
        "column_header",
        "row_header",
        "value",
        "value"
    ]


@pytest.mark.parametrize("problem", [
    "missing_review",
    "duplicate_month",
    "invalid_month",
    "currency",
    "merged_cell",
    "invalid_number",
    "missing_cell",
    "duplicate_coordinate",
    "conflicting_role",
    "unsupported_metric"
])
def test_reject_invalid_horizontal_table(problem):
    cells = make_cells()

    if problem == "missing_review":
        cells[4].attributes["dual_cell_review"] = False
    elif problem == "duplicate_month":
        cells[2].text = "June"
    elif problem == "invalid_month":
        cells[2].text = "Unknown"
    elif problem == "currency":
        cells[4].attributes["currency"] = "GBP"
    elif problem == "merged_cell":
        cells[4].column_span = 2
    elif problem == "invalid_number":
        cells[4].text = "unknown"
    elif problem == "missing_cell":
        cells.pop()
    elif problem == "duplicate_coordinate":
        cells[5].column = 1
    elif problem == "conflicting_role":
        cells[4].role = "column_header"
    elif problem == "unsupported_metric":
        cells[3].text = "Revenue"

    original_roles = [c.role for c in cells]

    assert infer_horizontal_monthly_headers(cells) is False
    assert [c.role for c in cells] == original_roles
