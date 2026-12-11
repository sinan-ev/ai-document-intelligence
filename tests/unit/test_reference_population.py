from copy import deepcopy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from evaluation.validate_reference import validate_population


DOCUMENT = "a" * 64
EMAIL = "b" * 64


@pytest.fixture
def synthetic_population():
    return {
        "schema_version": 2,
        "freeze": {"reviewer": "Synthetic test reviewer", "frozen_at": "2026-01-01T00:00:00Z",
                   "candidate_tree_sha256": "c" * 64, "rubric_id": "synthetic-only",
                   "coordinate_tolerance_points": 1, "text_matching_rule": "nfc-whitespace"},
        "source": {"email_sha256": EMAIL, "email_size_bytes": 10, "attachments": [
            {"sha256": DOCUMENT, "size_bytes": 9, "media_type": "application/pdf", "physical_pages": 1},
        ]},
        "pages": [{"attachment_sha256": DOCUMENT, "physical_page": 1, "orientation_degrees": 0,
                   "width_points": 100, "height_points": 100, "review_status": "readable_reviewed",
                   "required_field_ids": ["text"]}],
        "fields": [{"id": "text", "kind": "text", "text": "Synthetic note", "relationships": [], "locations": [
            {"attachment_sha256": DOCUMENT, "physical_page": 1, "reading_order": 1, "bbox": [1, 1, 5, 10]},
        ]}],
        "questions": [{"id": f"q{i}", "population": "initial", "question": f"Synthetic question {i}",
                       "disposition": "abstain", "abstention_reason": "No independent evidence",
                       "required_field_ids": [], "material_claims": []} for i in range(9)],
    }


def test_synthetic_freeze_schema_and_population(synthetic_population):
    schema = json.loads(Path("evaluation/financial-reference.schema.json").read_bytes())
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(synthetic_population)
    assert validate_population(synthetic_population, 1)["fields"] == 1
    with pytest.raises(ValueError, match="differs from the brief"):
        validate_population(synthetic_population, 254)


@pytest.mark.parametrize("defect", ["omitted_fields", "duplicate", "outside_page", "unknown_question_field"])
def test_incomplete_synthetic_population_is_refused(synthetic_population, defect):
    reference = deepcopy(synthetic_population)
    if defect == "omitted_fields":
        reference["pages"][0]["required_field_ids"] = []
    elif defect == "duplicate":
        reference["pages"].append(reference["pages"][0])
    elif defect == "outside_page":
        reference["fields"][0]["locations"][0]["bbox"][2] = 101
    else:
        reference["questions"][0]["required_field_ids"] = ["absent"]
    with pytest.raises(ValueError):
        validate_population(reference)
