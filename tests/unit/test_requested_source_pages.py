from app.generation.verdict import include_requested_source_pages


def test_requested_physical_page_is_rendered_from_verified_citations():
    task = {"objective": "Identify the address and note its PDF page number."}
    finding = {"id": "prior", "status": "reported", "answer": "Public address: info@example.test",
               "citations": [{"page": 17, "source_id": "source"}]}

    result = include_requested_source_pages(task, finding)

    assert result["answer"].endswith("Physical PDF page: 17.")
    assert result["amends_finding_id"] == "prior"
    assert result["id"] != finding["id"]


def test_unrequested_or_unanchored_page_is_not_added():
    finding = {"id": "finding", "status": "reported", "answer": "A result.",
               "citations": [{"page": 17, "source_id": "source"}]}
    assert include_requested_source_pages({"objective": "Report the result."}, finding) == finding
    assert include_requested_source_pages(
        {"objective": "Report the PDF page number."}, {**finding, "citations": []}
    )["answer"] == finding["answer"]


def test_existing_page_reference_is_not_duplicated():
    task = {"objective": "State the physical page number."}
    finding = {"status": "reported", "answer": "The source is on PDF page 17.",
               "citations": [{"page": 17}]}
    assert include_requested_source_pages(task, finding) == finding
