from types import SimpleNamespace

from app.extraction.service import docling_wide_shadow_candidate
from app.retrieval.service import EvidenceEdges, can_index_edges, rank_linked_chunks, retrieve_task
from app.reconstruction.service import can_keep_review_worker, group_review_renders
from app.schemas.extracted_pdf import Attempt


def test_docling_shadow_targets_only_a_wide_retry_after_a_missing_table():
    missing = Attempt(tool="Docling", status="failed", error="structured_table_missing")
    conflict = missing.model_copy(update={"error": "table_column_order_conflicts_with_source"})
    assert docling_wide_shadow_candidate({"output_scope": (0, 0, 10, 10)}, [missing])
    assert not docling_wide_shadow_candidate({}, [missing])
    assert not docling_wide_shadow_candidate({"output_scope": (0, 0, 10, 10)}, [conflict])


def test_render_deduplication_preserves_job_keys_and_keeps_scale_and_page_specific():
    first = {"key": "a", "page": 1, "bbox": [0, 0, 10, 10], "scale": 4}
    renders, refs = group_review_renders([
        first, {**first, "key": "same"}, {**first, "key": "padded", "scale": 6},
        {**first, "key": "other", "page": 2},
    ])
    assert [job["key"] for job in renders] == ["a", "padded", "other"]
    assert refs == {"a": "a", "same": "a", "padded": "padded", "other": "other"}


def test_memory_and_commit_limits_retain_the_existing_execution_paths(monkeypatch):
    gib = 1024**3
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=4 * gib))
    monkeypatch.setattr("app.core.compute.windows_commit_bytes", lambda: (15 * gib, 16 * gib))
    monkeypatch.setattr("app.reconstruction.service.windows_commit_bytes", lambda: (15 * gib, 16 * gib))
    assert not can_keep_review_worker()
    assert not can_index_edges(5, 10000)
    monkeypatch.setattr("app.core.compute.windows_commit_bytes", lambda: (8 * gib, 16 * gib))
    monkeypatch.setattr("app.reconstruction.service.windows_commit_bytes", lambda: (8 * gib, 16 * gib))
    assert can_keep_review_worker()
    assert can_index_edges(5, 10000)
    assert not can_index_edges(2, 10000)
    assert not can_index_edges(5, 500001)


def test_indexed_retrieval_preserves_directed_edges_order_evidence_and_exact_hits():
    evidence = {
        "chunk": {"id": "chunk", "kind": "chunk"},
        "request": {"id": "request", "kind": "unit"},
        "fact": {"id": "fact", "kind": "reported_fact"},
        "header": {"id": "header", "kind": "unit"},
        "alternate": {"id": "alternate", "kind": "raw_reading"},
    }
    edges = [
        ("fact", "header", "row_headers", "fact"),
        ("header", "header", "row_headers", "header"),
        ("chunk", "fact", "owns_text_fragment", "fact"),
        ("fact", "alternate", "supported_by", "alternate"),
    ]
    indexed = EvidenceEdges(edges)
    assert list(indexed.incident({"fact", "header"})) == edges
    assert list(indexed.incoming({"fact", "header"})) == edges[:3]
    assert rank_linked_chunks(indexed, {"fact", "chunk"}, {"chunk"}) == ["chunk"]
    task = SimpleNamespace(source_ids=["request"])
    prepared = ((["chunk"], ["chunk"], {"fact"}), (["chunk"], ["chunk"], {"chunk"}, None), None)
    expected = retrieve_task(None, None, "fixture", task, None, use_graph=False,
                             snapshot=(evidence, edges), prepared=prepared)
    observed = retrieve_task(None, None, "fixture", task, None, use_graph=False,
                             snapshot=(evidence, indexed), prepared=prepared)
    assert observed == expected
    assert observed["protected_ids"] == ["fact"]
    assert {row["id"] for row in observed["evidence"]} == set(evidence)
