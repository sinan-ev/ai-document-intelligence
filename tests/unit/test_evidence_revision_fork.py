from hashlib import sha256

import pytest

from app.core.exceptions import StorageError
from app.storage.document import derive_evidence_revision


def parent_snapshot_rows():
    revision = {
        "id": "parent", "run_id": "run", "document_id": "document",
        "email_sha256": "e" * 64, "pdf_sha256": "f" * 64,
        "manifest_sha256": "a" * 64, "manifests": {"extraction": {"pages": []}},
    }
    records = [dict(revision_id="parent", id="unit:source", kind="unit", page=1,
                    raw_text="4", numeric_value=None, payload={"bbox": [1, 2, 3, 4]}, blob_sha256=None)]
    links = []
    body = "Verified source fact"
    chunks = [dict(revision_id="parent", id="chunk:source", body=body,
                   body_sha256=sha256(body.encode()).hexdigest(), tokens=3)]
    return revision, records, links, chunks


def test_evidence_revision_fork_reuses_parent_records_and_adds_provenance():
    parent, records, links, chunks = parent_snapshot_rows()
    added = [dict(id="unit:verified", kind="unit", page=1, raw_text="5", numeric_value=None,
                  payload={"bbox": [4, 5, 6, 7]}, blob_sha256=None),
             dict(id="chunk:verified", kind="chunk", page=None, raw_text=None, numeric_value=None,
                  payload={}, blob_sha256=None)]
    relation = [dict(source_id="unit:verified", target_id="unit:source", kind="supported_by",
                     evidence_id="unit:source")]
    body = "Verified source fact, independently corroborated"
    chunk = [dict(id="chunk:verified", body=body, body_sha256=sha256(body.encode()).hexdigest(), tokens=5)]

    child = derive_evidence_revision(parent, records, links, chunks, {"method": "targeted_verification"},
                                     added, relation, chunk)

    assert child.revision["id"] != parent["id"]
    assert child.revision["manifests"]["recovery"] == {"parent_revision_id": "parent"}
    assert {row["id"] for row in child.records} == {"unit:source", "unit:verified", "chunk:verified"}
    assert all(row["revision_id"] == child.revision["id"] for row in child.records + child.links + child.chunks)
    assert child.links[0]["evidence_id"] == "unit:source"
    assert len(child.chunks) == 2
    assert records[0]["revision_id"] == "parent"


def test_evidence_revision_fork_rejects_missing_relationship_provenance():
    parent, records, links, chunks = parent_snapshot_rows()
    with pytest.raises(StorageError, match="provenance endpoint"):
        derive_evidence_revision(parent, records, links, chunks, {"method": "targeted_verification"},
                                 added_links=[dict(source_id="missing", target_id="unit:source",
                                                   kind="supported_by", evidence_id="unit:source")])


def test_evidence_revision_fork_rejects_changed_chunk_digest():
    parent, records, links, chunks = parent_snapshot_rows()
    with pytest.raises(StorageError, match="chunk digest"):
        derive_evidence_revision(parent, records, links, chunks, {"method": "targeted_verification"},
                                 added_records=[dict(id="chunk:bad", kind="chunk", page=None, raw_text=None,
                                                     numeric_value=None, payload={}, blob_sha256=None)],
                                 added_chunks=[dict(id="chunk:bad", body="changed", body_sha256="0" * 64,
                                                    tokens=1)])
