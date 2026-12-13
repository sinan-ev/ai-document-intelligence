"""Commit and reconcile the complete verified document evidence in PostgreSQL."""

import json
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select, tuple_
from sqlalchemy.dialects.postgresql import insert

from app.core.exceptions import SecurityError, StorageError
from app.core.performance import measured, record, span
from app.extraction.service import PdfExtractionService
from app.preprocessing.service import PdfAnalysisService, analysis_request, analysis_revision, read_result
from app.reconstruction.service import PreparedDocumentService
from app.schemas.intake import IntakeManifest, Integrity
from app.storage.intake import open_clean_attachment_receipt, verified_artifact
from app.storage.schema_v1 import blobs, chunks, jobs, links, records, revisions


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


class Finding(BaseModel):
    text: str = Field(min_length=1)
    status: Literal["reported", "uncertain", "abstained"]
    evidence: list[str] = Field(min_length=1)
    details: dict = Field(default_factory=dict)


@dataclass
class Snapshot:
    revision: dict
    sources: dict[str, tuple[Path, Integrity]]
    records: list[dict]
    links: list[dict]
    chunks: list[dict]


def admit_snapshot(settings, run_id, document_id, *, options=None, budget=512, findings=()):
    prepared = PreparedDocumentService(settings)
    chunked = prepared.chunks(run_id, document_id, options, budget=budget)
    reconstructed = prepared.reconstruct(run_id, document_id, options)
    extracted = PdfExtractionService(settings).extract(run_id, document_id, options)
    analyzed = PdfAnalysisService(settings).analyze(run_id, document_id, options)
    original = settings.originals_dir / run_id.hex
    intake = IntakeManifest.model_validate_json(read_result(original / "manifest.json"))
    with open_clean_attachment_receipt(settings.originals_dir, run_id, document_id) as (_, attachment):
        if attachment.detected_type != "application/pdf" or attachment.integrity.sha256 != reconstructed.sha256:
            raise SecurityError("Committed source does not match the verified PDF")
        sources = {
            intake.email.sha256: (original / "original.eml", intake.email),
            attachment.integrity.sha256: (original / f"{document_id.hex}.bin", attachment.integrity),
        }
    path_identity = analysis_request(settings, run_id, document_id, analyzed.sha256, analyzed.options)
    analysis_dir = settings.processed_dir / "pdf-analysis" / run_id.hex / analysis_revision(path_identity)
    stages = {
        "intake": intake.model_dump(mode="json"), "analysis": analyzed.model_dump(mode="json"),
        "extraction": extracted.model_dump(mode="json"), "reconstruction": reconstructed.model_dump(mode="json"),
        "chunking": chunked.model_dump(mode="json"), "findings": [f.model_dump(mode="json") for f in findings],
    }
    fingerprint = digest(stages)
    revision_id = digest([str(run_id), str(document_id), fingerprint])
    revision = dict(id=revision_id, run_id=str(run_id), document_id=str(document_id), email_sha256=intake.email.sha256,
                    pdf_sha256=attachment.integrity.sha256, manifest_sha256=fingerprint, manifests=stages)
    items, relations, indexable = {}, {}, []

    def record(key, kind, payload, *, page=None, raw=None, blob=None, numeric=None):
        if key in items:
            raise StorageError("Duplicate durable evidence identifier")
        items[key] = dict(revision_id=revision_id, id=key, kind=kind, page=page, raw_text=raw,
                          payload=payload, blob_sha256=blob, numeric_value=numeric)
        return key

    def link(source, target, kind, evidence):
        key = (source, target, kind, evidence)
        if source != target:
            relations[key] = dict(revision_id=revision_id, source_id=source, target_id=target,
                                  kind=kind, evidence_id=evidence)

    email = record("source:email", "source", {"sha256": intake.email.sha256}, blob=intake.email.sha256)
    pdf = record("source:pdf", "source", attachment.model_dump(mode="json"), blob=attachment.integrity.sha256)
    link(email, pdf, "contains_attachment", pdf)
    for page in analyzed.pages:
        page_key = record(f"page:{page.page_id}", "page", page.model_dump(mode="json"), page=page.page_number)
        link(pdf, page_key, "has_page", page_key)
        for asset in page.artifacts:
            integrity = Integrity(sha256=asset.sha256, size_bytes=asset.size_bytes)
            sources.setdefault(asset.sha256, (analysis_dir / asset.name, integrity))
            key = record(f"image:{page.page_id}:{asset.name}", "image", asset.model_dump(mode="json"),
                         page=page.page_number, blob=asset.sha256)
            link(page_key, key, "has_scan_cleared_image", key)
    for page in extracted.pages:
        for region in page.regions:
            region_key = record(f"region:{region.region_id}", "region", region.model_dump(mode="json"),
                                page=page.page_number)
            link(f"page:{page.page_id}", region_key, "has_region", region_key)
            for element in region.elements:
                raw = record(f"raw:{element.element_id}", "raw_reading", element.model_dump(mode="json"),
                             page=page.page_number, raw=element.raw_text)
                link(region_key, raw, "has_raw_reading", raw)
                for cell in element.cells:
                    key = record(f"raw:{cell.element_id}", "raw_reading", cell.model_dump(mode="json"),
                                 page=page.page_number, raw=cell.raw_text)
                    link(raw, key, "has_raw_cell", key)
    for unit in reconstructed.units:
        key = record(f"unit:{unit.id}", "unit", unit.model_dump(mode="json"), page=unit.page, raw=unit.text)
        if unit.kind == "email":
            link(email, key, "has_message_segment", key)
        else:
            for evidence in unit.evidence:
                raw = f"raw:{evidence}"
                link(key, raw, "supported_by", raw)
        for kind, targets in unit.links.items():
            for target in targets:
                link(key, f"unit:{target}", kind, key)
        if unit.attributes.get("numeric_literal"):
            literal = unit.attributes["numeric_literal"]
            decimal_text = literal.replace(",", "").replace("%", "").replace("−", "-")
            number = -Decimal(decimal_text[1:-1]) if decimal_text.startswith("(") else Decimal(decimal_text)
            fact = record(f"fact:{unit.id}", "reported_fact", unit.model_dump(mode="json"),
                          page=unit.page, raw=literal, numeric=number)
            link(fact, key, "reported_at", key)
    for chunk in chunked.chunks:
        key = record(chunk.id, "chunk", chunk.model_dump(mode="json"))
        indexable.append(dict(revision_id=revision_id, id=chunk.id, body=chunk.text,
                              body_sha256=sha256(chunk.text.encode()).hexdigest(), tokens=chunk.tokens))
        for fragment in chunk.fragments:
            target = f"unit:{fragment.unit_id}"
            link(key, target, "owns_text_fragment", target)
        for context in chunk.context_ids:
            target = f"unit:{context}"
            link(key, target, "includes_context_reference", target)
    for finding in stages["findings"]:
        key = record(f"finding:{digest(finding)}", "finding", finding, raw=finding["text"])
        for source_id in finding["evidence"]:
            target = f"unit:{source_id}"
            link(key, target, "cites_evidence", target)
    if any(value[column] not in items for value in relations.values() for column in ("source_id", "target_id", "evidence_id")):
        raise StorageError("Missing relational provenance endpoint")
    return Snapshot(revision, sources, list(items.values()), list(relations.values()), indexable)


@measured(7, "stage")
def put_snapshot(engine, snapshot):
    revision_id = snapshot.revision["id"]
    with engine.begin() as db:
        existing = set(db.scalars(select(blobs.c.sha256).where(blobs.c.sha256.in_(snapshot.sources))))
        pending = []
        pending_bytes = 0
        statement = insert(blobs).on_conflict_do_nothing()
        for fingerprint, (path, integrity) in sorted(snapshot.sources.items()):
            if fingerprint != integrity.sha256:
                raise StorageError("Source content address differs from its integrity receipt")
            with verified_artifact(path, integrity) as source:
                if fingerprint in existing:
                    record("db_blob_reuses")
                    continue
                if pending and pending_bytes + integrity.size_bytes > 8 * 1024**2:
                    db.execute(statement, pending)
                    pending, pending_bytes = [], 0
                with span(None, "blob_source_read"):
                    content = source.read()
            pending.append(dict(sha256=fingerprint, content=content, size_bytes=integrity.size_bytes))
            pending_bytes += len(content)
            record("db_blob_bytes_submitted", len(content))
        if pending:
            db.execute(statement, pending)
        new = db.execute(insert(revisions).values(snapshot.revision).on_conflict_do_nothing().returning(revisions.c.id)).scalar()
        if new:
            for table, rows in ((records, snapshot.records), (links, snapshot.links), (chunks, snapshot.chunks)):
                if rows:
                    record("db_evidence_rows_submitted", len(rows))
                    db.execute(insert(table), rows)
            db.execute(insert(jobs), [dict(revision_id=revision_id, stage=stage, status="pending", detail={})
                                      for stage in ("graph", "vector")])
    return readback(engine, snapshot, created=bool(new))


def verify_blob_group(db, expected):
    statement = select(blobs.c.sha256, blobs.c.content).where(
        tuple_(blobs.c.sha256, blobs.c.size_bytes).in_(list(expected.items())),
    )
    checked = set()
    for fingerprint, content in db.execute(statement):
        record("db_blob_bytes_read", len(content))
        if len(content) != expected[fingerprint] or sha256(content).hexdigest() != fingerprint:
            raise StorageError("Committed source readback failed")
        checked.add(fingerprint)
    if checked != expected.keys():
        raise StorageError("Committed source population differs")


@measured(7, "committed_readback")
def readback(engine, snapshot, *, created=False):
    """Verify committed data using a fresh transaction and exact populations."""
    revision_id = snapshot.revision["id"]
    result = dict(revision_id=revision_id, created=created)
    with engine.connect() as db:
        actual = db.execute(select(revisions).where(revisions.c.id == revision_id)).mappings().one()
        if any(actual[key] != value for key, value in snapshot.revision.items()):
            raise StorageError("Committed revision differs from the verified receipt")
        for table, expected, name in ((records, snapshot.records, "records"), (links, snapshot.links, "links"),
                                       (chunks, snapshot.chunks, "chunks")):
            values = db.execute(select(*(table.c[key] for key in expected[0])).where(
                table.c.revision_id == revision_id)).mappings().all() if expected else db.execute(
                    select(table.c.revision_id).where(table.c.revision_id == revision_id)).mappings().all()
            def key(row):
                return tuple(row[column.name] for column in table.primary_key.columns)

            if {key(row): dict(row) for row in values} != {key(row): row for row in expected}:
                raise StorageError(f"Committed {name} population differs")
            result[name] = len(values)
        # Group by validated input sizes, preserving original-byte readback with bounded buffers.
        group, total = {}, 0
        for fingerprint, (_, integrity) in snapshot.sources.items():
            if group and (len(group) >= 64 or total + integrity.size_bytes > 8 * 1024**2):
                verify_blob_group(db, group)
                group, total = {}, 0
            group[fingerprint] = integrity.size_bytes
            total += integrity.size_bytes
        if group:
            verify_blob_group(db, group)
        result["blobs"] = len(snapshot.sources)
    return result
