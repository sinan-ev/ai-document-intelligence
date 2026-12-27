"""Commit and reconcile the complete verified document evidence in PostgreSQL."""

import json
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import func, literal, select, tuple_
from sqlalchemy.dialects.postgresql import insert

from app.core.exceptions import SecurityError, StorageError
from app.core.performance import measured, record, span
from app.extraction.service import PdfExtractionService
from app.preprocessing.service import PdfAnalysisService, analysis_request, analysis_revision, read_result
from app.reconstruction.service import PreparedDocumentService
from app.schemas.intake import IntakeManifest, Integrity
from app.storage.intake import open_clean_attachment_receipt, verified_artifact
from app.storage.schema_v1 import blobs, chunks, embeddings, jobs, links, records, revisions


READBACK_BATCH = 128
WRITE_BATCH = 512
BLOB_READBACK_BYTES = 8 * 1024**2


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


def derive_evidence_revision(parent_revision, parent_records, parent_links, parent_chunks, amendment,
                             added_records=(), added_links=(), added_chunks=()):
    """Fork an immutable evidence revision, retaining prior records and source lineage."""
    if not isinstance(amendment, dict) or not amendment:
        raise StorageError("Evidence amendment metadata is required")
    manifests = dict(parent_revision["manifests"])
    parent_id = parent_revision["id"]
    manifests["recovery"] = {"parent_revision_id": parent_id}
    manifests["evidence_amendment"] = amendment
    manifest_sha = digest([parent_revision["manifest_sha256"], amendment])
    identifier = digest([parent_revision["run_id"], parent_revision["document_id"], manifest_sha])
    revision = {**{key: parent_revision[key] for key in (
        "run_id", "document_id", "email_sha256", "pdf_sha256")},
        "id": identifier, "manifest_sha256": manifest_sha, "manifests": manifests}

    copied_records = [{**dict(row), "revision_id": identifier} for row in parent_records]
    copied_links = [{**dict(row), "revision_id": identifier} for row in parent_links]
    copied_chunks = [{**dict(row), "revision_id": identifier} for row in parent_chunks]
    record_ids = {row["id"] for row in copied_records}
    chunk_ids = {row["id"] for row in copied_chunks}
    for row in added_records:
        item = {**row, "revision_id": identifier}
        if item["id"] in record_ids:
            raise StorageError("Evidence amendment duplicates a stable record identifier")
        record_ids.add(item["id"])
        copied_records.append(item)
    for row in added_links:
        item = {**row, "revision_id": identifier}
        if not {item["source_id"], item["target_id"], item["evidence_id"]} <= record_ids:
            raise StorageError("Evidence amendment relationship lacks a provenance endpoint")
        copied_links.append(item)
    for row in added_chunks:
        item = {**row, "revision_id": identifier}
        if item["id"] not in record_ids or item["id"] in chunk_ids:
            raise StorageError("Evidence amendment chunk lacks a unique source record")
        if sha256(item["body"].encode("utf-8")).hexdigest() != item["body_sha256"]:
            raise StorageError("Evidence amendment chunk digest mismatch")
        chunk_ids.add(item["id"])
        copied_chunks.append(item)
    return Snapshot(revision, {}, copied_records, copied_links, copied_chunks)


def fork_evidence_revision(engine, parent_revision_id, amendment, added_records=(), added_links=(), added_chunks=()):
    """Build a child Snapshot from committed rows without re-extraction or rechunking."""
    with engine.connect() as db:
        parent = db.execute(select(revisions).where(revisions.c.id == parent_revision_id)).mappings().one_or_none()
        if parent is None:
            raise StorageError("Evidence amendment parent revision is unavailable")
        parent = dict(parent)
        rows = []
        for table in (records, links, chunks):
            rows.append([dict(row) for row in db.execute(
                select(table).where(table.c.revision_id == parent_revision_id).order_by(*table.primary_key.columns)
            ).mappings()])
    # PostgreSQL computes this tsvector column; it must not be included in child inserts.
    rows[2] = [{key: value for key, value in row.items() if key != "lexical"} for row in rows[2]]
    return derive_evidence_revision(parent, *rows, amendment, added_records, added_links, added_chunks)


def admit_snapshot(settings, run_id, document_id, *, options=None, budget=512, findings=(), parent_revision_id=None):
    prepared = PreparedDocumentService(settings)
    chunked = prepared.chunks(run_id, document_id, options, budget=budget)
    reconstructed = prepared.reconstruct(run_id, document_id, options)
    import os
    recovered = None
    if os.environ.get("DOCINTEL_HISTORICAL_RECOVERY") == "1" and options is None:
        from app.reconstruction.service import recover_historical_extraction
        recovered = recover_historical_extraction(settings, run_id, document_id)
        if recovered is None:
            raise StorageError("Compatible historical evidence unavailable")

    if recovered is not None:
        extracted, analyzed, recovered_analysis_dir, recovered_extraction_dir = recovered
    else:
        extracted = PdfExtractionService(settings).extract(run_id, document_id, options)
        analyzed = PdfAnalysisService(settings).analyze(run_id, document_id, options)

    from hashlib import sha256
    extraction_hash = sha256(extracted.model_dump_json().encode()).hexdigest()

    if reconstructed.extraction_sha256 != extraction_hash:
        raise StorageError("Storage and reconstruction extraction mismatch")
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
    analysis_dir = (
        recovered_analysis_dir if recovered is not None
        else settings.processed_dir / "pdf-analysis" / run_id.hex / analysis_revision(path_identity)
    )
    stages = {
        "intake": intake.model_dump(mode="json"), "analysis": analyzed.model_dump(mode="json"),
        "extraction": extracted.model_dump(mode="json"), "reconstruction": reconstructed.model_dump(mode="json"),
        "chunking": chunked.model_dump(mode="json"), "findings": [f.model_dump(mode="json") for f in findings],
    }
    if parent_revision_id is not None:
        stages["recovery"] = {"parent_revision_id": parent_revision_id}
    fingerprint = digest(stages)
    revision_id = digest([str(run_id), str(document_id), fingerprint])
    revision = dict(id=revision_id, run_id=str(run_id), document_id=str(document_id), email_sha256=intake.email.sha256,
                    pdf_sha256=attachment.integrity.sha256, manifest_sha256=fingerprint, manifests=stages)
    items, relations, indexable = build_evidence_records(
        revision_id, intake, attachment, sources, analysis_dir, analyzed, extracted, reconstructed, chunked,
        stages["findings"], review_crops_dir=settings.processed_dir / "pdf-reconstruction" / run_id.hex
        / "source-review-crops",
    )
    return Snapshot(revision, sources, items, relations, indexable)


def build_evidence_records(revision_id, intake, attachment, sources, analysis_dir, analyzed, extracted,
                           reconstructed, chunked, findings=(), *, review_crops_dir=None):
    """Project authenticated stage receipts into records and checked provenance links."""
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
    analyzed_pages = {page.page_number: page for page in analyzed.pages}
    for reviewed in reconstructed.reviewed_readings:
        if reviewed.page not in analyzed_pages:
            raise StorageError("Independent review page is outside the document")
        page = analyzed_pages[reviewed.page]
        attempt = reviewed.attempt
        crop = reviewed.source_crop
        if (page.page_number != reviewed.page or attempt.status != "extracted" or attempt.error
                or attempt.tool not in {"Tesseract", "PaddleOCR"} or not attempt.scope_bbox):
            raise StorageError("Independent review does not identify a verified source crop")
        crop_key = None
        if crop is not None:
            scale, b, c, vertical, dx, dy = crop.source_to_image
            x0, y0, x1, y1 = attempt.scope_bbox
            sx0, sy0, sx1, sy1 = page.source_box or (0, 0, 0, 0)
            if (review_crops_dir is None or crop.sha256 != attempt.input_artifact_sha256
                    or reviewed.reading.attributes.get("input_artifact_sha256", crop.sha256) != crop.sha256
                    or page.rotation or not (sx0 <= x0 < x1 <= sx1 and sy0 <= y0 < y1 <= sy1)
                    or scale not in {4, 6} or (b, c, vertical) != (0, 0, scale)
                    or crop.operations != ["targeted_source_render", f"render_scale_{int(scale)}"]
                    or max(abs(x0 * scale + dx), abs(y0 * scale + dy),
                           abs(x1 * scale + dx - crop.width), abs(y1 * scale + dy - crop.height)) > 1.01):
                raise StorageError("Independent review crop provenance mismatch")
            integrity = Integrity(sha256=crop.sha256, size_bytes=crop.size_bytes)
            path = review_crops_dir / (crop.sha256 + ".png")
            crop_key = f"review-image:{page.page_id}:{crop.sha256}"
            if crop_key not in items:
                with verified_artifact(path, integrity):
                    pass
                sources.setdefault(crop.sha256, (path, integrity))
                record(crop_key, "image", crop.model_dump(mode="json"), page=reviewed.page, blob=crop.sha256)
                link(f"page:{page.page_id}", crop_key, "has_scan_cleared_image", crop_key)
        elif not any(asset.sha256 == attempt.input_artifact_sha256 for asset in page.artifacts):
            raise StorageError("Independent review does not identify a verified source crop")
        reading = reviewed.reading.model_dump(mode="json")
        reading["attributes"].update(ocr_attempt=attempt.model_dump(mode="json"),
                                     source_pdf_sha256=extracted.sha256)
        key = record(f"raw:{reviewed.reading.element_id}", "raw_reading", reading,
                     page=reviewed.page, raw=reviewed.reading.raw_text)
        link(f"page:{page.page_id}", key, "has_raw_reading", key)
        if crop_key is not None:
            link(crop_key, key, "has_raw_reading", key)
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
        if (unit.attributes.get("numeric_literal") and (not unit.attributes.get("rotated_table_source")
                or unit.attributes.get("verification_state") == "independently_verified")):
            literal = unit.attributes["numeric_literal"]
            from app.calculations.decimal_ops import read_number

            number = read_number(literal)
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
    for finding in findings:
        key = record(f"finding:{digest(finding)}", "finding", finding, raw=finding["text"])
        for source_id in finding["evidence"]:
            target = f"unit:{source_id}"
            link(key, target, "cites_evidence", target)
    if any(value[column] not in items for value in relations.values() for column in ("source_id", "target_id", "evidence_id")):
        raise StorageError("Missing relational provenance endpoint")
    return list(items.values()), list(relations.values()), indexable


@measured(7, "stage")
def put_snapshot(engine, snapshot):
    revision_id = snapshot.revision["id"]
    with engine.begin() as db:
        lookup = select(revisions.c.id).where(revisions.c.id == revision_id)
        exists = db.scalar(lookup) is not None
        if not exists:
            # Serialize competing publishers before either sends the large JSONB manifest.
            key = int.from_bytes(sha256(f"storage:{revision_id}".encode()).digest()[:8], "big", signed=True)
            db.execute(select(func.pg_advisory_xact_lock(key)))
            exists = db.scalar(lookup) is not None
        created = False if exists else write_snapshot(db, snapshot)
    if exists:
        record("checkpoint_hits")
        for fingerprint, (path, integrity) in snapshot.sources.items():
            if fingerprint != integrity.sha256:
                raise StorageError("Source content address differs from its integrity receipt")
            with verified_artifact(path, integrity):
                pass
    return readback(engine, snapshot, created=created)


def verify_recovery_parent(db, revision):
    if recovery := revision["manifests"].get("recovery"):
        parent = db.scalar(select(revisions.c.id).where(
            revisions.c.id == recovery["parent_revision_id"],
            revisions.c.run_id == revision["run_id"], revisions.c.document_id == revision["document_id"],
            revisions.c.email_sha256 == revision["email_sha256"], revisions.c.pdf_sha256 == revision["pdf_sha256"],
        ))
        if parent is None or parent == revision["id"]:
            raise StorageError("Recovery parent does not identify the same verified source")


def write_snapshot(db, snapshot):
    revision = snapshot.revision
    revision_id = revision["id"]
    verify_recovery_parent(db, revision)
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
            if pending and pending_bytes + integrity.size_bytes > BLOB_READBACK_BYTES:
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
                statement = insert(table)
                for start in range(0, len(rows), WRITE_BATCH):
                    db.execute(statement, rows[start:start + WRITE_BATCH])
        parent_id = revision["manifests"].get("recovery", {}).get("parent_revision_id")
        if parent_id:
            parent_jobs = {row.stage: row.detail for row in db.execute(select(
                jobs.c.stage, jobs.c.detail).where(jobs.c.revision_id == parent_id))}
            vector_detail = parent_jobs.get("vector", {})
            db.execute(insert(jobs), [
                dict(revision_id=revision_id, stage="graph", status="pending", detail={}),
                dict(revision_id=revision_id, stage="vector", status="pending",
                     detail={key: vector_detail[key] for key in ("model_fingerprint",)
                             if vector_detail.get(key)}),
            ])
            # Reuse parent vectors whose chunk identity and content digest are unchanged.
            child_chunk_ids = select(chunks.c.id).where(chunks.c.revision_id == revision_id)
            copied = insert(embeddings).from_select(
                ["revision_id", "chunk_id", "model_revision", "input_sha256", "value"],
                select(literal(revision_id), embeddings.c.chunk_id, embeddings.c.model_revision,
                       embeddings.c.input_sha256, embeddings.c.value).where(
                           embeddings.c.revision_id == parent_id,
                           embeddings.c.chunk_id.in_(child_chunk_ids)),
            )
            db.execute(copied.on_conflict_do_nothing(
                index_elements=[embeddings.c.revision_id, embeddings.c.chunk_id]))
        else:
            db.execute(insert(jobs), [dict(revision_id=revision_id, stage=stage, status="pending", detail={})
                                      for stage in ("graph", "vector")])
    return bool(new)


def verify_blob_group(db, expected):
    statement = select(blobs.c.sha256, blobs.c.content).where(
        tuple_(blobs.c.sha256, blobs.c.size_bytes).in_(list(expected.items())),
    )
    checked = set()
    with db.execute(statement.execution_options(yield_per=1)) as result:
        for fingerprint, content in result:
            record("db_blob_bytes_read", len(content))
            if len(content) != expected[fingerprint] or sha256(content).hexdigest() != fingerprint:
                raise StorageError("Committed source readback failed")
            checked.add(fingerprint)
    if checked != expected.keys():
        raise StorageError("Committed source population differs")


def verify_large_blob(db, fingerprint, size):
    digest = sha256()
    for offset in range(0, size, BLOB_READBACK_BYTES):
        length = min(BLOB_READBACK_BYTES, size - offset)
        part = db.scalar(select(func.substr(blobs.c.content, offset + 1, length)).where(
            blobs.c.sha256 == fingerprint, blobs.c.size_bytes == size))
        if part is None or len(part) != length:
            raise StorageError("Committed source readback failed")
        record("db_blob_bytes_read", len(part))
        digest.update(part)
    if digest.hexdigest() != fingerprint:
        raise StorageError("Committed source readback failed")


def verify_rows(db, table, expected, revision_id, name):
    primary_key = tuple(column.name for column in table.primary_key.columns)

    def key(row):
        return tuple(row[column] for column in primary_key)

    remaining = {key(row): row for row in expected}
    if len(remaining) != len(expected):
        raise StorageError(f"Expected {name} population contains duplicate keys")
    columns = tuple(table.c[field] for field in expected[0]) if expected else tuple(table.primary_key.columns)
    statement = select(*columns).where(table.c.revision_id == revision_id).execution_options(
        yield_per=READBACK_BATCH)
    with db.execute(statement) as result:
        for row in result.mappings():
            if remaining.pop(key(row), None) != row:
                raise StorageError(f"Committed {name} population differs")
    if remaining:
        raise StorageError(f"Committed {name} population differs")


@measured(7, "committed_readback")
def readback(engine, snapshot, *, created=False):
    """Verify committed data using a fresh transaction and exact populations."""
    revision_id = snapshot.revision["id"]
    result = dict(revision_id=revision_id, created=created)
    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as db:
        identity = {key: value for key, value in snapshot.revision.items() if key != "manifests"}
        where = revisions.c.id == revision_id
        actual = db.execute(select(*(revisions.c[key] for key in identity)).where(where)).mappings().one_or_none()
        if actual != identity:
            raise StorageError("Committed revision differs from the verified receipt")
        verify_recovery_parent(db, snapshot.revision)
        manifests = snapshot.revision["manifests"]
        keys = db.scalars(select(func.jsonb_object_keys(revisions.c.manifests)).where(where))
        if set(keys) != manifests.keys():
            raise StorageError("Committed manifest population differs")
        for key, expected in manifests.items():
            if db.scalar(select(revisions.c.manifests[key]).where(where)) != expected:
                raise StorageError("Committed manifest differs from the verified receipt")
        for table, expected, name in ((records, snapshot.records, "records"), (links, snapshot.links, "links"),
                                       (chunks, snapshot.chunks, "chunks")):
            verify_rows(db, table, expected, revision_id, name)
            result[name] = len(expected)
        # Group by validated input sizes, preserving original-byte readback with bounded buffers.
        group, total = {}, 0
        for fingerprint, (_, integrity) in snapshot.sources.items():
            if group and (len(group) >= 64 or total + integrity.size_bytes > BLOB_READBACK_BYTES):
                verify_blob_group(db, group)
                group, total = {}, 0
            if integrity.size_bytes > BLOB_READBACK_BYTES:
                verify_large_blob(db, fingerprint, integrity.size_bytes)
                continue
            group[fingerprint] = integrity.size_bytes
            total += integrity.size_bytes
        if group:
            verify_blob_group(db, group)
        result["blobs"] = len(snapshot.sources)
    return result
