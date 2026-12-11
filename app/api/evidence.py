"""Read committed evidence and render a bounded scan-cleared PDF preview."""

import json
from math import isfinite
import os
from pathlib import Path
import subprocess

from sqlalchemy import select

from app.core.config import PROJECT_ROOT
from app.core.exceptions import SecurityError, StorageError
from app.storage.document import digest
from app.storage.intake import open_clean_attachment_receipt
from app.storage.schema_v1 import records, revisions


def read_revision(engine, run_id, document_id, revision_id):
    with engine.connect() as db:
        revision = db.execute(select(revisions).where(
            revisions.c.id == revision_id, revisions.c.run_id == str(run_id),
            revisions.c.document_id == str(document_id),
        )).mappings().one_or_none()
    if revision:
        # The stored digest identifies the pre-insert manifest. JSONB may normalize
        # numeric spellings, so reserialization is not an original-byte checksum.
        if digest([str(run_id), str(document_id), revision["manifest_sha256"]]) != revision_id:
            raise StorageError("Committed revision identity check failed")
        stages = revision["manifests"]
        for kind in ("analysis", "extraction", "reconstruction", "chunking"):
            stage = stages[kind]
            if stage["run_id"] != str(run_id) or stage["document_id"] != str(document_id):
                raise StorageError("Committed stage belongs to a different source")
            if kind != "chunking" and stage["sha256"] != revision["pdf_sha256"]:
                raise StorageError("Committed stage PDF identity differs")
    return revision


def evidence_record(db, revision_id, source_id, page):
    row = db.execute(select(records.c.id, records.c.kind, records.c.page, records.c.raw_text,
                            records.c.payload).where(
        records.c.revision_id == revision_id, records.c.id == source_id, records.c.page == page,
    )).one_or_none()
    if row is None:
        raise LookupError("No committed source exists on this page")
    return row


def source_details(engine, revision_id, source_id, page, page_bounds, original_sha256):
    with engine.connect() as db:
        row = evidence_record(db, revision_id, source_id, page)
        payload = row.payload
        relations = {key: targets for key, targets in payload.get("links", {}).items()
                     if key in {"row_headers", "column_headers", "footnotes", "unit_context"}}
        requested = {"raw:" + item for item in payload.get("evidence", [])}
        requested.update("unit:" + item for targets in relations.values() for item in targets)
        related = {item.id: item for item in db.execute(select(
            records.c.id, records.c.page, records.c.raw_text, records.c.payload,
        ).where(records.c.revision_id == revision_id, records.c.id.in_(requested)))} if requested else {}
    readings = [related[key] for key in ("raw:" + item for item in payload.get("evidence", [])) if key in related]
    box = payload.get("bbox")
    kind = payload.get("kind")
    attributes = payload.get("attributes") or {}
    scope = "unavailable"
    alternate = None
    if valid_box(box, page_bounds):
        if row.kind == "region" or (row.kind == "raw_reading" and kind in {"image", "chart_or_figure"}
                                    and (not payload.get("supporting")
                                         or attributes.get("coordinate_precision") == "figure_scope_only")):
            scope = "region_only"
        elif row.kind in {"unit", "reported_fact"} and any(
                reading.page == page and reading.payload.get("bbox") == box
                and not reading.payload.get("supporting")
                and (not row.raw_text or " ".join(row.raw_text.split()) == " ".join(
                    (reading.raw_text or "").split())) for reading in readings):
            scope = "source_box"
        elif row.kind == "raw_reading" and not payload.get("supporting"):
            scope = "source_box"
        elif kind == "cell" and payload.get("role") == "column_header":
            alternate = corroborated_header_span(row.raw_text, payload, page, readings)
            if alternate is not None:
                scope = "source_text"
    return {
        "source_id": row.id, "revision_id": revision_id, "page": page, "quote": row.raw_text,
        "original_sha256": original_sha256, "kind": kind, "bbox": box, "highlight_scope": scope,
        "preview_bbox": alternate.payload["bbox"] if alternate is not None else (
            box if scope != "unavailable" else None),
        "preview_source_id": alternate.id if alternate is not None else (
            row.id if scope != "unavailable" else None),
        "attributes": attributes, "table_position": {key: payload.get(key) for key in
                                                      ("row", "column", "row_span", "column_span", "role", "parent_table")}
        if payload.get("parent_table") else None,
        "context": {relation: [{"source_id": item.id, "page": item.page, "text": item.raw_text}
                               for target in targets if (item := related.get("unit:" + target)) is not None]
                    for relation, targets in relations.items()},
        "raw_readings": [{"source_id": item.id, "page": item.page, "text": item.raw_text,
                          "attributes": item.payload.get("attributes"), "bbox": item.payload.get("bbox"),
                          "supporting": item.payload.get("supporting")} for item in readings],
    }


def corroborated_header_span(text, cell, page, readings):
    """Find a unique native text span corroborated by a separate table reading."""
    if not text or cell.get("row") is None or cell.get("column") is None:
        return None
    clean_text = " ".join(text.split())
    matching = [item for item in readings if item.page == page and not item.payload.get("supporting")
                and " ".join((item.raw_text or "").split()) == clean_text
                and valid_box(item.payload.get("bbox"), cell["bbox"])]
    native = []
    table = []
    for item in matching:
        attrs = item.payload.get("attributes") or {}
        spans = attrs.get("spans") or []
        if (attrs.get("hidden_layer") is False and len(spans) == 1
                and spans[0].get("bbox") == item.payload["bbox"]
                and " ".join((spans[0].get("text") or "").split()) == clean_text):
            native.append(item)
        elif (attrs.get("column_header") is True and attrs.get("row") == cell["row"]
              and attrs.get("column") == cell["column"]):
            table.append(item)
    if len(native) != 1 or not table:
        return None
    a, b, c, d = native[0].payload["bbox"]
    for x0, y0, x1, y1 in (item.payload["bbox"] for item in table):
        overlap = max(0, min(c, x1) - max(a, x0)) * max(0, min(d, y1) - max(b, y0))
        if overlap >= 0.75 * max((c - a) * (d - b), (x1 - x0) * (y1 - y0)):
            return native[0]
    return None


def valid_box(box, bounds):
    return (isinstance(box, (list, tuple)) and isinstance(bounds, (list, tuple))
            and len(box) == len(bounds) == 4 and all(type(x) in (float, int) and isfinite(x) for x in (*box, *bounds))
            and bounds[0] <= box[0] < box[2] <= bounds[2] and bounds[1] <= box[1] < box[3] <= bounds[3])


def render_preview(settings, run_id, document_id, source_hash, page, bbox):
    interpreter = PROJECT_ROOT / ".venv-paddle" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    worker = Path(__file__).with_name("preview_worker.py")
    env = {key: os.environ[key] for key in ("SystemRoot", "TEMP", "TMP") if key in os.environ}
    with open_clean_attachment_receipt(settings.originals_dir, run_id, document_id) as (source, receipt):
        if receipt.detected_type != "application/pdf" or receipt.integrity.sha256 != source_hash:
            raise SecurityError("Preview source does not match the committed scan-cleared PDF")
        result = subprocess.run(
            [str(interpreter), "-I", "-B", str(worker), source_hash, str(page), json.dumps(bbox),
             str(settings.max_attachment_bytes)],
            stdin=source, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=min(30, settings.pdf_analysis_timeout_seconds), env=env, check=False,
        )
    if result.returncode or len(result.stdout) > 8 * 1024**2 or not result.stdout.startswith(b"\x89PNG\r\n\x1a\n"):
        raise StorageError("PDF preview could not be rendered")
    return result.stdout
