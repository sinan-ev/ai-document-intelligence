"""Frozen PostgreSQL schema for the first durable evidence revision."""

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger, CheckConstraint, Column, Computed, DateTime, ForeignKey,
    ForeignKeyConstraint, Index, Integer, LargeBinary, MetaData, Numeric, String, Table, Text, UniqueConstraint, func,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR

metadata = MetaData()

blobs = Table(
    "di_blob", metadata, Column("sha256", String(64), primary_key=True),
    Column("content", LargeBinary, nullable=False), Column("size_bytes", BigInteger, nullable=False),
    CheckConstraint("size_bytes = octet_length(content)", name="di_blob_size"),
    CheckConstraint("sha256 = encode(digest(content, 'sha256'), 'hex')", name="di_blob_sha256"),
)

revisions = Table(
    "di_revision", metadata, Column("id", String(64), primary_key=True),
    Column("run_id", String(36), nullable=False), Column("document_id", String(36), nullable=False),
    Column("email_sha256", ForeignKey("di_blob.sha256"), nullable=False),
    Column("pdf_sha256", ForeignKey("di_blob.sha256"), nullable=False),
    Column("manifest_sha256", String(64), nullable=False), Column("manifests", JSONB, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)
Index("di_revision_document", revisions.c.run_id, revisions.c.document_id)

records = Table(
    "di_record", metadata, Column("revision_id", ForeignKey("di_revision.id"), primary_key=True),
    Column("id", Text, primary_key=True), Column("kind", String(32), nullable=False),
    Column("page", Integer), Column("raw_text", Text), Column("numeric_value", Numeric),
    Column("payload", JSONB, nullable=False),
    Column("blob_sha256", ForeignKey("di_blob.sha256")),
    CheckConstraint("page IS NULL OR page >= 1", name="di_record_physical_page"),
)
Index("di_record_revision_kind", records.c.revision_id, records.c.kind)
Index("di_record_raw_value", records.c.revision_id, records.c.raw_text,
      postgresql_where=func.octet_length(records.c.raw_text) <= 512)

links = Table(
    "di_link", metadata, Column("revision_id", String(64), primary_key=True),
    Column("source_id", Text, primary_key=True), Column("target_id", Text, primary_key=True),
    Column("kind", String(40), primary_key=True), Column("evidence_id", Text, primary_key=True),
    ForeignKeyConstraint(["revision_id", "source_id"], ["di_record.revision_id", "di_record.id"]),
    ForeignKeyConstraint(["revision_id", "target_id"], ["di_record.revision_id", "di_record.id"]),
    ForeignKeyConstraint(["revision_id", "evidence_id"], ["di_record.revision_id", "di_record.id"]),
    CheckConstraint("source_id <> target_id", name="di_link_distinct_endpoints"),
)

chunks = Table(
    "di_chunk", metadata, Column("revision_id", String(64), primary_key=True),
    Column("id", String(64), primary_key=True), Column("body", Text, nullable=False),
    Column("body_sha256", String(64), nullable=False), Column("tokens", Integer, nullable=False),
    Column("lexical", TSVECTOR, Computed("to_tsvector('simple'::regconfig, body)", persisted=True)),
    ForeignKeyConstraint(["revision_id", "id"], ["di_record.revision_id", "di_record.id"]),
    CheckConstraint("tokens BETWEEN 1 AND 8192", name="di_chunk_token_limit"),
    CheckConstraint("body_sha256 = encode(digest(convert_to(body, 'UTF8'), 'sha256'), 'hex')", name="di_chunk_sha256"),
    UniqueConstraint("revision_id", "id", "body_sha256", name="di_chunk_input_identity"),
)
Index("di_chunk_lexical_gin", chunks.c.lexical, postgresql_using="gin")

embeddings = Table(
    "di_embedding", metadata, Column("revision_id", String(64), primary_key=True),
    Column("chunk_id", String(64), primary_key=True), Column("model_revision", String(40), nullable=False),
    Column("input_sha256", String(64), nullable=False), Column("value", Vector(1024), nullable=False),
    ForeignKeyConstraint(["revision_id", "chunk_id", "input_sha256"],
                         ["di_chunk.revision_id", "di_chunk.id", "di_chunk.body_sha256"]),
    CheckConstraint("vector_norm(value) > 0", name="di_embedding_nonzero"),
)

jobs = Table(
    "di_job", metadata, Column("revision_id", ForeignKey("di_revision.id"), primary_key=True),
    Column("stage", String(16), primary_key=True), Column("status", String(16), nullable=False),
    Column("detail", JSONB, nullable=False), Column("updated_at", DateTime(timezone=True), nullable=False,
                                             server_default=func.now()),
    CheckConstraint("stage IN ('vector', 'graph')", name="di_known_stage"),
    CheckConstraint("status IN ('pending','failed','complete')", name="di_known_state"),
)
