"""Immutable consolidated verdicts linked to committed plans and evidence."""

from sqlalchemy import Column, DateTime, ForeignKey, ForeignKeyConstraint, MetaData, String, Table, func
from sqlalchemy.dialects.postgresql import JSONB

from app.storage.schema_v1 import revisions
from app.storage.schema_v2 import plans

metadata = MetaData()
verdicts = Table(
    "di_verdict", metadata,
    Column("id", String(64), primary_key=True),
    Column("run_id", String(36), nullable=False, index=True),
    Column("request_key", String(64), nullable=False, unique=True),
    Column("plan_id", String(64), nullable=False),
    Column("plan_revision_id", String(64), nullable=False),
    Column("payload", JSONB, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ForeignKeyConstraint(["plan_revision_id", "plan_id"], [plans.c.revision_id, plans.c.id]),
)
verdict_sources = Table(
    "di_verdict_source", metadata,
    Column("verdict_id", ForeignKey(verdicts.c.id), primary_key=True),
    Column("revision_id", ForeignKey(revisions.c.id), primary_key=True),
)
