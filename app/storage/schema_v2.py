"""Immutable planning outputs attached to a committed evidence revision."""

from sqlalchemy import Column, DateTime, ForeignKey, MetaData, String, Table, func
from sqlalchemy.dialects.postgresql import JSONB

from app.storage.schema_v1 import revisions

metadata = MetaData()

plans = Table(
    "di_plan", metadata,
    Column("revision_id", ForeignKey(revisions.c.id), primary_key=True),
    Column("id", String(64), primary_key=True),
    Column("plan", JSONB, nullable=False),
    Column("audit", JSONB, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)
