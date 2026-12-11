"""Immutable evidence, relational provenance, lexical and exact vector storage."""

from alembic import op

from app.storage.schema_v1 import metadata

revision = "0001_durable_evidence"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    metadata.create_all(op.get_bind(), checkfirst=False)


def downgrade():
    metadata.drop_all(op.get_bind(), checkfirst=False)
