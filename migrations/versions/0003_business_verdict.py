"""Publish immutable verdicts and their evidence revisions transactionally."""

from alembic import op
from app.storage.schema_v3 import metadata

revision = "0003_business_verdict"
down_revision = "0002_business_plan"
branch_labels = None
depends_on = None


def upgrade():
    metadata.create_all(op.get_bind(), checkfirst=False)


def downgrade():
    metadata.drop_all(op.get_bind(), checkfirst=False)
