"""Link validated business plans and call audits to evidence revisions."""

from alembic import op

from app.storage.schema_v2 import plans

revision = "0002_business_plan"
down_revision = "0001_durable_evidence"
branch_labels = None
depends_on = None


def upgrade():
    plans.create(op.get_bind(), checkfirst=False)


def downgrade():
    plans.drop(op.get_bind(), checkfirst=False)
