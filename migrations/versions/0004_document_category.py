"""Add an optional suggested category to documents."""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("suggested_category", sa.String(16)))
    op.add_column("documents", sa.Column("category_confidence", sa.Float()))


def downgrade() -> None:
    op.drop_column("documents", "category_confidence")
    op.drop_column("documents", "suggested_category")
