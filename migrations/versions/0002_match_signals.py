"""persist keyword/semantic match signals for the PDF report

Revision ID: 0002_match_signals
Revises: 0001_initial
Create Date: 2026-12-05
"""
from alembic import op
import sqlalchemy as sa

revision = "0002_match_signals"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("analyses") as batch:
        batch.add_column(sa.Column("keyword_match", sa.Float(), nullable=True))
        batch.add_column(sa.Column("semantic_match", sa.Float(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("analyses") as batch:
        batch.drop_column("semantic_match")
        batch.drop_column("keyword_match")