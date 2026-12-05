"""initial security schema: users table + per-user scoping columns

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-05
"""
from alembic import op
import sqlalchemy as sa

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("email", sa.String(), nullable=False, unique=True),
        sa.Column("password_hash", sa.String(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)
    op.create_index("ix_users_id", "users", ["id"], unique=False)

    # Scope existing tables to a user.
    with op.batch_alter_table("job_descriptions") as batch:
        batch.add_column(sa.Column("user_id", sa.String(), nullable=True))
        batch.create_index("ix_job_descriptions_user_id", ["user_id"])

    with op.batch_alter_table("analyses") as batch:
        batch.add_column(sa.Column("user_id", sa.String(), nullable=True))
        batch.create_index("ix_analyses_user_id", ["user_id"])


def downgrade() -> None:
    with op.batch_alter_table("analyses") as batch:
        batch.drop_index("ix_analyses_user_id")
        batch.drop_column("user_id")
    with op.batch_alter_table("job_descriptions") as batch:
        batch.drop_index("ix_job_descriptions_user_id")
        batch.drop_column("user_id")
    op.drop_table("users")