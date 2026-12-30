"""experiment management: run names, notes, baseline and provenance

Revision ID: 0005
Revises: 0004
"""

from alembic import op
import sqlalchemy as sa


revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("experiment_runs") as batch:
        batch.add_column(sa.Column("name", sa.String(), nullable=True))
        batch.add_column(sa.Column("notes", sa.String(), nullable=True))
        batch.add_column(sa.Column("is_baseline", sa.Boolean(), server_default="0", nullable=False))
        batch.add_column(sa.Column("provenance_json", sa.JSON(), nullable=True))
    with op.batch_alter_table("experiments") as batch:
        batch.add_column(sa.Column("intent_json", sa.JSON(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("experiments") as batch:
        batch.drop_column("intent_json")
    with op.batch_alter_table("experiment_runs") as batch:
        batch.drop_column("provenance_json")
        batch.drop_column("is_baseline")
        batch.drop_column("notes")
        batch.drop_column("name")
