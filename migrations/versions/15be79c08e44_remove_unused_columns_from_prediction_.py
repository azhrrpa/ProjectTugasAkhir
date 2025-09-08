"""remove unused columns from prediction_runs and orders

Revision ID: 15be79c08e44
Revises: 584f21744a0a
Create Date: 2025-09-06 14:02:48.396050

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '15be79c08e44'
down_revision = '584f21744a0a'
branch_labels = None
depends_on = None

def upgrade():
    bind = op.get_bind()
    insp = sa.inspect(bind)

    # --- prediction_runs ---
    cols = {c["name"] for c in insp.get_columns("prediction_runs")}
    with op.batch_alter_table("prediction_runs") as batch_op:
        if "total_rev_pred" in cols:
            batch_op.drop_column("total_rev_pred")
        if "avg_rev_pred" in cols:
            batch_op.drop_column("avg_rev_pred")

    # --- orders ---
    cols2 = {c["name"] for c in insp.get_columns("orders")}
    with op.batch_alter_table("orders") as batch_op:
        if "revenue_pred" in cols2:
            batch_op.drop_column("revenue_pred")

def downgrade():
    with op.batch_alter_table("prediction_runs") as batch_op:
        batch_op.add_column(sa.Column("total_rev_pred", sa.Float, nullable=True))
        batch_op.add_column(sa.Column("avg_rev_pred", sa.Float, nullable=True))
    with op.batch_alter_table("orders") as batch_op:
        batch_op.add_column(sa.Column("revenue_pred", sa.Float, nullable=True))