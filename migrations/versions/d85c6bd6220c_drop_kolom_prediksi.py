from alembic import op
import sqlalchemy as sa

# sesuaikan kalau ID kamu beda
revision = "d85c6bd6220c"
down_revision = "15be79c08e44"
branch_labels = None
depends_on = None

def _has_column(table, col):
    res = op.get_bind().exec_driver_sql(f"PRAGMA table_info('{table}')").fetchall()
    cols = {r[1] for r in res}  # kolom ada di index 1
    return col in cols

def upgrade():
    bind = op.get_bind()

    # prediction_runs
    if _has_column("prediction_runs", "total_rev_pred"):
        op.execute("ALTER TABLE prediction_runs DROP COLUMN total_rev_pred")
    if _has_column("prediction_runs", "avg_rev_pred"):
        op.execute("ALTER TABLE prediction_runs DROP COLUMN avg_rev_pred")

    # orders
    if _has_column("orders", "revenue_pred"):
        op.execute("ALTER TABLE orders DROP COLUMN revenue_pred")

def downgrade():
    # tipe kolom sesuaikan bila perlu
    # SQLite: ADD COLUMN tanpa NOT NULL/DEFAULT biasanya aman
    if not _has_column("prediction_runs", "total_rev_pred"):
        op.execute("ALTER TABLE prediction_runs ADD COLUMN total_rev_pred FLOAT")
    if not _has_column("prediction_runs", "avg_rev_pred"):
        op.execute("ALTER TABLE prediction_runs ADD COLUMN avg_rev_pred FLOAT")
    if not _has_column("orders", "revenue_pred"):
        op.execute("ALTER TABLE orders ADD COLUMN revenue_pred FLOAT")
