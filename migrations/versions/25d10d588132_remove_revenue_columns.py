from alembic import op
import sqlalchemy as sa
from sqlalchemy import text

# revision identifiers, used by Alembic.
revision = '25d10d588132'
down_revision = '39f565a3f838'
branch_labels = None
depends_on = None


def upgrade():
    # --- Bersihkan sisa temp table kalau run sebelumnya kepotong (aman jika tidak ada)
    op.execute(text("DROP TABLE IF EXISTS _alembic_tmp_container_types"))
    op.execute(text("DROP TABLE IF EXISTS _alembic_tmp_branches"))

    # --- Fokus: hapus jejak revenue saja. Jangan sentuh tabel lain.
    # Kolom revenue yang pernah ada di model kita: prediction_runs.did_revenue
    try:
        with op.batch_alter_table('prediction_runs', schema=None) as batch_op:
            batch_op.drop_column('did_revenue')
    except Exception:
        # kalau kolom sudah tidak ada, lanjutkan saja
        pass

    # Tidak ada perubahan lain.


def downgrade():
    # Kembalikan kolom did_revenue bila dibutuhkan rollback
    with op.batch_alter_table('prediction_runs', schema=None) as batch_op:
        batch_op.add_column(sa.Column('did_revenue', sa.Boolean(), nullable=True))
