"""drop branches table & branch_id from orders

Revision ID: 39f565a3f838
Revises: 9e3762d8a6ae
Create Date: 2025-08-26 02:24:07.399600

"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = '39f565a3f838'
down_revision = '9e3762d8a6ae'
branch_labels = None
depends_on = None

def upgrade():
    # Bersihkan sisa-sisa kalau migrasi sebelumnya sempat crash
    op.execute("DROP TABLE IF EXISTS _alembic_tmp_orders")
    op.execute("DROP INDEX IF EXISTS ix_orders_branch_id")
    # (opsional tapi aman di SQLite)
    op.execute("PRAGMA foreign_keys=OFF")

    # Hapus kolom branch_id dari orders
    with op.batch_alter_table("orders") as batch_op:
        # kalau kolomnya masih ada, drop
        batch_op.drop_column("branch_id")

    # Hapus tabel branches kalau ada
    op.execute("DROP TABLE IF EXISTS branches")

    op.execute("PRAGMA foreign_keys=ON")

def downgrade():
    # Balikin (opsional; sesuaikan kebutuhan)
    op.create_table(
        "branches",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(length=120), nullable=False, unique=True),
        sa.Column("is_active", sa.Boolean, server_default=sa.text("1")),
        sa.Column("created_at", sa.DateTime),
    )
    with op.batch_alter_table("orders") as batch_op:
        batch_op.add_column(sa.Column("branch_id", sa.Integer, nullable=True))
        batch_op.create_foreign_key(
            "fk_orders_branch_id_branches",
            "branches",
            ["branch_id"],
            ["id"],
            ondelete="SET NULL",
        )
