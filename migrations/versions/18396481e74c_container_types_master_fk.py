"""container types master + fk

Revision ID: 18396481e74c
Revises: 3972436a74bd
Create Date: 2025-08-25 23:28:31.800718

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '18396481e74c'
down_revision = '3972436a74bd'
branch_labels = None
depends_on = None


def upgrade():
    conn = op.get_bind()

    # master table
    op.create_table(
        "container_types",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("code", sa.String(64), nullable=False, unique=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime, server_default=sa.text("(datetime('now'))")),
    )

    # kolom FK di orders
    with op.batch_alter_table("orders") as b:
        b.add_column(sa.Column("container_type_id", sa.Integer, nullable=True))
    op.create_index("ix_orders_container_type_id", "orders", ["container_type_id"])

    # seed dari distinct orders.container_type
    conn.exec_driver_sql("""
        INSERT OR IGNORE INTO container_types(code, name, is_active)
        SELECT LOWER(TRIM(container_type)) AS code, TRIM(container_type) AS name, 1
        FROM orders
        WHERE container_type IS NOT NULL AND TRIM(container_type) <> ''
        GROUP BY LOWER(TRIM(container_type));
    """)

    # (opsional) tambahkan opsi umum kalau belum ada
    conn.exec_driver_sql("""
        INSERT OR IGNORE INTO container_types(code,name,is_active) VALUES
        ('20gp','20 GP',1), ('40gp','40 GP',1), ('40hc','40 HC',1),
        ('45hc','45 HC',1), ('lcl','LCL',1), ('fcl','FCL',1);
    """)

    # backfill FK
    conn.exec_driver_sql("""
        UPDATE orders
        SET container_type_id = (
            SELECT ct.id FROM container_types ct
            WHERE LOWER(ct.code) = LOWER(TRIM(orders.container_type))
            LIMIT 1
        )
        WHERE container_type IS NOT NULL AND TRIM(container_type) <> '';
    """)

def downgrade():
    op.drop_index("ix_orders_container_type_id", table_name="orders")
    with op.batch_alter_table("orders") as b:
        b.drop_column("container_type_id")
    op.drop_table("container_types")
