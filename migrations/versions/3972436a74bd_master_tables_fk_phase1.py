"""master tables + fk phase1

Revision ID: 3972436a74bd
Revises: 173359d1cc74
Create Date: 2025-08-25 23:02:32.443532

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '3972436a74bd'
down_revision = '173359d1cc74'
branch_labels = None
depends_on = None

def upgrade():
    conn = op.get_bind()

    # --- Master tables ---
    op.create_table(
        "branches",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("code", sa.String(64), nullable=False, unique=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime, server_default=sa.text("(datetime('now'))")),
    )
    op.create_table(
        "payment_methods",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("code", sa.String(64), nullable=False, unique=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime, server_default=sa.text("(datetime('now'))")),
    )
    op.create_table(
        "order_categories",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("code", sa.String(64), nullable=False, unique=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime, server_default=sa.text("(datetime('now'))")),
    )

    # --- Tambah kolom FK di orders ---
    with op.batch_alter_table("orders") as batch:
        batch.add_column(sa.Column("branch_id", sa.Integer, nullable=True))
        batch.add_column(sa.Column("payment_method_id", sa.Integer, nullable=True))
        batch.add_column(sa.Column("order_category_id", sa.Integer, nullable=True))

    # Index
    op.create_index("ix_orders_branch_id", "orders", ["branch_id"])
    op.create_index("ix_orders_payment_method_id", "orders", ["payment_method_id"])
    op.create_index("ix_orders_order_category_id", "orders", ["order_category_id"])

    # ---- Seed master dari distinct values di orders ----
    conn.exec_driver_sql("""
        INSERT OR IGNORE INTO branches(code,name,is_active)
        SELECT LOWER(TRIM(branch)) AS code, TRIM(branch) AS name, 1
        FROM orders WHERE branch IS NOT NULL AND TRIM(branch) <> ''
        GROUP BY LOWER(TRIM(branch));
    """)
    conn.exec_driver_sql("""
        INSERT OR IGNORE INTO payment_methods(code,name,is_active)
        SELECT LOWER(TRIM(payment_method)) AS code, TRIM(payment_method) AS name, 1
        FROM orders WHERE payment_method IS NOT NULL AND TRIM(payment_method) <> ''
        GROUP BY LOWER(TRIM(payment_method));
    """)
    conn.exec_driver_sql("""
        INSERT OR IGNORE INTO order_categories(code,name,is_active)
        SELECT LOWER(TRIM(order_category)) AS code, TRIM(order_category) AS name, 1
        FROM orders WHERE order_category IS NOT NULL AND TRIM(order_category) <> ''
        GROUP BY LOWER(TRIM(order_category));
    """)

    # ---- Backfill FK di orders ----
    conn.exec_driver_sql("""
        UPDATE orders
        SET branch_id = (
            SELECT b.id FROM branches b
            WHERE LOWER(b.code) = LOWER(TRIM(orders.branch)) LIMIT 1
        )
        WHERE branch IS NOT NULL AND TRIM(branch) <> '';
    """)
    conn.exec_driver_sql("""
        UPDATE orders
        SET payment_method_id = (
            SELECT p.id FROM payment_methods p
            WHERE LOWER(p.code) = LOWER(TRIM(orders.payment_method)) LIMIT 1
        )
        WHERE payment_method IS NOT NULL AND TRIM(payment_method) <> '';
    """)
    conn.exec_driver_sql("""
        UPDATE orders
        SET order_category_id = (
            SELECT c.id FROM order_categories c
            WHERE LOWER(c.code) = LOWER(TRIM(orders.order_category)) LIMIT 1
        )
        WHERE order_category IS NOT NULL AND TRIM(order_category) <> '';
    """)

def downgrade():
    op.drop_index("ix_orders_order_category_id", table_name="orders")
    op.drop_index("ix_orders_payment_method_id", table_name="orders")
    op.drop_index("ix_orders_branch_id", table_name="orders")
    with op.batch_alter_table("orders") as batch:
        batch.drop_column("order_category_id")
        batch.drop_column("payment_method_id")
        batch.drop_column("branch_id")
    op.drop_table("order_categories")
    op.drop_table("payment_methods")
    op.drop_table("branches")
