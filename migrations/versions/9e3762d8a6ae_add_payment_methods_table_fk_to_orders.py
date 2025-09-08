"""add payment_methods table + fk to orders

Revision ID: 9e3762d8a6ae
Revises: 18396481e74c
Create Date: 2025-08-26 00:56:28.134552

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '9e3762d8a6ae'
down_revision = '18396481e74c'
branch_labels = None
depends_on = None

def upgrade():
    bind = op.get_bind()
    insp = sa.inspect(bind)

    # 1) Buat tabel master kalau belum ada
    if not insp.has_table('payment_methods'):
        op.create_table(
            'payment_methods',
            sa.Column('id', sa.Integer(), primary_key=True),
            sa.Column('name', sa.String(length=120), nullable=False, unique=True),
            sa.Column('is_active', sa.Boolean(), nullable=False, server_default=sa.text('1')),
            sa.Column('created_at', sa.DateTime(), server_default=sa.text('(CURRENT_TIMESTAMP)')),
        )

    # 2) Tambah kolom & FK di orders (cek eksistensi dulu)
    with op.batch_alter_table('orders', schema=None) as batch_op:
        cols = [c['name'] for c in insp.get_columns('orders')]
        if 'payment_method_id' not in cols:
            batch_op.add_column(sa.Column('payment_method_id', sa.Integer(), nullable=True))

        existing_fks = {fk.get('name') for fk in insp.get_foreign_keys('orders') if fk.get('name')}
        if 'fk_orders_payment_method_id' not in existing_fks:
            batch_op.create_foreign_key(
                'fk_orders_payment_method_id',
                'payment_methods',
                ['payment_method_id'],
                ['id'],
                ondelete='SET NULL'
            )

def downgrade():
    bind = op.get_bind()
    insp = sa.inspect(bind)

    with op.batch_alter_table('orders', schema=None) as batch_op:
        # drop FK kalau ada
        existing_fks = {fk.get('name') for fk in insp.get_foreign_keys('orders') if fk.get('name')}
        if 'fk_orders_payment_method_id' in existing_fks:
            batch_op.drop_constraint('fk_orders_payment_method_id', type_='foreignkey')

        # drop kolom kalau ada
        cols = [c['name'] for c in insp.get_columns('orders')]
        if 'payment_method_id' in cols:
            batch_op.drop_column('payment_method_id')

    # drop tabel master hanya jika memang ada
    if insp.has_table('payment_methods'):
        op.drop_table('payment_methods')
