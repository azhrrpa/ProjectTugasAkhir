"""add delay_days_est to orders

Revision ID: 584f21744a0a
Revises: 25d10d588132
Create Date: 2025-09-01 21:28:25.910220

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '584f21744a0a'
down_revision = '25d10d588132'
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table('orders', schema=None) as batch_op:
        batch_op.add_column(sa.Column('delay_days_est', sa.Float(), nullable=True))

def downgrade():
    with op.batch_alter_table('orders', schema=None) as batch_op:
        batch_op.drop_column('delay_days_est')