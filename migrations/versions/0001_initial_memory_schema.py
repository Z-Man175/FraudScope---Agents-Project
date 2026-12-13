"""Initial verified-memory schema (memory_cases, case_accounts, account_links,
analyst_queue, integrity_alerts).

The first revision builds the tables straight from the SQLAlchemy models so the
pgvector column type is created correctly. Later changes: `alembic revision --autogenerate`.

Revision ID: 0001
Revises:
Create Date: 2026-12-08
"""
from alembic import op

from src.memory.db import Base

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    Base.metadata.create_all(bind=op.get_bind())


def downgrade() -> None:
    Base.metadata.drop_all(bind=op.get_bind())
