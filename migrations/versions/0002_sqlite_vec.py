"""sqlite-vec vector index for semantic search (SQLite only).

Adds the `memory_vectors` vec0 virtual table (cosine distance, 384 dims) that mirrors
`memory_cases.embedding`, and fills it from the rows already stored. PostgreSQL keeps using the
pgvector column and is untouched. If sqlite-vec is not installed the revision is a no-op and
retrieval keeps using the numpy fallback.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11
"""
import logging

from alembic import op

from src.memory.db import VEC_TABLE, ensure_vec_table, load_sqlite_vec

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

log = logging.getLogger("alembic.runtime.migration")


def _load(bind) -> bool:
    if bind.dialect.name != "sqlite":
        return False
    if not load_sqlite_vec(bind.connection.driver_connection):
        log.warning("sqlite-vec not available: skipping %s", VEC_TABLE)
        return False
    return True


def upgrade() -> None:
    bind = op.get_bind()
    if _load(bind):
        ensure_vec_table(bind)


def downgrade() -> None:
    bind = op.get_bind()
    if _load(bind):
        bind.exec_driver_sql(f"DROP TABLE IF EXISTS {VEC_TABLE}")
