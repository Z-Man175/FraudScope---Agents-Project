"""Storage models: PostgreSQL + pgvector (primary), SQLite (tests / no-server fallback).

Tables
    memory_cases     one row per case VERSION (versions are append-only; corrections add a row)
    case_accounts    case <-> account relationship (role: originator / recipient / linked)
    account_links    sender -> recipient edges (from case links and, optionally, bulk history);
                     recursive SQL over this table gives exact paths without a graph database
    analyst_queue    unresolved cases. Never reusable memory.
    integrity_alerts tamper / missing / deleted / unavailable events

On PostgreSQL the `embedding` column is a pgvector `vector(384)` and semantic search runs
in SQL (cosine distance). On SQLite it is stored as JSON; when the sqlite-vec extension loads,
a `vec0` virtual table `memory_vectors` mirrors it (cosine, 384 dims) and semantic search runs
in SQL there. If sqlite-vec is missing, vectors are compared in numpy instead.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.types import TypeDecorator

from src.memory.embeddings import EMBED_DIM

try:  # pgvector is optional so SQLite-only environments still work
    from pgvector.sqlalchemy import Vector as _PgVector
except Exception:  # pragma: no cover
    _PgVector = None

try:  # sqlite-vec is optional: without it SQLite falls back to numpy cosine search
    import sqlite_vec as _sqlite_vec
except Exception:  # pragma: no cover
    _sqlite_vec = None

log = logging.getLogger(__name__)

VEC_TABLE = "memory_vectors"
VEC_TABLE_DDL = (
    f"CREATE VIRTUAL TABLE IF NOT EXISTS {VEC_TABLE} USING vec0("
    f"case_row_id INTEGER PRIMARY KEY, embedding float[{EMBED_DIM}] distance_metric=cosine)"
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class EmbeddingType(TypeDecorator):
    """pgvector on PostgreSQL, JSON text elsewhere."""

    impl = Text
    cache_ok = True

    def __init__(self, dim: int = EMBED_DIM) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql" and _PgVector is not None:
            return dialect.type_descriptor(_PgVector(self.dim))
        return dialect.type_descriptor(Text())

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        vals = [float(x) for x in value]
        if dialect.name == "postgresql" and _PgVector is not None:
            return vals
        return json.dumps(vals)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if isinstance(value, str):
            return json.loads(value)
        return [float(x) for x in value]


class Base(DeclarativeBase):
    pass


class MemoryCase(Base):
    __tablename__ = "memory_cases"
    __table_args__ = (
        UniqueConstraint("case_id", "version", name="uq_case_version"),
        Index("ix_memory_cases_status", "status"),
        Index("ix_memory_cases_event_step", "event_step"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    case_id: Mapped[str] = mapped_column(String(128), index=True)
    version: Mapped[int] = mapped_column(Integer)
    prior_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    record_id: Mapped[str] = mapped_column(String(66), index=True)  # hex bytes32, opaque

    # pending_anchor -> eligible -> superseded ; or quarantined / rejected
    status: Mapped[str] = mapped_column(String(32), default="pending_anchor")
    is_latest: Mapped[bool] = mapped_column(Boolean, default=True)

    outcome: Mapped[str] = mapped_column(String(16))  # fraud | legitimate
    confirmation_source: Mapped[str] = mapped_column(String(64))
    verifier: Mapped[str] = mapped_column(String(128))
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    reviewer_verdict: Mapped[str | None] = mapped_column(String(32), nullable=True)

    event_step: Mapped[int] = mapped_column(Integer)
    confirmation_step: Mapped[int] = mapped_column(Integer)
    primary_txn_id: Mapped[str] = mapped_column(String(64), index=True)
    pattern_types: Mapped[str] = mapped_column(String(256), default="")
    amount: Mapped[float] = mapped_column(Float, default=0.0)
    summary: Mapped[str] = mapped_column(Text, default="")

    payload: Mapped[dict] = mapped_column(JSON)  # full CaseEpisode (private, off-chain)
    nonce: Mapped[str] = mapped_column(String(64))  # private, off-chain
    commitment: Mapped[str] = mapped_column(String(66))  # hex sha256
    correction_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    importance: Mapped[float] = mapped_column(Float, default=0.0)
    quality: Mapped[float] = mapped_column(Float, default=0.0)
    embedding = mapped_column(EmbeddingType(EMBED_DIM), nullable=True)
    embedder: Mapped[str] = mapped_column(String(128), default="")

    tx_hash: Mapped[str | None] = mapped_column(String(80), nullable=True)
    anchor_attempts: Mapped[int] = mapped_column(Integer, default=0)
    last_anchor_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    anchored_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class CaseAccount(Base):
    __tablename__ = "case_accounts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    case_row_id: Mapped[int] = mapped_column(ForeignKey("memory_cases.id", ondelete="CASCADE"), index=True)
    account_id: Mapped[str] = mapped_column(String(64), index=True)
    role: Mapped[str] = mapped_column(String(16))


class AccountLink(Base):
    __tablename__ = "account_links"
    __table_args__ = (Index("ix_links_src_step", "src", "step"), Index("ix_links_dst", "dst"))
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    src: Mapped[str] = mapped_column(String(64))
    dst: Mapped[str] = mapped_column(String(64))
    step: Mapped[int | None] = mapped_column(Integer, nullable=True)
    txn_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    amount: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(16), default="case")  # case | history
    case_row_id: Mapped[int | None] = mapped_column(ForeignKey("memory_cases.id", ondelete="CASCADE"), nullable=True)


class AnalystQueueItem(Base):
    __tablename__ = "analyst_queue"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    case_id: Mapped[str] = mapped_column(String(128), index=True)
    txn_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reason: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16), default="open")
    payload: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class IntegrityAlert(Base):
    __tablename__ = "integrity_alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(String(32))  # tampered | missing_on_chain | deleted | chain_unavailable | rejected_write
    case_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    record_id: Mapped[str | None] = mapped_column(String(66), nullable=True)
    detail: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


def load_sqlite_vec(dbapi_conn) -> bool:
    """Load sqlite-vec into one raw sqlite3 connection. Returns False (and logs) on failure."""
    if _sqlite_vec is None:
        return False
    try:
        dbapi_conn.enable_load_extension(True)
        try:
            _sqlite_vec.load(dbapi_conn)
        finally:
            dbapi_conn.enable_load_extension(False)
        return True
    except Exception as exc:  # pragma: no cover - depends on the local sqlite build
        log.warning("sqlite-vec could not be loaded (%s); using numpy vector search", exc)
        return False


def ensure_vec_table(conn) -> None:
    """Create `memory_vectors` and bring it in line with `memory_cases` (SQLAlchemy connection
    with sqlite-vec loaded). Rows whose embedding is not EMBED_DIM long are left out."""
    conn.exec_driver_sql(VEC_TABLE_DDL)
    conn.exec_driver_sql(f"DELETE FROM {VEC_TABLE} WHERE case_row_id NOT IN (SELECT id FROM memory_cases)")
    conn.exec_driver_sql(
        f"INSERT INTO {VEC_TABLE}(case_row_id, embedding) "
        f"SELECT id, embedding FROM memory_cases WHERE embedding IS NOT NULL "
        f"AND json_array_length(embedding) = {EMBED_DIM} "
        f"AND id NOT IN (SELECT case_row_id FROM {VEC_TABLE})"
    )


def vec_enabled(engine: Engine) -> bool:
    """True when this engine is SQLite with sqlite-vec loaded and `memory_vectors` present."""
    state = getattr(engine, "_fraudscope_vec", None)
    return bool(state and state.get("ok") and state.get("table"))


def _vec_sync(connection, row_id: int, embedding) -> None:
    connection.exec_driver_sql(f"DELETE FROM {VEC_TABLE} WHERE case_row_id = ?", (row_id,))
    if embedding is not None and len(embedding) == EMBED_DIM:
        connection.exec_driver_sql(
            f"INSERT INTO {VEC_TABLE}(case_row_id, embedding) VALUES (?, ?)",
            (row_id, json.dumps([float(x) for x in embedding])),
        )


# Keep memory_vectors in step with memory_cases on every ORM insert / update / delete,
# wherever it happens (store writes, corrections, tamper experiments).
@event.listens_for(MemoryCase, "after_insert")
def _vec_after_insert(_mapper, connection, target) -> None:
    if vec_enabled(connection.engine):
        _vec_sync(connection, target.id, target.embedding)


@event.listens_for(MemoryCase, "after_update")
def _vec_after_update(_mapper, connection, target) -> None:
    if vec_enabled(connection.engine):
        from sqlalchemy import inspect as _inspect

        if _inspect(target).attrs.embedding.history.has_changes():
            _vec_sync(connection, target.id, target.embedding)


@event.listens_for(MemoryCase, "after_delete")
def _vec_after_delete(_mapper, connection, target) -> None:
    if vec_enabled(connection.engine):
        _vec_sync(connection, target.id, None)


def default_database_url() -> str:
    return os.environ.get("FRAUDSCOPE_DATABASE_URL", "sqlite:///outputs/memory/fraudscope_memory.db")


def make_engine(url: str | None = None, create: bool = True) -> Engine:
    url = url or default_database_url()
    if url.startswith("sqlite:///") and not url.startswith("sqlite:///:memory:"):
        from pathlib import Path

        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, future=True)
    vec_state = {"ok": _sqlite_vec is not None and os.environ.get("FRAUDSCOPE_DISABLE_SQLITE_VEC") != "1"}
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn, _):  # pragma: no cover - trivial
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()
            if vec_state["ok"] and not load_sqlite_vec(dbapi_conn):
                vec_state["ok"] = False
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")
    if create:
        Base.metadata.create_all(engine)
    if engine.dialect.name == "sqlite":
        with engine.begin() as conn:  # opening a connection runs the extension loader above
            has_cases = conn.exec_driver_sql(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_cases'"
            ).first()
            if vec_state["ok"] and has_cases:
                ensure_vec_table(conn)
        vec_state["table"] = bool(vec_state["ok"] and has_cases)
        engine._fraudscope_vec = vec_state  # type: ignore[attr-defined]
    return engine


def make_session_factory(engine: Engine):
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)
