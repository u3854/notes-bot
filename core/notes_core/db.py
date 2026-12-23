"""SQLite database connection, migrations, and optional sqlite-vec loading."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

-- Core Library
CREATE TABLE IF NOT EXISTS shelves (
    id TEXT PRIMARY KEY,
    pointer TEXT NOT NULL UNIQUE,
    slug TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT,
    version INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS books (
    id TEXT PRIMARY KEY,
    pointer TEXT NOT NULL UNIQUE,
    shelf_id TEXT NOT NULL REFERENCES shelves(id),
    slug TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_by TEXT NOT NULL CHECK (created_by IN ('user', 'agent_approved')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT,
    version INTEGER NOT NULL DEFAULT 1,
    UNIQUE (shelf_id, slug)
);

CREATE TABLE IF NOT EXISTS pages (
    id TEXT PRIMARY KEY,
    pointer TEXT NOT NULL UNIQUE,
    shelf_id TEXT NOT NULL REFERENCES shelves(id),
    slug TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT,
    version INTEGER NOT NULL DEFAULT 1,
    UNIQUE (shelf_id, slug)
);

CREATE TABLE IF NOT EXISTS book_pages (
    book_id TEXT NOT NULL REFERENCES books(id),
    page_id TEXT NOT NULL REFERENCES pages(id),
    position INTEGER NOT NULL DEFAULT 0,
    added_by TEXT NOT NULL CHECK (added_by IN ('user', 'agent_approved')),
    added_at TEXT NOT NULL,
    PRIMARY KEY (book_id, page_id)
);

-- Calendar (no inherent reminder capability; no .ics integration)
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    pointer TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    start_at TEXT NOT NULL,
    end_at TEXT,
    timezone TEXT NOT NULL DEFAULT 'UTC',
    recurrence_json TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    shelf_id TEXT REFERENCES shelves(id),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT,
    version INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS event_occurrences (
    id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL REFERENCES events(id),
    scheduled_start TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('pending', 'awaiting_closure', 'closed', 'rescheduled', 'skipped')
    ),
    rescheduled_to TEXT,
    prompt_emitted_at TEXT,
    resolved_at TEXT,
    UNIQUE (event_id, scheduled_start)
);

-- To-dos (4th first-class primitive)
CREATE TABLE IF NOT EXISTS todos (
    id TEXT PRIMARY KEY,
    pointer TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK (status IN ('open', 'done', 'cancelled')) DEFAULT 'open',
    due_at TEXT,
    shelf_id TEXT REFERENCES shelves(id),
    tags_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT,
    version INTEGER NOT NULL DEFAULT 1
);

-- Independent Reminders (0..N pointer targets)
CREATE TABLE IF NOT EXISTS reminders (
    id TEXT PRIMARY KEY,
    pointer TEXT NOT NULL UNIQUE,
    message TEXT NOT NULL,
    trigger_at TEXT NOT NULL,
    recurrence_json TEXT,
    status TEXT NOT NULL CHECK (
        status IN ('active', 'triggered', 'dismissed', 'completed')
    ) DEFAULT 'active',
    last_triggered_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT,
    version INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS reminder_targets (
    reminder_id TEXT NOT NULL REFERENCES reminders(id),
    target_type TEXT NOT NULL CHECK (target_type IN ('shelf', 'book', 'page', 'event', 'todo')),
    target_id TEXT NOT NULL,
    PRIMARY KEY (reminder_id, target_type, target_id)
);

-- Rename-safe pointer aliases
CREATE TABLE IF NOT EXISTS pointer_aliases (
    alias_pointer TEXT PRIMARY KEY,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- Deterministic prompts emitted by the background scheduler
CREATE TABLE IF NOT EXISTS pending_prompts (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'resolved', 'dismissed')) DEFAULT 'open',
    created_at TEXT NOT NULL,
    resolved_at TEXT
);

-- Persisted user settings
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- Unified search index metadata
CREATE TABLE IF NOT EXISTS search_docs (
    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    pointer TEXT NOT NULL,
    shelf_id TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    tags_text TEXT NOT NULL DEFAULT '',
    temporal_at TEXT,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding_model TEXT,
    UNIQUE (entity_type, entity_id)
);

CREATE VIRTUAL TABLE IF NOT EXISTS search_docs_fts USING fts5(
    pointer,
    title,
    content,
    tags_text,
    content='search_docs',
    content_rowid='doc_id',
    tokenize='porter unicode61'
);

-- Fallback embedding storage (works even if sqlite-vec cannot load)
CREATE TABLE IF NOT EXISTS search_embeddings (
    doc_id INTEGER PRIMARY KEY REFERENCES search_docs(doc_id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL
);

-- Useful indexes
CREATE INDEX IF NOT EXISTS idx_pages_shelf ON pages(shelf_id) WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_books_shelf ON books(shelf_id) WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_events_start ON events(start_at) WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_todos_status_due ON todos(status, due_at) WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_reminders_trigger ON reminders(status, trigger_at)
    WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_pending_prompts_status ON pending_prompts(status, created_at);
CREATE INDEX IF NOT EXISTS idx_search_docs_type ON search_docs(entity_type, shelf_id);
CREATE INDEX IF NOT EXISTS idx_search_docs_temporal ON search_docs(temporal_at);
"""


def _try_load_sqlite_vec(conn: sqlite3.Connection) -> bool:
    try:
        import sqlite_vec  # type: ignore[import-untyped]
    except ImportError:
        logger.info("sqlite-vec package not installed; using Python cosine fallback.")
        return False
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return True
    except Exception as exc:  # pragma: no cover - platform dependent
        logger.warning("Failed to load sqlite-vec extension (%s); using cosine fallback.", exc)
        try:
            conn.enable_load_extension(False)
        except Exception:
            pass
        return False


class Database:
    """Thread-safe SQLite wrapper supporting WAL mode, FTS5, and optional sqlite-vec."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._is_memory = str(db_path) == ":memory:"
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        if not self._is_memory:
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
        self.vec_enabled = _try_load_sqlite_vec(self._conn)
        self._vec_dim: int | None = None
        self.migrate()

    def migrate(self) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._migrate_search_docs_fts()
            # Detect existing sqlite-vec table dimension if already created
            if self.vec_enabled:
                row = self._conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='search_docs_vec'"
                ).fetchone()
                if row and row["sql"]:
                    self._vec_dim = _parse_vec_dim(row["sql"])

    def _migrate_search_docs_fts(self) -> None:
        """Align legacy DBs where search_docs_fts declared `tags` instead of `tags_text`."""
        cols = {
            r["name"]
            for r in self._conn.execute("PRAGMA table_info(search_docs)").fetchall()
        }
        needs_fts_rebuild = False
        if "tags_text" not in cols:
            self._conn.execute(
                "ALTER TABLE search_docs ADD COLUMN tags_text TEXT NOT NULL DEFAULT ''"
            )
            rows = self._conn.execute("SELECT doc_id, tags_json FROM search_docs").fetchall()
            for row in rows:
                tags = json.loads(row["tags_json"] or "[]")
                self._conn.execute(
                    "UPDATE search_docs SET tags_text = ? WHERE doc_id = ?",
                    (" ".join(str(t) for t in tags), row["doc_id"]),
                )
            needs_fts_rebuild = True

        fts_row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='search_docs_fts'"
        ).fetchone()
        if fts_row and fts_row["sql"] and "tags_text" not in fts_row["sql"]:
            needs_fts_rebuild = True

        if needs_fts_rebuild:
            self._conn.executescript(
                """
                DROP TABLE IF EXISTS search_docs_fts;
                CREATE VIRTUAL TABLE search_docs_fts USING fts5(
                    pointer,
                    title,
                    content,
                    tags_text,
                    content='search_docs',
                    content_rowid='doc_id',
                    tokenize='porter unicode61'
                );
                INSERT INTO search_docs_fts(search_docs_fts) VALUES('rebuild');
                """
            )

    def ensure_vec_table(self, dim: int) -> bool:
        """Ensure sqlite-vec virtual table matches the active embedding dimension."""
        if not self.vec_enabled:
            return False
        with self.transaction() as conn:
            if self._vec_dim == dim:
                return True
            if self._vec_dim is not None and self._vec_dim != dim:
                conn.execute("DROP TABLE IF EXISTS search_docs_vec")
            conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS search_docs_vec "
                f"USING vec0(doc_id INTEGER PRIMARY KEY, embedding float[{int(dim)}])"
            )
            self._vec_dim = dim
            return True

    @property
    def vec_dim(self) -> int | None:
        return self._vec_dim

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            started = False
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN")
                started = True
            try:
                yield self._conn
                if started and self._conn.in_transaction:
                    self._conn.execute("COMMIT")
            except Exception:
                if started and self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._conn

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _parse_vec_dim(create_sql: str) -> int | None:
    marker = "float["
    idx = create_sql.lower().find(marker)
    if idx == -1:
        return None
    end = create_sql.find("]", idx + len(marker))
    if end == -1:
        return None
    try:
        return int(create_sql[idx + len(marker) : end])
    except ValueError:
        return None
