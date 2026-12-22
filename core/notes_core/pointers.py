"""Typed, readable pointer generation, alias recording, and resolution."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from notes_core.models import EntityType, utc_now_iso

ENTITY_TABLES: dict[EntityType, str] = {
    "shelf": "shelves",
    "book": "books",
    "page": "pages",
    "event": "events",
    "todo": "todos",
    "rem": "reminders",
}

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_POINTER_RE = re.compile(r"^(shelf|book|page|event|todo|rem):([a-z0-9][a-z0-9._/-]*)$")


@dataclass(frozen=True)
class ResolvedEntity:
    entity_type: EntityType
    entity_id: str
    pointer: str
    via_alias: bool = False


def slugify(text: str, max_len: int = 48) -> str:
    """Turn arbitrary text into a clean ASCII lowercase slug."""
    cleaned = _SLUG_CLEAN_RE.sub("-", text.strip().lower()).strip("-")
    if not cleaned:
        cleaned = "item"
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("-") or "item"
    return cleaned


def is_pointer(value: str) -> bool:
    return bool(_POINTER_RE.match(value.strip().lower()))


def parse_pointer(pointer: str) -> tuple[EntityType, str]:
    normalized = pointer.strip().lower()
    match = _POINTER_RE.match(normalized)
    if not match:
        raise ValueError(f"Invalid pointer format: {pointer!r}")
    return match.group(1), match.group(2)  # type: ignore[return-value]


def make_unique_pointer(
    conn: sqlite3.Connection,
    entity_type: EntityType,
    scope: str | None,
    raw_slug: str,
    exclude_id: str | None = None,
) -> tuple[str, str]:
    """Return a unique (slug, canonical_pointer) checking active rows and aliases."""
    base_slug = slugify(raw_slug)
    table = ENTITY_TABLES[entity_type]
    suffix = 1
    while True:
        candidate_slug = base_slug if suffix == 1 else f"{base_slug}-{suffix}"
        if entity_type == "shelf":
            pointer = f"shelf:{candidate_slug}"
        else:
            clean_scope = slugify(scope or "inbox", max_len=32)
            pointer = f"{entity_type}:{clean_scope}/{candidate_slug}"

        row = conn.execute(
            f"SELECT id FROM {table} WHERE pointer = ?",
            (pointer,),
        ).fetchone()
        alias_row = conn.execute(
            "SELECT entity_id FROM pointer_aliases WHERE alias_pointer = ?",
            (pointer,),
        ).fetchone()

        conflict_row = row and row["id"] != exclude_id
        conflict_alias = alias_row and alias_row["entity_id"] != exclude_id
        if not conflict_row and not conflict_alias:
            return candidate_slug, pointer
        suffix += 1


def record_alias(
    conn: sqlite3.Connection,
    old_pointer: str,
    entity_type: EntityType,
    entity_id: str,
) -> None:
    """Keep old pointers resolvable after renames or shelf moves."""
    conn.execute(
        """
        INSERT OR REPLACE INTO pointer_aliases (alias_pointer, entity_type, entity_id, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (old_pointer, entity_type, entity_id, utc_now_iso()),
    )


def resolve_pointer(
    conn: sqlite3.Connection,
    pointer_or_id: str,
    expected_types: tuple[EntityType, ...] | None = None,
) -> ResolvedEntity | None:
    """Resolve a canonical pointer, alias pointer, or raw UUID to an active entity."""
    target = pointer_or_id.strip()
    if not target:
        return None

    candidate_types = expected_types or tuple(ENTITY_TABLES.keys())

    # 1. Exact typed pointer match
    if is_pointer(target):
        etype, _ = parse_pointer(target)
        if etype not in candidate_types:
            return None
        table = ENTITY_TABLES[etype]
        normalized = target.lower()
        row = conn.execute(
            f"SELECT id, pointer FROM {table} WHERE pointer = ? AND deleted_at IS NULL",
            (normalized,),
        ).fetchone()
        if row:
            return ResolvedEntity(etype, row["id"], row["pointer"], via_alias=False)

        alias = conn.execute(
            "SELECT entity_type, entity_id FROM pointer_aliases WHERE alias_pointer = ?",
            (normalized,),
        ).fetchone()
        if alias and alias["entity_type"] in candidate_types:
            alias_type: EntityType = alias["entity_type"]
            alias_table = ENTITY_TABLES[alias_type]
            live = conn.execute(
                f"SELECT id, pointer FROM {alias_table} WHERE id = ? AND deleted_at IS NULL",
                (alias["entity_id"],),
            ).fetchone()
            if live:
                return ResolvedEntity(alias_type, live["id"], live["pointer"], via_alias=True)
        return None

    # 2. Fallback: raw UUID match across allowed tables
    for etype in candidate_types:
        table = ENTITY_TABLES[etype]
        row = conn.execute(
            f"SELECT id, pointer FROM {table} WHERE id = ? AND deleted_at IS NULL",
            (target,),
        ).fetchone()
        if row:
            return ResolvedEntity(etype, row["id"], row["pointer"], via_alias=False)

    return None
