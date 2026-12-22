"""Pending prompt queue and persisted runtime settings repositories."""

from __future__ import annotations

import json
import sqlite3
from typing import Literal

from notes_core.config import RuntimeSettings
from notes_core.db import Database
from notes_core.models import PendingPromptRecord, new_id, utc_now_iso
from notes_core.repositories.library import NotFoundError

SETTINGS_KEY = "runtime_settings"


class PromptRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def create(self, kind: str, payload: dict) -> PendingPromptRecord:
        prompt_id = new_id()
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO pending_prompts (id, kind, payload_json, status, created_at)
                VALUES (?, ?, ?, 'open', ?)
                """,
                (prompt_id, kind, json.dumps(payload), now),
            )
            return PendingPromptRecord(
                id=prompt_id,
                kind=kind,
                payload=payload,
                status="open",
                created_at=now,
            )

    def get(self, prompt_id: str) -> PendingPromptRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM pending_prompts WHERE id = ?",
                (prompt_id,),
            ).fetchone()
            if not row:
                raise NotFoundError(f"Prompt not found: {prompt_id}")
            return self._row_to_record(row)

    def list(
        self, status: Literal["open", "resolved", "dismissed"] | None = "open"
    ) -> list[PendingPromptRecord]:
        with self.db.connection() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM pending_prompts WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM pending_prompts ORDER BY created_at DESC"
                ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def resolve(
        self, prompt_id: str, status: Literal["resolved", "dismissed"] = "resolved"
    ) -> PendingPromptRecord:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            cur = conn.execute(
                "UPDATE pending_prompts SET status = ?, resolved_at = ? WHERE id = ?",
                (status, now, prompt_id),
            )
            if cur.rowcount == 0:
                raise NotFoundError(f"Prompt not found: {prompt_id}")
            row = conn.execute(
                "SELECT * FROM pending_prompts WHERE id = ?",
                (prompt_id,),
            ).fetchone()
            return self._row_to_record(row)

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> PendingPromptRecord:
        return PendingPromptRecord(
            id=row["id"],
            kind=row["kind"],
            payload=json.loads(row["payload_json"] or "{}"),
            status=row["status"],
            created_at=row["created_at"],
            resolved_at=row["resolved_at"],
        )


class SettingsRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def get(self) -> RuntimeSettings:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT value_json FROM settings WHERE key = ?",
                (SETTINGS_KEY,),
            ).fetchone()
            if not row:
                return RuntimeSettings()
            return RuntimeSettings.model_validate_json(row["value_json"])

    def save(self, settings: RuntimeSettings) -> RuntimeSettings:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (SETTINGS_KEY, settings.model_dump_json(), now),
            )
        return settings

    def patch(self, updates: dict) -> RuntimeSettings:
        current = self.get().model_dump()
        _deep_merge(current, updates)
        updated = RuntimeSettings.model_validate(current)
        return self.save(updated)


def _deep_merge(base: dict, patch: dict) -> None:
    for key, val in patch.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
