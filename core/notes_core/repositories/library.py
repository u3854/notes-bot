"""Library repository: Shelves (agent-immutable), Books (curated pointers), Pages."""

from __future__ import annotations

import json
import sqlite3

from notes_core.db import Database
from notes_core.models import (
    AuthorKind,
    BookPageRef,
    BookRecord,
    PageRecord,
    ShelfRecord,
    new_id,
    utc_now_iso,
)
from notes_core.pointers import make_unique_pointer, record_alias, resolve_pointer, slugify


class LibraryError(ValueError):
    """Raised on domain constraint violations in the Library."""


class NotFoundError(LookupError):
    """Raised when an entity pointer or ID cannot be resolved."""


class LibraryRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    # ── Shelves (user-only mutations) ─────────────────────────────────────────

    def create_shelf(
        self, name: str, description: str = "", slug: str | None = None
    ) -> ShelfRecord:
        clean_name = name.strip()
        if not clean_name:
            raise LibraryError("Shelf name cannot be empty.")
        now = utc_now_iso()
        shelf_id = new_id()
        with self.db.transaction() as conn:
            final_slug, pointer = make_unique_pointer(conn, "shelf", None, slug or clean_name)
            conn.execute(
                """
                INSERT INTO shelves (id, pointer, slug, name, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (shelf_id, pointer, final_slug, clean_name, description.strip(), now, now),
            )
            return self._get_shelf_by_id(conn, shelf_id)

    def list_shelves(self) -> list[ShelfRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM shelves WHERE deleted_at IS NULL ORDER BY slug ASC"
            ).fetchall()
            return [self._row_to_shelf(r) for r in rows]

    def get_shelf(self, pointer_or_id: str) -> ShelfRecord:
        with self.db.connection() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("shelf",))
            if not resolved:
                # Allow convenient lookup by bare shelf slug for user calls
                row = conn.execute(
                    "SELECT * FROM shelves WHERE slug = ? AND deleted_at IS NULL",
                    (pointer_or_id.strip().lower(),),
                ).fetchone()
                if row:
                    return self._row_to_shelf(row)
                raise NotFoundError(f"Shelf not found: {pointer_or_id}")
            return self._get_shelf_by_id(conn, resolved.entity_id)

    def update_shelf(
        self,
        pointer_or_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> ShelfRecord:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            current = self._resolve_shelf(conn, pointer_or_id)
            new_name = name.strip() if name is not None else current.name
            if not new_name:
                raise LibraryError("Shelf name cannot be empty.")
            new_desc = description.strip() if description is not None else current.description
            conn.execute(
                """
                UPDATE shelves
                SET name = ?, description = ?, updated_at = ?, version = version + 1
                WHERE id = ?
                """,
                (new_name, new_desc, now, current.id),
            )
            return self._get_shelf_by_id(conn, current.id)

    def delete_shelf(self, pointer_or_id: str) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            current = self._resolve_shelf(conn, pointer_or_id)
            active_pages = conn.execute(
                "SELECT COUNT(*) AS c FROM pages WHERE shelf_id = ? AND deleted_at IS NULL",
                (current.id,),
            ).fetchone()["c"]
            active_books = conn.execute(
                "SELECT COUNT(*) AS c FROM books WHERE shelf_id = ? AND deleted_at IS NULL",
                (current.id,),
            ).fetchone()["c"]
            if active_pages > 0 or active_books > 0:
                raise LibraryError(
                    f"Cannot delete non-empty shelf {current.pointer} "
                    f"({active_pages} pages, {active_books} books)."
                )
            # Remove any aliases pointing to this shelf so its slug/pointer can be reused.
            conn.execute(
                "DELETE FROM pointer_aliases WHERE entity_type = 'shelf' AND entity_id = ?",
                (current.id,),
            )
            has_refs = (
                conn.execute("SELECT 1 FROM pages WHERE shelf_id = ? LIMIT 1", (current.id,))
                .fetchone()
                is not None
                or conn.execute("SELECT 1 FROM books WHERE shelf_id = ? LIMIT 1", (current.id,))
                .fetchone()
                is not None
                or conn.execute("SELECT 1 FROM events WHERE shelf_id = ? LIMIT 1", (current.id,))
                .fetchone()
                is not None
                or conn.execute("SELECT 1 FROM todos WHERE shelf_id = ? LIMIT 1", (current.id,))
                .fetchone()
                is not None
                or conn.execute(
                    "SELECT 1 FROM reminder_targets "
                    "WHERE target_type = 'shelf' AND target_id = ? LIMIT 1",
                    (current.id,),
                ).fetchone()
                is not None
            )
            if not has_refs:
                conn.execute("DELETE FROM shelves WHERE id = ?", (current.id,))
            else:
                # Preserve FK integrity for soft-deleted history while freeing slug/pointer.
                tombstone_slug = f"{current.slug}--deleted-{current.id[:8]}"
                tombstone_pointer = f"shelf:{tombstone_slug}"
                conn.execute(
                    "UPDATE shelves "
                    "SET slug = ?, pointer = ?, deleted_at = ?, updated_at = ?, "
                    "    version = version + 1 "
                    "WHERE id = ?",
                    (tombstone_slug, tombstone_pointer, now, now, current.id),
                )

    # ── Books (curated pointer lists) ─────────────────────────────────────────

    def create_book(
        self,
        shelf: str,
        title: str,
        description: str = "",
        created_by: AuthorKind = "user",
        initial_pages: list[str] | None = None,
        allow_cross_shelf: bool = False,
    ) -> BookRecord:
        clean_title = title.strip()
        if not clean_title:
            raise LibraryError("Book title cannot be empty.")
        now = utc_now_iso()
        book_id = new_id()
        with self.db.transaction() as conn:
            shelf_rec = self._resolve_shelf(conn, shelf)
            slug, pointer = make_unique_pointer(conn, "book", shelf_rec.slug, clean_title)
            conn.execute(
                """
                INSERT INTO books (
                    id, pointer, shelf_id, slug, title, description, created_by,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    book_id,
                    pointer,
                    shelf_rec.id,
                    slug,
                    clean_title,
                    description.strip(),
                    created_by,
                    now,
                    now,
                ),
            )
            for idx, page_ref in enumerate(initial_pages or []):
                self._attach_page(
                    conn,
                    book_id=book_id,
                    book_shelf_id=shelf_rec.id,
                    page_ref=page_ref,
                    position=idx,
                    added_by=created_by,
                    allow_cross_shelf=allow_cross_shelf,
                )
            return self._get_book_by_id(conn, book_id)

    def list_books(self, shelf: str | None = None) -> list[BookRecord]:
        with self.db.connection() as conn:
            if shelf:
                shelf_rec = self._resolve_shelf(conn, shelf)
                rows = conn.execute(
                    "SELECT id FROM books WHERE shelf_id = ? AND deleted_at IS NULL "
                    "ORDER BY pointer ASC",
                    (shelf_rec.id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id FROM books WHERE deleted_at IS NULL ORDER BY pointer ASC"
                ).fetchall()
            return [self._get_book_by_id(conn, r["id"]) for r in rows]

    def get_book(self, pointer_or_id: str) -> BookRecord:
        with self.db.connection() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("book",))
            if not resolved:
                raise NotFoundError(f"Book not found: {pointer_or_id}")
            return self._get_book_by_id(conn, resolved.entity_id)

    def add_page_to_book(
        self,
        book_ref: str,
        page_ref: str,
        *,
        added_by: AuthorKind = "user",
        allow_cross_shelf: bool = False,
    ) -> BookRecord:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            book_res = resolve_pointer(conn, book_ref, ("book",))
            if not book_res:
                raise NotFoundError(f"Book not found: {book_ref}")
            book_row = conn.execute(
                "SELECT id, shelf_id FROM books WHERE id = ? AND deleted_at IS NULL",
                (book_res.entity_id,),
            ).fetchone()
            assert book_row is not None
            pos_row = conn.execute(
                "SELECT COALESCE(MAX(position) + 1, 0) AS next_pos "
                "FROM book_pages WHERE book_id = ?",
                (book_row["id"],),
            ).fetchone()
            self._attach_page(
                conn,
                book_id=book_row["id"],
                book_shelf_id=book_row["shelf_id"],
                page_ref=page_ref,
                position=pos_row["next_pos"],
                added_by=added_by,
                allow_cross_shelf=allow_cross_shelf,
            )
            conn.execute(
                "UPDATE books SET updated_at = ?, version = version + 1 WHERE id = ?",
                (now, book_row["id"]),
            )
            return self._get_book_by_id(conn, book_row["id"])

    def remove_page_from_book(self, book_ref: str, page_ref: str) -> BookRecord:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            book_res = resolve_pointer(conn, book_ref, ("book",))
            page_res = resolve_pointer(conn, page_ref, ("page",))
            if not book_res:
                raise NotFoundError(f"Book not found: {book_ref}")
            if not page_res:
                raise NotFoundError(f"Page not found: {page_ref}")
            conn.execute(
                "DELETE FROM book_pages WHERE book_id = ? AND page_id = ?",
                (book_res.entity_id, page_res.entity_id),
            )
            conn.execute(
                "UPDATE books SET updated_at = ?, version = version + 1 WHERE id = ?",
                (now, book_res.entity_id),
            )
            return self._get_book_by_id(conn, book_res.entity_id)

    def delete_book(self, book_ref: str) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            book_res = resolve_pointer(conn, book_ref, ("book",))
            if not book_res:
                raise NotFoundError(f"Book not found: {book_ref}")
            conn.execute(
                "UPDATE books SET deleted_at = ?, updated_at = ?, version = version + 1 "
                "WHERE id = ?",
                (now, now, book_res.entity_id),
            )

    # ── Pages (atomic notes with exactly one canonical Shelf) ─────────────────

    def create_page(
        self,
        shelf: str,
        title: str,
        body: str,
        tags: list[str] | None = None,
        slug: str | None = None,
    ) -> PageRecord:
        clean_title = title.strip()
        if not clean_title:
            raise LibraryError("Page title cannot be empty.")
        now = utc_now_iso()
        page_id = new_id()
        clean_tags = _normalize_tags(tags)
        with self.db.transaction() as conn:
            shelf_rec = self._resolve_shelf(conn, shelf)
            final_slug, pointer = make_unique_pointer(
                conn, "page", shelf_rec.slug, slug or clean_title
            )
            conn.execute(
                """
                INSERT INTO pages (
                    id, pointer, shelf_id, slug, title, body, tags_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    page_id,
                    pointer,
                    shelf_rec.id,
                    final_slug,
                    clean_title,
                    body,
                    json.dumps(clean_tags),
                    now,
                    now,
                ),
            )
            return self._get_page_by_id(conn, page_id)

    def get_page(self, pointer_or_id: str) -> PageRecord:
        with self.db.connection() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("page",))
            if not resolved:
                raise NotFoundError(f"Page not found: {pointer_or_id}")
            return self._get_page_by_id(conn, resolved.entity_id)

    def find_duplicate_page(
        self, shelf: str, title: str, body: str
    ) -> tuple[PageRecord | None, bool]:
        """Return (existing_page, is_exact_match) for normalized content or slug collisions."""
        norm_title = " ".join(title.strip().lower().split())
        norm_body = body.strip()
        target_slug = slugify(title)
        with self.db.connection() as conn:
            try:
                shelf_rec = self._resolve_shelf(conn, shelf)
            except NotFoundError:
                return None, False
            rows = conn.execute(
                "SELECT id, slug, title, body FROM pages "
                "WHERE shelf_id = ? AND deleted_at IS NULL",
                (shelf_rec.id,),
            ).fetchall()
            near_match_id: str | None = None
            for row in rows:
                row_norm_title = " ".join(row["title"].strip().lower().split())
                row_norm_body = row["body"].strip()
                same_name = row_norm_title == norm_title or row["slug"] == target_slug
                if same_name and row_norm_body == norm_body:
                    return self._get_page_by_id(conn, row["id"]), True
                if same_name and near_match_id is None:
                    near_match_id = row["id"]
            if near_match_id is not None:
                return self._get_page_by_id(conn, near_match_id), False
            return None, False

    def find_duplicate_page_by_body(self, shelf: str, body: str) -> PageRecord | None:
        """Return an existing active page on the same shelf with identical normalized body."""
        norm_body = " ".join(body.strip().split())
        if not norm_body:
            return None
        with self.db.connection() as conn:
            try:
                shelf_rec = self._resolve_shelf(conn, shelf)
            except NotFoundError:
                return None
            rows = conn.execute(
                "SELECT id, body FROM pages WHERE shelf_id = ? AND deleted_at IS NULL",
                (shelf_rec.id,),
            ).fetchall()
            for row in rows:
                if " ".join(row["body"].strip().split()) == norm_body:
                    return self._get_page_by_id(conn, row["id"])
            return None

    def get_page_impact(self, pointer_or_id: str) -> dict[str, object]:
        """Return a page plus active book and reminder pointers referencing it."""
        with self.db.connection() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("page",))
            if not resolved:
                raise NotFoundError(f"Page not found: {pointer_or_id}")
            page = self._get_page_by_id(conn, resolved.entity_id)
            rem_rows = conn.execute(
                """
                SELECT r.pointer
                FROM reminder_targets rt
                JOIN reminders r ON r.id = rt.reminder_id
                WHERE rt.target_type = 'page'
                  AND rt.target_id = ?
                  AND r.deleted_at IS NULL
                ORDER BY r.pointer ASC
                """,
                (page.id,),
            ).fetchall()
            return {
                "page": page,
                "affected_books": list(page.book_pointers),
                "affected_reminders": [r["pointer"] for r in rem_rows],
            }

    def list_pages(self, shelf: str | None = None, tag: str | None = None) -> list[PageRecord]:
        with self.db.connection() as conn:
            if shelf:
                shelf_rec = self._resolve_shelf(conn, shelf)
                rows = conn.execute(
                    "SELECT id FROM pages WHERE shelf_id = ? AND deleted_at IS NULL "
                    "ORDER BY updated_at DESC",
                    (shelf_rec.id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id FROM pages WHERE deleted_at IS NULL ORDER BY updated_at DESC"
                ).fetchall()
            pages = [self._get_page_by_id(conn, r["id"]) for r in rows]
            if tag:
                target = tag.strip().lower()
                pages = [p for p in pages if target in p.tags]
            return pages

    def update_page(
        self,
        pointer_or_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
        tags: list[str] | None = None,
        shelf: str | None = None,
    ) -> PageRecord:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("page",))
            if not resolved:
                raise NotFoundError(f"Page not found: {pointer_or_id}")
            current = self._get_page_by_id(conn, resolved.entity_id)

            new_title = title.strip() if title is not None else current.title
            if not new_title:
                raise LibraryError("Page title cannot be empty.")
            new_body = body if body is not None else current.body
            new_tags = _normalize_tags(tags) if tags is not None else current.tags

            target_shelf = self._resolve_shelf(conn, shelf) if shelf else self._get_shelf_by_id(
                conn, current.shelf_id
            )
            new_slug = current.slug
            new_pointer = current.pointer
            if target_shelf.id != current.shelf_id or (
                title is not None and new_title != current.title
            ):
                new_slug, new_pointer = make_unique_pointer(
                    conn, "page", target_shelf.slug, new_title, exclude_id=current.id
                )
                if new_pointer != current.pointer:
                    record_alias(conn, current.pointer, "page", current.id)

            conn.execute(
                """
                UPDATE pages
                SET pointer = ?, shelf_id = ?, slug = ?, title = ?, body = ?, tags_json = ?,
                    updated_at = ?, version = version + 1
                WHERE id = ?
                """,
                (
                    new_pointer,
                    target_shelf.id,
                    new_slug,
                    new_title,
                    new_body,
                    json.dumps(new_tags),
                    now,
                    current.id,
                ),
            )
            return self._get_page_by_id(conn, current.id)

    def delete_page(self, pointer_or_id: str) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("page",))
            if not resolved:
                raise NotFoundError(f"Page not found: {pointer_or_id}")
            conn.execute("DELETE FROM book_pages WHERE page_id = ?", (resolved.entity_id,))
            conn.execute(
                "DELETE FROM reminder_targets WHERE target_type = 'page' AND target_id = ?",
                (resolved.entity_id,),
            )
            conn.execute(
                "UPDATE pages SET deleted_at = ?, updated_at = ?, version = version + 1 "
                "WHERE id = ?",
                (now, now, resolved.entity_id),
            )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _resolve_shelf(self, conn: sqlite3.Connection, ref: str) -> ShelfRecord:
        resolved = resolve_pointer(conn, ref, ("shelf",))
        if resolved:
            return self._get_shelf_by_id(conn, resolved.entity_id)
        row = conn.execute(
            "SELECT * FROM shelves WHERE slug = ? AND deleted_at IS NULL",
            (ref.strip().lower(),),
        ).fetchone()
        if row:
            return self._row_to_shelf(row)
        raise NotFoundError(f"Shelf not found: {ref}")

    def _get_shelf_by_id(self, conn: sqlite3.Connection, shelf_id: str) -> ShelfRecord:
        row = conn.execute(
            "SELECT * FROM shelves WHERE id = ? AND deleted_at IS NULL",
            (shelf_id,),
        ).fetchone()
        if not row:
            raise NotFoundError(f"Shelf not found: {shelf_id}")
        return self._row_to_shelf(row)

    def _get_book_by_id(self, conn: sqlite3.Connection, book_id: str) -> BookRecord:
        row = conn.execute(
            """
            SELECT b.*, s.slug AS shelf_slug
            FROM books b
            JOIN shelves s ON s.id = b.shelf_id
            WHERE b.id = ? AND b.deleted_at IS NULL
            """,
            (book_id,),
        ).fetchone()
        if not row:
            raise NotFoundError(f"Book not found: {book_id}")
        page_rows = conn.execute(
            """
            SELECT p.id AS page_id, p.pointer, p.title, p.shelf_id, s.slug AS shelf_slug,
                   bp.position, bp.added_by, bp.added_at
            FROM book_pages bp
            JOIN pages p ON p.id = bp.page_id
            JOIN shelves s ON s.id = p.shelf_id
            WHERE bp.book_id = ? AND p.deleted_at IS NULL
            ORDER BY bp.position ASC, bp.added_at ASC
            """,
            (book_id,),
        ).fetchall()
        pages = [
            BookPageRef(
                page_id=pr["page_id"],
                pointer=pr["pointer"],
                title=pr["title"],
                shelf_id=pr["shelf_id"],
                shelf_slug=pr["shelf_slug"],
                is_cross_shelf=(pr["shelf_id"] != row["shelf_id"]),
                position=pr["position"],
                added_by=pr["added_by"],
                added_at=pr["added_at"],
            )
            for pr in page_rows
        ]
        return BookRecord(
            id=row["id"],
            pointer=row["pointer"],
            shelf_id=row["shelf_id"],
            shelf_slug=row["shelf_slug"],
            slug=row["slug"],
            title=row["title"],
            description=row["description"],
            created_by=row["created_by"],
            pages=pages,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            version=row["version"],
        )

    def _get_page_by_id(self, conn: sqlite3.Connection, page_id: str) -> PageRecord:
        row = conn.execute(
            """
            SELECT p.*, s.slug AS shelf_slug
            FROM pages p
            JOIN shelves s ON s.id = p.shelf_id
            WHERE p.id = ? AND p.deleted_at IS NULL
            """,
            (page_id,),
        ).fetchone()
        if not row:
            raise NotFoundError(f"Page not found: {page_id}")
        book_rows = conn.execute(
            """
            SELECT b.pointer
            FROM book_pages bp
            JOIN books b ON b.id = bp.book_id
            WHERE bp.page_id = ? AND b.deleted_at IS NULL
            ORDER BY b.pointer ASC
            """,
            (page_id,),
        ).fetchall()
        return PageRecord(
            id=row["id"],
            pointer=row["pointer"],
            shelf_id=row["shelf_id"],
            shelf_slug=row["shelf_slug"],
            slug=row["slug"],
            title=row["title"],
            body=row["body"],
            tags=json.loads(row["tags_json"] or "[]"),
            book_pointers=[br["pointer"] for br in book_rows],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            version=row["version"],
        )

    def _attach_page(
        self,
        conn: sqlite3.Connection,
        *,
        book_id: str,
        book_shelf_id: str,
        page_ref: str,
        position: int,
        added_by: AuthorKind,
        allow_cross_shelf: bool,
    ) -> None:
        page_res = resolve_pointer(conn, page_ref, ("page",))
        if not page_res:
            raise NotFoundError(f"Page not found: {page_ref}")
        page_row = conn.execute(
            "SELECT id, pointer, shelf_id FROM pages WHERE id = ? AND deleted_at IS NULL",
            (page_res.entity_id,),
        ).fetchone()
        assert page_row is not None
        if page_row["shelf_id"] != book_shelf_id and not allow_cross_shelf:
            raise LibraryError(
                f"Page {page_row['pointer']} belongs to a different shelf; "
                "set allow_cross_shelf=True to link across shelves explicitly."
            )
        conn.execute(
            """
            INSERT OR IGNORE INTO book_pages (book_id, page_id, position, added_by, added_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (book_id, page_row["id"], position, added_by, utc_now_iso()),
        )

    @staticmethod
    def _row_to_shelf(row: sqlite3.Row) -> ShelfRecord:
        return ShelfRecord(
            id=row["id"],
            pointer=row["pointer"],
            slug=row["slug"],
            name=row["name"],
            description=row["description"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            version=row["version"],
        )


def _normalize_tags(tags: list[str] | None) -> list[str]:
    if not tags:
        return []
    seen: list[str] = []
    for tag in tags:
        clean = tag.strip().lower()
        if clean and clean not in seen:
            seen.append(clean)
    return seen
