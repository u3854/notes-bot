"""Tests for Library invariants: single canonical shelf, curated books, cross-shelf guard."""

import pytest

from notes_core.db import Database
from notes_core.repositories.library import LibraryError
from notes_core.retrieval.embeddings import NullEmbeddingProvider
from notes_core.service import NotesService


def test_shelf_non_empty_delete_blocked(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())

    svc.create_shelf("Work")
    page = svc.create_page("work", "Standup Notes", "Discussed roadmap")

    with pytest.raises(LibraryError, match="non-empty shelf"):
        svc.delete_shelf("shelf:work")

    svc.delete_page(page.pointer)
    svc.delete_shelf("shelf:work")
    assert svc.library.list_shelves() == []

    # Recreating a shelf with the same name reuses shelf:work (not shelf:work-2)
    recreated = svc.create_shelf("Work", description="Fresh work shelf")
    assert recreated.pointer == "shelf:work"
    assert recreated.slug == "work"

    # Deleting a completely unused shelf hard-deletes it from the DB
    svc.create_shelf("Temp")
    svc.delete_shelf("shelf:temp")
    with db.connection() as conn:
        row = conn.execute("SELECT id FROM shelves WHERE slug = 'temp'").fetchone()
    assert row is None
    db.close()


def test_book_curated_pointers_and_cross_shelf_guard(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())

    svc.create_shelf("Work")
    svc.create_shelf("Hobby")
    work_page = svc.create_page("work", "FFmpeg Cover", "ffmpeg -i in.mp3 -i cover.jpg out.mp3")
    hobby_book = svc.create_book("hobby", "Video Pipeline", "Weekend editing notes")
    work_book = svc.create_book("work", "Media Tools", "CLI references")

    # Same-shelf link succeeds by default
    work_book = svc.add_page_to_book(work_book.pointer, work_page.pointer)
    assert len(work_book.pages) == 1
    assert work_book.pages[0].is_cross_shelf is False

    # Cross-shelf link blocked unless explicitly allowed
    with pytest.raises(LibraryError, match="different shelf"):
        svc.add_page_to_book(hobby_book.pointer, work_page.pointer)

    # Explicit cross-shelf link succeeds and flags origin shelf
    hobby_book = svc.add_page_to_book(
        hobby_book.pointer, work_page.pointer, allow_cross_shelf=True
    )
    assert len(hobby_book.pages) == 1
    assert hobby_book.pages[0].is_cross_shelf is True
    assert hobby_book.pages[0].shelf_slug == "work"

    # Page tracks both books (many-to-many via pointers, single canonical shelf owner)
    refreshed = svc.library.get_page(work_page.pointer)
    assert refreshed.shelf_slug == "work"
    assert set(refreshed.book_pointers) == {work_book.pointer, hobby_book.pointer}
    db.close()
