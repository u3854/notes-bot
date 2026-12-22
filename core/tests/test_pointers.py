"""Tests for readable pointer generation, collision handling, and rename aliases."""

from notes_core.db import Database
from notes_core.pointers import is_pointer, make_unique_pointer, parse_pointer, resolve_pointer
from notes_core.retrieval.embeddings import NullEmbeddingProvider
from notes_core.service import NotesService


def test_pointer_format_and_collisions(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())

    work = svc.create_shelf("Work")
    assert work.pointer == "shelf:work"
    assert is_pointer(work.pointer)
    assert parse_pointer(work.pointer) == ("shelf", "work")

    p1 = svc.create_page("work", "FFmpeg Embed Cover", "ffmpeg -i a.mp3 ...")
    p2 = svc.create_page("work", "FFmpeg Embed Cover", "ffmpeg -i b.mp3 ...")
    assert p1.pointer == "page:work/ffmpeg-embed-cover"
    assert p2.pointer == "page:work/ffmpeg-embed-cover-2"

    # Shelf collision also gets unique suffix
    with db.connection() as conn:
        slug, ptr = make_unique_pointer(conn, "shelf", None, "Work")
        assert slug == "work-2"
        assert ptr == "shelf:work-2"
    db.close()


def test_rename_and_move_preserve_alias_resolution(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())

    svc.create_shelf("Work")
    svc.create_shelf("Hobby")
    page = svc.create_page("work", "Audio Snippet", "ffmpeg -version")
    old_pointer = page.pointer

    # Rename and move to Hobby shelf
    moved = svc.update_page(old_pointer, title="MP3 Audio Tool", shelf="hobby")
    assert moved.pointer == "page:hobby/mp3-audio-tool"
    assert moved.id == page.id

    with db.connection() as conn:
        res_new = resolve_pointer(conn, moved.pointer)
        res_old = resolve_pointer(conn, old_pointer)
        res_uuid = resolve_pointer(conn, page.id)

    assert res_new is not None and not res_new.via_alias and res_new.entity_id == page.id
    assert res_old is not None and res_old.via_alias and res_old.pointer == moved.pointer
    assert res_uuid is not None and res_uuid.entity_id == page.id
    db.close()
