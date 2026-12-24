"""Tests for hybrid retrieval: FTS5 BM25 + dense vectors + RRF + metadata/temporal filters."""

from notes_core.db import Database
from notes_core.retrieval.embeddings import EmbeddingProvider, NullEmbeddingProvider
from notes_core.service import NotesService


class FakeEmbeddingProvider(EmbeddingProvider):
    """Tiny deterministic 3-dim embedding provider for testing semantic fusion."""

    name = "fake"
    model_name = "fake-3d"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            low = text.lower()
            # Axis 0: media/audio, Axis 1: finance/tax, Axis 2: health/medical
            media = float(any(k in low for k in ("ffmpeg", "mp3", "audio", "cover", "song")))
            finance = float(any(k in low for k in ("invoice", "tax", "budget", "receipt")))
            health = float(any(k in low for k in ("dentist", "clinic", "checkup", "tooth")))
            vectors.append([media, finance, health])
        return vectors


def test_hybrid_search_keyword_semantic_and_filters(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=FakeEmbeddingProvider())

    svc.create_shelf("Work")
    svc.create_shelf("Personal")

    p_ffmpeg = svc.create_page(
        "work",
        "MP3 Artwork Command",
        "ffmpeg -i in.mp3 -i cover.jpg -c copy out.mp3",
        tags=["cli", "media"],
    )
    svc.create_page(
        "work",
        "Quarterly Invoice Process",
        "Export receipts and send tax summary.",
        tags=["finance"],
    )
    svc.create_event(
        "Dentist Checkup",
        start_at="2026-12-28T15:00:00Z",
        description="Annual tooth cleaning",
        shelf="personal",
        tags=["health"],
    )

    # Exact keyword hit finds ffmpeg command
    kw = svc.search("ffmpeg")
    assert kw and kw[0].pointer == p_ffmpeg.pointer
    assert "keyword" in kw[0].matched_by

    # Pure semantic query ("song") with zero keyword overlap still finds MP3 Artwork via vector
    sem = svc.search("song")
    assert sem and sem[0].pointer == p_ffmpeg.pointer
    assert "semantic" in sem[0].matched_by
    assert sem[0].vector_score == 1.0
    assert sem[0].keyword_overlap == 0.0

    # Tag & shelf filter
    fin = svc.search("", shelf="work", tags=["finance"])
    assert len(fin) == 1
    assert fin[0].title == "Quarterly Invoice Process"

    # Temporal + entity_type filter
    upcoming = svc.search(
        "",
        entity_types=["event"],
        after="2026-12-27T00:00:00Z",
        before="2026-12-30T00:00:00Z",
    )
    assert len(upcoming) == 1
    assert upcoming[0].title == "Dentist Checkup"

    # FTS5 rebuild works cleanly with aligned tags_text schema
    with db.transaction() as conn:
        conn.execute("INSERT INTO search_docs_fts(search_docs_fts) VALUES('rebuild')")
    assert svc.search("ffmpeg")[0].pointer == p_ffmpeg.pointer
    db.close()


def test_fts_only_fallback_when_embeddings_disabled(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.patch_settings({"embeddings": {"provider": "none"}})

    svc.create_shelf("Work")
    p = svc.create_page("work", "Docker Cleanup", "docker system prune -af", tags=["ops"])

    hits = svc.search("prune")
    assert len(hits) == 1
    assert hits[0].pointer == p.pointer
    assert hits[0].matched_by == ["keyword"]
    db.close()


def test_updates_recalculate_embeddings_for_atomic_items(tmp_path):
    class SpyEmbeddingProvider(FakeEmbeddingProvider):
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls.append(list(texts))
            return super().embed(texts)

    from fastapi.testclient import TestClient

    from notes_core.api import create_app
    from notes_core.config import AppConfig

    spy = SpyEmbeddingProvider()
    cfg = AppConfig(db_path=tmp_path / "embed_update.db", scheduler_enabled=False)
    app = create_app(cfg, embedding_provider=spy)

    with TestClient(app) as client:
        client.post("/api/v1/library/shelves", json={"name": "Work"})
        page_ptr = client.post(
            "/api/v1/library/pages",
            json={"shelf": "work", "title": "Old Note", "body": "invoice summary"},
        ).json()["pointer"]
        ev_ptr = client.post(
            "/api/v1/calendar/events",
            json={
                "title": "Budget Sync",
                "start_at": "2026-12-25T10:00:00Z",
                "end_at": "2026-12-25T11:00:00Z",
            },
        ).json()["pointer"]
        td_ptr = client.post(
            "/api/v1/todos", json={"title": "File tax return", "notes": "receipt"}
        ).json()["pointer"]
        rem_ptr = client.post(
            "/api/v1/reminders",
            json={"message": "Pay invoice", "trigger_at": "2026-12-26T09:00:00Z"},
        ).json()["pointer"]

        spy.calls.clear()

        r_page = client.patch(
            f"/api/v1/library/pages/{page_ptr}",
            json={"title": "Audio Note", "body": "ffmpeg cover art"},
        )
        assert r_page.status_code == 200
        assert len(spy.calls) == 1 and "ffmpeg cover art" in spy.calls[-1][0]

        r_ev = client.patch(
            f"/api/v1/calendar/events/{ev_ptr}",
            json={"title": "Dentist Visit", "description": "tooth checkup", "clear_end_at": True},
        )
        assert r_ev.status_code == 200
        assert r_ev.json()["end_at"] is None
        assert len(spy.calls) == 2 and "Dentist Visit" in spy.calls[-1][0]

        r_td = client.patch(
            f"/api/v1/todos/{td_ptr}",
            json={"title": "Book dentist", "notes": "annual checkup"},
        )
        assert r_td.status_code == 200
        assert len(spy.calls) == 3 and "Book dentist" in spy.calls[-1][0]

        r_rem = client.patch(
            f"/api/v1/reminders/{rem_ptr}",
            json={"message": "Replace mp3 artwork"},
        )
        assert r_rem.status_code == 200
        assert len(spy.calls) == 4 and "Replace mp3 artwork" in spy.calls[-1][0]

        # Semantic search now finds the updated page via "song" (media axis)
        hits = client.post("/api/v1/search", json={"query": "song", "entity_types": ["page"]})
        assert hits.status_code == 200
        assert [h["pointer"] for h in hits.json()] == [r_page.json()["pointer"]]

