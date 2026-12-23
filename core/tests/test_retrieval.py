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
