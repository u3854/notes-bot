"""End-to-end HTTP API tests covering all 4 primitives, search, settings, and agent turns."""

import json

from fastapi.testclient import TestClient

from notes_core.agent.providers import LLMCompletion, MockLLMProvider
from notes_core.api import create_app
from notes_core.config import AppConfig
from notes_core.retrieval.embeddings import NullEmbeddingProvider


def test_full_api_lifecycle(tmp_path):
    cfg = AppConfig(db_path=tmp_path / "api.db", scheduler_enabled=False)
    mock_llm = MockLLMProvider(
        responses=[
            LLMCompletion(
                content=json.dumps(
                    {
                        "mode": "reply",
                        "tasks": [],
                        "reply": "Saved your note.",
                    }
                )
            )
        ]
    )
    app = create_app(cfg, llm_provider=mock_llm, embedding_provider=NullEmbeddingProvider())

    with TestClient(app) as client:
        # Health
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        # Shelves, Books, Pages
        s = client.post("/api/v1/library/shelves", json={"name": "Work"})
        assert s.status_code == 201
        assert s.json()["pointer"] == "shelf:work"

        p = client.post(
            "/api/v1/library/pages",
            json={
                "shelf": "work",
                "title": "FFmpeg MP3 Cover",
                "body": "ffmpeg -i in.mp3 -i cover.jpg out.mp3",
                "tags": ["ffmpeg", "audio"],
            },
        )
        assert p.status_code == 201
        page_ptr = p.json()["pointer"]

        b = client.post(
            "/api/v1/library/books",
            json={"shelf": "work", "title": "Media Tools", "initial_pages": [page_ptr]},
        )
        assert b.status_code == 201
        book_ptr = b.json()["pointer"]
        assert len(b.json()["pages"]) == 1

        # Unlink page from book (tests :path route matching)
        unlink = client.delete(f"/api/v1/library/books/{book_ptr}/pages/{page_ptr}")
        assert unlink.status_code == 200
        assert unlink.json()["pages"] == []

        # Calendar Event & To-do & Reminder
        ev = client.post(
            "/api/v1/calendar/events",
            json={
                "title": "Demo Review",
                "start_at": "2026-12-25T14:00:00Z",
                "end_at": "2026-12-25T15:00:00Z",
            },
        )
        assert ev.status_code == 201
        ev_ptr = ev.json()["pointer"]
        ev_cleared = client.patch(
            f"/api/v1/calendar/events/{ev_ptr}",
            json={"clear_end_at": True},
        )
        assert ev_cleared.status_code == 200
        assert ev_cleared.json()["end_at"] is None

        td = client.post("/api/v1/todos", json={"title": "Prepare slides", "shelf": "work"})
        assert td.status_code == 201
        td_ptr = td.json()["pointer"]

        rem = client.post(
            "/api/v1/reminders",
            json={
                "message": "Review before demo",
                "trigger_at": "2026-12-25T13:30:00Z",
                "targets": [ev_ptr, td_ptr, page_ptr],
            },
        )
        assert rem.status_code == 201
        assert len(rem.json()["targets"]) == 3

        # Search endpoint
        sr = client.post("/api/v1/search", json={"query": "ffmpeg", "entity_types": ["page"]})
        assert sr.status_code == 200
        assert len(sr.json()) == 1
        assert sr.json()[0]["pointer"] == page_ptr

        # Settings toggle reflected in dynamic schema endpoint
        client.patch("/api/v1/settings", json={"suggestions": {"suggest_new_shelf": False}})
        schema = client.get("/api/v1/agent/schema").json()
        enum = schema["$defs"]["AgentPrompt"]["properties"]["kind"]["enum"]
        assert "suggest_new_shelf" not in enum

        # Agent turn
        turn = client.post("/api/v1/turn", json={"message": "hi"})
        assert turn.status_code == 200
        assert turn.json()["response"] == "Saved your note."
