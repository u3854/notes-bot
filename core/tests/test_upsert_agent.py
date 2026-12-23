"""Tests for the UpsertAgent sub-agent (search-before-write for Pages and Books)."""

import json

from notes_core.agent.orchestrator import AgentOrchestrator
from notes_core.agent.providers import LLMCompletion, MockLLMProvider, ToolCall
from notes_core.agent.upsert_agent import UpsertAgent
from notes_core.db import Database
from notes_core.retrieval.embeddings import NullEmbeddingProvider
from notes_core.service import NotesService


async def test_upsert_page_fast_paths_use_zero_llm_calls(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")

    mock = MockLLMProvider()
    agent = UpsertAgent(svc, provider_getter=lambda: mock)

    # Zero related pages -> create_new immediately with 0 LLM calls
    r1 = await agent.upsert_page(
        shelf="work",
        title="FFmpeg Cover",
        body="ffmpeg -i in.mp3 -i cover.jpg out.mp3",
    )
    assert r1["ok"] is True
    assert r1["action"] == "create_new"
    assert r1["result"]["pointer"] == "page:work/ffmpeg-cover"
    assert len(mock.recorded_calls) == 0

    # Exact duplicate -> noop immediately with 0 LLM calls
    r2 = await agent.upsert_page(
        shelf="work",
        title="  ffmpeg cover ",
        body="ffmpeg -i in.mp3 -i cover.jpg out.mp3",
    )
    assert r2["ok"] is True
    assert r2["action"] == "noop"
    assert r2["already_existed"] is True
    assert len(svc.library.list_pages()) == 1
    assert len(mock.recorded_calls) == 0
    db.close()


async def test_upsert_page_conservative_default_downgrades_update_to_ask_user(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")
    existing = svc.create_page(
        "work",
        "FFmpeg Cover Art",
        "ffmpeg -i in.mp3 -i cover.jpg -c copy out.mp3",
    )

    # Default upsert.auto_update_existing is False (conservative)
    assert svc.get_settings().upsert.auto_update_existing is False

    mock = MockLLMProvider(
        responses=[
            LLMCompletion(
                content=json.dumps(
                    {
                        "action": "update_existing",
                        "target_pointer": existing.pointer,
                        "merged_body": "ffmpeg -i in.mp3 -i cover.jpg -id3v2_version 3 out.mp3",
                        "reason": "Updates the existing ffmpeg cover command.",
                    }
                )
            )
        ]
    )
    agent = UpsertAgent(svc, provider_getter=lambda: mock)
    res = await agent.upsert_page(
        shelf="work",
        title="FFmpeg MP3 Cover",
        body="ffmpeg -i in.mp3 -i cover.jpg -id3v2_version 3 out.mp3",
    )
    assert res["ok"] is False
    assert res["action"] == "ask_user"
    assert res["conflict"] is True
    assert res["existing_pointer"] == existing.pointer
    # Existing note must NOT be overwritten
    assert svc.library.get_page(existing.pointer).body == existing.body
    assert len(svc.library.list_pages()) == 1
    db.close()


async def test_upsert_page_autonomous_mode_updates_existing_in_place(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")
    svc.patch_settings({"upsert": {"auto_update_existing": True}})
    existing = svc.create_page(
        "work",
        "FFmpeg Cover Art",
        "ffmpeg -i in.mp3 -i cover.jpg out.mp3",
    )

    new_body = "ffmpeg -i in.mp3 -i cover.jpg -id3v2_version 3 out.mp3"
    mock = MockLLMProvider(
        responses=[
            LLMCompletion(
                content=json.dumps(
                    {
                        "action": "update_existing",
                        "target_pointer": existing.pointer,
                        "merged_body": new_body,
                        "reason": "Same ffmpeg cover note with updated flag.",
                    }
                )
            )
        ]
    )
    agent = UpsertAgent(svc, provider_getter=lambda: mock)
    res = await agent.upsert_page(
        shelf="work",
        title="FFmpeg Cover Art",
        body=new_body,
    )
    assert res["ok"] is True
    assert res["action"] == "update_existing"
    assert res["result"]["pointer"] == existing.pointer
    assert svc.library.get_page(existing.pointer).body == new_body
    assert len(svc.library.list_pages()) == 1
    db.close()


async def test_upsert_page_handles_hallucinated_target_pointer_safely(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")
    existing = svc.create_page("work", "FFmpeg Cover", "ffmpeg -i in.mp3 out.mp3")

    mock = MockLLMProvider(
        responses=[
            LLMCompletion(
                content=json.dumps(
                    {
                        "action": "update_existing",
                        "target_pointer": "page:work/does-not-exist",
                        "reason": "Hallucinated pointer",
                    }
                )
            )
        ]
    )
    agent = UpsertAgent(svc, provider_getter=lambda: mock)
    res = await agent.upsert_page(
        shelf="work",
        title="FFmpeg Audio",
        body="ffmpeg -i a.mp3 b.mp3",
    )
    # Conservative mode + validated pointer falls back to real existing pointer
    assert res["action"] == "ask_user"
    assert res["existing_pointer"] == existing.pointer
    db.close()


async def test_upsert_book_conservative_overlap_and_orchestrator_wiring(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")
    p = svc.create_page("work", "FFmpeg Tips", "ffmpeg -version")
    book = svc.create_book("work", "Media Tools", "CLI tools for audio and video")

    mock = MockLLMProvider(
        responses=[
            # 1. Main planner delegates to library
            LLMCompletion(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "tasks": [
                            {
                                "domain": "library",
                                "instruction": "Create book Media CLI Tools in work with ffmpeg.",
                            }
                        ],
                        "reply": None,
                    }
                )
            ),
            # 2. Library sub-agent chooses upsert_book
            LLMCompletion(
                tool_calls=[
                    ToolCall(
                        id="b1",
                        name="upsert_book",
                        arguments={
                            "shelf": "work",
                            "title": "Media CLI Tools",
                            "description": "ffmpeg and audio helpers",
                            "initial_pages": [p.pointer],
                        },
                    )
                ]
            ),
            # 3. UpsertAgent sub-agent suggests updating existing book -> downgraded to ask_user
            LLMCompletion(
                content=json.dumps(
                    {
                        "action": "update_existing",
                        "target_pointer": book.pointer,
                        "reason": "Overlaps existing Media Tools book.",
                    }
                )
            ),
        ]
    )
    orch = AgentOrchestrator(svc, provider=mock)
    resp = await orch.run_turn("create a book Media CLI Tools in work with ffmpeg tips")
    assert resp.prompt is not None
    assert resp.prompt.kind == "confirm_action"
    assert resp.prompt.payload["entity_kind"] == "book"
    assert resp.prompt.payload["existing_pointer"] == book.pointer
    assert resp.prompt.payload["action"] == "upsert_book"
    assert resp.prompt.payload.get("prompt_id") is not None
    assert len(svc.library.list_books()) == 1
    assert any(t.agent_id == "main" and t.tool == "plan" for t in resp.trace)
    assert any(t.agent_id == "library" and t.tool == "upsert_book" for t in resp.trace)
    assert any(t.agent_id == "upsert" and t.tool == "search_related" for t in resp.trace)
    assert any(t.agent_id == "upsert" and t.tool == "decide" for t in resp.trace)

    # Confirming mechanically via pending_prompts links the page with zero LLM calls
    calls_before = len(mock.recorded_calls)
    resolved = svc.respond_to_pending_prompt(resp.prompt.payload["prompt_id"], "update")
    assert resolved.status == "resolved"
    assert [pg.pointer for pg in svc.library.get_book(book.pointer).pages] == [p.pointer]
    assert len(mock.recorded_calls) == calls_before
    db.close()


class _FixedEmbeddingProvider:
    name = "fake-sim"
    model_name = "fake-sim-2d"
    enabled = True

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            low = t.lower()
            if "ffmpeg" in low or "mp3" in low or "cover" in low:
                out.append([1.0, 0.0])
            elif "docker" in low or "container" in low:
                out.append([0.92, 0.39])  # cos ~ 0.92 with [1, 0]
            else:
                out.append([0.0, 1.0])
        return out


async def test_upsert_page_hard_blocks_body_match_vector_and_keyword_and_allows_other_shelf(
    tmp_path,
):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=_FixedEmbeddingProvider())
    svc.create_shelf("Work")
    svc.create_shelf("Personal")

    orig = svc.create_page(
        "work",
        "MP3 Artwork Guide",
        "ffmpeg -i in.mp3 -i cover.jpg -c copy out.mp3",
    )

    mock = MockLLMProvider()
    agent = UpsertAgent(svc, provider_getter=lambda: mock)

    # 1. Exact body under a DIFFERENT title on same shelf -> blocked with 0 LLM calls
    r_body = await agent.upsert_page(
        shelf="work",
        title="Audio Tagging Snippet",
        body="ffmpeg -i in.mp3 -i cover.jpg -c copy out.mp3",
    )
    assert r_body["ok"] is False
    assert r_body["action"] == "ask_user"
    assert r_body["blocked_by"] == "exact_body"
    assert r_body["existing_pointer"] == orig.pointer
    assert len(mock.recorded_calls) == 0

    # 2. Same topic/body on a DIFFERENT shelf -> allowed cleanly with 0 LLM calls
    r_other_shelf = await agent.upsert_page(
        shelf="personal",
        title="MP3 Artwork Guide",
        body="ffmpeg -i in.mp3 -i cover.jpg -c copy out.mp3",
    )
    assert r_other_shelf["ok"] is True
    assert r_other_shelf["action"] == "create_new"
    assert r_other_shelf["result"]["pointer"] == "page:personal/mp3-artwork-guide"
    assert len(mock.recorded_calls) == 0

    # 3. High vector similarity (>= 0.85) hard-blocks even if LLM returns create_new
    mock_create = MockLLMProvider(
        responses=[
            LLMCompletion(
                content=json.dumps({"action": "create_new", "reason": "Looks different to me."})
            )
        ]
    )
    agent_vec = UpsertAgent(svc, provider_getter=lambda: mock_create)
    r_vec = await agent_vec.upsert_page(
        shelf="work",
        title="MP3 Cover Tips",
        body="Different text describing ffmpeg cover embedding for mp3 files.",
    )
    assert r_vec["ok"] is False
    assert r_vec["action"] == "ask_user"
    assert r_vec["blocked_by"] == "vector_similarity"
    assert r_vec["existing_pointer"] == orig.pointer

    # 4. High keyword overlap (>= 0.75) hard-blocks even with embeddings disabled
    svc_kw = NotesService(db, embedding_provider=NullEmbeddingProvider())
    mock_kw = MockLLMProvider(
        responses=[
            LLMCompletion(
                content=json.dumps({"action": "create_new", "reason": "Let me create it."})
            )
        ]
    )
    agent_kw = UpsertAgent(svc_kw, provider_getter=lambda: mock_kw)
    r_kw = await agent_kw.upsert_page(
        shelf="work",
        title="MP3 Artwork Guide",
        body="ffmpeg -i in.mp3 -i cover.jpg -c copy out.mp3 extra",
    )
    assert r_kw["ok"] is False
    assert r_kw["action"] == "ask_user"
    assert r_kw["blocked_by"] in ("same_title_or_slug", "keyword_overlap")
    assert len(svc.library.list_pages(shelf="work")) == 1
    db.close()


async def test_request_delete_page_and_mechanical_confirm_actions(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")
    page = svc.create_page("work", "Temp Note", "delete me later")
    book = svc.create_book("work", "Scratch Book", initial_pages=[page.pointer])
    rem = svc.create_reminder(
        "Check temp note",
        trigger_at="2026-12-30T10:00:00Z",
        targets=[page.pointer],
    )

    # Agent calls request_delete_page -> must NOT delete immediately
    mock = MockLLMProvider(
        responses=[
            LLMCompletion(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "tasks": [
                            {"domain": "library", "instruction": f"Delete page {page.pointer}."}
                        ],
                        "reply": None,
                    }
                )
            ),
            LLMCompletion(
                tool_calls=[
                    ToolCall(
                        id="del1",
                        name="request_delete_page",
                        arguments={"pointer": page.pointer},
                    )
                ]
            ),
        ]
    )
    orch = AgentOrchestrator(svc, provider=mock)
    resp = await orch.run_turn(f"delete {page.pointer}")
    assert resp.prompt is not None
    assert resp.prompt.kind == "confirm_action"
    assert resp.prompt.payload["action"] == "delete_page"
    assert resp.prompt.payload["affected_books"] == [book.pointer]
    assert resp.prompt.payload["affected_reminders"] == [rem.pointer]
    # Page still exists until user clicks Confirm Delete
    assert svc.library.get_page(page.pointer).pointer == page.pointer

    # Cancel leaves page untouched (0 LLM calls)
    pid_cancel = resp.prompt.payload["prompt_id"]
    calls_before = len(mock.recorded_calls)
    assert svc.respond_to_pending_prompt(pid_cancel, "cancel").status == "dismissed"
    assert svc.library.get_page(page.pointer).pointer == page.pointer
    assert len(mock.recorded_calls) == calls_before

    # Second request -> Confirm Delete removes page and cleans up links (0 LLM calls)
    prompt2, _ = svc.request_delete_page(page.pointer)
    assert svc.respond_to_pending_prompt(prompt2.id, "confirm_delete").status == "resolved"
    assert svc.library.list_pages() == []
    assert svc.library.get_book(book.pointer).pages == []
    assert svc.reminders.get_reminder(rem.pointer).targets == []
    db.close()
