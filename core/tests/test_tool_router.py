"""Tests for the hybrid (dense + keyword) in-memory ToolRouter."""

from notes_core.agent.tool_router import PINNED_TOOLS, ToolRouter
from notes_core.agent.tools import TOOL_DEFINITIONS
from notes_core.retrieval.embeddings import NullEmbeddingProvider


class _StubEmbeddingProvider:
    name = "stub"
    model_name = "stub-3d"
    enabled = True

    def __init__(self) -> None:
        self.embed_calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls += 1
        out: list[list[float]] = []
        for t in texts:
            low = t.lower()
            if "remind" in low or "alarm" in low or "notify" in low or "snooze" in low:
                out.append([1.0, 0.0, 0.0])
            elif "calendar" in low or "event" in low or "meeting" in low or "appointment" in low:
                out.append([0.0, 1.0, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return out


def test_tool_router_keyword_pins_and_arithmetic_boost():
    router = ToolRouter(lambda: NullEmbeddingProvider(), top_k=5)

    rem_names = {t["function"]["name"] for t in router.select_tools("remove upcoming reminder")}
    assert set(PINNED_TOOLS).issubset(rem_names)
    assert "dismiss_reminder" in rem_names
    assert len(rem_names) == 5 + len(PINNED_TOOLS)

    calc_names = {t["function"]["name"] for t in router.select_tools("6 * 7")}
    assert set(PINNED_TOOLS).issubset(calc_names)
    assert "calculate" in calc_names

    ptr_names = {
        t["function"]["name"] for t in router.select_tools("delete page:work/old-note")
    }
    assert "request_delete_page" in ptr_names

    # Zero keyword hits with embeddings disabled -> falls back safely to all tools
    vague = router.select_tools("hello there")
    assert len(vague) == len(TOOL_DEFINITIONS)


def test_tool_router_caches_dense_vectors_in_ram_and_ranks_semantically():
    stub = _StubEmbeddingProvider()
    router = ToolRouter(lambda: stub, top_k=4)

    first = {t["function"]["name"] for t in router.select_tools("snooze my alarm")}
    assert set(PINNED_TOOLS).issubset(first)
    assert "create_reminder" in first or "update_reminder" in first
    assert len(first) == 4 + len(PINNED_TOOLS)
    # 1 call to embed tool profiles + 1 call to embed the query
    assert stub.embed_calls == 2

    # Second query reuses cached tool vectors (only 1 embed call for the query itself)
    second = {t["function"]["name"] for t in router.select_tools("move my meeting")}
    assert "create_event" in second or "update_event" in second
    assert stub.embed_calls == 3
