"""Hybrid (dense + keyword) in-memory tool router to keep Phase A context compact."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from notes_core.agent.tools import TOOL_DEFINITIONS
from notes_core.retrieval.embeddings import EmbeddingProvider
from notes_core.retrieval.search import _cosine_similarity

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ARITH_RE = re.compile(r"\d\s*[+\-*/%^]\s*\d")
_POINTER_PREFIX_RE = re.compile(r"\b(shelf|book|page|event|todo|rem):")

# Always included so lookup -> detail/mutate chains remain possible without dropping reads.
PINNED_TOOLS: tuple[str, ...] = ("search_items", "get_item")

# Rich intent profiles used only for in-memory matching (never sent to the LLM).
_TOOL_PROFILES: dict[str, tuple[str, frozenset[str]]] = {
    "list_shelves": (
        "list show all shelves categories folders workspace",
        frozenset({"shelf", "shelves", "category", "categories", "folder", "folders", "list"}),
    ),
    "list_books": (
        "list show all books collections notebooks",
        frozenset({"book", "books", "collection", "collections", "notebook", "list"}),
    ),
    "upsert_page": (
        "save remember store write add create update edit modify note page command snippet",
        frozenset(
            {
                "save", "remember", "store", "write", "note", "notes", "page", "pages",
                "command", "cmd", "snippet", "update", "edit", "modify", "change", "keep",
            }
        ),
    ),
    "upsert_book": (
        "create make new update edit book collection group pages list",
        frozenset({"book", "books", "collection", "group", "create", "make", "update"}),
    ),
    "request_delete_page": (
        "delete remove erase trash drop page note",
        frozenset({"delete", "remove", "erase", "trash", "drop", "page", "note"}),
    ),
    "add_page_to_book": (
        "add link attach put move page into book collection",
        frozenset({"link", "attach", "put", "add", "book", "page", "into"}),
    ),
    "create_event": (
        "schedule add create plan calendar event meeting appointment class call date time",
        frozenset(
            {
                "schedule", "calendar", "event", "events", "meeting", "appointment",
                "class", "call", "plan", "coming", "upcoming", "today", "tomorrow",
            }
        ),
    ),
    "update_event": (
        "update edit change reschedule move postpone calendar event meeting appointment",
        frozenset(
            {"update", "edit", "change", "reschedule", "move", "postpone", "event", "meeting"}
        ),
    ),
    "resolve_event_occurrence": (
        "close skip reschedule mark recurring event occurrence attended done missed",
        frozenset({"close", "skip", "reschedule", "occurrence", "recurring", "event", "done"}),
    ),
    "create_todo": (
        "add create new todo task checklist action item errand",
        frozenset({"todo", "todos", "task", "tasks", "checklist", "add", "create", "buy"}),
    ),
    "update_todo": (
        "update edit change reschedule due date status todo task",
        frozenset({"update", "edit", "change", "due", "todo", "todos", "task", "tasks"}),
    ),
    "complete_todo": (
        "complete done finish check off mark close todo task",
        frozenset({"complete", "completed", "done", "finish", "finished", "mark", "todo", "task"}),
    ),
    "create_reminder": (
        "remind reminder alert alarm notify timer ping minutes hours tomorrow later",
        frozenset(
            {
                "remind", "reminder", "reminders", "alert", "alarm", "notify",
                "minute", "minutes", "min", "hour", "hours", "hr", "tomorrow", "later",
            }
        ),
    ),
    "update_reminder": (
        "update edit change reschedule move postpone snooze reminder alert time",
        frozenset(
            {
                "update", "edit", "change", "reschedule", "move", "postpone", "snooze",
                "reminder", "reminders", "alert",
            }
        ),
    ),
    "dismiss_reminder": (
        "dismiss remove cancel delete stop clear turn off reminder alert",
        frozenset(
            {
                "dismiss", "remove", "cancel", "delete", "stop", "clear",
                "reminder", "reminders", "alert", "upcoming",
            }
        ),
    ),
    "calculate": (
        "calculate math arithmetic compute sum total difference product divide multiply percent",
        frozenset(
            {
                "calculate", "calc", "math", "compute", "sum", "add", "subtract",
                "multiply", "divide", "percent", "percentage", "times", "plus", "minus",
            }
        ),
    ),
}

_POINTER_TYPE_BOOST: dict[str, tuple[str, ...]] = {
    "shelf": ("list_shelves", "list_books"),
    "book": ("list_books", "upsert_book", "add_page_to_book"),
    "page": ("upsert_page", "request_delete_page", "add_page_to_book"),
    "event": ("create_event", "update_event", "resolve_event_occurrence"),
    "todo": ("create_todo", "update_todo", "complete_todo"),
    "rem": ("create_reminder", "update_reminder", "dismiss_reminder"),
}


class ToolRouter:
    """Selects pinned read tools + top-K relevant tools using RAM-cached embeddings & keywords."""

    def __init__(
        self,
        provider_getter: Callable[[], EmbeddingProvider],
        *,
        tools: list[dict[str, Any]] | None = None,
        pinned: tuple[str, ...] = PINNED_TOOLS,
        top_k: int = 5,
    ) -> None:
        self._provider_getter = provider_getter
        self._tools: list[dict[str, Any]] = list(tools if tools is not None else TOOL_DEFINITIONS)
        self._pinned = frozenset(pinned)
        self.top_k = max(1, top_k)
        self._cache_key: tuple[str, str | None] | None = None
        self._tool_vectors: dict[str, list[float]] = {}

    def select_tools(self, query: str) -> list[dict[str, Any]]:
        """Return pinned tools + top-K ranked tools for `query`, preserving original order."""
        candidates = [t for t in self._tools if t["function"]["name"] not in self._pinned]
        if len(candidates) <= self.top_k:
            return list(self._tools)

        q_lower = query.strip().lower()
        q_tokens = set(_TOKEN_RE.findall(q_lower))
        is_arith = bool(_ARITH_RE.search(q_lower))
        ptr_prefixes = set(_POINTER_PREFIX_RE.findall(q_lower))

        provider = self._provider_getter()
        use_dense = self._ensure_tool_vectors(provider)
        query_vec: list[float] | None = None
        if use_dense:
            try:
                vecs = provider.embed([query])
                if vecs:
                    query_vec = vecs[0]
            except Exception as exc:
                logger.warning("ToolRouter embedding failed; falling back to keywords: %s", exc)
                query_vec = None

        scored: list[tuple[float, str]] = []
        any_kw_hit = False
        for tool in candidates:
            name = tool["function"]["name"]
            _, kw_set = _TOOL_PROFILES.get(name, (name, frozenset()))
            hits = len(q_tokens & kw_set)
            if name == "calculate" and is_arith:
                hits += 3
            for prefix in ptr_prefixes:
                if name in _POINTER_TYPE_BOOST.get(prefix, ()):
                    hits += 2
            if hits > 0:
                any_kw_hit = True
            kw_score = min(1.0, hits / 2.0)

            dense_score = 0.0
            if query_vec is not None and name in self._tool_vectors:
                dense_score = max(0.0, _cosine_similarity(query_vec, self._tool_vectors[name]))

            total = (0.65 * dense_score + 0.35 * kw_score) if query_vec is not None else kw_score
            scored.append((total, name))

        # With embeddings off and zero keyword hits, fall back to full tool list for safety.
        if query_vec is None and not any_kw_hit:
            return list(self._tools)

        scored.sort(key=lambda item: item[0], reverse=True)
        chosen = set(self._pinned) | {name for _, name in scored[: self.top_k]}
        selected = [t for t in self._tools if t["function"]["name"] in chosen]
        logger.info(
            "ToolRouter selected %d/%d tools (dense=%s): %s",
            len(selected),
            len(self._tools),
            query_vec is not None,
            [t["function"]["name"] for t in selected],
        )
        return selected

    def _ensure_tool_vectors(self, provider: EmbeddingProvider) -> bool:
        if not getattr(provider, "enabled", False):
            return False
        key = (provider.name, provider.model_name)
        if self._cache_key == key and self._tool_vectors:
            return True
        names: list[str] = []
        texts: list[str] = []
        for tool in self._tools:
            name = tool["function"]["name"]
            if name in self._pinned:
                continue
            profile_text, _ = _TOOL_PROFILES.get(
                name, (tool["function"].get("description", name), frozenset())
            )
            names.append(name)
            texts.append(f"{name.replace('_', ' ')}: {profile_text}")
        try:
            vectors = provider.embed(texts)
        except Exception as exc:
            logger.warning("ToolRouter failed to embed tool profiles: %s", exc)
            return False
        if len(vectors) != len(names):
            return False
        self._tool_vectors = dict(zip(names, vectors, strict=True))
        self._cache_key = key
        return True
