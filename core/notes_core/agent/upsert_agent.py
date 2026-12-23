"""UpsertAgent sub-agent: enforces search-before-write for Library Pages and Books."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from notes_core.agent.providers import LLMProvider
from notes_core.retrieval.search import token_jaccard_similarity
from notes_core.service import NotesService

logger = logging.getLogger(__name__)

UpsertAction = Literal["create_new", "update_existing", "ask_user", "noop"]


class UpsertDecision(BaseModel):
    """Compact JSON schema emitted by the UpsertAgent sub-agent."""

    action: UpsertAction = Field(
        description=(
            "create_new (distinct item), update_existing (same item to update/merge), "
            "ask_user (ambiguous overlap — user must decide), or noop (already covered)."
        )
    )
    target_pointer: str | None = Field(
        default=None,
        description="Pointer from related_items when action is update_existing, ask_user, or noop.",
    )
    merged_title: str | None = Field(
        default=None,
        description="Optional updated title when action='update_existing'.",
    )
    merged_body: str | None = Field(
        default=None,
        description="Optional updated/merged content when action='update_existing'.",
    )
    reason: str = Field(
        default="",
        max_length=120,
        description="Ultra-brief explanation (≤12 words).",
    )


def _upsert_system_prompt(auto_update: bool) -> str:
    policy = (
        "Autonomous mode: you may choose update_existing when clearly the same note/book."
        if auto_update
        else "Conservative mode: prefer ask_user when overlap exists; never silently overwrite."
    )
    return (
        "You are UpsertAgent, a focused sub-agent deciding how to persist ONE candidate item "
        "given closely related existing items on the same shelf.\n"
        f"{policy}\n"
        "Library rules:\n"
        "- Same-topic pages are allowed on different shelves (related_items are already "
        "scoped to the target shelf).\n"
        "- Within one shelf, keep ONE canonical page per topic; Books are pointer lists, "
        "so reuse page pointers across books instead of duplicating pages.\n"
        "Decision rules:\n"
        "- Only reference a target_pointer that appears verbatim in related_items.\n"
        "- Choose create_new if the candidate is genuinely distinct from related_items.\n"
        "- Choose noop if related_items already completely covers the candidate.\n"
        "- Choose update_existing only if it clearly updates/replaces the same topic/note.\n"
        "- Choose ask_user whenever there is partial overlap or doubt.\n"
        "Respond strictly with JSON matching the schema."
    )


class UpsertAgent:
    """Sub-agent invoked by the main agent before creating/updating Pages or Books."""

    def __init__(
        self,
        service: NotesService,
        provider_getter: Callable[[], LLMProvider],
    ) -> None:
        self.service = service
        self._provider_getter = provider_getter

    async def upsert_page(
        self,
        *,
        shelf: str,
        title: str,
        body: str,
        tags: list[str] | None = None,
        target_pointer: str | None = None,
        allow_duplicate: bool = False,
        trace_entries: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        def _trace(
            tool: str,
            arguments: dict[str, Any],
            *,
            ok: bool = True,
            action: str | None = None,
            summary: str = "",
            duration_ms: int = 0,
            input_tokens: int | None = None,
            output_tokens: int | None = None,
        ) -> None:
            if trace_entries is not None:
                trace_entries.append(
                    {
                        "agent_id": "upsert",
                        "tool": tool,
                        "arguments": arguments,
                        "ok": ok,
                        "action": action,
                        "summary": summary,
                        "duration_ms": duration_ms,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                    }
                )

        # 1. Explicit target pointer update bypasses ambiguity search
        if target_pointer:
            page = self.service.update_page(
                target_pointer, title=title, body=body, tags=tags, shelf=shelf
            )
            return {"ok": True, "action": "update_existing", "result": page.model_dump()}

        settings = self.service.get_settings()
        auto_update = settings.upsert.auto_update_existing
        related_limit = settings.upsert.related_limit
        sim_threshold = settings.upsert.similarity_block_threshold
        kw_threshold = settings.upsert.keyword_overlap_threshold

        # 2. Fast path: exact duplicate check (0 LLM tokens)
        existing, is_exact = self.service.library.find_duplicate_page(shelf, title, body)
        if existing is not None and is_exact:
            return {
                "ok": True,
                "action": "noop",
                "already_existed": True,
                "result": existing.model_dump(),
            }

        # 3. User explicitly confirmed saving a separate copy
        if allow_duplicate:
            page = self.service.create_page(shelf=shelf, title=title, body=body, tags=tags)
            return {"ok": True, "action": "create_new", "result": page.model_dump()}

        # 4. Fast path: exact normalized body match under a different title (0 LLM tokens)
        body_match = self.service.library.find_duplicate_page_by_body(shelf, body)
        if body_match is not None:
            _trace(
                "hard_block",
                {"shelf": shelf, "title": title},
                ok=False,
                action="exact_body",
                summary=f"conflict: {body_match.pointer}",
            )
            return {
                "ok": False,
                "action": "ask_user",
                "conflict": True,
                "blocked_by": "exact_body",
                "entity_kind": "page",
                "existing_pointer": body_match.pointer,
                "existing_title": body_match.title,
                "existing_body": body_match.body[:400],
                "related_pointers": [body_match.pointer],
                "candidate": {"shelf": shelf, "title": title, "body": body, "tags": tags or []},
                "error": (
                    f"A page with identical content already exists at {body_match.pointer} "
                    f"('{body_match.title}'). Update it or save a new copy?"
                ),
            }

        # 5. Deterministic hybrid pre-search for closely related Pages on the same shelf
        candidate_text = f"{title} {body}".strip()
        t_search = time.perf_counter()
        related_hits = self.service.search(
            candidate_text,
            entity_types=["page"],
            shelf=shelf,
            limit=related_limit,
        )
        search_ms = int((time.perf_counter() - t_search) * 1000)
        related_map: dict[str, dict[str, Any]] = {}
        if existing is not None:
            kw_overlap = round(
                token_jaccard_similarity(candidate_text, f"{existing.title} {existing.body}"), 4
            )
            related_map[existing.pointer] = {
                "pointer": existing.pointer,
                "title": existing.title,
                "snippet": existing.body[:400],
                "match": "same_title_or_slug",
                "vector_score": None,
                "keyword_overlap": kw_overlap,
            }
        for hit in related_hits:
            full_page = self.service.library.get_page(hit.pointer)
            kw_overlap = round(
                token_jaccard_similarity(candidate_text, f"{full_page.title} {full_page.body}"),
                4,
            )
            if hit.pointer in related_map:
                related_map[hit.pointer]["vector_score"] = hit.vector_score
                related_map[hit.pointer]["keyword_overlap"] = max(
                    related_map[hit.pointer]["keyword_overlap"], kw_overlap
                )
            else:
                related_map[hit.pointer] = {
                    "pointer": hit.pointer,
                    "title": hit.title,
                    "snippet": hit.snippet,
                    "match": "+".join(hit.matched_by) or "related",
                    "vector_score": hit.vector_score,
                    "keyword_overlap": kw_overlap,
                }

        _trace(
            "search_related",
            {"entity_type": "page", "shelf": shelf, "limit": related_limit},
            ok=True,
            summary=f"{len(related_map)} related item(s)",
            duration_ms=search_ms,
        )

        # 6. Fast path: nothing closely related -> create immediately (0 LLM tokens)
        if not related_map:
            page = self.service.create_page(shelf=shelf, title=title, body=body, tags=tags)
            return {"ok": True, "action": "create_new", "result": page.model_dump()}

        # 7. Focused 1-shot LLM decision over {candidate, related_items}
        t_decide = time.perf_counter()
        decision, in_tok, out_tok = await self._decide_with_usage(
            entity_kind="page",
            candidate={"shelf": shelf, "title": title, "body": body, "tags": tags or []},
            related_items=list(related_map.values()),
            auto_update=auto_update,
        )
        _trace(
            "decide",
            {"entity_kind": "page", "related_count": len(related_map)},
            ok=True,
            action=decision.action,
            summary=decision.target_pointer or decision.reason,
            duration_ms=int((time.perf_counter() - t_decide) * 1000),
            input_tokens=in_tok,
            output_tokens=out_tok,
        )
        logger.info("UpsertAgent(page) decision: %s", decision.model_dump())

        # Enforce valid target_pointer when referencing an existing item
        valid_target = (
            decision.target_pointer
            if decision.target_pointer in related_map
            else next(iter(related_map))
        )

        # Conservative guardrail enforced deterministically in code
        action = decision.action
        blocked_by: str | None = None
        block_reason: str | None = None

        if action == "update_existing" and not auto_update:
            action = "ask_user"
            blocked_by = "conservative_mode"

        # Hard deterministic similarity block on create_new
        if action == "create_new":
            blocker = _find_hard_blocker(
                related_map,
                sim_threshold=sim_threshold,
                kw_threshold=kw_threshold,
            )
            if blocker is not None:
                blocker_ptr, blocker_reason_code, blocker_msg = blocker
                valid_target = blocker_ptr
                action = "ask_user"
                blocked_by = blocker_reason_code
                block_reason = blocker_msg
                _trace(
                    "hard_block",
                    {"entity_kind": "page", "target": blocker_ptr},
                    ok=False,
                    action=blocker_reason_code,
                    summary=f"conflict: {blocker_ptr}",
                )
                logger.info(
                    "UpsertAgent(page) hard-blocked create_new (%s): %s",
                    blocker_reason_code,
                    blocker_msg,
                )

        if action == "noop":
            kept = self.service.library.get_page(valid_target)
            return {
                "ok": True,
                "action": "noop",
                "already_existed": True,
                "result": kept.model_dump(),
            }

        if action == "create_new":
            page = self.service.create_page(shelf=shelf, title=title, body=body, tags=tags)
            return {"ok": True, "action": "create_new", "result": page.model_dump()}

        if action == "update_existing":
            updated = self.service.update_page(
                valid_target,
                title=decision.merged_title or title,
                body=decision.merged_body or body,
                tags=tags,
            )
            return {"ok": True, "action": "update_existing", "result": updated.model_dump()}

        # action == "ask_user"
        ref = related_map[valid_target]
        candidate_payload: dict[str, Any] = {
            "shelf": shelf,
            "title": title,
            "body": body,
            "tags": tags or [],
        }
        if decision.merged_title:
            candidate_payload["merged_title"] = decision.merged_title
        if decision.merged_body:
            candidate_payload["merged_body"] = decision.merged_body
        return {
            "ok": False,
            "action": "ask_user",
            "conflict": True,
            "blocked_by": blocked_by,
            "entity_kind": "page",
            "existing_pointer": valid_target,
            "existing_title": ref["title"],
            "existing_body": ref["snippet"],
            "related_pointers": list(related_map.keys()),
            "candidate": candidate_payload,
            "error": block_reason
            or decision.reason
            or (
                f"Closely related page '{ref['title']}' already exists at {valid_target}. "
                "Update it or save a new copy?"
            ),
        }

    async def upsert_book(
        self,
        *,
        shelf: str,
        title: str,
        description: str = "",
        initial_pages: list[str] | None = None,
        allow_cross_shelf: bool = False,
        allow_duplicate: bool = False,
        trace_entries: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        def _trace(
            tool: str,
            arguments: dict[str, Any],
            *,
            ok: bool = True,
            action: str | None = None,
            summary: str = "",
            duration_ms: int = 0,
            input_tokens: int | None = None,
            output_tokens: int | None = None,
        ) -> None:
            if trace_entries is not None:
                trace_entries.append(
                    {
                        "agent_id": "upsert",
                        "tool": tool,
                        "arguments": arguments,
                        "ok": ok,
                        "action": action,
                        "summary": summary,
                        "duration_ms": duration_ms,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                    }
                )

        settings = self.service.get_settings()
        auto_update = settings.upsert.auto_update_existing
        related_limit = settings.upsert.related_limit
        sim_threshold = settings.upsert.similarity_block_threshold
        kw_threshold = settings.upsert.keyword_overlap_threshold

        existing_books = self.service.library.list_books(shelf=shelf)
        norm_title = " ".join(title.strip().lower().split())

        # Fast path: exact matching book on the same shelf
        for b in existing_books:
            if " ".join(b.title.strip().lower().split()) == norm_title:
                if initial_pages:
                    if not auto_update and not allow_duplicate:
                        return {
                            "ok": False,
                            "action": "ask_user",
                            "conflict": True,
                            "entity_kind": "book",
                            "existing_pointer": b.pointer,
                            "existing_title": b.title,
                            "related_pointers": [b.pointer],
                            "candidate": {
                                "shelf": shelf,
                                "title": title,
                                "description": description,
                                "initial_pages": initial_pages,
                            },
                            "error": (
                                f"Book '{b.title}' already exists at {b.pointer}. "
                                "Link pages to it or create a new book?"
                            ),
                        }
                    for page_ptr in initial_pages:
                        b = self.service.add_page_to_book(
                            b.pointer,
                            page_ptr,
                            added_by="agent_approved",
                            allow_cross_shelf=allow_cross_shelf,
                        )
                    return {"ok": True, "action": "update_existing", "result": b.model_dump()}
                return {
                    "ok": True,
                    "action": "noop",
                    "already_existed": True,
                    "result": b.model_dump(),
                }

        if allow_duplicate:
            book = self.service.create_book(
                shelf=shelf,
                title=title,
                description=description,
                created_by="agent_approved",
                initial_pages=initial_pages,
                allow_cross_shelf=allow_cross_shelf,
            )
            return {"ok": True, "action": "create_new", "result": book.model_dump()}

        # Pre-search related books on the same shelf
        candidate_text = f"{title} {description}".strip()
        t_search = time.perf_counter()
        related_hits = self.service.search(
            candidate_text,
            entity_types=["book"],
            shelf=shelf,
            limit=related_limit,
        )
        search_ms = int((time.perf_counter() - t_search) * 1000)
        related_map: dict[str, dict[str, Any]] = {}
        for hit in related_hits:
            full_book = self.service.library.get_book(hit.pointer)
            kw_overlap = round(
                token_jaccard_similarity(
                    candidate_text, f"{full_book.title} {full_book.description}"
                ),
                4,
            )
            related_map[hit.pointer] = {
                "pointer": hit.pointer,
                "title": hit.title,
                "snippet": hit.snippet,
                "match": "+".join(hit.matched_by) or "related",
                "vector_score": hit.vector_score,
                "keyword_overlap": kw_overlap,
            }

        _trace(
            "search_related",
            {"entity_type": "book", "shelf": shelf, "limit": related_limit},
            ok=True,
            summary=f"{len(related_map)} related item(s)",
            duration_ms=search_ms,
        )

        if not related_map:
            book = self.service.create_book(
                shelf=shelf,
                title=title,
                description=description,
                created_by="agent_approved",
                initial_pages=initial_pages,
                allow_cross_shelf=allow_cross_shelf,
            )
            return {"ok": True, "action": "create_new", "result": book.model_dump()}

        t_decide = time.perf_counter()
        decision, in_tok, out_tok = await self._decide_with_usage(
            entity_kind="book",
            candidate={
                "shelf": shelf,
                "title": title,
                "description": description,
                "initial_pages": initial_pages or [],
            },
            related_items=list(related_map.values()),
            auto_update=auto_update,
        )
        _trace(
            "decide",
            {"entity_kind": "book", "related_count": len(related_map)},
            ok=True,
            action=decision.action,
            summary=decision.target_pointer or decision.reason,
            duration_ms=int((time.perf_counter() - t_decide) * 1000),
            input_tokens=in_tok,
            output_tokens=out_tok,
        )
        logger.info("UpsertAgent(book) decision: %s", decision.model_dump())

        valid_target = (
            decision.target_pointer
            if decision.target_pointer in related_map
            else next(iter(related_map))
        )
        action = decision.action
        blocked_by: str | None = None
        block_reason: str | None = None
        if action == "update_existing" and not auto_update:
            action = "ask_user"
            blocked_by = "conservative_mode"

        if action == "create_new":
            blocker = _find_hard_blocker(
                related_map,
                sim_threshold=sim_threshold,
                kw_threshold=kw_threshold,
            )
            if blocker is not None:
                blocker_ptr, blocker_reason_code, blocker_msg = blocker
                valid_target = blocker_ptr
                action = "ask_user"
                blocked_by = blocker_reason_code
                block_reason = blocker_msg
                _trace(
                    "hard_block",
                    {"entity_kind": "book", "target": blocker_ptr},
                    ok=False,
                    action=blocker_reason_code,
                    summary=f"conflict: {blocker_ptr}",
                )
                logger.info(
                    "UpsertAgent(book) hard-blocked create_new (%s): %s",
                    blocker_reason_code,
                    blocker_msg,
                )

        if action == "noop":
            kept = self.service.library.get_book(valid_target)
            return {
                "ok": True,
                "action": "noop",
                "already_existed": True,
                "result": kept.model_dump(),
            }

        if action == "create_new":
            book = self.service.create_book(
                shelf=shelf,
                title=title,
                description=description,
                created_by="agent_approved",
                initial_pages=initial_pages,
                allow_cross_shelf=allow_cross_shelf,
            )
            return {"ok": True, "action": "create_new", "result": book.model_dump()}

        if action == "update_existing":
            book = self.service.library.get_book(valid_target)
            for page_ptr in initial_pages or []:
                book = self.service.add_page_to_book(
                    book.pointer,
                    page_ptr,
                    added_by="agent_approved",
                    allow_cross_shelf=allow_cross_shelf,
                )
            return {"ok": True, "action": "update_existing", "result": book.model_dump()}

        ref = related_map[valid_target]
        return {
            "ok": False,
            "action": "ask_user",
            "conflict": True,
            "blocked_by": blocked_by,
            "entity_kind": "book",
            "existing_pointer": valid_target,
            "existing_title": ref["title"],
            "related_pointers": list(related_map.keys()),
            "candidate": {
                "shelf": shelf,
                "title": title,
                "description": description,
                "initial_pages": initial_pages or [],
                "allow_cross_shelf": allow_cross_shelf,
            },
            "error": block_reason
            or decision.reason
            or (
                f"Closely related book '{ref['title']}' already exists at {valid_target}. "
                "Update it or create a new book?"
            ),
        }

    async def _decide_with_usage(
        self,
        *,
        entity_kind: Literal["page", "book"],
        candidate: dict[str, Any],
        related_items: list[dict[str, Any]],
        auto_update: bool,
    ) -> tuple[UpsertDecision, int | None, int | None]:
        provider = self._provider_getter()
        messages = [
            {"role": "system", "content": _upsert_system_prompt(auto_update)},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "entity_kind": entity_kind,
                        "candidate": candidate,
                        "related_items": related_items,
                    }
                ),
            },
        ]
        completion = await provider.complete(
            messages,
            tools=None,
            json_schema=UpsertDecision.model_json_schema(),
        )
        raw = (completion.content or "").strip()
        if raw.startswith("```"):
            lines = raw.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            raw = "\n".join(lines).strip()
        try:
            decision = UpsertDecision.model_validate_json(raw)
        except ValidationError:
            logger.warning("UpsertAgent returned invalid JSON (%r); falling back to ask_user.", raw)
            decision = UpsertDecision(
                action="ask_user",
                target_pointer=related_items[0]["pointer"],
                reason="Found closely related item; confirm whether to update or save new.",
            )
        return decision, completion.input_tokens, completion.output_tokens

    async def _decide(
        self,
        *,
        entity_kind: Literal["page", "book"],
        candidate: dict[str, Any],
        related_items: list[dict[str, Any]],
        auto_update: bool,
    ) -> UpsertDecision:
        decision, _, _ = await self._decide_with_usage(
            entity_kind=entity_kind,
            candidate=candidate,
            related_items=related_items,
            auto_update=auto_update,
        )
        return decision


def _find_hard_blocker(
    related_map: dict[str, dict[str, Any]],
    *,
    sim_threshold: float,
    kw_threshold: float,
) -> tuple[str, str, str] | None:
    """Return (pointer, reason_code, message) if any match exceeds hard duplicate thresholds."""
    for ptr, info in related_map.items():
        if info.get("match") == "same_title_or_slug":
            return (
                ptr,
                "same_title_or_slug",
                f"A matching title/slug already exists at {ptr} ('{info['title']}'). "
                "Update it or save a new copy?",
            )
    best_vec: tuple[float, str, dict[str, Any]] | None = None
    best_kw: tuple[float, str, dict[str, Any]] | None = None
    for ptr, info in related_map.items():
        vscore = info.get("vector_score")
        if isinstance(vscore, (int, float)) and vscore >= sim_threshold:
            if best_vec is None or vscore > best_vec[0]:
                best_vec = (float(vscore), ptr, info)
        kscore = info.get("keyword_overlap")
        if isinstance(kscore, (int, float)) and kscore >= kw_threshold:
            if best_kw is None or kscore > best_kw[0]:
                best_kw = (float(kscore), ptr, info)
    if best_vec is not None:
        score, ptr, info = best_vec
        return (
            ptr,
            "vector_similarity",
            f"Very similar item already exists at {ptr} ('{info['title']}', "
            f"similarity {score:.2f}). Update it or save a new copy?",
        )
    if best_kw is not None:
        score, ptr, info = best_kw
        return (
            ptr,
            "keyword_overlap",
            f"Very similar item already exists at {ptr} ('{info['title']}', "
            f"keyword overlap {score:.2f}). Update it or save a new copy?",
        )
    return None
