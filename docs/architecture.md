# Notes-Bot Architecture & Agent Flow

## 1. General End-to-End Flow

```mermaid
flowchart TD
    USER["User / Client UI\n(macOS now; Windows / Android later)"]
    API["FastAPI Local Core\n(127.0.0.1:7420)"]
    MAIN["Main Agent\n(AgentOrchestrator)"]
    TOOLS["ToolDispatcher\n(allow-listed tools)"]
    UPSERT["UpsertAgent Sub-Agent\n(search-before-write)"]
    SEARCH["Hybrid SearchIndex\n(FTS5 + fastembed/HTTP + RRF)"]
    SVC["NotesService + Repositories"]
    DB[("SQLite WAL\nnotes.db")]
    SCHED["Deterministic Scheduler\n(0 LLM calls)"]
    SSE["SSE EventHub\n/api/v1/events/stream"]

    USER -- "POST /api/v1/turn" --> API
    API --> MAIN
    MAIN -- "tool loop (no json_schema)" --> TOOLS
    TOOLS -- "upsert_page / upsert_book" --> UPSERT
    UPSERT -- "1. exact check + hybrid pre-search" --> SEARCH
    UPSERT -- "2. fast path OR 1-shot decision" --> SVC
    TOOLS -- "search / get / event / todo / rem / calc" --> SVC
    SEARCH --> DB
    SVC --> DB
    MAIN -- "final formatting pass\n(json_schema, no tools)\n+ deterministic card backfill" --> API
    API -- "Fixed JSON:\n{response, prompt, output}" --> USER

    SCHED -- "timestamp sweep" --> DB
    SCHED -- "pending_prompts" --> SSE
    SSE -- "real-time push" --> USER
```

### Turn Lifecycle
1. **Two-phase `llama-server` compatibility:** `llama-server` forbids sending `tools` and `response_format: json_schema` in the same request.
   - **Phase A (Tool Loop):** Sends `tools` only (`json_schema=None`). Stops once the model produces no tool calls (or hits `MAX_TOOL_ITERATIONS = 5`).
   - **Phase B (Lean Formatting Pass):** If Phase A didn't already return valid schema JSON, sends only `{user_request, tool_results, draft_reply, allowed_prompt_kinds}` with `tools=None` and the dynamic `json_schema` (keeping requests well inside a 4,096-token Gemma 4 context window).
2. **Ephemeral context:** Only the last `max_ephemeral_turns` (default `2`) user/assistant exchanges live in RAM (`AgentOrchestrator._history`) using compact summaries + pointers. Nothing from conversation history is ever persisted to SQLite or the Library.
3. **Minimal `response`, rich `output`:** `response` is constrained (`max_length=120`) to a brief status phrase (e.g., `"Saved."`, `"Found 1 note."`). All retrieved/created items appear as typed cards in `output`, with deterministic backfill if the model omits them.
4. **Dynamic suggestion toggles:** Disabled `suggest_*` prompt kinds are removed from the JSON schema enum sent to the LLM *and* stripped server-side if emitted anyway.

---

## 2. Agents

### 1) Main Agent — `AgentOrchestrator`
- **File:** `core/notes_core/agent/orchestrator.py`
- **Role:** Primary user-facing router for short, purposeful turns.
- **Responsibilities:**
  - Interprets explicit user intent (retrieve, upsert note/book, create event/todo/reminder, calculate).
  - Delegates Library page/book writes to `UpsertAgent` via `upsert_page` / `upsert_book` (never creates/deletes Shelves — no shelf-write tool exists).
  - Enforces minimal `response`, `prompt` toggle filtering, and deterministic `output` card / `confirm_action` prompt backfill.
- **Context:** Ephemeral RAM deque (`max_ephemeral_turns = 2`).

### 2) Upsert Agent (Sub-Agent) — `UpsertAgent`
- **File:** `core/notes_core/agent/upsert_agent.py`
- **Role:** Dedicated **search-before-write** sub-agent for Library `Pages` and `Books`. Guarantees the agent always checks for closely related items before creating or modifying notes/books.
- **Execution flow:**
  1. **Explicit target shortcut:** If `target_pointer` is explicitly supplied for a Page update, update directly.
  2. **Deterministic exact-match check (0 LLM tokens):** Exact normalized duplicates return `noop` (`already_existed: true`) with no new row.
  3. **Deterministic hybrid pre-search (0 LLM tokens):** Runs `SearchIndex` (`FTS5` + dense embeddings + RRF) scoped to the target Shelf (`limit = upsert.related_limit`, default `5`).
  4. **Zero-related fast path (0 LLM tokens):** If nothing closely related exists on the Shelf, immediately executes `create_new`.
  5. **1-shot decision call (tiny schema, no tools, no history):** When closely related items exist, invokes the LLM once with `{entity_kind, candidate, related_items}` and `UpsertDecision` schema:
     - `create_new`: candidate is distinct → create fresh entity.
     - `update_existing`: candidate updates/replaces an existing item (validated to be in `related_items`).
     - `ask_user`: ambiguous overlap → emit `confirm_action` prompt (*Update existing / Save new copy / Cancel*).
     - `noop`: already covered by existing item.
- **Policy toggle (`settings.upsert.auto_update_existing`):**
  - **`false` (default — conservative):** Code deterministically downgrades any `update_existing` decision to `ask_user`, guaranteeing existing notes/books are never silently overwritten.
  - **`true` (autonomous):** Allows `UpsertAgent` to apply `update_existing` directly when it determines a high-confidence match.
  - Configurable via `PATCH /api/v1/settings`:
    ```json
    {"upsert": {"auto_update_existing": false, "related_limit": 5}}
    ```
- **Hallucination guardrail:** Any `target_pointer` returned by `UpsertAgent` must appear verbatim in the pre-searched `related_items` map; invalid JSON falls back safely to `ask_user`.

---

## 3. Non-Agent Deterministic Components
- **Pointer Resolver (`core/notes_core/pointers.py`):** Maps typed readable pointers (`shelf:`, `book:`, `page:`, `event:`, `todo:`, `rem:`) ↔ immutable UUIDs, preserving links across renames/moves via `pointer_aliases`.
- **Hybrid Retrieval (`core/notes_core/retrieval/`):** `FTS5` BM25 + dense vectors (`fastembed` local ONNX default, optional OpenAI-compatible `/v1/embeddings`, or `none` fallback) fused with Reciprocal Rank Fusion (RRF) + metadata/temporal filters.
- **Deterministic Scheduler (`core/notes_core/scheduler.py`):** Zero-LLM background loop sweeping due `reminders` and recurring `event_occurrences`, writing `pending_prompts`, and publishing over SSE (`EventHub`).
- **Safe Calculator (`core/notes_core/agent/tools.py`):** AST-based arithmetic evaluator (no `eval()`).

---

## 4. Configuration Defaults (Local Gemma 4, 4K Context)
Defined in `core/notes_core/config.py`:
- **LLM (`OpenAICompatibleProvider`):** `temperature: 1.0`, `top_p: 0.95`, `top_k: 64`, `reasoning_effort: "none"`, `reasoning_budget: 512`, `timeout_seconds: 180.0`, `use_chat_template_kwargs: true`.
- **Embeddings:** `provider: "fastembed"` (`BAAI/bge-small-en-v1.5`, 384-dim).
- **Upsert:** `auto_update_existing: false` (conservative), `related_limit: 5`.
- **Suggestions:** `suggest_save_note`, `suggest_new_book`, `suggest_new_shelf` individually toggleable.
