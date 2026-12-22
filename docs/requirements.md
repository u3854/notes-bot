# Notes-Bot Requirements

## 1. Product Philosophy & Non-Goals
- **User-driven notekeeper:** Short, purposeful interactions focused on persisting, organizing, and retrieving information the user cares about.
- **Not a chatbot or coding agent:** Does not hold open-ended conversations or perform heavy project/repository work.
- **No mundane conversation persistence:** Ephemeral turn context is never saved into the Library.
- **Minimal background behavior:** No autonomous LLM loops. Background execution is strictly a deterministic scheduler for Reminders and recurring-event closure/reschedule prompts.
- **Light utility capability:** May perform calculations and answer quick lookups (e.g., an `ffmpeg` command) alongside stored note retrieval.

## 2. Core Domain Model (4 Primitives)

1. **Library**
   - **Shelf:** Top-level user-defined category (e.g., `work`, `hobby`, `mtech`). Mutable only by explicit user action; **agent-immutable** (agent can only propose a new Shelf when the `suggest_new_shelf` toggle is enabled).
   - **Book:** Curated collection of **pointers** referencing Pages. The only structural container the agent has freedom to propose/add to (with user approval or explicit command). Cross-shelf Page references are allowed only explicitly and display their canonical origin shelf.
   - **Page:** Atomic note (knowledge, meeting note, project idea, command snippet, "might need later" item). Every Page has **exactly one** canonical Shelf (`shelf_id`).
2. **Calendar**
   - Stores one-off and recurring **Events**.
   - **User-input driven only** (no `.ics` import).
   - **No inherent reminder behavior.**
   - Recurring event occurrences track closure/reschedule status and emit deterministic closure prompts.
3. **To-dos**
   - 4th first-class entity type for actionable items (`open`, `done`, `cancelled`), optional `due_at`, optional canonical `shelf_id`, tags, and notes.
4. **Reminders**
   - Independent scheduler (one-off or periodic).
   - Can point to 0..N targets of any entity type (Events, To-dos, Pages, Books, Shelves) plus standalone message text.

*Out of scope as a dedicated feature:* Special system-level user preference storage/injection (preferences can simply be stored explicitly as a Page if desired).

## 3. Readable Pointers
Every primary entity has an immutable internal UUID and a unique typed, scoped, human- and agent-readable pointer displayed in the UI and used in tool calls/prompts:

- `shelf:<slug>` (e.g., `shelf:work`)
- `book:<shelf-slug>/<slug>` (e.g., `book:work/media-tools`)
- `page:<shelf-slug>/<slug>` (e.g., `page:work/ffmpeg-embed-cover`)
- `event:<YYYY-MM-DD>/<slug>` (e.g., `event:2026-12-23/dentist-visit`)
- `todo:<scope>/<slug>` (e.g., `todo:work/send-q4-report` or `todo:inbox/buy-milk`)
- `rem:<YYYY-MM-DD>/<slug>` (e.g., `rem:2026-12-23/morning-check`)

Renames and moves preserve integrity via a `pointer_aliases` table mapping old pointers to the immutable entity UUID.

## 4. Capture Agency & Suggestion Toggles
- Default to **explicit commands** (`"remember this"`, `"remind me..."`, etc.).
- Proactive agent suggestions are **individually toggleable**:
  - `suggest_save_note`
  - `suggest_new_book`
  - `suggest_new_shelf`
- Disabled suggestion types are enforced both in the system prompt and **structurally** by removing them from the dynamic JSON response schema enum (plus server-side validation defense-in-depth).
- Library writes (`Pages` and `Books`) route through the **`UpsertAgent` sub-agent** (search-before-write):
  - Pre-searches closely related items on the same Shelf before deciding (`create_new`, `update_existing`, `ask_user`, `noop`).
  - Controlled by `upsert.auto_update_existing` (default `false` — conservative: asks user before updating overlapping items; set `true` for autonomous updates).
  - See [architecture.md](architecture.md) for the full flow and agent breakdown.

## 5. Retrieval
Hybrid retrieval across persisted entities combining:
- **Keyword search** (`SQLite FTS5` BM25)
- **Dense embeddings** (`sqlite-vec` cosine similarity), supporting both:
  - In-process local ONNX (`fastembed`) — default/preferred local option
  - OpenAI-compatible `/v1/embeddings` HTTP endpoint (e.g., `llama-server --embeddings` or cloud API)
  - Graceful FTS5-only fallback when disabled or unavailable
- **Reciprocal Rank Fusion (RRF)** merging keyword + semantic rankings
- **Metadata filters:** entity type, shelf, tags
- **Temporal filters:** date range (`after`, `before`)

## 6. Agent Response Contract
Every interaction turn responds with a fixed JSON schema matching the UI (no free-flowing text outside the schema):
- `response`: concise natural-English reply.
- `prompt` *(optional)*: structured decision/approval card with explicit `kind`, `message`, `options`, and `payload`.
- `output`: typed list of structured content cards (`page_card`, `book_card`, `event_card`, `todo_card`, `reminder_card`, `entity_list`, `calculation_result`, `command_snippet`).

## 7. Architecture & Platform Scope
- **Phase 1–4 (now):** Decoupled local core service (Python 3.12 + `uv` + FastAPI + Pydantic v2 + SQLite WAL), talking to local `llama-server` (OpenAI-compatible API) with a pluggable adapter for cloud APIs.
- **Phase 5 (next):** Native macOS SwiftUI client built via SwiftPM/`swiftc` (mirroring the `local-transcribe` pattern) communicating over localhost HTTP/SSE.
- **Future scope:** Windows and Android clients + optional cloud sync. Every primary table includes `id` (UUID), `created_at`, `updated_at`, `deleted_at` (soft-delete tombstone), and `version`.
