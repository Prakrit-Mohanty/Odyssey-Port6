# SmartDoc — How It Works

SmartDoc is a hierarchical RAG document Q&A assistant with a personalized,
role-based HR layer on top. It answers questions grounded in ingested PDFs
(with citations), self-corrects when retrieval is weak, and — for logged-in
personas — also answers questions about their own leave, role, and salary
from a durable employee record store, with RBAC gating who can see what.

## 1. High-level architecture

```mermaid
flowchart TB
    subgraph UI["Streamlit UI (app.py)"]
        Login[Login form]
        Chat[Chat tab]
        Prompts[Suggested Prompts tab]
        History[History tab]
        Upload[PDF upload / view / download]
        Scope[Document scope selector]
    end

    UI -->|Bearer JWT| API["FastAPI (api.py)"]

    API -->|"/auth/login"| Auth[src/auth.py]
    API -->|"/query"| Router[src/query_router.py classify_query]
    API -->|"/history"| ChatHistory[src/chat_history.py]

    Router -->|category=general| TemporalQuery[Temporal: AnswerQueryWorkflow]
    Router -->|category=leave/role_info/salary| Personal[answer_personal_query]

    Personal --> EmployeeStore[src/employee_store.py]
    Personal -->|best-effort merge| Retriever[src/retriever.py hierarchical_retrieve]
    EmployeeStore --> Postgres[(Postgres: smartdoc-postgres :5436)]

    TemporalQuery --> Retriever
    Retriever --> Chroma[(ChromaDB: documents / sections / chunks)]

    Upload -->|Temporal| TemporalIngest[Temporal: IngestDocumentWorkflow]
    TemporalIngest --> Chroma
    TemporalIngest --> RawPDFs[(data/raw_pdfs/)]

    ChatHistory --> Postgres
```

Two separate pieces of durable infrastructure, each dedicated to this
project and isolated from other local projects on the same machine:

- **Temporal** — dev server on port **7234** (UI on 8234), worker process
  running `temporal/worker.py`. Handles document ingestion and the
  self-correction query loop as workflows.
- **Postgres** — Docker container `smartdoc-postgres` on port **5436**.
  Holds employee profiles, leave/salary data, and persisted chat history.

## 2. Tech stack

| Layer | Choice | Why |
|---|---|---|
| Vector store | ChromaDB (persisted to `data/chroma_db/`) | 3 collections for the hierarchical cascade |
| Embeddings | OpenAI `text-embedding-3-small` | |
| Generation / grading / classification | OpenAI `gpt-4o-mini` | one model used for everything: answers, section summaries, self-correction grading, query classification |
| Orchestration | Temporal (dedicated dev server) | durable workflows for ingestion + the self-correction loop — retries, history, resumability for free |
| Employee data | Postgres (dedicated container) + SQLAlchemy | profiles, leave requests, chat history |
| Auth | PyJWT, HS256, demo password gate | simulated login, not a real IdP |
| API | FastAPI | JWT-protected `/query`, `/history`, `/auth/login` |
| UI | Streamlit | tabs, sidebar login, PDF upload/preview/download |
| PDF parsing | PyMuPDF (`pymupdf`) | |
| Chunking | `langchain-text-splitters` `RecursiveCharacterTextSplitter` | 700 chars / 120 overlap |

## 3. Directory structure

```
port6/
├── app.py                    # Streamlit UI
├── api.py                    # FastAPI app: /auth/login, /query, /history
├── requirements.txt
├── data/
│   ├── raw_pdfs/             # persisted copies of every ingested PDF (view/download)
│   ├── chroma_db/            # persisted Chroma collections
│   ├── temporal.db           # Temporal dev server's persistent history
│   └── seed_profiles.json    # demo persona seed data (Priya/Raj/HR Admin)
├── src/
│   ├── config.py             # all tunables: chunk size, k's, ports, RBAC limits, demo creds
│   ├── ingest.py             # parse PDF -> detect sections -> chunk+summarize -> store in Chroma
│   ├── ingest_client.py      # sync wrapper that starts IngestDocumentWorkflow
│   ├── retriever.py          # hierarchical_retrieve: doc -> section -> chunk cascade
│   ├── rag_chain.py          # prompt template, citation formatting, generate_answer
│   ├── self_correction.py    # grade_documents, rewrite_query, grade_generation
│   ├── query_client.py       # sync wrapper that starts AnswerQueryWorkflow
│   ├── query_router.py       # classify_query + RBAC table + personal-data answering
│   ├── employee_store.py     # Postgres models (Employee, LeaveRequest) + queries
│   ├── chat_history.py       # Postgres model (ChatMessage) + persisted history
│   └── auth.py               # JWT issue/verify + login() password check
└── temporal/
    ├── worker.py              # runs the Temporal worker (both workflows, all activities)
    ├── workflows.py           # IngestDocumentWorkflow, AnswerQueryWorkflow
    └── activities.py          # thin activity wrappers around src/ functions
```

## 4. Ingestion pipeline

Runs as `IngestDocumentWorkflow` (Temporal), one activity per stage so a
failure only re-runs that stage, not the whole pipeline:

1. **`parse_pdf_activity`** — PyMuPDF extracts text per page, then
   `detect_sections()` splits it into sections using a heading heuristic.
   Raises a non-retryable error if a PDF has no extractable text.
2. **`chunk_and_summarize_activity`** — for each section: prepend the
   section's title to its body text (see §4.1 for why), summarize it with
   an LLM call, and split it into ~700-char chunks
   (`RecursiveCharacterTextSplitter`, 120-char overlap). Then summarize the
   whole document from its section summaries.
3. **`store_document_activity`** — embeds and writes everything into three
   Chroma collections, keyed by a slugified `document_id`:
   - `documents` — one entry per PDF, embedding = document summary
   - `sections` — one entry per section, embedding = section summary,
     tagged with `document_id`
   - `chunks` — one entry per chunk, embedding = raw chunk text, tagged
     with `document_id` + `section_id`

   Re-ingesting the same filename deletes its old entries first (no
   duplicates).

The original PDF bytes are also saved to `data/raw_pdfs/<original filename>`
so the sidebar's "Ingested" list can offer a **Download** button and an
inline **Preview** (base64 `data:application/pdf` iframe) for anything
ingested through the UI.

### 4.1 Section-detection heuristic (and its failure modes)

`_is_strong_heading()` / `_is_weak_heading()` in `src/ingest.py` classify
each line while scanning a page:

- **Strong** signals (numbered headings like `5.1 X` or `5. X`, ALL-CAPS
  lines) always start a new section immediately.
- **Weak** signals (a short, mostly Title-Case line — the fallback for
  headings with no numbering) only start a new section once the *current*
  one has already accumulated at least `CHUNK_SIZE` (700) characters of
  body text.

That guard exists because table rows look exactly like headings to a naive
Title-Case check — "Employee ID", "Band", "Reporting Manager" are all
short, capitalized, 1–3 word lines. Without the accumulated-length guard, a
one-employee table gets shredded into a dozen disconnected, mis-titled
fragments (confirmed and fixed against a real HR records PDF during
development — see the section title also getting prepended into the
chunked/summarized text, fix #4.1b below).

A second, sharper bug was found in the *strong* pattern itself: the
numbered-heading regex originally allowed a fully optional dot
(`^\d+(\.\d+)*\.?\s+[A-Z]`), which also matches plain dates like
`"3 February 2023"` (digit, space, capitalized word — no period anywhere).
Since strong signals always split regardless of the length guard, dates
inside a personnel record were being treated as section boundaries,
slicing a field label off from its own value (e.g. cutting right after
"Date of Joining" before the actual date). Fixed by requiring a real
period in the numbering (`^\d+(?:\.\d+)+\.?\s+[A-Z]` or `^\d+\.\s+[A-Z]`).

**4.1b — title text must be in the embedded content.** Even with correct
section boundaries, the section *title* (often the only place a person's
name appears) was never included in the text that got chunked or
summarized — only the body was. `chunk_and_summarize()` now prepends
`f"{section['title']}\n{section['text']}"` before summarizing/splitting,
so a query like "what band is Priya in" has an actual "Priya" token to
match against in the embedding space.

## 5. Retrieval — the hierarchical cascade

`hierarchical_retrieve()` in `src/retriever.py`:

1. Embed the question, search `documents` → top `K_DOCUMENTS` (2) most
   relevant PDFs — **skipped** if the caller passes an explicit
   `document_id` (see §8, file scoping).
2. Search `sections`, filtered to those document(s) → top `K_SECTIONS` (2).
3. Search `chunks`, filtered to those section(s) → top `K_CHUNKS` (5).

Because the section is already known before reaching chunk-level search,
citations are section-accurate by construction, not a hopeful guess from
chunk metadata.

## 6. Self-correction — `AnswerQueryWorkflow` (Temporal)

Originally planned as a LangGraph graph; rebuilt as a Temporal workflow
instead (per-request, short-lived) so there's a single orchestrator
(Temporal) for both durable ingestion and the in-request reasoning loop.

```mermaid
flowchart TD
    Start([question]) --> Retrieve[retrieve_activity]
    Retrieve --> Grade[grade_documents_activity]
    Grade -->|relevant chunks found| Generate[generate_activity]
    Grade -->|none, attempts < 2| Rewrite1[rewrite_query_activity]
    Rewrite1 --> Retrieve
    Grade -->|none, attempts >= 2| DontKnow(["I don't know based on\nthe provided documents."])
    Generate --> GradeGen[grade_generation_activity]
    GradeGen -->|grounded| Answer([answer + citations])
    GradeGen -->|not grounded, attempts < 2| Rewrite2[rewrite_query_activity]
    Rewrite2 --> Retrieve
    GradeGen -->|not grounded, attempts >= 2| Caveat(["answer + verification\ncaveat appended"])
```

A single shared `attempts` counter (capped at `MAX_SELF_CORRECTION_ATTEMPTS
= 2`) gates both the "nothing relevant" rewrite loop and the "generated but
ungrounded" rewrite loop — one retry budget, not two independent ones.

Activities (`temporal/activities.py`) are plain sync `def`s, not `async
def` — they do blocking I/O (OpenAI, ChromaDB), and the worker runs them in
a thread pool (`temporal/worker.py`'s `ThreadPoolExecutor`) rather than
inside the asyncio event loop, so one slow call can't stall the others.

## 7. Query routing and the personal-data layer

`classify_query()` (an LLM call in `src/query_router.py`) sorts every
question into one of four buckets:

| Category | Meaning | Handled by |
|---|---|---|
| `general` | company-wide policy/process, not tied to one person | `AnswerQueryWorkflow` (§6) |
| `leave` | leave balance/history, why a request was approved/revoked | `answer_personal_query()` |
| `role_info` | any other personal-record fact — job title, department, manager, employee ID, date of joining, work location, band, etc. | `answer_personal_query()` |
| `salary` | compensation/CTC | `answer_personal_query()` |

`role_info` is deliberately the catch-all for "anything about one specific
person that isn't leave or salary" — question text using "I"/"my" for
anything not obviously leave/salary is steered there rather than falling
into `general`, because `general` has no identity context at all and
can't resolve a first-person pronoun to anyone.

### 7.1 `answer_personal_query()`

1. **Resolve the target employee** — defaults to the requester's own
   record; switches to someone else only if the question names them by
   first or full name (`resolve_target_employee`).
2. **RBAC check** (`_RBAC` table) — see §7.2. Fails closed: not explicitly
   allowed → `"You're not authorized to view that."`, no LLM call at all.
3. **Build context** from two sources, merged:
   - The Postgres record for the relevant field (`leave_balance` +
     `leave_history`, `profile`, or `salary`).
   - A best-effort RAG lookup (`hierarchical_retrieve` +
     `grade_documents`) for anything the fixed Postgres schema doesn't
     cover (band, employee ID, CTC breakdown, policy limits behind a
     "why" question). The retrieval query is anchored with the target's
     actual name (`f"{profile['name']}: {question}"`) — an embedding has
     no way to resolve "I" to a specific employee otherwise, and would
     just as easily retrieve a different employee's matching-topic
     record.
4. Generate the answer from the merged context; return dual citations —
   an `"HR system — <name>'s profile, field: X"` entry plus any document
   citations from the RAG merge, rendered with a distinct 🔒 icon in the
   UI so personal-record citations are visually distinct from document
   ones (📄).

### 7.2 RBAC table

```python
_RBAC = {
    "leave":     lambda role, is_self: is_self or role in ("manager", "hr_admin"),
    "role_info": lambda role, is_self: is_self or role in ("manager", "hr_admin"),
    "salary":    lambda role, is_self: role == "hr_admin" or is_self,
}
```

Everyone can see their own salary; `hr_admin` can see anyone's; a manager
cannot see a report's salary (that's HR-only, not manager-only). Managers
and HR admins can view a report's leave/role info; a plain employee can
only view their own.

## 8. Scoping Q&A to one document

The sidebar's "Ask about → Scope questions to" selector lets a user pin
every question to a single ingested PDF instead of searching all of them.
`document_id` threads all the way through the stack:

`app.py` (selector) → `/query` request body → `answer_question(question,
document_id)` / `answer_personal_query(..., document_id)` →
`hierarchical_retrieve(question, document_id=...)`, which skips the
document-level similarity search entirely and scopes straight to that
document's sections. Scoping to the wrong document correctly returns "I
don't know" rather than leaking content from an unrelated PDF.

## 9. Employee store (Postgres)

`src/employee_store.py` — two tables, no ORM magic beyond SQLAlchemy models:

- **`employees`** — `id, name, role, job_title, department, manager_id,
  salary, leave_used`. `annual_leave_limit` is *not* stored per-row — it's
  derived from `role` via `POLICY_ANNUAL_LEAVE_LIMITS` in `config.py`
  (`employee: 10, manager: 12, hr_admin: 10`), matching the plan's "start
  as a hardcoded constant, upgradable later to read the policy PDF live."
- **`leave_requests`** — `employee_id, start_date, end_date, leave_type,
  status, reason, requested_at`. `submit_leave_request()` computes
  `leave_used + requested_days` against the role's limit and
  approves/revokes accordingly, appending a row either way.

Seeded from `data/seed_profiles.json` (Priya/employee, Raj/manager,
HR Admin) via `python -m src.employee_store`.

## 10. Chat history (Postgres)

`src/chat_history.py` — a `chat_messages` table (`employee_id, role,
content, citations, category, created_at`). Every `/query` call logs both
the user's question and the assistant's answer server-side, so the UI's
**History** tab (via `GET /history`) shows a persona's full conversation
history across logins and app restarts, not just the current browser
session.

## 11. Auth

`src/auth.py`:

- `login(user_id, password)` — checks `DEMO_CREDENTIALS` (plaintext,
  demo-only), then calls `issue_token()`.
- `issue_token(user_id)` — pulls the profile from Postgres, encodes a JWT
  (`sub`, `name`, `role`, `department`, `exp`) with HS256 and
  `JWT_SECRET`.
- `get_current_user()` — a FastAPI dependency that verifies the bearer
  token on every `/query` and `/history` call; 401 on missing/expired/
  invalid tokens.

The UI login is a real gate, not just a persona dropdown: picking a
persona alone does nothing until the matching demo password is entered
(`priya123` / `raj123` / `hradmin123`), and "Log out" actually clears the
session (token, claims, chat history) rather than just cosmetically
resetting a selector.

## 12. Streamlit UI (`app.py`)

- **Sidebar**: login form (or "Logged in as X" + Log out), PDF upload →
  ingest, document-scope selector, "Ingested" list with per-document
  expanders (Download button + inline Preview checkbox).
- **Chat tab**: the live conversation. New messages are appended to
  `st.session_state.messages` and the script immediately reruns
  (`st.rerun()`) so the render loop — which runs *before* the
  `st.chat_input` widget in the script — picks up the new pair and the
  input box stays visually pinned at the bottom.
- **Suggested Prompts tab**: per-role curated buttons
  (`SUGGESTED_PROMPTS` in `config.py`). Clicking one calls the same
  `_ask()` helper as the chat box, so it behaves identically and also
  lands in the Chat tab and persisted History.
- **History tab**: reads `GET /history`, rendered read-only.

Two Streamlit-specific gotchas fixed during development, worth knowing if
extending the UI further:
- **Tab content all executes every script run**, regardless of which tab
  is visually active — CSS just hides the inactive ones. Code that
  mutates shared state (like a Suggested Prompt click appending to
  `st.session_state.messages`) has to run *before* the code that reads
  that state for display, in script order, not tab-declaration order.
- **`st.expander(expanded=...)` resets to closed on every rerun** unless
  told otherwise. The PDF preview checkbox lives inside an expander, and
  checking it triggers a rerun — so `expanded=` is explicitly keyed off
  the checkbox's own already-persisted session-state value, or checking
  "preview" would immediately hide the preview it just requested.

## 13. Running it

Three long-running processes, one FastAPI app, one Streamlit app:

```bash
# 1. Temporal dev server (dedicated, port 7234 / UI 8234)
temporal server start-dev --port 7234 --ui-port 8234 --db-filename data/temporal.db

# 2. Postgres (dedicated container, port 5436) — one-time setup
docker run -d --name smartdoc-postgres -e POSTGRES_PASSWORD=smartdoc \
  -e POSTGRES_USER=smartdoc -e POSTGRES_DB=smartdoc -p 5436:5432 \
  -v smartdoc-postgres-data:/var/lib/postgresql/data postgres:16
python -m src.employee_store   # creates tables + seeds demo personas

# 3. Temporal worker
source .venv/bin/activate
python -u -m temporal.worker

# 4. API
uvicorn api:app --port 8500

# 5. UI
streamlit run app.py --server.port 8501
```

`.env` needs `OPENAI_API_KEY` (required) and optionally `JWT_SECRET`
(defaults to an insecure dev value).

## 14. Known limitations

- No image/table-figure understanding — PDFs are parsed as text only.
- Section-detection is still a heuristic (regex-based), not a real layout
  parser — it's been hardened against tables and dates but will still have
  edge cases on sufficiently unusual documents.
- `POLICY_ANNUAL_LEAVE_LIMITS` is a hardcoded config dict, not read live
  from an ingested policy PDF (flagged in the plan as a future upgrade).
- Auth is a simulated login (hardcoded demo passwords, HS256 shared
  secret) — fine for a demo, not production-grade.
- Chunk-boundary bad luck can still occasionally slice a fact away from
  its label in unrelated documents (observed once on a lease-agreement
  PDF, separate from the personnel-records fixes above) — increasing
  overlap or shrinking chunk size for that document class would help but
  hasn't been generalized into a fix.
