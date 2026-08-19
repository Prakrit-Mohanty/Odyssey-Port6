# SmartDoc

A hierarchical RAG document Q&A assistant with a role-based HR layer on
top. Ask questions grounded in your ingested PDFs — cited down to the
section and page — and, if you log in as one of the demo personas, ask
personal questions too ("why was my leave revoked?", "what's my salary?"),
gated by role-based access control.

For a deep dive into how every piece works and why, see
[ARCHITECTURE.md](ARCHITECTURE.md).

## What it does

- **Ingests PDFs** and indexes them at three levels of granularity
  (document → section → chunk) in ChromaDB, so retrieval narrows down
  precisely instead of guessing from raw chunk similarity alone.
- **Answers with citations** — every document-grounded answer names the
  file, section, and page it came from.
- **Self-corrects** — a retrieve → grade → rewrite → generate → grade
  loop (run as a Temporal workflow) catches weak retrieval and rewrites
  the query before giving up, and refuses to answer ungrounded questions
  rather than guessing.
- **Answers personal HR questions** — leave balance/history, role
  details, salary — from a Postgres-backed employee store, merged with
  document content when relevant (e.g. citing the policy limit behind a
  leave revocation).
- **Enforces RBAC** — who can see what is governed by role (employee /
  manager / hr_admin), not just self-vs-other.
- **Guards against garbage and abuse** — nonsensical input and
  policy-violating content are caught before they ever reach retrieval or
  generation.
- **Lets you scope a question to one specific document**, instead of
  always searching everything you've ingested.
- **Persists chat history** per user across logins, and offers curated
  per-role "suggested prompts" as one-click questions.
- **Lets you preview and download** any PDF you've ingested, right from
  the sidebar.

## Tech stack

| Piece | Technology |
|---|---|
| Vector store | ChromaDB (persisted locally) |
| Embeddings / generation | OpenAI (`text-embedding-3-small`, `gpt-4o-mini`) |
| Orchestration | Temporal (self-hosted dev server) |
| Employee data store | PostgreSQL + SQLAlchemy |
| API | FastAPI |
| UI | Streamlit |
| Auth | JWT (PyJWT) |
| PDF parsing | PyMuPDF |
| Chunking | LangChain text splitters |

## Prerequisites

- Python 3.12
- [Temporal CLI](https://docs.temporal.io/cli) (`brew install temporal` on macOS)
- Docker (for Postgres)
- An OpenAI API key

## Setup

```bash
git clone https://github.com/Prakrit-Mohanty/Odyssey-Port6.git
cd Odyssey-Port6

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...
```

### 1. Start a dedicated Temporal dev server

Runs on its own ports so it doesn't collide with any other Temporal
server you might have running locally.

```bash
temporal server start-dev --port 7234 --ui-port 8234 --db-filename data/temporal.db
```

Web UI: http://localhost:8234

### 2. Start a dedicated Postgres container

```bash
docker run -d --name smartdoc-postgres \
  -e POSTGRES_USER=smartdoc -e POSTGRES_PASSWORD=smartdoc -e POSTGRES_DB=smartdoc \
  -p 5436:5432 \
  -v smartdoc-postgres-data:/var/lib/postgresql/data \
  postgres:16
```

Then create the tables and seed the demo personas (Priya/employee,
Raj/manager, HR Admin):

```bash
python -m src.employee_store
```

### 3. Start the Temporal worker

```bash
python -u -m temporal.worker
```

### 4. Start the API

```bash
uvicorn api:app --port 8500
```

### 5. Start the UI

```bash
streamlit run app.py --server.port 8501
```

Open http://localhost:8501.

## Using it

1. **Log in** from the sidebar. Demo personas and passwords:

   | Persona | Password | Role |
   |---|---|---|
   | Priya Sharma | `priya123` | employee |
   | Raj Mehta | `raj123` | manager |
   | HR Admin | `hradmin123` | hr_admin |

2. **Upload PDFs** in the sidebar to ingest them — they'll show up under
   "Ingested" with buttons to download or preview them inline.

3. **Ask questions** in the Chat tab, click a curated question in
   Suggested Prompts, or scope a question to one specific document via
   the "Ask about" selector in the sidebar.

4. **Try the RBAC boundaries**: log in as Priya and ask about her own
   leave/role/salary (all succeed), then ask about Raj's salary (denied).
   Log in as Raj and ask about a report's leave (succeeds, managers can
   see reports' leave/role) vs. his own salary (also succeeds — everyone
   can see their own). Log in as HR Admin to see anyone's salary.

5. **Check History** to see your persisted conversation across logins.

## Project structure

```
├── app.py                 # Streamlit UI
├── api.py                 # FastAPI: /auth/login, /query, /history
├── src/                   # ingestion, retrieval, RAG, RBAC, auth, employee store
├── temporal/               # Temporal workflows, activities, worker
└── data/                   # seed profiles, raw PDFs, Chroma DB (gitignored)
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full breakdown of every
component, the data flow through a request, and the design decisions
(and bugs found and fixed) behind them.

## Known limitations

- No image/table-figure understanding — PDFs are parsed as text only.
- Section detection is heuristic, not a true layout parser.
- Leave-policy limits are a hardcoded config, not read live from a
  policy PDF.
- Auth is a simulated login for demo purposes (hardcoded passwords,
  shared HS256 secret) — not production-grade.
