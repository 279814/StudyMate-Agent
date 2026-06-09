# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

StudyMate Agent is a Python learning-assistant application for AI interview preparation. It combines a FastAPI backend, a Streamlit demo UI, a LangGraph agent workflow, local SQLite memory, and Chroma-backed RAG over a local markdown knowledge file.

The repository intentionally uses real model calls and real retrieval for user-visible agent behavior. If `LLM_BASE_URL` or `LLM_API_KEY` is missing, LLM and embedding paths raise runtime errors; do not replace those failures with fake answers or mocked user-facing behavior.

## Common commands

Install dependencies:

```bash
uv sync
```

Create local configuration, then fill in a real API key:

```bash
cp .env.example .env
```

Run the FastAPI backend:

```bash
uv run uvicorn app.main:app --reload
```

Run the Streamlit frontend in a second terminal:

```bash
uv run streamlit run web/streamlit_app.py
```

Run unit tests that do not require real model credentials:

```bash
uv run pytest -m "not integration" -v
```

Run a single test file or a single test:

```bash
uv run pytest tests/test_router.py -v
uv run pytest tests/test_router.py::test_detect_make_plan -v
```

Run integration tests that require real LLM and embedding credentials:

```bash
uv run pytest -m integration -v
```

There is no dedicated build or lint command configured in `pyproject.toml` at the moment. Do not assume tools such as Ruff, Black, or mypy are available unless they are added to project configuration.

## Configuration and runtime data

Settings are defined in `app/config.py` and loaded from `.env` via `pydantic-settings` aliases:

- `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` configure the OpenAI-compatible chat model.
- `EMBEDDING_MODEL` configures embeddings for Chroma retrieval.
- `KNOWLEDGE_FILE` defaults to `data/knowledge/ai_interview.md`.
- `DATABASE_PATH` defaults to `data/studymate.db`.
- `CHROMA_DIR` defaults to `data/chroma`.

`.gitignore` excludes local `.env`, the SQLite database, and the Chroma persistence directory. These are runtime artifacts, not source files.

## High-level architecture

### Backend request flow

`app/main.py` creates the FastAPI app and includes the `/api` router from `app/api/routes.py`. The main API endpoints are:

- `POST /api/chat`: invokes the compiled LangGraph workflow and returns `ChatResponse`.
- `GET /api/memory`: returns the current SQLite-backed memory snapshot.
- `GET /api/logs`: returns recent agent execution logs.

`app/api/routes.py` initializes the database, creates a shared `MemoryRepository`, lazily builds a cached `RagService`, and compiles the StudyMate LangGraph once at module import time.

### Agent workflow

The core workflow lives in `app/agent/graph.py`. `build_studymate_graph()` compiles a `StateGraph[StudyMateState]` with these stages:

1. `route` calls `detect_intent()` from `app/agent/router.py`.
2. Conditional routing maps intents to one of the learning actions.
3. `learn_topic` goes through `retrieve` first, using `RagService.search()` for knowledge chunks.
4. `make_plan`, `review_record`, `generate_quiz`, and `grade_answer` call the real chat model and write memory or traces as needed.

`StudyMateState` in `app/agent/state.py` is the shared state contract. API schemas and structured LLM output models are in `app/agent/schemas.py`. Prompts are centralized in `app/agent/prompts.py`, and structured JSON model invocation is handled by `app/agent/structured.py`.

### LLM and structured output

`app/llm/factory.py` builds `ChatOpenAI` and `OpenAIEmbeddings` using OpenAI-compatible settings, with DashScope-compatible defaults from `.env.example`. Missing credentials intentionally raise `RuntimeError` for real interaction paths.

Plan/review/quiz/grade nodes use Pydantic models from `app/agent/schemas.py` as structured output contracts. When changing these models, update the corresponding prompt and tests together.

### RAG pipeline

The RAG layer is split into small modules:

- `app/rag/loader.py` reads the markdown knowledge source.
- `app/rag/splitter.py` chunks markdown and preserves heading metadata as `section`.
- `app/rag/index.py` builds or loads a Chroma vector store with real embeddings.
- `app/rag/service.py` exposes `RagService.from_file()` and `search()` for the agent graph.

The backend constructs `RagService` from `KNOWLEDGE_FILE` and `CHROMA_DIR`, so changes to retrieval behavior usually involve both the RAG modules and `app/agent/graph.py`'s retrieve/learn nodes.

### Memory and logging

SQLite schema creation is in `app/memory/db.py`; repository methods are in `app/memory/repository.py`. The memory layer stores:

- user goals and focus topics,
- learning records,
- weaknesses with levels,
- quiz results,
- agent logs including tool traces and final answers.

Agent nodes write long-term memory through `MemoryRepository`, while `POST /api/chat` records per-trace execution logs after graph invocation.

### Frontend

`web/streamlit_app.py` is a thin demo UI. It assumes the FastAPI backend is running at `http://127.0.0.1:8000`, posts chat messages to `/api/chat`, and displays `/api/memory` plus `/api/logs` in the sidebar.

## Testing notes

`pyproject.toml` configures `pythonpath = ["."]` and the `integration` pytest marker.

Current non-integration coverage focuses on intent routing, SQLite memory behavior, local helper tools, and markdown loading/splitting. Integration tests in `tests/test_rag.py` and `tests/test_live_smoke.py` require real credentials and may call external model/embedding endpoints.
