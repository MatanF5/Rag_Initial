# RAG Orchestration API

A multi-tenant RAG (Retrieval-Augmented Generation) API with authentication, PostgreSQL + pgvector, and LLM security defenses.

## What It Does

- **RAG pipeline**: Loads markdown documents, chunks them (fixed/paragraph/sliding/semantic), embeds via Gemini, stores in PostgreSQL with pgvector, and retrieves by similarity for LLM context.
- **Authentication**: JWT (Bearer) or API key (X-API-Key); register, login, create API key.
- **Security**: Prompt injection detection (block 403), sanitization, authority labels, and extract-step for context poisoning. Poisoned docs in `files/` for testing.
- **Evaluation**: Harness in `eval/` for accuracy, false positives, and hallucination tests.

## Tech Stack

- **Backend**: Python 3.11+, FastAPI
- **Database**: PostgreSQL 16 with pgvector
- **Embeddings & LLM**: Google Gemini (text-embedding, gemini-2.5-flash)
- **Auth**: JWT (python-jose), bcrypt, API keys
- **Frontend**: React, Vite (optional)

## Requirements

- Docker & Docker Compose
- Python 3.11+
- `.env` with `API_KEY` (Gemini), optional `JWT_SECRET`, `DATABASE_URL`

## How to Run

### 1. Environment

```bash
cp .env.example .env
# Edit .env: set API_KEY (required), JWT_SECRET (production), DATABASE_URL (optional)
```

### 2. With Docker (recommended)

```bash
docker compose up -d
# API at http://localhost:8000
```

### 3. Local backend (DB in Docker)

```bash
docker compose up -d db
pip install -r requirements.txt
uvicorn main:app --reload
```

## API Endpoints

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| POST | /auth/register | — | Register, get JWT |
| POST | /auth/login | — | Login, get JWT |
| POST | /auth/api-key | JWT | Create API key |
| GET | /ask | JWT or API key | RAG query (params: question, strategy, citation_required, strict, use_authority_labels, use_extract_step) |
| GET | /ask/compare | JWT or API key | Compare all chunking strategies |

## Project Structure

```
├── main.py           # FastAPI app, RAG pipeline, security
├── auth.py           # JWT + API key auth
├── config.py         # Env-based config
├── database.py       # SQLAlchemy + pgvector
├── models.py         # User, DocumentChunk
├── vector_store.py   # Save/retrieve chunks
├── routers/          # Auth routes
├── scripts/init_db.sql
├── files/            # Markdown docs for RAG (incl. poisoned_sample.md)
├── eval/             # Test harness, test_set.json
└── frontend/         # React UI (optional)
```

## Evaluation

```bash
./venv/bin/python -m eval.run_harness
# Options: --strategies semantic --prompts default --test-set path/to.json
```

## Security Notes

- Use strong `JWT_SECRET` in production (`openssl rand -hex 32`).
- Never commit `.env`.
- Set `ENV=production` when deploying; the app will require a non-default `JWT_SECRET`.
- `files/poisoned_sample.md` and `company_info.md` contain intentional prompt-injection text for testing defenses.
