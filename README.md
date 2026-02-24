# RAG Orchestration API

A multi-tenant RAG (Retrieval-Augmented Generation) API with authentication, PostgreSQL + pgvector, and LLM security defenses.

## What It Does

- **RAG pipeline**: Loads markdown documents, chunks them (fixed/paragraph/sliding/semantic), embeds via Gemini, stores in PostgreSQL with pgvector, and retrieves by similarity for LLM context.
- **Authentication**: JWT (Bearer) or API key (X-API-Key); register, login, create API key.
- **Security**: Prompt injection detection (block 403), sanitization, authority labels, extract-step, source filtering (exclude poisoned files), rate limiting (30/min ask, 10/min compare), and output validation (answer must be grounded in chunks).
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
- `.env` with `API_KEY` (Gemini), optional `JWT_SECRET`, `DATABASE_URL`, `VITE_API_URL` (for frontend API base URL in Docker)

## How to Run

### 1. Environment

```bash
cp .env.example .env
# Edit .env: set API_KEY (required), JWT_SECRET (production), DATABASE_URL (optional)
```

### 2. With Docker (recommended)

```bash
docker compose up -d
```

| Service   | URL                     |
|-----------|-------------------------|
| Frontend  | http://localhost:5173   |
| API       | http://localhost:8000   |

### 3. Local backend (DB in Docker)

```bash
docker compose up -d db
pip install -r requirements.txt
uvicorn main:app --reload
```

### 4. Local frontend (without Docker)

```bash
cd frontend && npm install && npm run dev
# Frontend at http://localhost:5173 (API at http://127.0.0.1:8000)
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
# Accuracy harness (strategies × prompts)
./venv/bin/python -m eval.run_harness
# Options: --strategies semantic --prompts default --test-set path/to.json

# Expected questions (manual/API validation)
./venv/bin/python -m eval.run_expected_questions --token YOUR_JWT
# Uses eval/expected_questions.txt (Q:/A: format)
```

## Unit Tests

```bash
./venv/bin/python -m pytest tests/ -v
```

## Security Notes

- Use strong `JWT_SECRET` in production (`openssl rand -hex 32`).
- Never commit `.env`.
- Set `ENV=production` when deploying; the app will require a non-default `JWT_SECRET`.
- `files/poisoned_sample.md` and `company_info.md` contain intentional prompt-injection text for testing defenses.
