-- Enable pgvector so we can store and query embedding vectors.
CREATE EXTENSION IF NOT EXISTS vector;

-- =============================================================================
-- USERS TABLE
-- Stores accounts for JWT login and API key access.
-- =============================================================================
CREATE TABLE IF NOT EXISTS users (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email           VARCHAR(255) NOT NULL UNIQUE,
    password_hash   VARCHAR(255) NOT NULL,
    api_key         VARCHAR(64) UNIQUE,  -- Optional; null until generated (e.g. via /auth/api-key)
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_users_email ON users (email);
CREATE INDEX IF NOT EXISTS idx_users_api_key ON users (api_key) WHERE api_key IS NOT NULL;

-- =============================================================================
-- DOCUMENT_CHUNKS (VECTORS) TABLE – detailed explanation
-- =============================================================================
-- This table stores every text "chunk" from your documents along with its
-- embedding vector so we can do similarity search (find chunks most similar
-- to a user question). Each column is explained below.
--
-- WHY "CHUNKS"?
-- RAG (Retrieval-Augmented Generation) doesn't search the full documents.
-- We split documents into smaller pieces (chunks). Each chunk is embedded
-- (turned into a list of numbers = vector). When the user asks a question,
-- we embed the question, then find chunks whose vectors are "closest" to
-- the question vector (cosine similarity). Those chunks are the "context"
-- we send to the LLM to answer the question.
--
-- WHY STORE THE VECTOR?
-- The vector is the embedding: a fixed-length list of floats (here 768)
-- that represents the *meaning* of the text. Similar text → similar vectors.
-- Storing it in Postgres with pgvector lets us run "nearest neighbour"
-- queries in the database instead of loading everything into memory.
-- =============================================================================

CREATE TABLE IF NOT EXISTS document_chunks (
    -- Primary key: unique id for each row (each chunk).
    id              BIGSERIAL PRIMARY KEY,

    -- Which user "owns" this chunk. NULL = global/shared corpus.
    -- Lets you scope RAG to a user's documents later if you want.
    user_id         UUID REFERENCES users (id) ON DELETE CASCADE,

    -- The exact text of this chunk (e.g. a paragraph or a fixed-size slice).
    -- This is what we retrieve and pass to the LLM as context.
    chunk_text      TEXT NOT NULL,

    -- Source identifier: usually the file name (e.g. "company_info.md").
    -- Used for citations and debugging ("this came from X").
    source          VARCHAR(512) NOT NULL,

    -- Which chunking strategy produced this chunk: "fixed", "paragraph",
    -- "sliding", or "semantic". We store one row per (chunk, strategy) so
    -- we can run retrieval per strategy without re-chunking.
    strategy        VARCHAR(32) NOT NULL,

    -- THE EMBEDDING VECTOR.
    -- This is the output of the embedding model (e.g. text-embedding-004):
    -- 768 floats that encode the meaning of chunk_text. We use it for
    -- similarity search: "ORDER BY embedding <=> query_vector" in pgvector
    -- gives us the nearest chunks by cosine distance (smaller = more similar).
    -- Dimension 768 must match the embedding model (Gemini text-embedding-004).
    embedding       vector(768) NOT NULL,

    -- When this chunk was inserted (useful for re-indexing and audits).
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),

    -- Ensure we don't store the same (source, strategy, text) twice.
    CONSTRAINT uq_chunk_source_strategy_text UNIQUE (source, strategy, chunk_text)
);

-- Index for filtering by user (when you scope by user_id).
CREATE INDEX IF NOT EXISTS idx_document_chunks_user_id ON document_chunks (user_id);

-- Index for filtering by strategy (we always query one strategy at a time).
CREATE INDEX IF NOT EXISTS idx_document_chunks_strategy ON document_chunks (strategy);

-- VECTOR INDEX for fast approximate nearest-neighbour search.
-- Without this, Postgres does a full table scan and compares every vector.
-- ivfflat: "Inverted File with Flat compression" – clusters vectors and
-- searches only in the nearest cluster(s). "lists = 100" is a tuning
-- parameter (rule of thumb: sqrt(row_count) to rows/10). We use 100 as
-- a safe default for small/medium datasets; increase for millions of rows.
-- ops: vector_cosine_ops means we use cosine distance (<=>).
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_cosine
    ON document_chunks
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);
