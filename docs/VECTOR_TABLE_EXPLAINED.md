# Document Chunks (Vectors) Table – Full Explanation

This document explains every part of the `document_chunks` table and how it fits into RAG (Retrieval-Augmented Generation). If vectors and embeddings are new to you, read this from top to bottom.

---

## Why we need this table

Your RAG app answers questions using your own documents. It doesn’t send the whole doc set to the LLM every time. Instead it:

1. **Splits** documents into smaller pieces (chunks).
2. **Embeds** each chunk (turns text into a list of numbers = vector).
3. **Stores** chunk text + vector in the database.
4. When the user **asks a question**, you embed the question, **search** for chunks whose vectors are “closest” to the question vector, then send only those chunks as context to the LLM.

The `document_chunks` table is where we store step 3 and run the “closest vectors” search (with the pgvector extension).

---

## What is an “embedding” or “vector”?

- **Embedding** = a fixed-length list of numbers (e.g. 768 floats) produced by a model (e.g. Gemini `text-embedding-004`) from a piece of text.
- **Vector** = that same list of numbers; in the DB we store it in a column of type `vector(768)`.

Semantically similar text gets similar vectors. So “What is your return policy?” and “Returns and refunds” will have vectors that are “close” in the sense of cosine similarity. We use that to find the most relevant chunks for a question.

---

## Column-by-column explanation

| Column       | Type         | Purpose |
|-------------|--------------|--------|
| **id**      | BIGSERIAL    | Primary key. One row = one chunk. Auto-incremented. |
| **user_id** | UUID (nullable) | Who “owns” this chunk. `NULL` = global corpus (everyone can use it). If you add per-user docs later, you’d set this to the user’s ID. |
| **chunk_text** | TEXT     | The exact text of the chunk (e.g. a paragraph or a 400‑char slice). This is what we retrieve and pass to the LLM as context. |
| **source**  | VARCHAR(512) | Where the chunk came from, e.g. `"company_info.md"`. Used for citations (“According to company_info.md …”). |
| **strategy**| VARCHAR(32)  | Which chunking strategy produced this row: `"fixed"`, `"paragraph"`, `"sliding"`, or `"semantic"`. We store one row per (chunk, strategy) so we can run retrieval per strategy without re-chunking. |
| **embedding** | vector(768) | The embedding of `chunk_text`: 768 floats from the embedding model. This is what we compare against the question embedding for similarity search. |
| **created_at** | TIMESTAMPTZ | When the row was inserted. Useful for re-indexing and auditing. |

**Unique constraint:** `(source, strategy, chunk_text)` – we don’t store the same chunk twice for the same strategy.

---

## Why 768 dimensions?

The Gemini model `text-embedding-004` outputs **768** numbers per text. The column type must match: `vector(768)`. If you switch to another model, check its output dimension and change the table and code accordingly.

---

## How we search: cosine distance in pgvector

- **Cosine similarity** between two vectors: 1 = identical direction, 0 = unrelated, −1 = opposite. Your Python code used it to rank chunks.
- In **pgvector**, the operator **`<=>`** is **cosine distance** = `1 - cosine_similarity`. So *smaller* distance = *more similar*.

We run a query like:

```sql
SELECT chunk_text, source, 1 - (embedding <=> :query_vector) AS score
FROM document_chunks
WHERE strategy = :strategy
ORDER BY embedding <=> :query_vector
LIMIT :top_k;
```

- `ORDER BY embedding <=> :query_vector` → sort by “closest” first.
- `1 - (embedding <=> :query_vector) AS score` → turn distance back into a similarity score (higher = better) so the rest of your app still sees “score”.

---

## Why the vector index (IVFFlat)?

Without an index, Postgres would scan every row and compute distance to the query vector. That’s slow for large tables.

- **IVFFlat** = “Inverted File with Flat storage”. Vectors are grouped into clusters; at query time we look only at the nearest cluster(s), then do exact distance inside that set. So we get approximate nearest neighbours much faster.
- **lists = 100** is a tuning parameter (rough rule of thumb: around `sqrt(row_count)` to `row_count/10`). For small/medium corpora, 100 is a safe default; for millions of rows you’d increase it.
- **vector_cosine_ops** tells pgvector we’re using cosine distance (`<=>`) for this index.

---

## Flow summary

1. **Indexing (startup or ingest):** Load `.md` files → chunk by each strategy → embed each chunk → `INSERT` into `document_chunks` (and clear old chunks for that strategy if re-indexing).
2. **Query:** User asks a question → embed the question → run the `SELECT ... ORDER BY embedding <=> :query_vector LIMIT :top_k` on `document_chunks` → get chunk text + source + score → build prompt with those chunks → send to LLM → return answer.

That’s how the vectors table ties chunking, embedding, and retrieval together in one place.
