"""
Persist and retrieve RAG chunks using the document_chunks (vectors) table.

- save_chunks: insert chunk text + embedding + source + strategy into PostgreSQL.
- retrieve_relevant_chunks_db: run similarity search with pgvector (cosine distance).
"""
from typing import List, Dict, Any, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from database import SessionLocal
from models import DocumentChunk, EMBEDDING_DIM

# pgvector uses cosine distance: embedding <=> query_vector (smaller = more similar)
# We convert to a "score" as 1 - distance so higher = better, matching your existing code.


def save_chunks(
    chunks: List[Dict[str, Any]],
    embeddings: List[List[float]],
    strategy: str,
    user_id: Optional[str] = None,
) -> None:
    """
    Insert chunks and their embeddings into document_chunks.
    chunks[i] = {"text": ..., "source": ...}; embeddings[i] = list of 768 floats.
    """
    db = SessionLocal()
    try:
        for chunk, emb in zip(chunks, embeddings):
            if emb is None or len(emb) != EMBEDDING_DIM:
                continue
            row = DocumentChunk(
                user_id=user_id,
                chunk_text=chunk["text"],
                source=chunk["source"],
                strategy=strategy,
                embedding=emb,
            )
            db.add(row)
        db.commit()
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()


# Sources to exclude from retrieval (e.g. poisoned/test files)
EXCLUDED_SOURCES: List[str] = ["poisoned_sample.md"]


def retrieve_relevant_chunks_db(
    question_embedding: List[float],
    strategy: str,
    top_k: int = 3,
    user_id: Optional[str] = None,
    excluded_sources: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Find the top_k chunks whose embedding is closest to question_embedding (cosine).
    Returns list of {"score": float, "text": str, "source": str}.
    Excludes chunks from excluded_sources (default: poisoned files).
    """
    if len(question_embedding) != EMBEDDING_DIM:
        return []

    excluded = set(excluded_sources) if excluded_sources is not None else set(EXCLUDED_SOURCES)
    fetch_k = top_k + (10 * len(excluded)) if excluded else top_k

    db = SessionLocal()
    try:
        vec_str = "[" + ",".join(str(x) for x in question_embedding) + "]"
        if user_id:
            r = db.execute(
                text("""
                    SELECT chunk_text, source,
                           1 - (embedding <=> CAST(:vec AS vector)) AS score
                    FROM document_chunks
                    WHERE strategy = :strategy AND (user_id = :user_id OR user_id IS NULL)
                    ORDER BY embedding <=> CAST(:vec AS vector)
                    LIMIT :top_k
                """),
                {"vec": vec_str, "strategy": strategy, "user_id": user_id, "top_k": fetch_k},
            )
        else:
            r = db.execute(
                text("""
                    SELECT chunk_text, source,
                           1 - (embedding <=> CAST(:vec AS vector)) AS score
                    FROM document_chunks
                    WHERE strategy = :strategy
                    ORDER BY embedding <=> CAST(:vec AS vector)
                    LIMIT :top_k
                """),
                {"vec": vec_str, "strategy": strategy, "top_k": fetch_k},
            )
        rows = r.fetchall()
        result = [
            {"score": row.score, "text": row.chunk_text, "source": row.source}
            for row in rows
            if not excluded or row.source not in excluded
        ]
        return result[:top_k]
    finally:
        db.close()


def clear_chunks_for_strategy(strategy: str, user_id: Optional[str] = None) -> int:
    """Delete existing chunks for this strategy (and optionally user). Returns count deleted."""
    db = SessionLocal()
    try:
        if user_id:
            r = db.execute(
                text("DELETE FROM document_chunks WHERE strategy = :s AND user_id = :uid"),
                {"s": strategy, "uid": user_id},
            )
        else:
            r = db.execute(
                text("DELETE FROM document_chunks WHERE strategy = :s AND user_id IS NULL"),
                {"s": strategy},
            )
        db.commit()
        return r.rowcount
    finally:
        db.close()
