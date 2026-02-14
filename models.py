"""
SQLAlchemy models for users and document chunks (vectors).

VECTOR TABLE (document_chunks) – quick reference
------------------------------------------------
- id:          Primary key for each chunk row.
- user_id:    Optional owner (NULL = global corpus).
- chunk_text: The text we pass to the LLM as context.
- source:     File/source name for citations.
- strategy:   Chunking strategy that produced this chunk.
- embedding:  vector(768) – embedding from text-embedding-004 for similarity search.
- created_at: Insert time.
"""
import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import Column, String, Text, DateTime, ForeignKey, BigInteger
from sqlalchemy.dialects.postgresql import UUID, JSON
from sqlalchemy.orm import declarative_base, relationship
from pgvector.sqlalchemy import Vector

Base = declarative_base()


# Embedding dimension for Gemini text-embedding-004 (do not change unless you switch model)
EMBEDDING_DIM = 768


class User(Base):
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    api_key = Column(String(64), unique=True, nullable=True, index=True)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)
    updated_at = Column(DateTime(timezone=True), default=datetime.utcnow, onupdate=datetime.utcnow)


class DocumentChunk(Base):
    """
    One row = one chunk of text + its embedding for RAG.

    - chunk_text: The exact substring of a document we retrieved (e.g. a paragraph).
    - source:     Identifier of the document (e.g. "company_info.md").
    - strategy:   "fixed" | "paragraph" | "sliding" | "semantic".
    - embedding:  Vector of 768 floats from the embedding model; used for similarity search.
    """
    __tablename__ = "document_chunks"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=True)
    chunk_text = Column(Text, nullable=False)
    source = Column(String(512), nullable=False)
    strategy = Column(String(32), nullable=False)
    embedding = Column(Vector(EMBEDDING_DIM), nullable=False)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)
