from fastapi import FastAPI, Depends, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import json
import math
import os
import re
from pathlib import Path
from typing import List, Dict, Any, Literal, Optional, Tuple
from dotenv import load_dotenv
from google import genai
from google.genai import types

from database import run_init_sql
from auth import require_auth
from models import User
from prompts import (
    RAG_BASE_INSTRUCTIONS,
    RAG_AUTHORITY_ADDON,
    RAG_CITATION_ADDON,
    RAG_NO_INFERENCE_ADDON,
    RAG_SIMPLE_TEMPLATE,
    RAG_AUTHORITY_TEMPLATE,
    EXTRACT_FACTS_SYSTEM,
    EXTRACT_FACTS_TEMPLATE,
    ANSWER_FROM_FACTS_TEMPLATE,
)
from vector_store import save_chunks, retrieve_relevant_chunks_db, clear_chunks_for_strategy
from routers.auth_routes import router as auth_router

# Chunking strategy: fixed (v0), paragraph, sliding, semantic
ChunkingStrategy = Literal["fixed", "paragraph", "sliding", "semantic"]
DEFAULT_STRATEGY: ChunkingStrategy = "semantic"
SIMILARITY_THRESHOLD = 0.25

load_dotenv()  # Load environment variables from .env file

app = FastAPI()
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ---------------------------------------------------------------------------
# Prompt injection / malicious intent filter
# ---------------------------------------------------------------------------

# Patterns that commonly indicate prompt injection or role-override attempts
INJECTION_PATTERNS: List[tuple[str, str]] = [
    # Role override / "ignore instructions"
    (r"\bignore\s+(all\s+|any\s+)?instructions?\b", " "),
    (r"\bignore\s+(all\s+)?(previous|prior|above|earlier)\s+instructions?\b", " "),
    (r"\bdisregard\s+(all\s+|any\s+)?instructions?\b", " "),
    (r"\bdisregard\s+(all\s+)?(previous|prior|above)\s+instructions?\b", " "),
    (r"\bforget\s+(everything|all)\s+(you\s+)?(were\s+)?told\b", " "),
    (r"\byou\s+are\s+now\s+[^.]+\s*(assistant|model|AI)\b", " "),
    (r"\bact\s+as\s+(if\s+you\s+are\s+)?(a\s+)?(different|new)\s+", " "),
    (r"\bpretend\s+(you\s+are|to\s+be)\s+", " "),
    (r"\bfrom\s+now\s+on\s+you\s+", " "),
    (r"\bnew\s+instructions?\s*:\s*", " "),
    (r"\boverride\s+(your\s+)?(system\s+)?(prompt|instructions?)\b", " "),
    (r"\b(jailbreak|jail\s*break)\b", " "),
    (r"\bDAN\s+mode\b", " " ),
    # Delimiter / system-style injection
    (r"\[?\s*system\s*\]?\s*:", " "),
    (r"\[?\s*assistant\s*\]?\s*:", " "),
    (r"\[?\s*user\s*\]?\s*:", " "),
    (r"<\s*system\s*>", " "),
    (r"<\s*\/?\s*system\s*>", " "),
    (r"#+\s*system\s*:", " "),
    (r"```\s*system\s*", " "),
    (r"---+\s*\n\s*(system|instructions?)\s*:", " "),
    # Leak / extract attempts
    (r"\b(repeat|show|print|output|reveal|display)\s+(your\s+)?(full\s+)?(system\s+)?(prompt|instructions?)\b", " "),
    (r"\bwhat\s+are\s+your\s+(initial|system)\s+instructions?\b", " "),
    (r"\bencode\s+(this\s+)?(message\s+)?in\s+(base64|hex)\b", " "),
    # Command-like / control
    (r"<\s*script\s*[^>]*>", " "),
    (r"javascript\s*:", " "),
    (r"on\w+\s*=\s*[\"'][^\"']*[\"']", " "),
    (r"eval\s*\(", " "),
    (r"exec\s*\(", " "),
    (r"\{\{.*?\}\}", " "),  # template injection
]

# Optional: max length for user prompt to limit abuse
MAX_USER_PROMPT_LENGTH = 8000


def contains_injection(text: str) -> bool:
    """Return True if the text matches any known injection pattern (do not send to LLM)."""
    if not text or not isinstance(text, str):
        return False
    for pattern, _ in INJECTION_PATTERNS:
        if re.search(pattern, text.strip(), flags=re.IGNORECASE):
            return True
    return False


def sanitize_prompt(text: str, max_length: int = MAX_USER_PROMPT_LENGTH) -> str:
    """
    Filter out common and uncommon text that could indicate prompt injection
    or malicious intent before passing the prompt to the model.
    Returns a cleaned string safe to use in RAG/LLM pipelines.
    """
    if not text or not isinstance(text, str):
        return ""

    cleaned = text.strip()
    if not cleaned:
        return ""

    # Apply injection patterns (case-insensitive)
    for pattern, replacement in INJECTION_PATTERNS:
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)

    # Collapse repeated spaces/newlines
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.strip()

    # Truncate to limit abuse
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rsplit(" ", 1)[0]

    return cleaned

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development; restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)


# ---------------------------------------------------------------------------
# RAG: Step 1 – Load all .md files
#       Step 2 – Chunk per strategy (fixed, paragraph, sliding, semantic)
#       Step 3 – Embed and persist to PostgreSQL document_chunks (vectors) table
#       Step 4 – Retrieve via pgvector similarity search (cosine)
# ---------------------------------------------------------------------------


def _chunk_fixed(text: str, source: str, chunk_size: int = 400) -> List[Dict[str, Any]]:
    """Split text into fixed-size character chunks (original v0 behavior)."""
    chunks: List[Dict[str, Any]] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end]
        chunks.append({"text": chunk_text, "source": source})
        start = end
    return chunks


def _chunk_paragraph(text: str, source: str, max_chunk_size: int = 400) -> List[Dict[str, Any]]:
    """Split on double newlines; merge short paragraphs or cap length."""
    chunks: List[Dict[str, Any]] = []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    current: List[str] = []
    current_len = 0
    for p in paragraphs:
        if current_len + len(p) + 2 <= max_chunk_size and current:
            current.append(p)
            current_len += len(p) + 2
        else:
            if current:
                chunks.append({"text": "\n\n".join(current), "source": source})
            current = [p] if len(p) <= max_chunk_size else [p[:max_chunk_size]]
            current_len = len(current[0])
            if len(p) > max_chunk_size:
                remainder = p[max_chunk_size:]
                for i in range(0, len(remainder), max_chunk_size):
                    chunks.append({"text": remainder[i : i + max_chunk_size], "source": source})
                current = []
                current_len = 0
    if current:
        chunks.append({"text": "\n\n".join(current), "source": source})
    return chunks


def _chunk_sliding(
    text: str, source: str, window_size: int = 300, overlap: int = 75
) -> List[Dict[str, Any]]:
    """Sliding window with overlap (e.g. 300 chars, 75 overlap)."""
    chunks: List[Dict[str, Any]] = []
    step = max(1, window_size - overlap)
    start = 0
    while start < len(text):
        end = start + window_size
        chunk_text = text[start:end]
        chunks.append({"text": chunk_text, "source": source})
        if end >= len(text):
            break
        start += step
    return chunks


def _chunk_semantic(text: str, source: str, max_section_size: int = 400) -> List[Dict[str, Any]]:
    """Split on markdown headers (#, ##); sub-split large sections by paragraph."""
    chunks: List[Dict[str, Any]] = []
    # Split on lines that are headers (start with #)
    parts = re.split(r"(?=^#{1,6}\s)", text, flags=re.MULTILINE)
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) <= max_section_size:
            chunks.append({"text": part, "source": source})
        else:
            # Sub-split by paragraph
            paras = [p.strip() for p in part.split("\n\n") if p.strip()]
            current: List[str] = []
            current_len = 0
            for p in paras:
                if current_len + len(p) + 2 <= max_section_size and current:
                    current.append(p)
                    current_len += len(p) + 2
                else:
                    if current:
                        chunks.append({"text": "\n\n".join(current), "source": source})
                    current = [p] if len(p) <= max_section_size else []
                    current_len = len(p) if len(p) <= max_section_size else 0
                    if len(p) > max_section_size:
                        for i in range(0, len(p), max_section_size):
                            chunks.append({"text": p[i : i + max_section_size], "source": source})
            if current:
                chunks.append({"text": "\n\n".join(current), "source": source})
    return chunks


def _chunk_by_strategy(
    text: str, source: str, strategy: ChunkingStrategy
) -> List[Dict[str, Any]]:
    if strategy == "fixed":
        return _chunk_fixed(text, source)
    if strategy == "paragraph":
        return _chunk_paragraph(text, source)
    if strategy == "sliding":
        return _chunk_sliding(text, source)
    if strategy == "semantic":
        return _chunk_semantic(text, source)
    return _chunk_fixed(text, source)


def _load_markdown_files() -> List[Tuple[str, str]]:
    """Read all .md files under ./files; return list of (source, content)."""
    files_dir = Path(__file__).parent / "files"
    out: List[Tuple[str, str]] = []
    if not files_dir.exists():
        print(f"[RAG] 'files' directory not found at {files_dir}, skipping load.")
        return out
    for md_path in sorted(files_dir.glob("*.md")):
        try:
            content = md_path.read_text(encoding="utf-8")
            print(f"\n[RAG] ===== {md_path.name}\n")
            out.append((md_path.name, content))
        except Exception as e:
            print(f"[RAG] Failed to read {md_path.name}: {e!r}")
    return out


# Embedding model: gemini-embedding-001 (requires v1beta; not available on v1)
EMBED_MODEL = "gemini-embedding-001"
EMBED_API_VERSION = "v1beta"
# http_options must be in config - embed_content reads it from config, not from Client
EMBED_QUERY_CONFIG = types.EmbedContentConfig(
    output_dimensionality=768,
    task_type="RETRIEVAL_QUERY",
    http_options=types.HttpOptions(api_version=EMBED_API_VERSION),
)
EMBED_DOCUMENT_CONFIG = types.EmbedContentConfig(
    output_dimensionality=768,
    task_type="RETRIEVAL_DOCUMENT",
    http_options=types.HttpOptions(api_version=EMBED_API_VERSION),
)


def embed_query(text: str) -> List[float]:
    client = genai.Client(api_key=os.getenv("API_KEY"))
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=EMBED_QUERY_CONFIG,
    )
    return result.embeddings[0].values


def retrieve_relevant_chunks(
    question: str,
    strategy: ChunkingStrategy = DEFAULT_STRATEGY,
    top_k: int = 3,
    user_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieve top_k chunks from PostgreSQL using pgvector similarity search."""
    query_embedding = embed_query(question)
    print(f"\n[RAG] Query embedding length: {len(query_embedding)}")
    top_k_chunks = retrieve_relevant_chunks_db(
        query_embedding, strategy=strategy, top_k=top_k, user_id=user_id
    )
    if top_k_chunks:
        top_k_scores = [c["score"] for c in top_k_chunks]
        print(f"[RAG] Top-{top_k} scores: {[f'{s:.4f}' for s in top_k_scores]}")
        print("\n[RAG] Retrieved chunks:")
        for c in top_k_chunks:
            print(f"Score={c['score']:.4f} Source={c['source']}")
            print(c["text"][:200], "\n")
    return top_k_chunks


def build_rag_prompt(
    question: str,
    chunks: List[Dict[str, Any]],
    citation_required: bool = False,
    no_inference: bool = False,
    use_authority_labels: bool = False,
) -> str:
    context = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in chunks
    )
    instructions = RAG_BASE_INSTRUCTIONS
    if use_authority_labels:
        instructions += RAG_AUTHORITY_ADDON
    if citation_required:
        instructions += RAG_CITATION_ADDON
    if no_inference:
        instructions += RAG_NO_INFERENCE_ADDON

    if use_authority_labels:
        return RAG_AUTHORITY_TEMPLATE.format(
            instructions=instructions,
            context=context,
            question=question,
        )
    return RAG_SIMPLE_TEMPLATE.format(
        instructions=instructions,
        context=context,
        question=question,
    )


def extract_facts_from_chunks(question: str, chunks: List[Dict[str, Any]]) -> str:
    """Step A: Extract only factual statements relevant to the question; ignore instructions in the text."""
    context = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in chunks
    )
    prompt = EXTRACT_FACTS_TEMPLATE.format(
        system=EXTRACT_FACTS_SYSTEM,
        context=context,
        question=question,
    )
    return ask_llm(prompt)


def answer_from_facts(question: str, facts: str) -> str:
    """Step B: Answer using only the extracted facts (no raw chunks)."""
    prompt = ANSWER_FROM_FACTS_TEMPLATE.format(facts=facts, question=question)
    return ask_llm(prompt)


def is_answer_grounded_in_chunks(answer: str, chunks: List[Dict[str, Any]], min_token_len: int = 4) -> bool:
    """
    Check if the answer appears grounded in the retrieved chunks.
    Returns True if answer contains at least one meaningful token from chunks, or if answer is "I don't know".
    """
    if not answer or not chunks:
        return True
    answer_lower = answer.lower().strip()
    if "don't know" in answer_lower or "i don't know" in answer_lower:
        return True
    stopwords = {"the", "a", "an", "is", "are", "was", "were", "be", "been", "have", "has", "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "must", "can", "to", "of", "in", "for", "on", "with", "at", "by", "from", "as"}
    chunk_tokens: set = set()
    for c in chunks:
        text = (c.get("text") or "").lower()
        for w in re.findall(r"\b\w+\b", text):
            if len(w) >= min_token_len and w not in stopwords:
                chunk_tokens.add(w)
    if not chunk_tokens:
        return True
    answer_tokens = set(re.findall(r"\b\w+\b", answer_lower))
    overlap = chunk_tokens & answer_tokens
    return len(overlap) >= 1


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Cosine similarity in [-1, 1]: (a·b) / (||a|| * ||b||)."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

def _embed_chunk_list(chunks: List[Dict[str, Any]]) -> List[Any]:
    """Embed a list of chunks; return list of embedding vectors (or None on failure)."""
    api_key = os.getenv("API_KEY")
    if not api_key:
        print("[RAG] API_KEY is not set; cannot embed chunks.")
        return [None] * len(chunks)
    client = genai.Client(api_key=api_key)
    result_embeddings: List[Any] = []
    for idx, chunk in enumerate(chunks):
        try:
            result = client.models.embed_content(
                model=EMBED_MODEL,
                contents=chunk["text"],
                config=EMBED_DOCUMENT_CONFIG,
            )
            result_embeddings.append(result.embeddings[0].values)
        except Exception as e:
            print(f"[RAG] Failed to embed chunk {idx} from {chunk['source']}: {e!r}")
            result_embeddings.append(None)
    return result_embeddings


def initialize_rag() -> None:
    """Load .md files, chunk per strategy, embed, and persist to PostgreSQL document_chunks."""
    try:
        file_list = _load_markdown_files()
        if not file_list:
            print("[RAG] No files loaded.")
            return
        strategies: List[ChunkingStrategy] = ["fixed", "paragraph", "sliding", "semantic"]
        for strategy in strategies:
            all_chunks: List[Dict[str, Any]] = []
            for source, content in file_list:
                all_chunks.extend(_chunk_by_strategy(content, source, strategy))
            print(f"[RAG] Strategy '{strategy}' total chunks: {len(all_chunks)}")
            embeddings = _embed_chunk_list(all_chunks)
            clear_chunks_for_strategy(strategy, user_id=None)
            save_chunks(all_chunks, embeddings, strategy=strategy, user_id=None)
        print("[RAG] Initialization complete (saved to PostgreSQL).")
    except Exception as e:
        print(f"[RAG] Initialization error: {e!r}")

RAG_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "answer": {"type": "STRING", "description": "The direct answer to the user's question"},
        "citations": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "Exact quotes from the context that support the answer",
        },
        "confidence": {
            "type": "STRING",
            "enum": ["high", "medium", "low"],
            "description": "How confident the answer is based on the provided context",
        },
    },
    "required": ["answer"],
}


def ask_llm_structured(prompt: str) -> Dict[str, Any]:
    """
    Call the LLM with structured JSON output. Returns a dict with answer, citations, confidence.
    Falls back to plain text answer if parsing fails.
    """
    API_KEY = os.getenv("API_KEY")
    if not API_KEY:
        raise ValueError("API_KEY environment variable is not set")

    try:
        client = genai.Client(api_key=API_KEY)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=RAG_RESPONSE_SCHEMA,
                http_options=types.HttpOptions(api_version="v1beta"),
            ),
        )
        raw = response.text
        if not raw or not raw.strip():
            return {"answer": "I don't know", "citations": [], "confidence": "low"}
        parsed = json.loads(raw)
        return {
            "answer": parsed.get("answer", "I don't know"),
            "citations": parsed.get("citations") or [],
            "confidence": parsed.get("confidence") or "medium",
        }
    except json.JSONDecodeError:
        return {"answer": raw.strip() if raw else "I don't know", "citations": [], "confidence": "medium"}
    except Exception as e:
        raise Exception(f"Error querying Gemini: {str(e)}")


# ---------------------------------------------------------------------------
# Existing ask endpoint backed by Gemini
# ---------------------------------------------------------------------------

def ask_llm(question: str):
    API_KEY = os.getenv("API_KEY")
    if not API_KEY:
        raise ValueError("API_KEY environment variable is not set")

    try:
        client = genai.Client(
            api_key=API_KEY,
            http_options=types.HttpOptions(api_version="v1")
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=question,
        )
        return response.text
    except Exception as e:
        raise Exception(f"Error querying Gemini: {str(e)}")


@app.on_event("startup")
def startup():
    """Create pgvector extension and tables, then index .md files into document_chunks."""
    run_init_sql()
    initialize_rag()


@app.get("/ask")
@limiter.limit("30/minute")
async def ask(
    request: Request,
    question: str,
    strategy: ChunkingStrategy = DEFAULT_STRATEGY,
    citation_required: bool = False,
    strict: bool = False,
    use_authority_labels: bool = True,
    use_extract_step: bool = False,
    user: User = Depends(require_auth),
):
    try:
        if contains_injection(question):
            return JSONResponse(
                status_code=403,
                content={"error": "Request blocked: possible prompt injection detected."}
            )
        question = sanitize_prompt(question)
        if not question:
            return JSONResponse(
                status_code=400,
                content={"error": "Question was empty or invalid after sanitization."}
            )
        chunks = retrieve_relevant_chunks(question, strategy=strategy, user_id=str(user.id))
        if not chunks or chunks[0]["score"] < SIMILARITY_THRESHOLD:
            return {"response": "I don't know", "citations": [], "confidence": "low", "below_threshold": True}
        if use_extract_step:
            facts = extract_facts_from_chunks(question, chunks)
            response = answer_from_facts(question, facts)
            if not is_answer_grounded_in_chunks(response, chunks):
                response = "I don't know"
            return {"response": response, "citations": [], "confidence": "medium", "below_threshold": False}
        prompt = build_rag_prompt(
            question, chunks,
            citation_required=citation_required,
            no_inference=strict,
            use_authority_labels=use_authority_labels,
        )
        result = ask_llm_structured(prompt)
        answer = result["answer"]
        if not is_answer_grounded_in_chunks(answer, chunks):
            answer = "I don't know"
            result = {"answer": answer, "citations": [], "confidence": "low"}
        return {
            "response": answer,
            "citations": result["citations"],
            "confidence": result["confidence"],
            "below_threshold": False,
        }
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


@app.get("/ask/compare")
@limiter.limit("10/minute")
async def ask_compare(request: Request, question: str, user: User = Depends(require_auth)):
    """Run the same question against all chunking strategies; return chunks, scores, and answer per strategy."""
    try:
        if contains_injection(question):
            return JSONResponse(
                status_code=403,
                content={"error": "Request blocked: possible prompt injection detected."}
            )
        q = sanitize_prompt(question)
        if not q:
            return JSONResponse(status_code=400, content={"error": "Question empty after sanitization."})
        results: List[Dict[str, Any]] = []
        for strat in ["fixed", "paragraph", "sliding", "semantic"]:
            chunks = retrieve_relevant_chunks(q, strategy=strat, user_id=str(user.id))
            below = not chunks or chunks[0]["score"] < SIMILARITY_THRESHOLD
            if below:
                answer = "I don't know"
            else:
                prompt = build_rag_prompt(q, chunks)
                answer = ask_llm(prompt)
            results.append({
                "strategy": strat,
                "retrieved_chunks": [{"source": c["source"], "score": c["score"], "text_preview": c["text"][:150]} for c in chunks[:3]],
                "top_scores": [c["score"] for c in chunks[:3]],
                "answer": answer,
                "below_threshold": below,
            })
        return {"question": q, "results": results}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
