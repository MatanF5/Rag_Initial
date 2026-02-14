"""Database connection and session. Run init_db.sql (pgvector + tables) before first use."""
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session

from config import DATABASE_URL

# Register pgvector type with SQLAlchemy (must be before importing models that use it)
import pgvector.sqlalchemy  # noqa: F401

from models import Base

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    echo=False,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Session:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _strip_leading_comments(sql: str) -> str:
    """Remove leading blank lines and comment-only lines so CREATE TABLE etc. are not skipped."""
    lines = sql.splitlines()
    start = 0
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("--"):
            break
        start += 1
    return "\n".join(lines[start:]).strip()


def run_init_sql():
    """Run scripts/init_db.sql to create extension and tables. Safe to call multiple times."""
    from pathlib import Path
    init_path = Path(__file__).parent / "scripts" / "init_db.sql"
    sql = init_path.read_text()
    # Split into statements: ");\n" and ";\n" are statement boundaries (avoid breaking inside CREATE TABLE)
    sql = sql.replace(");\n", ");\n\x00").replace(";\n", ";\n\x00")
    raw_statements = [s.strip() for s in sql.split("\x00") if s.strip()]
    with engine.connect() as conn:
        for stmt in raw_statements:
            stmt = _strip_leading_comments(stmt)
            if not stmt:
                continue
            conn.execute(text(stmt))
        conn.commit()
