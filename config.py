"""App configuration from environment. Never hardcode secrets."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Database: override via DATABASE_URL in .env (required in production)
# Default matches local docker-compose for development only
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://rag:rag_secret@localhost:5432/rag_db",
)

# JWT: MUST set JWT_SECRET in production (e.g. openssl rand -hex 32)
# Weak default only allowed when ENV != production
_JWT_FROM_ENV = os.getenv("JWT_SECRET")
_IS_PRODUCTION = os.getenv("ENV", "").lower() == "production"
if _IS_PRODUCTION and (not _JWT_FROM_ENV or _JWT_FROM_ENV == "change-me-in-production-use-openssl-rand-hex-32"):
    raise ValueError(
        "JWT_SECRET must be set to a strong random value in production. "
        "Use: openssl rand -hex 32"
    )
JWT_SECRET = _JWT_FROM_ENV or "change-me-in-production-use-openssl-rand-hex-32"
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = 60 * 24 * 7  # 7 days

# Gemini (existing)
API_KEY = os.getenv("API_KEY")

# Path to markdown files for RAG (unchanged)
FILES_DIR = Path(__file__).parent / "files"
