"""JWT and API key authentication, registration, and login."""
import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials, APIKeyHeader
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from config import JWT_SECRET, JWT_ALGORITHM, JWT_EXPIRE_MINUTES
from database import get_db
from models import User

# Use bcrypt directly (no passlib) to avoid 72-byte / detect_wrap_bug issues in Docker.
# Pre-hash with SHA-256 so we always pass 64 bytes to bcrypt.


def _to_bcrypt_input(password: str) -> str:
    """64-char hex string; bcrypt never sees > 72 bytes."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def hash_password(password: str) -> str:
    data = _to_bcrypt_input(password).encode("utf-8")
    return bcrypt.hashpw(data, bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    data = _to_bcrypt_input(plain).encode("utf-8")
    return bcrypt.checkpw(data, hashed.encode("utf-8"))


# Security schemes
bearer_scheme = HTTPBearer(auto_error=False)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def create_access_token(subject: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=JWT_EXPIRE_MINUTES)
    to_encode = {"sub": subject, "exp": expire}
    return jwt.encode(to_encode, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> Optional[str]:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload.get("sub")
    except JWTError:
        return None


def generate_api_key() -> str:
    return secrets.token_urlsafe(32)


def get_user_by_email(db: Session, email: str) -> Optional[User]:
    return db.query(User).filter(User.email == email).first()


def get_user_by_api_key(db: Session, api_key: str) -> Optional[User]:
    if not api_key:
        return None
    return db.query(User).filter(User.api_key == api_key).first()


def get_user_by_id(db: Session, user_id: str) -> Optional[User]:
    try:
        uid = user_id if isinstance(user_id, str) else str(user_id)
        return db.query(User).filter(User.id == uid).first()
    except Exception:
        return None


def require_auth(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    api_key: Optional[str] = Depends(api_key_header),
    db: Session = Depends(get_db),
) -> User:
    """Dependency: require either valid JWT (Bearer) or valid X-API-Key. Returns the User."""
    # Try API key first
    if api_key:
        user = get_user_by_api_key(db, api_key)
        if user:
            return user
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )
    # Then Bearer token
    if credentials:
        subject = decode_token(credentials.credentials)
        if subject:
            user = get_user_by_id(db, subject)
            if user:
                return user
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        )
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing authentication: provide Authorization: Bearer <token> or X-API-Key: <key>",
    )
