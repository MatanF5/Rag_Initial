"""Registration, login, and API key management."""
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session  # type: ignore[import-untyped]

from database import get_db
from auth import (
    hash_password,
    verify_password,
    create_access_token,
    generate_api_key,
    get_user_by_email,
    require_auth,
)
from models import User

router = APIRouter(prefix="/auth", tags=["auth"])


class RegisterBody(BaseModel):
    email: EmailStr
    password: str


class LoginBody(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class ApiKeyResponse(BaseModel):
    api_key: str


@router.post("/register", response_model=TokenResponse)
def register(body: RegisterBody, db: Session = Depends(get_db)):
    """Create a new user and return a JWT."""
    if get_user_by_email(db, body.email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )
    user = User(
        email=body.email,
        password_hash=hash_password(body.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    token = create_access_token(str(user.id))
    return TokenResponse(access_token=token)


@router.post("/login", response_model=TokenResponse)
def login(body: LoginBody, db: Session = Depends(get_db)):
    """Authenticate with email/password and return a JWT."""
    user = get_user_by_email(db, body.email)
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )
    token = create_access_token(str(user.id))
    return TokenResponse(access_token=token)


@router.post("/api-key", response_model=ApiKeyResponse, dependencies=[Depends(require_auth)])
def create_api_key(user: User = Depends(require_auth), db: Session = Depends(get_db)):
    """Generate a new API key for the current user (JWT required). Stores and returns the key."""
    api_key = generate_api_key()
    user.api_key = api_key
    db.commit()
    return ApiKeyResponse(api_key=api_key)
