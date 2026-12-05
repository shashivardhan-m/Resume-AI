"""
Security primitives: password hashing, JWT issuance/verification, the
authenticated-user dependency, a lightweight in-memory rate limiter, and Gemini
cost controls.

No secrets are ever logged. Passwords are hashed with bcrypt (over a SHA-256
pre-hash so the 72-byte bcrypt limit can never truncate a long password).
"""

import base64
import hashlib
import logging
import secrets
import threading
import time
from collections import defaultdict, deque
from typing import Optional

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.config import settings
from backend.database import get_db, User

logger = logging.getLogger("resume_ai.security")

_bearer = HTTPBearer(auto_error=False)

# Generic, non-enumerating auth error messages.
_UNAUTHORIZED = "Not authenticated."
_FORBIDDEN = "Not permitted."


# ---------------------------------------------------------------------------
# Password hashing (bcrypt over a SHA-256 pre-hash)
# ---------------------------------------------------------------------------
def _prehash(password: str) -> bytes:
    digest = hashlib.sha256(password.encode("utf-8")).digest()
    return base64.b64encode(digest)


def hash_password(password: str) -> str:
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    return bcrypt.hashpw(_prehash(password), bcrypt.gensalt(rounds=settings.bcrypt_rounds)).decode("utf-8")


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(_prehash(password), hashed.encode("utf-8"))
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# JWT
# ---------------------------------------------------------------------------
def _get_jwt_secret() -> str:
    if not settings.jwt_secret:
        if settings.is_production:
            raise RuntimeError("JWT_SECRET must be set in production.")
        settings.jwt_secret = secrets.token_urlsafe(48)
    return settings.jwt_secret


def create_access_token(user_id: int) -> str:
    now = int(time.time())
    payload = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + settings.access_token_expire_minutes * 60,
    }
    return jwt.encode(payload, _get_jwt_secret(), algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> dict:
    try:
        return jwt.decode(token, _get_jwt_secret(), algorithms=[settings.jwt_algorithm])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired.")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=_UNAUTHORIZED)


# ---------------------------------------------------------------------------
# Current-user dependency
# ---------------------------------------------------------------------------
def get_default_user(db: Session) -> User:
    email = settings.default_user_email
    user = db.query(User).filter(User.email == email).first()
    if not user:
        user = User(email=email, password_hash="", is_active=True)
        db.add(user)
        db.commit()
        db.refresh(user)
    return user


def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
    db: Session = Depends(get_db),
) -> User:
    """
    Resolve the authenticated user.

    When ``AUTH_REQUIRED`` is false (dev/test), a shared default user is used so
    the API stays convenient locally. When true, a valid bearer token is
    mandatory and every DB query is scoped to that user.
    """
    if not settings.auth_required:
        return get_default_user(db)

    if credentials is None or not credentials.credentials:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=_UNAUTHORIZED)

    payload = decode_access_token(credentials.credentials)
    user_id = payload.get("sub")
    if user_id is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=_UNAUTHORIZED)

    user = db.query(User).filter(User.id == int(user_id), User.is_active.is_(True)).first()
    if not user:
        # Do not reveal whether the user exists.
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=_UNAUTHORIZED)
    return user


def require_auth(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
    db: Session = Depends(get_db),
) -> User:
    """
    Require authentication unconditionally (even when AUTH_REQUIRED=false).

    Use for sensitive endpoints like /api/gemini/usage that should never be
    accessible without valid credentials.
    """
    if credentials is None or not credentials.credentials:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=_UNAUTHORIZED)

    payload = decode_access_token(credentials.credentials)
    user_id = payload.get("sub")
    if user_id is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=_UNAUTHORIZED)

    user = db.query(User).filter(User.id == int(user_id), User.is_active.is_(True)).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=_UNAUTHORIZED)
    return user


# ---------------------------------------------------------------------------
# Rate limiting (in-memory fixed-window, per client IP)
# ---------------------------------------------------------------------------
class RateLimiter:
    def __init__(self, limit: int, window_seconds: int = 60):
        self.limit = limit
        self.window = window_seconds
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.limit <= 0:
            return True
        now = time.time()
        with self._lock:
            bucket = self._hits[key]
            while bucket and now - bucket[0] > self.window:
                bucket.popleft()
            if len(bucket) >= self.limit:
                return False
            bucket.append(now)
            return True


rate_limiter = RateLimiter(settings.rate_limit_per_minute)


def client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# ---------------------------------------------------------------------------
# Gemini cost controls (per-user hourly + global daily)
# ---------------------------------------------------------------------------
class CostLimiter:
    def __init__(self):
        self._user = defaultdict(deque)  # user_id -> call timestamps
        self._global = deque()           # all call timestamps (daily window)
        self._lock = threading.Lock()

    def check_and_charge(self, user_id: int) -> bool:
        """Return True if the call is allowed, and record it if so."""
        now = time.time()
        hour_ago = now - 3600
        day_ago = now - 86400
        with self._lock:
            while self._global and self._global[0] < day_ago:
                self._global.popleft()
            if settings.gemini_daily_call_cap and len(self._global) >= settings.gemini_daily_call_cap:
                return False

            bucket = self._user[user_id]
            while bucket and bucket[0] < hour_ago:
                bucket.popleft()
            if settings.gemini_per_user_hour_cap and len(bucket) >= settings.gemini_per_user_hour_cap:
                return False

            bucket.append(now)
            self._global.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._user.clear()
            self._global.clear()


cost_limiter = CostLimiter()