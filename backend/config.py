"""
Centralised, validated configuration for the AI Resume Analyzer.

All tunable security and cost parameters are read from the environment once at
import time and exposed through a single ``settings`` object. ``validate_settings``
performs fail-fast checks so a misconfigured production deployment refuses to
start instead of silently running with insecure defaults.
"""

import os
import secrets
from dataclasses import dataclass, field
from typing import List

from dotenv import load_dotenv

load_dotenv()


def _as_bool(value: str, default: bool = False) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _as_int(value: str, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _split_csv(value: str) -> List[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


@dataclass
class Settings:
    # --- Runtime ---
    env: str = os.getenv("ENV", "development").strip().lower()
    debug: bool = _as_bool(os.getenv("DEBUG", "false"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()

    # --- Auth / crypto ---
    # When False (default, dev/test convenience) requests without a token are
    # treated as a shared anonymous user. Production MUST set this to true.
    auth_required: bool = _as_bool(os.getenv("AUTH_REQUIRED", "false"))
    jwt_secret: str = os.getenv("JWT_SECRET", "")
    jwt_algorithm: str = os.getenv("JWT_ALGORITHM", "HS256")
    access_token_expire_minutes: int = _as_int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES"), 60)
    default_user_email: str = os.getenv("DEFAULT_USER_EMAIL", "dev@local")
    bcrypt_rounds: int = _as_int(os.getenv("BCRYPT_ROUNDS"), 12)

    # --- Database ---
    database_url: str = os.getenv(
        "DATABASE_URL",
        "sqlite:////tmp/resume_ai.db" if os.getenv("VERCEL") else "sqlite:///./resume_ai.db",
    )

    # --- CORS ---
    cors_origins: List[str] = field(default_factory=lambda: _split_csv(
        os.getenv("CORS_ORIGINS", "http://localhost:5173")
    ))

    # --- Uploads / input ---
    max_upload_mb: int = _as_int(os.getenv("MAX_UPLOAD_MB"), 10)
    max_resume_chars: int = _as_int(os.getenv("MAX_RESUME_TEXT_CHARS"), 200000)
    max_jd_chars: int = _as_int(os.getenv("MAX_JD_CHARS"), 50000)
    max_batch_files: int = _as_int(os.getenv("MAX_BATCH_FILES"), 25)

    # --- Privacy / retention ---
    # Raw resume text is NOT persisted unless explicitly enabled.
    store_raw_resume: bool = _as_bool(os.getenv("STORE_RAW_RESUME", "false"))
    retention_days: int = _as_int(os.getenv("RETENTION_DAYS"), 0)  # 0 = keep forever

    # --- Rate limiting (per client IP, fixed window) ---
    rate_limit_per_minute: int = _as_int(os.getenv("RATE_LIMIT_PER_MINUTE"), 30)
    rate_limit_enabled: bool = _as_bool(os.getenv("RATE_LIMIT_ENABLED", "true"))

    # --- Gemini cost controls ---
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    allow_demo_mode: bool = _as_bool(os.getenv("ALLOW_DEMO_MODE", "true"))
    gemini_daily_call_cap: int = _as_int(os.getenv("GEMINI_DAILY_CALL_CAP"), 500)
    gemini_per_user_hour_cap: int = _as_int(os.getenv("GEMINI_PER_USER_HOUR_CAP"), 20)

    def __post_init__(self) -> None:
        if not self.jwt_secret and not self.is_production:
            self.jwt_secret = secrets.token_urlsafe(48)

    @property
    def is_production(self) -> bool:
        return self.env in ("prod", "production")

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def gemini_configured(self) -> bool:
        key = (self.gemini_api_key or "").strip()
        return bool(key) and key != "YOUR_GEMINI_API_KEY"


settings = Settings()


class ConfigError(RuntimeError):
    """Raised when configuration is unsafe for the selected environment."""


def validate_settings(cfg: Settings = settings) -> None:
    """
    Fail fast on insecure production configuration. In non-production
    environments a random ephemeral JWT secret is generated so local runs work
    without setup, but tokens will not survive a restart.
    """
    if not cfg.jwt_secret:
        if cfg.is_production:
            raise ConfigError("JWT_SECRET must be set in production.")
        cfg.jwt_secret = secrets.token_urlsafe(48)

    if cfg.is_production:
        if cfg.auth_required is not True:
            raise ConfigError("AUTH_REQUIRED must be true in production.")
        if "*" in cfg.cors_origins:
            raise ConfigError("CORS_ORIGINS must not contain '*' in production.")
        if not cfg.cors_origins:
            raise ConfigError("CORS_ORIGINS must be set in production.")
        if cfg.allow_demo_mode:
            raise ConfigError("ALLOW_DEMO_MODE must be false in production.")
        if not cfg.gemini_configured():
            raise ConfigError("GEMINI_API_KEY must be configured in production.")
        if cfg.debug:
            raise ConfigError("DEBUG must be false in production.")

    if cfg.max_upload_mb <= 0 or cfg.max_upload_mb > 100:
        raise ConfigError("MAX_UPLOAD_MB must be between 1 and 100.")
    if cfg.retention_days < 0:
        raise ConfigError("RETENTION_DAYS must be >= 0.")