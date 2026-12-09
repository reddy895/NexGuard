"""Backend configuration loaded from the shared local .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value.strip() == "" else value.strip()


def _bool(name: str, default: bool) -> bool:
    raw = _env(name, "true" if default else "false").lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def _int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _path(name: str, default: str) -> Path:
    value = Path(_env(name, default)).expanduser()
    return value if value.is_absolute() else ROOT_DIR / value


@dataclass(frozen=True)
class BackendSettings:
    api_key: str
    storage_dir: Path
    incidents_dir: Path
    host: str
    port: int
    dry_run: bool
    whatsapp_url: str
    whatsapp_api_key: str
    whatsapp_enabled: bool
    dispatch_timeout: float
    dispatch_retries: int
    dispatch_retry_seconds: float
    max_image_bytes: int

    def validate(self) -> list[str]:
        errors = []
        if not self.api_key:
            errors.append("NEXGUARD_API_KEY is required")
        if not self.whatsapp_api_key:
            errors.append("WHATSAPP_API_KEY is required")
        if self.port <= 0 or self.port > 65535:
            errors.append("NEXGUARD_BACKEND_PORT is invalid")
        if self.dispatch_retries < 0:
            errors.append("NEXGUARD_DISPATCH_RETRIES cannot be negative")
        if self.max_image_bytes < 1:
            errors.append("WHATSAPP_MAX_IMAGE_BYTES must be positive")
        if not self.whatsapp_url.startswith(("http://", "https://")):
            errors.append("WHATSAPP_DISPATCH_URL must be an http(s) URL")
        return errors

    def require_valid(self) -> None:
        errors = self.validate()
        if errors:
            raise ValueError("Invalid backend configuration:\n- " + "\n- ".join(errors))


def load_backend_settings(env_file: str | os.PathLike | None = None) -> BackendSettings:
    load_dotenv(env_file or ROOT_DIR / ".env", override=False)
    storage = _path("NEXGUARD_STORAGE_DIR", "storage")
    return BackendSettings(
        api_key=_env("NEXGUARD_API_KEY", "change-me-shared-local-key"),
        storage_dir=storage,
        incidents_dir=_path("NEXGUARD_INCIDENTS_DIR", "storage/incidents"),
        host=_env("NEXGUARD_BACKEND_HOST", "127.0.0.1"),
        port=_int("NEXGUARD_BACKEND_PORT", 8000),
        dry_run=_bool("NEXGUARD_DRY_RUN", True),
        whatsapp_url=_env("WHATSAPP_DISPATCH_URL", "http://127.0.0.1:8001").rstrip("/"),
        whatsapp_api_key=_env("WHATSAPP_API_KEY", _env("NEXGUARD_API_KEY", "change-me-shared-local-key")),
        whatsapp_enabled=_bool("WHATSAPP_ENABLED", True),
        dispatch_timeout=_float("NEXGUARD_DISPATCH_TIMEOUT", 10.0),
        dispatch_retries=_int("NEXGUARD_DISPATCH_RETRIES", 3),
        dispatch_retry_seconds=_float("NEXGUARD_DISPATCH_RETRY_SECONDS", 15.0),
        max_image_bytes=_int("WHATSAPP_MAX_IMAGE_BYTES", 5 * 1024 * 1024),
    )
