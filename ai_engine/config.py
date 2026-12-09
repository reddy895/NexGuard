"""Runtime configuration for the NexGuard AI engine.

Values come from environment variables (optionally loaded from ``.env``) and are
validated before any camera or model is touched. Bad configuration must fail
loudly instead of silently degrading detection.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value.strip() == "" else value.strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = _env(name, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name, "true" if default else "false").lower()
    if raw in _TRUTHY:
        return True
    if raw in _FALSY:
        return False
    raise ValueError(f"{name} must be a boolean, got {raw!r}")


def _env_list(name: str, default: str) -> tuple[str, ...]:
    raw = _env(name, default)
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _resolve(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else ROOT_DIR / path


def parse_camera_source(value: str | int):
    """Return an int for webcam indexes, otherwise the raw string."""
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text.isdigit():
        return int(text)
    return text


@dataclass(frozen=True)
class Settings:
    device: str
    log_level: str

    camera_source: str
    camera_id: str
    camera_location: str
    frame_width: int
    frame_height: int
    max_fps: float
    reconnect_seconds: float

    detector_weights: Path
    detector_device: str
    detector_confidence: float
    detector_iou: float
    detector_imgsz: int
    detector_classes: tuple[int, ...]

    spatial_model: Path
    temporal_model: Path
    accident_threshold: float
    temporal_window: int
    confirm_frames: int
    alert_cooldown: float
    decel_threshold: float

    backend_url: str
    api_key: str
    dry_run: bool
    dispatch_timeout: float
    dispatch_retries: int
    dispatch_retry_seconds: float

    storage_dir: Path
    evidence_dir: Path

    @property
    def camera_endpoint(self):
        return parse_camera_source(self.camera_source)

    def resolved_device(self) -> str:
        return resolve_device(self.device)

    def detector_resolved_device(self) -> str:
        return resolve_device(self.detector_device)

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.api_key or self.api_key in {"change-me-shared-local-key"}:
            errors.append("NEXGUARD_API_KEY is unset or still the example value")
        if not (0.0 < self.max_fps <= 20.0):
            errors.append("NEXGUARD_MAX_FPS must be > 0 and <= 20")
        if not (0.0 < self.accident_threshold < 1.0):
            errors.append("NEXGUARD_ACCIDENT_THRESHOLD must be between 0 and 1")
        if self.temporal_window < 2:
            errors.append("NEXGUARD_TEMPORAL_WINDOW must be >= 2")
        if self.confirm_frames < 1:
            errors.append("NEXGUARD_CONFIRM_FRAMES must be >= 1")
        if not (0.0 <= self.detector_confidence <= 1.0):
            errors.append("NEXGUARD_DETECTOR_CONFIDENCE must be between 0 and 1")
        if self.frame_width < 0 or self.frame_height < 0:
            errors.append("frame dimensions cannot be negative")
        if self.dispatch_retries < 0:
            errors.append("NEXGUARD_DISPATCH_RETRIES cannot be negative")
        if not self.backend_url.startswith(("http://", "https://")):
            errors.append("NEXGUARD_BACKEND_URL must be an http(s) URL")
        return errors

    def require_valid(self) -> None:
        errors = self.validate()
        if errors:
            raise ValueError("Invalid NexGuard configuration:\n- " + "\n- ".join(errors))


def resolve_device(requested: str) -> str:
    """Resolve ``auto`` to cuda when torch can really use it, else cpu."""
    requested = (requested or "auto").lower()
    if requested in {"cpu", "cuda", "mps"}:
        return requested
    if requested != "auto":
        raise ValueError(f"Unknown device {requested!r}; use auto, cuda, cpu or mps")
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def load_settings(env_file: str | os.PathLike | None = None) -> Settings:
    load_dotenv(env_file or ROOT_DIR / ".env", override=False)

    settings = Settings(
        device=_env("NEXGUARD_DEVICE", "auto"),
        log_level=_env("NEXGUARD_LOG_LEVEL", "INFO").upper(),
        camera_source=_env("NEXGUARD_CAMERA_SOURCE", "0"),
        camera_id=_env("NEXGUARD_CAMERA_ID", "CAM-01"),
        camera_location=_env("NEXGUARD_CAMERA_LOCATION", "Unknown location"),
        frame_width=_env_int("NEXGUARD_FRAME_WIDTH", 1280),
        frame_height=_env_int("NEXGUARD_FRAME_HEIGHT", 720),
        max_fps=_env_float("NEXGUARD_MAX_FPS", 20.0),
        reconnect_seconds=_env_float("NEXGUARD_RECONNECT_SECONDS", 3.0),
        detector_weights=_resolve(_env("NEXGUARD_DETECTOR_WEIGHTS", "models/weights/yolov8n.pt")),
        detector_device=_env("NEXGUARD_DETECTOR_DEVICE", "auto"),
        detector_confidence=_env_float("NEXGUARD_DETECTOR_CONFIDENCE", 0.25),
        detector_iou=_env_float("NEXGUARD_DETECTOR_IOU", 0.45),
        detector_imgsz=_env_int("NEXGUARD_DETECTOR_IMGSZ", 640),
        detector_classes=tuple(
            int(x) for x in _env_list("NEXGUARD_DETECTOR_CLASSES", "2,3,5,7")
        ),
        spatial_model=_resolve(_env("NEXGUARD_SPATIAL_MODEL", "models/accident_spatial.pt")),
        temporal_model=_resolve(_env("NEXGUARD_TEMPORAL_MODEL", "models/accident_temporal.pt")),
        accident_threshold=_env_float("NEXGUARD_ACCIDENT_THRESHOLD", 0.65),
        temporal_window=_env_int("NEXGUARD_TEMPORAL_WINDOW", 12),
        confirm_frames=_env_int("NEXGUARD_CONFIRM_FRAMES", 5),
        alert_cooldown=_env_float("NEXGUARD_ALERT_COOLDOWN", 60.0),
        decel_threshold=_env_float("NEXGUARD_DECEL_THRESHOLD", 0.55),
        backend_url=_env("NEXGUARD_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/"),
        api_key=_env("NEXGUARD_API_KEY", "change-me-shared-local-key"),
        dry_run=_env_bool("NEXGUARD_DRY_RUN", True),
        dispatch_timeout=_env_float("NEXGUARD_DISPATCH_TIMEOUT", 10.0),
        dispatch_retries=_env_int("NEXGUARD_DISPATCH_RETRIES", 3),
        dispatch_retry_seconds=_env_float("NEXGUARD_DISPATCH_RETRY_SECONDS", 15.0),
        storage_dir=_resolve(_env("NEXGUARD_STORAGE_DIR", "storage")),
        evidence_dir=_resolve(_env("NEXGUARD_EVIDENCE_DIR", "storage/incidents")),
    )
    return settings


def format_errors(errors: Iterable[str]) -> str:
    return "\n".join(f"- {e}" for e in errors)
