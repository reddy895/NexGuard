"""Runtime configuration loader and hardware inspector for NexGuard 2.0."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

ROOT_DIR = Path(__file__).resolve().parent.parent


def _parse_bool(value: str | bool | None, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    cleaned = str(value).strip().lower()
    if cleaned in {"1", "true", "yes", "on"}:
        return True
    if cleaned in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def normalize_whatsapp_target(raw: str) -> str:
    """Normalize a phone number to international digits (10-digit Indian -> 91XXXXXXXXXX)."""
    cleaned = str(raw or "").strip()
    if not cleaned:
        return ""
    if any(ch in cleaned.lower() for ch in ("x",)):
        return cleaned
    digits = "".join(ch for ch in cleaned if ch.isdigit())
    if len(digits) == 10 and digits[0] in "6789":
        return f"91{digits}"
    if len(digits) == 11 and digits.startswith("0") and digits[1] in "6789":
        return f"91{digits[1:]}"
    return digits


def format_international_phone(raw: str) -> str:
    """Return E.164 display form (e.g. +919591152862) for normalized digits."""
    digits = normalize_whatsapp_target(raw)
    if digits and digits.isdigit():
        return f"+{digits}"
    return digits


def is_valid_whatsapp_target(raw: str) -> bool:
    """Return True if raw normalizes to an 8-15 digit phone number without placeholders."""
    normalized = normalize_whatsapp_target(raw)
    return bool(normalized and "x" not in normalized.lower() and re.fullmatch(r"\d{8,15}", normalized))
def _parse_int_tuple(value: str | tuple[int, ...], default: tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(value, tuple):
        return value
    raw = str(value).strip()
    if not raw:
        return default
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def inspect_hardware() -> dict[str, Any]:
    """Inspect local CPU, memory, and NVIDIA CUDA capabilities."""
    info: dict[str, Any] = {
        "cpu_count": os.cpu_count() or 1,
        "torch_available": False,
        "cuda_available": False,
        "cuda_device_count": 0,
        "gpu_name": None,
        "gpu_vram_mb": None,
        "nvidia_smi_gpu": None,
    }
    try:
        import torch

        info["torch_available"] = True
        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["cuda_device_count"] = int(torch.cuda.device_count())
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_mb"] = int(props.total_memory // (1024 * 1024))
    except Exception:
        pass

    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2:
                    info["nvidia_smi_gpu"] = {"name": parts[0], "vram_mb": int(float(parts[1]))}
        except Exception:
            pass
    return info


def resolve_device(requested: str = "auto") -> str:
    """Resolve compute device ('cuda' or 'cpu') with safe CPU fallback."""
    mode = (requested or "auto").strip().lower()
    if mode not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"Unsupported device setting {requested!r}; expected auto, cuda, or cpu")
    if mode == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings for the NexGuard AI surveillance engine."""

    camera_id: str = "CAM-01"
    camera_location: str = "Main Road Junction"
    camera_source: str = "0"
    frame_width: int = 1280
    frame_height: int = 720
    max_fps: int = 20
    reconnect_seconds: float = 3.0

    device: str = "auto"
    detector_weights: Path = field(default_factory=lambda: ROOT_DIR / "models/weights/yolov8n.pt")
    detector_confidence: float = 0.25
    detector_iou: float = 0.45
    detector_imgsz: int = 640
    detector_classes: tuple[int, ...] = (2, 3, 5, 7)

    spatial_model_path: Path = field(default_factory=lambda: ROOT_DIR / "models/accident_spatial.pt")
    temporal_model_path: Path = field(default_factory=lambda: ROOT_DIR / "models/accident_temporal.pt")
    damage_model_path: Path = field(default_factory=lambda: ROOT_DIR / "models/vehicle_damage.pt")
    damage_assess_interval_frames: int = 10
    accident_threshold: float = 0.65
    temporal_window: int = 12
    confirm_frames: int = 5
    alert_cooldown_seconds: float = 60.0

    storage_dir: Path = field(default_factory=lambda: ROOT_DIR / "storage")
    incidents_dir: Path = field(default_factory=lambda: ROOT_DIR / "storage/incidents")
    snapshots_dir: Path = field(default_factory=lambda: ROOT_DIR / "storage/snapshots")
    logs_dir: Path = field(default_factory=lambda: ROOT_DIR / "storage/logs")
    log_level: str = "INFO"

    whatsapp_ipc_url: str = "http://127.0.0.1:8001"
    whatsapp_api_key: str = "change-me-local-ipc-key"
    whatsapp_target: str = "919591152862"
    whatsapp_low_target: str = "919380844493"
    whatsapp_moderate_target: str = "919448186093"
    whatsapp_high_target: str = "919591152862"
    whatsapp_production_dispatch: bool = False
    test_mode: bool = False
    dispatch_timeout_seconds: float = 10.0
    dispatch_retries: int = 3
    retry_interval_seconds: float = 15.0

    def resolved_device(self) -> str:
        return resolve_device(self.device)

    def target_for_severity(self, severity: str | None) -> str | None:
        """Resolve configured WhatsApp target digits for confirmed severity, or None for UNKNOWN."""
        norm = str(severity or "UNKNOWN").strip().upper()
        if norm == "LOW":
            return normalize_whatsapp_target(self.whatsapp_low_target)
        if norm == "MODERATE":
            return normalize_whatsapp_target(self.whatsapp_moderate_target)
        if norm in {"HIGH", "CRITICAL"}:
            return normalize_whatsapp_target(self.whatsapp_high_target)
        return None

    def validate(self) -> list[str]:
        """Return a list of configuration validation errors (empty if valid)."""
        errors: list[str] = []
        if not self.camera_id.strip():
            errors.append("CAMERA_ID must not be empty")
        if not self.camera_location.strip():
            errors.append("CAMERA_LOCATION must not be empty")
        if not (1 <= self.max_fps <= 20):
            errors.append(f"MAX_FPS must be between 1 and 20 (got {self.max_fps})")
        if self.frame_width < 0 or self.frame_height < 0:
            errors.append("FRAME_WIDTH and FRAME_HEIGHT must be >= 0")
        if self.reconnect_seconds <= 0:
            errors.append("RECONNECT_SECONDS must be > 0")
        if self.device.lower() not in {"auto", "cuda", "cpu"}:
            errors.append(f"DEVICE must be auto, cuda, or cpu (got {self.device!r})")
        if not (0.0 < self.detector_confidence < 1.0):
            errors.append("DETECTOR_CONFIDENCE must be in (0, 1)")
        if not (0.0 < self.detector_iou <= 1.0):
            errors.append("DETECTOR_IOU must be in (0, 1]")
        if self.detector_imgsz < 128:
            errors.append("DETECTOR_IMGSZ must be >= 128")
        if not (0.0 < self.accident_threshold < 1.0):
            errors.append("ACCIDENT_THRESHOLD must be in (0, 1)")
        if self.temporal_window < 2:
            errors.append("TEMPORAL_WINDOW must be >= 2")
        if self.confirm_frames < 1:
            errors.append("CONFIRM_FRAMES must be >= 1")
        if self.alert_cooldown_seconds < 0:
            errors.append("ALERT_COOLDOWN_SECONDS must be >= 0")
        if not self.whatsapp_ipc_url.startswith(("http://", "https://")):
            errors.append("WHATSAPP_IPC_URL must start with http:// or https://")
        if self.dispatch_timeout_seconds <= 0:
            errors.append("DISPATCH_TIMEOUT_SECONDS must be > 0")
        if self.dispatch_retries < 0:
            errors.append("DISPATCH_RETRIES must be >= 0")
        if not self.test_mode:
            for env_key, val in (
                ("WHATSAPP_LOW_TARGET", self.whatsapp_low_target),
                ("WHATSAPP_MODERATE_TARGET", self.whatsapp_moderate_target),
                ("WHATSAPP_HIGH_TARGET", self.whatsapp_high_target),
            ):
                if not is_valid_whatsapp_target(val):
                    errors.append(f"{env_key} must be a valid 8-15 digit number without placeholders (got {val!r})")
            if self.whatsapp_production_dispatch and not is_valid_whatsapp_target(self.whatsapp_target):
                errors.append(f"WHATSAPP_TARGET must be a valid 8-15 digit number without placeholders (got {self.whatsapp_target!r})")
        return errors

    def require_valid(self) -> None:
        errors = self.validate()
        if errors:
            raise ValueError("Invalid configuration:\n- " + "\n- ".join(errors))


def _resolve_path(raw: str, base_dir: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (base_dir / path).resolve()


def load_settings(env_path: str | Path | None = None, base_dir: Path | None = None) -> Settings:
    """Load settings from optional .env file and current process environment."""
    root = (base_dir or ROOT_DIR).resolve()
    merged: dict[str, str] = {}

    candidate_env = Path(env_path) if env_path is not None else (root / ".env")
    if candidate_env.exists():
        for k, v in dotenv_values(candidate_env).items():
            if v is not None:
                merged[k] = v

    for k, v in os.environ.items():
        merged[k] = v

    def get_val(*keys: str, default: str = "") -> str:
        for key in keys:
            if key in merged and merged[key] != "":
                return str(merged[key])
        return default

    return Settings(
        camera_id=get_val("CAMERA_ID", "NEXGUARD_CAMERA_ID", default="CAM-01"),
        camera_location=get_val("CAMERA_LOCATION", "NEXGUARD_CAMERA_LOCATION", default="Main Road Junction"),
        camera_source=get_val("CAMERA_SOURCE", "NEXGUARD_CAMERA_SOURCE", default="0"),
        frame_width=int(get_val("FRAME_WIDTH", "NEXGUARD_FRAME_WIDTH", default="1280")),
        frame_height=int(get_val("FRAME_HEIGHT", "NEXGUARD_FRAME_HEIGHT", default="720")),
        max_fps=int(get_val("MAX_FPS", "NEXGUARD_MAX_FPS", default="20")),
        reconnect_seconds=float(get_val("RECONNECT_SECONDS", "NEXGUARD_RECONNECT_SECONDS", default="3.0")),
        device=get_val("DEVICE", "NEXGUARD_DEVICE", default="auto"),
        detector_weights=_resolve_path(
            get_val("DETECTOR_WEIGHTS", "NEXGUARD_DETECTOR_WEIGHTS", default="models/weights/yolov8n.pt"), root
        ),
        detector_confidence=float(get_val("DETECTOR_CONFIDENCE", "NEXGUARD_DETECTOR_CONFIDENCE", default="0.25")),
        detector_iou=float(get_val("DETECTOR_IOU", "NEXGUARD_DETECTOR_IOU", default="0.45")),
        detector_imgsz=int(get_val("DETECTOR_IMGSZ", "NEXGUARD_DETECTOR_IMGSZ", default="640")),
        detector_classes=_parse_int_tuple(
            get_val("DETECTOR_CLASSES", "NEXGUARD_DETECTOR_CLASSES", default="2,3,5,7"), (2, 3, 5, 7)
        ),
        spatial_model_path=_resolve_path(
            get_val("SPATIAL_MODEL_PATH", "NEXGUARD_SPATIAL_MODEL", default="models/accident_spatial.pt"), root
        ),
        temporal_model_path=_resolve_path(
            get_val("TEMPORAL_MODEL_PATH", "NEXGUARD_TEMPORAL_MODEL", default="models/accident_temporal.pt"), root
        ),
        damage_model_path=_resolve_path(
            get_val("DAMAGE_MODEL_PATH", default="models/vehicle_damage.pt"), root
        ),
        damage_assess_interval_frames=max(
            1, int(get_val("DAMAGE_ASSESS_INTERVAL_FRAMES", default="10"))
        ),
        accident_threshold=float(get_val("ACCIDENT_THRESHOLD", "NEXGUARD_ACCIDENT_THRESHOLD", default="0.65")),
        temporal_window=int(get_val("TEMPORAL_WINDOW", "NEXGUARD_TEMPORAL_WINDOW", default="12")),
        confirm_frames=int(get_val("CONFIRM_FRAMES", "NEXGUARD_CONFIRM_FRAMES", default="5")),
        alert_cooldown_seconds=float(get_val("ALERT_COOLDOWN_SECONDS", "NEXGUARD_ALERT_COOLDOWN", default="60.0")),
        storage_dir=_resolve_path(get_val("STORAGE_DIR", "NEXGUARD_STORAGE_DIR", default="storage"), root),
        incidents_dir=_resolve_path(get_val("INCIDENTS_DIR", "NEXGUARD_INCIDENTS_DIR", default="storage/incidents"), root),
        snapshots_dir=_resolve_path(get_val("SNAPSHOTS_DIR", "NEXGUARD_EVIDENCE_DIR", default="storage/snapshots"), root),
        logs_dir=_resolve_path(get_val("LOGS_DIR", default="storage/logs"), root),
        log_level=get_val("LOG_LEVEL", "NEXGUARD_LOG_LEVEL", default="INFO").upper(),
        whatsapp_ipc_url=get_val("WHATSAPP_IPC_URL", "WHATSAPP_DISPATCH_URL", default="http://127.0.0.1:8001").rstrip("/"),
        whatsapp_api_key=get_val("WHATSAPP_API_KEY", "NEXGUARD_API_KEY", default="change-me-local-ipc-key"),
        whatsapp_target=normalize_whatsapp_target(
            get_val("WHATSAPP_TARGET", "WHATSAPP_TARGET_NUMBER", default="9591152862")
        ),
        whatsapp_low_target=normalize_whatsapp_target(
            merged["WHATSAPP_LOW_TARGET"] if "WHATSAPP_LOW_TARGET" in merged else "919380844493"
        ),
        whatsapp_moderate_target=normalize_whatsapp_target(
            merged["WHATSAPP_MODERATE_TARGET"] if "WHATSAPP_MODERATE_TARGET" in merged else "919448186093"
        ),
        whatsapp_high_target=normalize_whatsapp_target(
            merged["WHATSAPP_HIGH_TARGET"] if "WHATSAPP_HIGH_TARGET" in merged else "919591152862"
        ),
        whatsapp_production_dispatch=_parse_bool(merged.get("WHATSAPP_PRODUCTION_DISPATCH"), False),
        test_mode=_parse_bool(merged.get("NEXGUARD_TEST_MODE"), False),
        dispatch_timeout_seconds=float(get_val("DISPATCH_TIMEOUT_SECONDS", "NEXGUARD_DISPATCH_TIMEOUT", default="10.0")),
        dispatch_retries=int(get_val("DISPATCH_RETRIES", "NEXGUARD_DISPATCH_RETRIES", default="3")),
        retry_interval_seconds=float(get_val("RETRY_INTERVAL_SECONDS", "NEXGUARD_DISPATCH_RETRY_SECONDS", default="15.0")),
    )
