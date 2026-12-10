"""Camera and video file source validation, capture, RTSP reconnect, and bounded buffering."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from urllib.parse import urlparse


class CameraError(RuntimeError):
    """Raised when a camera or video source cannot be validated or opened."""


class SourceKind(str, Enum):
    WEBCAM = "webcam"
    RTSP = "rtsp"
    VIDEO_FILE = "video_file"


SUPPORTED_VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".ts"})


@dataclass(frozen=True)
class SourceSpec:
    """Parsed and validated video/camera source specification."""

    raw: str
    kind: SourceKind
    endpoint: int | str
    display_name: str

    @property
    def is_live(self) -> bool:
        return self.kind in {SourceKind.WEBCAM, SourceKind.RTSP}


def validate_video_file(path_str: str | Path) -> Path:
    """Validate that a local video path exists, is a readable file, and has a supported extension."""
    raw = str(path_str).strip().strip('"').strip("'")
    if not raw:
        raise CameraError("Video file path cannot be empty.")
    path = Path(raw).expanduser()
    if not path.exists():
        raise CameraError(f"Video file not found: {path}")
    if not path.is_file():
        raise CameraError(f"Video path is not a regular file: {path}")
    ext = path.suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_VIDEO_EXTENSIONS))
        raise CameraError(f"Unsupported video format {ext!r}. Supported formats: {supported}")
    if path.stat().st_size == 0:
        raise CameraError(f"Video file is empty (0 bytes): {path}")
    return path.resolve()


def parse_source(source: str | int) -> SourceSpec:
    """Parse a camera index, RTSP/HTTP stream URL, or local video file path."""
    raw = str(source).strip()
    if not raw:
        raise CameraError("Camera/video source cannot be empty.")

    if raw.isdigit():
        idx = int(raw)
        if idx < 0:
            raise CameraError(f"Camera index must be >= 0, got {idx}")
        return SourceSpec(raw=raw, kind=SourceKind.WEBCAM, endpoint=idx, display_name=f"Webcam #{idx}")

    lower = raw.lower()
    if lower.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        parsed = urlparse(raw)
        if not parsed.netloc:
            raise CameraError(f"Invalid stream URL: {raw!r}")
        host = parsed.hostname or "stream"
        return SourceSpec(raw=raw, kind=SourceKind.RTSP, endpoint=raw, display_name=f"Stream ({host})")

    if raw.startswith("/dev/video"):
        path = Path(raw)
        if not path.exists():
            raise CameraError(f"Video device not found: {raw}")
        return SourceSpec(raw=raw, kind=SourceKind.WEBCAM, endpoint=raw, display_name=raw)

    resolved = validate_video_file(raw)
    return SourceSpec(raw=raw, kind=SourceKind.VIDEO_FILE, endpoint=str(resolved), display_name=resolved.name)
