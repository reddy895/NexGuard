"""Camera and video file source validation, capture, RTSP reconnect, and bounded buffering."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import cv2
import numpy as np

from ai_engine.logging_utils import redact_secrets

logger = logging.getLogger(__name__)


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


class VideoSource:
    """OpenCV capture wrapper for USB webcams, RTSP streams, and local video files."""

    def __init__(
        self,
        source: str | int,
        width: int = 1280,
        height: int = 720,
        reconnect_seconds: float = 3.0,
        max_reconnect_attempts: int = 5,
        loop_file: bool = False,
        capture_factory: Callable[[int | str], Any] | None = None,
    ) -> None:
        self.spec = parse_source(source)
        self.width = width
        self.height = height
        self.reconnect_seconds = reconnect_seconds
        self.max_reconnect_attempts = max_reconnect_attempts
        self.loop_file = loop_file
        self._capture_factory = capture_factory or self._default_capture_factory

        self._cap: Any = None
        self._cap_lock = threading.Lock()
        self.source_fps: float = 0.0
        self.total_frames: int = 0
        self.frame_width: int = 0
        self.frame_height: int = 0
        self.duration_seconds: float = 0.0
        self.frames_read: int = 0
        self.current_frame_index: int = 0
        self.reconnect_count: int = 0

    @staticmethod
    def _default_capture_factory(endpoint: int | str) -> cv2.VideoCapture:
        if isinstance(endpoint, str) and endpoint.lower().startswith(("rtsp://", "rtsps://")):
            return cv2.VideoCapture(endpoint, cv2.CAP_FFMPEG)
        return cv2.VideoCapture(endpoint)

    def open(self) -> None:
        """Open the capture device or video file and read source metadata."""
        if self._cap is not None:
            self.release()

        cap = self._capture_factory(self.spec.endpoint)
        if cap is None or not cap.isOpened():
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            safe_ep = redact_secrets(str(self.spec.endpoint))
            raise CameraError(f"Failed to open {self.spec.kind.value} source: {safe_ep}")

        if self.spec.is_live and self.width > 0 and self.height > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.source_fps = fps if 0.5 <= fps <= 240.0 else 0.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.total_frames = total if (not self.spec.is_live and total > 0) else 0
        self.frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.duration_seconds = (
            float(self.total_frames) / self.source_fps
            if (self.total_frames > 0 and self.source_fps > 0.0)
            else 0.0
        )
        self.current_frame_index = 0
        self._cap = cap
        logger.info(
            "Opened %s source %s (%dx%d, source_fps=%.2f, total_frames=%d, duration=%.1fs)",
            self.spec.kind.value,
            redact_secrets(self.spec.display_name),
            self.frame_width,
            self.frame_height,
            self.source_fps,
            self.total_frames,
            self.duration_seconds,
        )

    @property
    def current_timestamp_sec(self) -> float:
        """Elapsed playback timestamp in seconds for uploaded videos based on read frames."""
        fps = self.source_fps if self.source_fps > 0.5 else 30.0
        return float(self.current_frame_index) / float(fps)

    def _resize_if_needed(self, frame: np.ndarray) -> np.ndarray:
        if self.width <= 0 or self.height <= 0:
            return frame
        h, w = frame.shape[:2]
        if w == self.width and h == self.height:
            return frame
        scale = min(self.width / max(w, 1), self.height / max(h, 1))
        if scale >= 1.0:
            return frame
        new_w = max(2, int(round(w * scale)))
        new_h = max(2, int(round(h * scale)))
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def reconnect(self) -> bool:
        """Attempt bounded reconnection for live RTSP/webcam streams."""
        if not self.spec.is_live:
            return False
        for attempt in range(1, self.max_reconnect_attempts + 1):
            self.reconnect_count += 1
            logger.warning(
                "Reconnecting to %s (attempt %d/%d)...",
                redact_secrets(self.spec.display_name),
                attempt,
                self.max_reconnect_attempts,
            )
            try:
                self.open()
                return True
            except CameraError:
                time.sleep(min(self.reconnect_seconds, 5.0))
        return False

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read next frame, handling EOF looping or live stream reconnection."""
        if self._cap is None:
            self.open()

        with self._cap_lock:
            try:
                ok, frame = self._cap.read()
            except Exception as exc:
                logger.warning("Capture read error on %s: %s", redact_secrets(self.spec.display_name), exc)
                ok, frame = False, None

            if ok and frame is not None and frame.size > 0 and frame.ndim == 3:
                self.frames_read += 1
                self.current_frame_index += 1
                return True, self._resize_if_needed(frame)

            if self.spec.kind == SourceKind.VIDEO_FILE:
                if self.loop_file and self.frames_read > 0:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok2, frame2 = self._cap.read()
                    if ok2 and frame2 is not None and frame2.size > 0:
                        self.frames_read += 1
                        self.current_frame_index = 1
                        return True, self._resize_if_needed(frame2)
                return False, None

        if self.reconnect():
            with self._cap_lock:
                ok2, frame2 = self._cap.read()
                if ok2 and frame2 is not None and frame2.size > 0:
                    self.frames_read += 1
                    self.current_frame_index += 1
                    return True, self._resize_if_needed(frame2)
        return False, None

    def seek_frame(self, frame_index: int) -> bool:
        """Seek uploaded video to a specific 0-based frame index."""
        if self.spec.is_live or self._cap is None:
            return False
        with self._cap_lock:
            target = max(0, int(frame_index))
            if self.total_frames > 0:
                target = min(target, max(0, self.total_frames - 1))
            ok = bool(self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(target)))
            if ok:
                self.current_frame_index = target
            return ok

    def seek_delta_seconds(self, delta_seconds: float) -> bool:
        """Seek forward/backward by delta_seconds in uploaded video."""
        fps = self.source_fps if self.source_fps > 0.0 else 25.0
        target = self.current_frame_index + int(round(delta_seconds * fps))
        return self.seek_frame(target)

    def release(self) -> None:
        with self._cap_lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                finally:
                    self._cap = None

    def __enter__(self) -> "VideoSource":
        self.open()
        return self

    def __exit__(self, *_: Any) -> None:
        self.release()


class BoundedFrameBuffer:
    """Thread-safe bounded frame queue that drops oldest frames on overflow."""

    def __init__(self, maxsize: int = 4) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = maxsize
        self._queue: deque[tuple[float, Any]] = deque()
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._not_full = threading.Condition(self._lock)
        self.dropped_frames = 0
        self.pushed_frames = 0
        self._closed = False

    def push(self, frame: Any, timestamp: float | None = None) -> None:
        ts = time.monotonic() if timestamp is None else timestamp
        with self._lock:
            if self._closed:
                return
            if len(self._queue) >= self.maxsize:
                self._queue.popleft()
                self.dropped_frames += 1
            self._queue.append((ts, frame))
            self.pushed_frames += 1
            self._not_empty.notify()

    def push_blocking(self, frame: Any, timestamp: float | None = None, timeout: float = 0.05) -> bool:
        """Push without dropping frames, waiting up to timeout when full (used for ordered playback)."""
        ts = time.monotonic() if timestamp is None else timestamp
        with self._lock:
            if self._closed:
                return False
            if len(self._queue) >= self.maxsize:
                self._not_full.wait(timeout=timeout)
            if self._closed or len(self._queue) >= self.maxsize:
                return False
            self._queue.append((ts, frame))
            self.pushed_frames += 1
            self._not_empty.notify()
            return True

    def pop(self, timeout: float = 0.05) -> tuple[float, Any] | None:
        with self._lock:
            if not self._queue and not self._closed:
                self._not_empty.wait(timeout=timeout)
            if not self._queue:
                return None
            item = self._queue.popleft()
            self._not_full.notify()
            return item

    def pop_latest(self, timeout: float = 0.05) -> tuple[float, Any] | None:
        """Return newest frame and discard older queued frames to avoid latency buildup."""
        with self._lock:
            if not self._queue and not self._closed:
                self._not_empty.wait(timeout=timeout)
            if not self._queue:
                return None
            dropped = len(self._queue) - 1
            if dropped > 0:
                self.dropped_frames += dropped
            item = self._queue[-1]
            self._queue.clear()
            self._not_full.notify_all()
            return item

    def clear(self) -> int:
        with self._lock:
            n = len(self._queue)
            self._queue.clear()
            self._not_full.notify_all()
            return n

    def reopen(self) -> None:
        with self._lock:
            self._closed = False
            self._queue.clear()
            self._not_full.notify_all()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._not_empty.notify_all()
            self._not_full.notify_all()

    def __len__(self) -> int:
        with self._lock:
            return len(self._queue)
