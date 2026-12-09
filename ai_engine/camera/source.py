"""USB, file and RTSP video source with explicit health and reconnection."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


class VideoSource:
    def __init__(
        self,
        source: int | str,
        width: int = 1280,
        height: int = 720,
        fps: float = 20.0,
        reconnect_seconds: float = 3.0,
        loop_file: bool = False,
    ) -> None:
        self.source = source
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.reconnect_seconds = float(reconnect_seconds)
        self.loop_file = bool(loop_file)
        self.capture: cv2.VideoCapture | None = None
        self.opened = False
        self.ended = False
        self.last_error: str | None = None
        self.last_attempt = 0.0
        self.frames_read = 0
        self.reconnect_count = 0
        self.open_count = 0
        self.frame_width = 0
        self.frame_height = 0
        self.source_fps = 0.0
        self.is_file = isinstance(source, str) and not source.lower().startswith(("rtsp://", "http://", "https://"))

    def open(self) -> bool:
        self.last_attempt = time.monotonic()
        self.close()
        if self.is_file and not Path(self.source).exists():
            self.opened = False
            self.last_error = f"video file not found: {self.source}"
            return False
        try:
            capture = cv2.VideoCapture(self.source)
            if not capture.isOpened():
                self.opened = False
                self.last_error = f"unable to open video source {self.source!r}"
                capture.release()
                return False
            if not self.is_file:
                if self.width > 0:
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                if self.height > 0:
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                if self.fps > 0:
                    capture.set(cv2.CAP_PROP_FPS, self.fps)
            self.frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            self.capture = capture
            self.opened = True
            self.ended = False
            self.last_error = None
            self.open_count += 1
            return True
        except Exception as exc:
            self.opened = False
            self.last_error = str(exc)
            return False

    def _maybe_reconnect(self) -> bool:
        if self.opened:
            return True
        if self.is_file and self.ended:
            return False
        if (time.monotonic() - self.last_attempt) < self.reconnect_seconds:
            return False
        self.reconnect_count += 1
        return self.open()

    def read(self) -> np.ndarray | None:
        if not self.opened or self.capture is None:
            if not self._maybe_reconnect():
                return None
        if self.capture is None:
            return None
        ok, frame = self.capture.read()
        if not ok or frame is None:
            self.last_error = "frame read failed or stream ended"
            self.close()
            if self.is_file and self.loop_file:
                self.ended = False
                self.open()
                if self.opened and self.capture is not None:
                    self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self.capture.read()
                    if ok and frame is not None:
                        self.frames_read += 1
                        return frame
            if self.is_file:
                self.ended = True
            return None
        self.frames_read += 1
        return frame

    def health(self) -> bool:
        return self.opened and not self.ended

    def status(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "source_type": "file" if self.is_file else ("webcam" if isinstance(self.source, int) else "network"),
            "opened": self.opened,
            "healthy": self.health(),
            "ended": self.ended,
            "resolution": [self.frame_width, self.frame_height],
            "source_fps": self.source_fps,
            "frames_read": self.frames_read,
            "reconnect_count": self.reconnect_count,
            "last_error": self.last_error,
        }

    def close(self) -> None:
        if self.capture is not None:
            try:
                self.capture.release()
            except Exception:
                pass
        self.capture = None
        self.opened = False

    def __enter__(self) -> "VideoSource":
        if not self.open():
            raise CameraError(self.last_error or "failed to open camera")
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
