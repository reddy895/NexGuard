"""Tests for camera source parsing, video validation, RTSP reconnect, and bounded buffer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ai_engine.camera import (
    BoundedFrameBuffer,
    CameraError,
    SourceKind,
    VideoSource,
    parse_source,
    validate_video_file,
)


class _FakeCapture:
    def __init__(self, frames: list[np.ndarray], fail_after: int | None = None, fps: float = 30.0) -> None:
        self._frames = list(frames)
        self._idx = 0
        self._fail_after = fail_after
        self._fps = fps
        self.released = False

    def isOpened(self) -> bool:
        return True

    def set(self, prop: int, value: float) -> bool:
        return True

    def get(self, prop: int) -> float:
        import cv2

        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(len(self._frames))
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._fail_after is not None and self._idx >= self._fail_after:
            return False, None
        if self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame

    def release(self) -> None:
        self.released = True


def test_parse_source_recognizes_webcam_rtsp_and_video(tmp_path: Path) -> None:
    cam = parse_source("0")
    assert cam.kind == SourceKind.WEBCAM
    assert cam.endpoint == 0
    assert cam.is_live is True

    rtsp = parse_source("rtsp://user:secret@192.168.1.10:554/stream")
    assert rtsp.kind == SourceKind.RTSP
    assert rtsp.is_live is True

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"fake-mp4-header")
    parsed = parse_source(str(vid))
    assert parsed.kind == SourceKind.VIDEO_FILE
    assert parsed.is_live is False


def test_validate_video_file_rejects_missing_empty_and_bad_ext(tmp_path: Path) -> None:
    with pytest.raises(CameraError, match="not found"):
        validate_video_file(tmp_path / "missing.mp4")

    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(CameraError, match="empty"):
        validate_video_file(empty)

    txt = tmp_path / "notes.txt"
    txt.write_text("hello", encoding="utf-8")
    with pytest.raises(CameraError, match="Unsupported video format"):
        validate_video_file(txt)


def test_rtsp_reconnection_recovers_after_stream_drop() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    calls = 0

    def factory(_: Any) -> _FakeCapture:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _FakeCapture([frame], fail_after=1)
        return _FakeCapture([frame, frame])

    src = VideoSource(
        "rtsp://127.0.0.1:8554/live",
        reconnect_seconds=0.01,
        max_reconnect_attempts=2,
        capture_factory=factory,
    )
    src.open()
    ok1, f1 = src.read()
    assert ok1 and f1 is not None
    ok2, f2 = src.read()
    assert ok2 and f2 is not None
    assert src.reconnect_count == 1
    src.release()


def test_video_source_resizes_oversized_frames(tmp_path: Path) -> None:
    vid = tmp_path / "sample.mp4"
    vid.write_bytes(b"data")
    big = np.zeros((1080, 1920, 3), dtype=np.uint8)

    src = VideoSource(str(vid), width=1280, height=720, capture_factory=lambda _: _FakeCapture([big]))
    src.open()
    ok, frame = src.read()
    assert ok and frame is not None
    assert frame.shape[:2] == (720, 1280)
    src.release()


def test_bounded_frame_buffer_drops_oldest_and_counts() -> None:
    buf = BoundedFrameBuffer(maxsize=2)
    for i in range(5):
        buf.push(np.full((8, 8, 3), i, dtype=np.uint8), timestamp=float(i))
    assert buf.dropped_frames == 3
    assert len(buf) == 2
    item = buf.pop_latest()
    assert item is not None
    assert int(item[1][0, 0, 0]) == 4
    assert buf.dropped_frames == 4
