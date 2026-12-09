from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_engine.camera.source import VideoSource


@pytest.fixture
def video_file(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    assert writer.isOpened()
    for index in range(10):
        writer.write(np.full((48, 64, 3), index * 10, dtype=np.uint8))
    writer.release()
    return path


def test_reads_all_frames_and_reports_end(video_file):
    source = VideoSource(str(video_file))
    assert source.open() is True
    frames = 0
    while True:
        frame = source.read()
        if frame is None:
            break
        assert frame.shape == (48, 64, 3)
        frames += 1
    assert frames == 10
    status = source.status()
    assert status["ended"] is True
    assert status["source_type"] == "file"
    source.close()


def test_loop_file(video_file):
    source = VideoSource(str(video_file), loop_file=True)
    assert source.open()
    for _ in range(15):
        assert source.read() is not None
    assert source.frames_read == 15
    source.close()


def test_missing_file_is_not_healthy(tmp_path):
    source = VideoSource(str(tmp_path / "missing.mp4"), reconnect_seconds=0)
    assert source.open() is False
    assert source.health() is False
    assert source.read() is None
    assert source.reconnect_count >= 1
    assert "not found" in (source.last_error or "")


def test_invalid_stream_open_failure():
    source = VideoSource("rtsp://127.0.0.1:1/does-not-exist", reconnect_seconds=0)
    assert source.open() is False
    assert source.status()["healthy"] is False
