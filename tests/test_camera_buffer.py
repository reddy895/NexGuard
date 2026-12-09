import numpy as np
import pytest

from ai_engine.camera.buffer import BoundedFrameBuffer


def frame(value):
    return np.full((4, 4, 3), value, dtype=np.uint8)


def test_buffer_is_bounded_and_drops_oldest():
    buffer = BoundedFrameBuffer(maxsize=2)
    assert buffer.put(frame(1), 1.0) is False
    assert buffer.put(frame(2), 2.0) is False
    assert buffer.put(frame(3), 3.0) is True
    assert buffer.size == 2
    timestamp, latest = buffer.latest()
    assert timestamp == 3.0
    assert int(latest[0, 0, 0]) == 3
    stats = buffer.stats()
    assert stats["total_received"] == 3
    assert stats["total_dropped"] == 1


def test_none_and_invalid_configuration_rejected():
    with pytest.raises(ValueError):
        BoundedFrameBuffer(maxsize=0)
    buffer = BoundedFrameBuffer()
    with pytest.raises(ValueError):
        buffer.put(None)


def test_clear():
    buffer = BoundedFrameBuffer()
    buffer.put(frame(1))
    buffer.clear()
    assert buffer.latest() is None
