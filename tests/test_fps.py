import time

import pytest

from ai_engine.inference.fps import FpsLimiter, RollingAverage, RollingFps


def test_fps_limiter_enforces_interval_and_caps():
    limiter = FpsLimiter(max_fps=100)
    started = time.monotonic()
    for _ in range(5):
        limiter.wait()
    elapsed = time.monotonic() - started
    assert elapsed >= 4 * limiter.interval * 0.8
    with pytest.raises(ValueError):
        FpsLimiter(max_fps=25)
    with pytest.raises(ValueError):
        FpsLimiter(max_fps=0)


def test_rolling_fps_and_average():
    rolling = RollingFps(window=5)
    for index in range(5):
        rolling.record(index * 0.05)
    assert rolling.fps() == pytest.approx(20.0)
    average = RollingAverage(window=3)
    for value in (10, 20, 30):
        average.record(value)
    assert average.mean() == pytest.approx(20.0)
    assert average.max() == 30
