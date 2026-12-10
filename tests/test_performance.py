"""Tests for 20-FPS ceiling enforcement, rolling FPS/latency, and GPU memory probe."""

from __future__ import annotations

import pytest

from ai_engine.performance import FpsLimiter, RollingFps, RollingLatency, get_gpu_memory_mb


def test_fps_limiter_rejects_above_20() -> None:
    with pytest.raises(ValueError):
        FpsLimiter(max_fps=25)


def test_fps_limiter_caps_observed_rate_under_20() -> None:
    now = 0.0

    def clock() -> float:
        return now

    def sleeper(dt: float) -> None:
        nonlocal now
        now += dt

    limiter = FpsLimiter(max_fps=20, clock=clock, sleeper=sleeper)
    rolling = RollingFps(window=20, clock=clock)
    for _ in range(25):
        ts = limiter.pace()
        rolling.tick(ts)
        now += 0.01  # pretend frame processing took 10ms (< 50ms interval)
    assert rolling.fps <= 20.01


def test_rolling_latency_and_gpu_probe() -> None:
    lat = RollingLatency(window=3)
    lat.add(10.0)
    lat.add(20.0)
    lat.add(30.0)
    assert lat.avg_ms == pytest.approx(20.0)
    mem = get_gpu_memory_mb()
    assert mem is None or ("allocated_mb" in mem and "reserved_mb" in mem)
