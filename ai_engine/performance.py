"""20-FPS ceiling limiter, actual rolling FPS/latency monitors, and GPU memory tracking."""

from __future__ import annotations

import time
from collections import deque
from typing import Callable

import torch


class FpsLimiter:
    """Enforces a strict processing ceiling (never exceeding max_fps <= 20)."""

    def __init__(
        self,
        max_fps: int = 20,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not (1 <= max_fps <= 20):
            raise ValueError(f"max_fps must be in [1, 20], got {max_fps}")
        self.max_fps = max_fps
        self.min_interval = 1.0 / float(max_fps)
        self._clock = clock
        self._sleep = sleeper
        self._last_tick: float | None = None

    def pace(self) -> float:
        """Sleep only if needed so consecutive iterations never exceed max_fps."""
        now = self._clock()
        if self._last_tick is not None:
            elapsed = now - self._last_tick
            remaining = self.min_interval - elapsed
            if remaining > 0.0:
                self._sleep(remaining)
                now = self._clock()
        self._last_tick = now
        return now


class RollingFps:
    """Computes genuine observed processing FPS from monotonic frame timestamps."""

    def __init__(self, window: int = 30, clock: Callable[[], float] = time.monotonic) -> None:
        self._timestamps: deque[float] = deque(maxlen=max(2, window))
        self._clock = clock

    def tick(self, timestamp: float | None = None) -> float:
        ts = self._clock() if timestamp is None else timestamp
        self._timestamps.append(ts)
        return self.fps

    @property
    def fps(self) -> float:
        if len(self._timestamps) < 2:
            return 0.0
        span = self._timestamps[-1] - self._timestamps[0]
        if span <= 0.0:
            return 0.0
        return float((len(self._timestamps) - 1) / span)


class RollingLatency:
    """Tracks rolling per-frame inference latency in milliseconds."""

    def __init__(self, window: int = 30) -> None:
        self._samples_ms: deque[float] = deque(maxlen=max(1, window))

    def add(self, latency_ms: float) -> None:
        self._samples_ms.append(max(0.0, float(latency_ms)))

    @property
    def avg_ms(self) -> float:
        if not self._samples_ms:
            return 0.0
        return float(sum(self._samples_ms) / len(self._samples_ms))


def get_gpu_memory_mb() -> dict[str, float] | None:
    """Return allocated and reserved CUDA memory in MiB if CUDA is active."""
    try:
        if not torch.cuda.is_available():
            return None
        return {
            "allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2),
            "reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 * 1024), 2),
        }
    except Exception:
        return None
