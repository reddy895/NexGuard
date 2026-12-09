"""Frame-rate limiting and rolling runtime measurements."""

from __future__ import annotations

import time
from collections import deque


class FpsLimiter:
    def __init__(self, max_fps: float = 20.0) -> None:
        if not (0 < max_fps <= 20):
            raise ValueError("max_fps must be > 0 and <= 20")
        self.max_fps = float(max_fps)
        self.interval = 1.0 / self.max_fps
        self._next_deadline: float | None = None
        self.total_wait = 0.0

    def wait(self) -> float:
        now = time.monotonic()
        if self._next_deadline is None:
            self._next_deadline = now
        sleep_for = self._next_deadline - now
        if sleep_for > 0:
            time.sleep(sleep_for)
            self.total_wait += sleep_for
        self._next_deadline += self.interval
        now_after = time.monotonic()
        if self._next_deadline < now_after:
            # We fell behind; do not build an unbounded backlog of catch-up ticks.
            self._next_deadline = now_after
        return max(0.0, sleep_for)

    def reset(self) -> None:
        self._next_deadline = None


class RollingFps:
    def __init__(self, window: int = 30) -> None:
        if window < 2:
            raise ValueError("window must be >= 2")
        self.timestamps: deque[float] = deque(maxlen=window)

    def record(self, timestamp: float | None = None) -> None:
        self.timestamps.append(time.monotonic() if timestamp is None else float(timestamp))

    def fps(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        duration = self.timestamps[-1] - self.timestamps[0]
        if duration <= 0:
            return 0.0
        return (len(self.timestamps) - 1) / duration

    def reset(self) -> None:
        self.timestamps.clear()


class RollingAverage:
    def __init__(self, window: int = 30) -> None:
        self.values: deque[float] = deque(maxlen=max(1, window))

    def record(self, value: float) -> None:
        self.values.append(float(value))

    def mean(self) -> float:
        return sum(self.values) / len(self.values) if self.values else 0.0

    def max(self) -> float:
        return max(self.values) if self.values else 0.0

    def reset(self) -> None:
        self.values.clear()
