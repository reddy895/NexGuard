"""Bounded, thread-safe frame buffer that never grows without limit."""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np


class BoundedFrameBuffer:
    def __init__(self, maxsize: int = 4) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = int(maxsize)
        self._frames: deque[tuple[float, np.ndarray]] = deque(maxlen=self.maxsize)
        self._lock = threading.Lock()
        self.total_received = 0
        self.total_dropped = 0

    def put(self, frame: np.ndarray, timestamp: float | None = None) -> bool:
        if frame is None:
            raise ValueError("cannot buffer a None frame")
        with self._lock:
            dropped = len(self._frames) >= self.maxsize
            if dropped:
                self._frames.popleft()
                self.total_dropped += 1
            self._frames.append((time.monotonic() if timestamp is None else float(timestamp), frame))
            self.total_received += 1
            return dropped

    def latest(self) -> tuple[float, np.ndarray] | None:
        with self._lock:
            if not self._frames:
                return None
            return self._frames[-1]

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._frames)

    def stats(self) -> dict:
        with self._lock:
            return {
                "maxsize": self.maxsize,
                "size": len(self._frames),
                "total_received": self.total_received,
                "total_dropped": self.total_dropped,
            }
