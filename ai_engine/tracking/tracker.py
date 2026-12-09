"""Multi-object tracker: IoU association with constant-velocity prediction.

This is a SORT-family tracker (the same family as ByteTrack) with track
lifecycle management, smoothed velocity and kinematic history. It deliberately
has no heavyweight dependency and reports real tracks only.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from ai_engine.detection.types import Detection, box_iou


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray
    confidence: float
    label: str
    created_at: float
    last_timestamp: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    speed_history: deque = field(default_factory=lambda: deque(maxlen=12))
    center_history: deque = field(default_factory=lambda: deque(maxlen=32))
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    acceleration: float = 0.0
    heading_change_deg: float = 0.0
    _last_heading: float | None = None

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0])

    @property
    def speed(self) -> float:
        return float(self.speed_history[-1]) if self.speed_history else 0.0

    @property
    def confirmed(self) -> bool:
        return self.hits >= 2

    def predict(self) -> np.ndarray:
        return self.bbox + np.array([self.velocity[0], self.velocity[1], self.velocity[0], self.velocity[1]])

    def update(self, detection: Detection, timestamp: float, frame_width: int, frame_height: int) -> None:
        old_center = self.center
        old_speed = self.speed
        old_heading = self._last_heading

        new_bbox = np.asarray(detection.xyxy, dtype=float)
        new_center = np.array([(new_bbox[0] + new_bbox[2]) / 2.0, (new_bbox[1] + new_bbox[3]) / 2.0])
        dt = max(1e-3, float(timestamp) - float(self.last_timestamp))

        displacement = new_center - old_center
        norm_dx = displacement[0] / max(1.0, frame_width)
        norm_dy = displacement[1] / max(1.0, frame_height)
        raw_velocity = np.array([norm_dx / dt, norm_dy / dt])
        alpha = 0.45
        self.velocity = (1 - alpha) * self.velocity + alpha * raw_velocity
        speed = float(np.linalg.norm(self.velocity))
        self.speed_history.append(speed)
        self.acceleration = (speed - old_speed) / dt if old_speed > 0 else 0.0

        heading = math.atan2(self.velocity[1], self.velocity[0]) if speed > 1e-5 else None
        if old_heading is not None and heading is not None:
            delta = abs(math.degrees(math.atan2(math.sin(heading - old_heading), math.cos(heading - old_heading))))
            self.heading_change_deg = delta
        else:
            self.heading_change_deg = 0.0
        self._last_heading = heading

        self.bbox = new_bbox
        self.confidence = detection.confidence
        self.label = detection.label
        self.last_timestamp = float(timestamp)
        self.age += 1
        self.hits += 1
        self.time_since_update = 0
        self.center_history.append(
            (float(timestamp), float(new_center[0] / max(1, frame_width)), float(new_center[1] / max(1, frame_height)))
        )

    def kinematics(self) -> dict:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "speed": self.speed,
            "acceleration": self.acceleration,
            "deceleration": max(0.0, -self.acceleration),
            "heading_change_deg": self.heading_change_deg,
            "hits": self.hits,
            "age": self.age,
            "missed": self.time_since_update,
            "confidence": self.confidence,
            "bbox": [float(v) for v in self.bbox],
            "confirmed": self.confirmed,
        }

    def to_dict(self) -> dict:
        data = self.kinematics()
        data["center"] = [float(v) for v in self.center]
        return data


class MultiObjectTracker:
    def __init__(
        self,
        iou_threshold: float = 0.30,
        max_age: int = 30,
        min_hits: int = 1,
        history_size: int = 32,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.history_size = int(history_size)
        self.tracks: list[Track] = []
        self._next_id = 1
        self.total_created = 0
        self.total_removed = 0

    def _new_track(self, detection: Detection, timestamp: float) -> Track:
        track = Track(
            track_id=self._next_id,
            bbox=np.asarray(detection.xyxy, dtype=float),
            confidence=detection.confidence,
            label=detection.label,
            created_at=float(timestamp),
            last_timestamp=float(timestamp),
        )
        self._next_id += 1
        self.total_created += 1
        return track

    def update(
        self,
        detections: list[Detection],
        timestamp: float,
        frame_width: int,
        frame_height: int,
    ) -> list[Track]:
        for track in self.tracks:
            track.time_since_update += 1

        if not detections and not self.tracks:
            return []

        predicted = [track.predict() for track in self.tracks]
        matches: list[tuple[int, int]] = []
        if predicted and detections:
            cost = np.ones((len(predicted), len(detections)), dtype=float)
            for row, box in enumerate(predicted):
                for col, detection in enumerate(detections):
                    cost[row, col] = 1.0 - box_iou(box, detection.xyxy)
            rows, cols = linear_sum_assignment(cost)
            for row, col in zip(rows, cols):
                if cost[row, col] <= 1.0 - self.iou_threshold:
                    matches.append((int(row), int(col)))

        matched_tracks = {row for row, _ in matches}
        matched_detections = {col for _, col in matches}

        for row, col in matches:
            self.tracks[row].update(detections[col], timestamp, frame_width, frame_height)

        for col, detection in enumerate(detections):
            if col not in matched_detections:
                self.tracks.append(self._new_track(detection, timestamp))

        survivors = []
        for index, track in enumerate(self.tracks):
            if track.time_since_update > self.max_age:
                self.total_removed += 1
                continue
            # A newly created track has time_since_update=0; predicted-but-unmatched
            # tracks keep their last observed box until they age out.
            survivors.append(track)
        self.tracks = survivors
        return [
            track
            for track in sorted(self.tracks, key=lambda t: t.track_id)
            if track.hits >= self.min_hits and track.time_since_update == 0
        ]

    def active_kinematics(self) -> list[dict]:
        return [track.kinematics() for track in self.tracks if track.time_since_update == 0]

    def status(self) -> dict:
        return {
            "active_tracks": len([t for t in self.tracks if t.time_since_update == 0]),
            "total_tracks": len(self.tracks),
            "total_created": self.total_created,
            "total_removed": self.total_removed,
            "next_id": self._next_id,
        }
