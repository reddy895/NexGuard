"""Kinematic accident cues derived from real tracker histories.

The cues intentionally distinguish normal motion, congestion, stationary
traffic, hard braking and a possible collision. A sudden stop alone is *not*
treated as an accident.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

STATIONARY_SPEED = 0.01
CONGESTION_SPEED = 0.05
HARD_HEADING_DEG = 25.0
COLLISION_HEADING_DEG = 45.0


@dataclass(frozen=True)
class KinematicSummary:
    motion_state: str
    cue_score: float
    max_deceleration: float
    max_acceleration: float
    max_heading_change_deg: float
    max_speed: float
    mean_speed: float
    confirmed_tracks: int
    stationary_ratio: float
    hard_braking_tracks: int

    def as_dict(self) -> dict:
        return asdict(self)


def summarize_kinematics(
    tracks: Iterable[dict],
    decel_threshold: float = 0.55,
    min_speed: float = 0.0,
) -> KinematicSummary:
    tracks = [t for t in tracks if t.get("confirmed", True)]
    if not tracks:
        return KinematicSummary(
            motion_state="empty",
            cue_score=0.0,
            max_deceleration=0.0,
            max_acceleration=0.0,
            max_heading_change_deg=0.0,
            max_speed=0.0,
            mean_speed=0.0,
            confirmed_tracks=0,
            stationary_ratio=0.0,
            hard_braking_tracks=0,
        )

    speeds = [float(t.get("speed", 0.0)) for t in tracks]
    decelerations = [float(t.get("deceleration", 0.0)) for t in tracks]
    accelerations = [float(t.get("acceleration", 0.0)) for t in tracks]
    headings = [float(t.get("heading_change_deg", 0.0)) for t in tracks]

    max_decel = max(decelerations, default=0.0)
    max_accel = max(accelerations, default=0.0)
    max_heading = max(headings, default=0.0)
    max_speed = max(speeds, default=0.0)
    mean_speed = sum(speeds) / len(speeds)
    stationary_ratio = sum(1 for s in speeds if s <= STATIONARY_SPEED) / len(speeds)
    hard_braking = sum(1 for d in decelerations if d >= decel_threshold)

    decel_score = _clip(max_decel / max(1e-6, decel_threshold))
    heading_score = _clip((max_heading - HARD_HEADING_DEG) / (COLLISION_HEADING_DEG - HARD_HEADING_DEG + 1e-6))
    # A collision cue requires deceleration *and* a direction change or a hard stop.
    cue = _clip(0.65 * decel_score * (0.55 + 0.45 * heading_score) + 0.35 * heading_score * decel_score)
    if max_speed < min_speed and decel_score == 0:
        cue = 0.0

    if mean_speed <= STATIONARY_SPEED and max_heading < HARD_HEADING_DEG:
        state = "stationary"
    elif mean_speed <= CONGESTION_SPEED and decel_score < 0.5:
        state = "congestion"
    elif max_decel >= decel_threshold and max_heading >= COLLISION_HEADING_DEG:
        state = "possible_collision"
    elif max_decel >= decel_threshold:
        state = "hard_braking"
    elif max_heading >= HARD_HEADING_DEG:
        state = "sharp_turn"
    else:
        state = "normal"

    return KinematicSummary(
        motion_state=state,
        cue_score=cue,
        max_deceleration=max_decel,
        max_acceleration=max_accel,
        max_heading_change_deg=max_heading,
        max_speed=max_speed,
        mean_speed=mean_speed,
        confirmed_tracks=len(tracks),
        stationary_ratio=stationary_ratio,
        hard_braking_tracks=hard_braking,
    )


def _clip(value: float) -> float:
    return float(max(0.0, min(1.0, value)))
