"""Accident event verification across consecutive analysed frames.

A single high score never raises an alert. The verifier requires persistent
evidence, applies a cooldown, and reports why an event was or was not confirmed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class VerificationResult:
    confirmed: bool
    score: float
    temporal_probability: float | None
    spatial_probability: float
    kinematic_score: float
    motion_state: str
    consecutive_confirmations: int
    reason: str

    def as_dict(self) -> dict:
        return asdict(self)


class AccidentVerifier:
    def __init__(
        self,
        threshold: float = 0.65,
        confirm_frames: int = 5,
        cooldown_seconds: float = 60.0,
        temporal_weight: float = 0.55,
        spatial_weight: float = 0.25,
        kinematic_weight: float = 0.20,
    ) -> None:
        if confirm_frames < 1:
            raise ValueError("confirm_frames must be >= 1")
        if not (0.0 < threshold < 1.0):
            raise ValueError("threshold must be between 0 and 1")
        total = temporal_weight + spatial_weight + kinematic_weight
        if total <= 0:
            raise ValueError("at least one evidence weight must be positive")
        self.threshold = float(threshold)
        self.confirm_frames = int(confirm_frames)
        self.cooldown_seconds = float(cooldown_seconds)
        self.temporal_weight = temporal_weight / total
        self.spatial_weight = spatial_weight / total
        self.kinematic_weight = kinematic_weight / total
        self.scores: deque[float] = deque(maxlen=max(confirm_frames * 4, 20))
        self.consecutive = 0
        self.last_confirmed_at: float | None = None
        self.total_observations = 0
        self.total_confirmations = 0
        self.suppressed_by_cooldown = 0

    def combine(self, temporal: float | None, spatial: float, kinematic: float) -> float:
        if temporal is None:
            temporal_weight = 0.0
        else:
            temporal_weight = self.temporal_weight
        spatial_weight = self.spatial_weight
        kinematic_weight = self.kinematic_weight
        total = temporal_weight + spatial_weight + kinematic_weight
        if total <= 0:
            return 0.0
        score = (
            (temporal_weight * float(temporal or 0.0))
            + (spatial_weight * float(spatial))
            + (kinematic_weight * float(kinematic))
        ) / total
        return max(0.0, min(1.0, score))

    def observe(
        self,
        timestamp: float,
        temporal_probability: float | None,
        spatial_probability: float,
        kinematic_score: float,
        motion_state: str = "unknown",
    ) -> VerificationResult:
        self.total_observations += 1
        score = self.combine(temporal_probability, spatial_probability, kinematic_score)
        self.scores.append(score)

        if score >= self.threshold:
            self.consecutive += 1
        else:
            self.consecutive = 0

        confirmed = False
        reason = "below_threshold"
        if self.consecutive >= self.confirm_frames:
            if self.last_confirmed_at is None or (timestamp - self.last_confirmed_at) >= self.cooldown_seconds:
                confirmed = True
                self.last_confirmed_at = float(timestamp)
                self.total_confirmations += 1
                self.consecutive = 0
                reason = "persistent_evidence"
            else:
                self.suppressed_by_cooldown += 1
                reason = "cooldown_suppressed"
        elif score >= self.threshold:
            reason = f"need_{self.confirm_frames - self.consecutive}_more_frames"

        return VerificationResult(
            confirmed=confirmed,
            score=score,
            temporal_probability=temporal_probability,
            spatial_probability=float(spatial_probability),
            kinematic_score=float(kinematic_score),
            motion_state=motion_state,
            consecutive_confirmations=self.consecutive,
            reason=reason,
        )

    def reset(self) -> None:
        self.scores.clear()
        self.consecutive = 0

    def status(self) -> dict:
        return {
            "threshold": self.threshold,
            "confirm_frames": self.confirm_frames,
            "cooldown_seconds": self.cooldown_seconds,
            "consecutive_confirmations": self.consecutive,
            "total_observations": self.total_observations,
            "total_confirmations": self.total_confirmations,
            "suppressed_by_cooldown": self.suppressed_by_cooldown,
            "last_confirmed_at": self.last_confirmed_at,
            "weights": {
                "temporal": self.temporal_weight,
                "spatial": self.spatial_weight,
                "kinematic": self.kinematic_weight,
            },
        }
