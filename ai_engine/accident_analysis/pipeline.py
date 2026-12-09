"""End-to-end accident analysis per frame.

Detection is used only to localise/track vehicles. The trained spatial model,
the trained temporal GRU (over its own embeddings) and tracker kinematics provide
the accident decision, which is then verified over consecutive frames.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from ai_engine.detection.detector import VehicleDetector
from ai_engine.tracking.kinematics import summarize_kinematics
from ai_engine.tracking.tracker import MultiObjectTracker, Track

from .spatial_classifier import SpatialAccidentClassifier
from .temporal_classifier import TemporalAccidentClassifier
from .verifier import AccidentVerifier, VerificationResult


@dataclass
class FrameAnalysis:
    timestamp: float
    detections: int
    tracks: list[dict]
    spatial_probability: float
    temporal_probability: float | None
    kinematic_score: float
    motion_state: str
    verification: VerificationResult
    inference_ms: float
    degraded_reason: str | None = None

    def as_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "detections": self.detections,
            "tracks": len(self.tracks),
            "spatial_probability": self.spatial_probability,
            "temporal_probability": self.temporal_probability,
            "kinematic_score": self.kinematic_score,
            "motion_state": self.motion_state,
            "verification": self.verification.as_dict(),
            "inference_ms": self.inference_ms,
            "degraded_reason": self.degraded_reason,
        }


class AccidentPipeline:
    def __init__(
        self,
        detector: VehicleDetector,
        tracker: MultiObjectTracker,
        spatial: SpatialAccidentClassifier | None,
        temporal: TemporalAccidentClassifier | None,
        verifier: AccidentVerifier,
        decel_threshold: float = 0.55,
        temporal_every: int = 1,
        embedding_window: int | None = None,
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self.spatial = spatial
        self.temporal = temporal
        self.verifier = verifier
        self.decel_threshold = float(decel_threshold)
        self.temporal_every = max(1, int(temporal_every))
        self.embedding_window = int(
            embedding_window or (temporal.window if temporal is not None else 12)
        )
        self.embeddings: deque[np.ndarray] = deque(maxlen=self.embedding_window)
        self.frame_count = 0
        self._last_temporal: dict | None = None
        self.detector_failures = 0
        self.spatial_failures = 0
        self.temporal_failures = 0

    def reset(self) -> None:
        self.embeddings.clear()
        self.frame_count = 0
        self._last_temporal = None
        self.verifier.reset()

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> FrameAnalysis:
        started = time.perf_counter()
        self.frame_count += 1
        height, width = frame_bgr.shape[:2]
        degraded_reason = None

        detections = self.detector.detect(frame_bgr)
        tracks: list[Track] = self.tracker.update(detections, timestamp, width, height)

        spatial_probability = 0.0
        temporal_probability: float | None = None
        if self.spatial is not None:
            try:
                analysis = self.spatial.analyze(frame_bgr)
                spatial_probability = float(analysis["accident_probability"])
                self.embeddings.append(analysis["embedding"])
            except Exception:
                self.spatial_failures += 1
                raise
        else:
            degraded_reason = "spatial_model_unavailable"

        if self.temporal is not None and len(self.embeddings) >= max(3, self.embedding_window // 2):
            if self.frame_count % self.temporal_every == 0:
                try:
                    self._last_temporal = self.temporal.predict_embeddings(np.stack(self.embeddings))
                except Exception:
                    self.temporal_failures += 1
                    self._last_temporal = None
            if self._last_temporal is not None:
                temporal_probability = float(self._last_temporal["accident_probability"])
        elif self.spatial is not None and self.temporal is None:
            degraded_reason = degraded_reason or "temporal_model_unavailable"

        kinematics = summarize_kinematics(
            [track.kinematics() for track in tracks],
            decel_threshold=self.decel_threshold,
        )
        verification = self.verifier.observe(
            timestamp=timestamp,
            temporal_probability=temporal_probability,
            spatial_probability=spatial_probability,
            kinematic_score=kinematics.cue_score,
            motion_state=kinematics.motion_state,
        )

        return FrameAnalysis(
            timestamp=timestamp,
            detections=len(detections),
            tracks=[track.to_dict() for track in tracks],
            spatial_probability=spatial_probability,
            temporal_probability=temporal_probability,
            kinematic_score=kinematics.cue_score,
            motion_state=kinematics.motion_state,
            verification=verification,
            inference_ms=(time.perf_counter() - started) * 1000.0,
            degraded_reason=degraded_reason,
        )

    def status(self) -> dict[str, Any]:
        return {
            "frames_processed": self.frame_count,
            "spatial_loaded": self.spatial is not None,
            "temporal_loaded": self.temporal is not None,
            "spatial_failures": self.spatial_failures,
            "temporal_failures": self.temporal_failures,
            "embedding_buffer": len(self.embeddings),
            "embedding_window": self.embedding_window,
            "temporal_every": self.temporal_every,
            "verifier": self.verifier.status(),
            "tracker": self.tracker.status(),
        }
