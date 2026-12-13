"""Hybrid Spatial + Temporal GRU + ByteTrack Kinematic Accident Analyzer."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ai_engine.config import resolve_device
from ai_engine.tracker import KinematicAssessment
from training.spatial_dataset import IMAGENET_MEAN, IMAGENET_STD
from training.spatial_model import SpatialAccidentNet, load_spatial_checkpoint
from training.temporal_model import TemporalAccidentGRU, load_temporal_checkpoint


class ModelUnavailableError(RuntimeError):
    """Raised when required trained accident model checkpoints cannot be loaded."""


@dataclass(frozen=True)
class AccidentDecision:
    """Per-frame multi-signal accident assessment and confirmation state."""

    spatial_prob: float
    temporal_prob: float
    kinematic_score: float
    combined_confidence: float
    motion_state: str
    accident_status: str  # NONE | SUSPECTED | CONFIRMED
    confirmed_now: bool  # True only on the frame an incident transitions to CONFIRMED (respecting cooldown)
    consecutive_hits: int
    involved_track_ids: tuple[int, ...]
    suspected_track_ids: tuple[int, ...] = ()


class AccidentAnalyzer:
    """Combines MobileNetV3 spatial features, Attention-GRU temporal classifier, and kinematics."""

    def __init__(
        self,
        spatial_model_path: str | Path,
        temporal_model_path: str | Path,
        device: str = "auto",
        threshold: float = 0.65,
        temporal_window: int = 12,
        confirm_frames: int = 5,
        cooldown_seconds: float = 60.0,
        spatial_model: SpatialAccidentNet | None = None,
        temporal_model: TemporalAccidentGRU | None = None,
    ) -> None:
        self.spatial_path = Path(spatial_model_path)
        self.temporal_path = Path(temporal_model_path)
        self.device = resolve_device(device)
        self.threshold = threshold
        self.temporal_window = temporal_window
        self.confirm_frames = max(1, confirm_frames)
        self.cooldown_seconds = cooldown_seconds

        self._spatial: SpatialAccidentNet | None = spatial_model
        self._temporal: TemporalAccidentGRU | None = temporal_model
        self._image_size = 224
        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._embedding_window: deque[torch.Tensor] = deque(maxlen=temporal_window)

        self._consecutive_hits = 0
        self._confirmed = False
        self._last_alert_at: float | None = None
        self._recent_kinematic_peak = 0.0
        self._recent_visual_peak = 0.0
        self._visual_history: deque[tuple[float, float]] = deque(maxlen=40)
        self._recent_involved_tracks: tuple[int, ...] = ()

    @property
    def is_loaded(self) -> bool:
        return self._spatial is not None and self._temporal is not None

    def load(self) -> None:
        if self._spatial is None:
            if not self.spatial_path.exists():
                raise ModelUnavailableError(
                    f"Trained spatial model missing: {self.spatial_path}. Run `bash scripts/train.sh`."
                )
            model, ckpt = load_spatial_checkpoint(self.spatial_path, device=self.device)
            self._spatial = model
            self._image_size = int(ckpt.get("meta", {}).get("image_size", 224))

        if self._temporal is None:
            if not self.temporal_path.exists():
                raise ModelUnavailableError(
                    f"Trained temporal model missing: {self.temporal_path}. Run `bash scripts/train.sh`."
                )
            t_model, t_ckpt = load_temporal_checkpoint(self.temporal_path, device=self.device)
            self._temporal = t_model
            win = int(t_ckpt.get("meta", {}).get("window", self.temporal_window))
            if win != self.temporal_window:
                self.temporal_window = win
                self._embedding_window = deque(self._embedding_window, maxlen=win)

    def reset(self) -> None:
        """Reset temporal sequence buffer and incident confirmation state."""
        self._embedding_window.clear()
        self._consecutive_hits = 0
        self._confirmed = False
        self._recent_kinematic_peak = 0.0
        self._recent_visual_peak = 0.0
        self._visual_history.clear()
        self._recent_involved_tracks = ()

    @torch.inference_mode()
    def _infer_models(self, frame_bgr: np.ndarray) -> tuple[float, float]:
        if not self.is_loaded:
            self.load()
        assert self._spatial is not None and self._temporal is not None

        resized = cv2.resize(frame_bgr, (self._image_size, self._image_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device=self.device, dtype=torch.float32).div_(255.0)
        tensor = (tensor - self._mean).div_(self._std)

        emb = self._spatial.extract_features(tensor)  # [1, 576]
        sp_logits = self._spatial.head(emb)
        sp_prob = float(torch.softmax(sp_logits, dim=1)[0, 1].item())

        self._embedding_window.append(emb.squeeze(0).detach().cpu())
        seq_list = list(self._embedding_window)
        if len(seq_list) < self.temporal_window:
            pad = [seq_list[0]] * (self.temporal_window - len(seq_list))
            seq_tensor = torch.stack(pad + seq_list, dim=0).unsqueeze(0).to(self.device)
        else:
            seq_tensor = torch.stack(seq_list, dim=0).unsqueeze(0).to(self.device)

        tm_logits = self._temporal(seq_tensor)
        tm_prob = float(torch.softmax(tm_logits, dim=1)[0, 1].item())
        return sp_prob, tm_prob

    def analyze(
        self,
        frame_bgr: np.ndarray,
        kinematics: KinematicAssessment,
        vehicle_count: int,
        now: float | None = None,
    ) -> AccidentDecision:
        """Evaluate current frame + temporal history + vehicle kinematics with FP suppression."""
        sp_prob, tm_prob = self._infer_models(frame_bgr)
        kin_score = float(kinematics.collision_score)

        if len(self._embedding_window) >= max(4, self.temporal_window // 2):
            visual_prob = 0.40 * sp_prob + 0.60 * tm_prob
        else:
            visual_prob = 0.70 * sp_prob + 0.30 * tm_prob

        # Track recent physical collision peak over the temporal confirmation horizon
        if kin_score >= 0.30:
            self._recent_kinematic_peak = max(kin_score, self._recent_kinematic_peak * 0.90)
            if kinematics.involved_track_ids:
                self._recent_involved_tracks = kinematics.involved_track_ids
        else:
            self._recent_kinematic_peak *= 0.88
            if self._recent_kinematic_peak < 0.15:
                self._recent_involved_tracks = ()

        ts = time.monotonic() if now is None else now
        if vehicle_count > 0:
            self._visual_history.append((ts, visual_prob))
            while self._visual_history and (ts - self._visual_history[0][0]) > 1.0:
                self._visual_history.popleft()
            self._recent_visual_peak = max((v for _, v in self._visual_history), default=visual_prob)
        else:
            self._visual_history.clear()
            self._recent_visual_peak *= 0.70

        effective_kin = max(kin_score, self._recent_kinematic_peak)
        # Allow causal 1.0s visual-kinematic alignment ONLY when physical impact kinematics exist
        effective_visual = max(visual_prob, self._recent_visual_peak * 0.94) if effective_kin >= 0.30 else visual_prob
        combined = min(1.0, 0.58 * effective_visual + 0.42 * effective_kin)

        # False-positive suppression:
        if vehicle_count == 0:
            combined *= 0.35
        elif kinematics.motion_state in {"SUDDEN_BRAKING", "CONGESTION_OR_STOP"} and effective_kin < 0.25:
            combined *= 0.68

        if kinematics.motion_state == "COLLISION_CUE" and effective_visual >= 0.45:
            combined = min(1.0, max(combined, 0.55 * effective_visual + 0.45 * effective_kin))

        # Strong sustained multi-vehicle physical collision cues confirm even when camera angle yields low visual CNN score
        active_involved = kinematics.involved_track_ids or self._recent_involved_tracks
        if (
            kinematics.motion_state == "COLLISION_CUE"
            and len(active_involved) >= 2
            and kinematics.has_post_impact_anomaly
            and effective_kin >= 0.72
        ):
            combined = min(1.0, max(combined, 0.30 * effective_visual + 0.75 * effective_kin))

        # Mandatory multi-signal gate: never confirm an accident from visual score alone without physical interaction
        has_physical_collision = effective_kin >= 0.30 or (
            kinematics.has_post_impact_anomaly and effective_kin >= 0.22
        )
        candidate_hit = (combined >= self.threshold) and (vehicle_count > 0) and has_physical_collision

        if candidate_hit:
            self._consecutive_hits += 1
        else:
            self._consecutive_hits = max(0, self._consecutive_hits - 1)
            if self._consecutive_hits < self.confirm_frames:
                self._confirmed = False

        confirmed_now = False
        suspected_ids = kinematics.suspected_track_ids or active_involved

        # Suppress false SUSPECTED alerts on stationary parked vehicles when no motion anomaly exists
        visual_suspect = (
            visual_prob >= self.threshold * 1.15
            and (kinematics.motion_state != "CONGESTION_OR_STOP" or effective_kin >= 0.12)
        )
        if self._consecutive_hits >= self.confirm_frames and candidate_hit:
            if not self._confirmed:
                cooldown_ok = (
                    self._last_alert_at is None or (ts - self._last_alert_at) >= self.cooldown_seconds
                )
                self._confirmed = True
                if cooldown_ok:
                    confirmed_now = True
                    self._last_alert_at = ts
            status = "CONFIRMED"
        elif (
            self._consecutive_hits >= 1
            or (vehicle_count > 0 and (effective_kin >= 0.30 or visual_suspect))
        ):
            status = "SUSPECTED"
        else:
            status = "NONE"

        return AccidentDecision(
            spatial_prob=round(sp_prob, 4),
            temporal_prob=round(tm_prob, 4),
            kinematic_score=round(effective_kin, 4),
            combined_confidence=round(combined, 4),
            motion_state=kinematics.motion_state,
            accident_status=status,
            confirmed_now=confirmed_now,
            consecutive_hits=self._consecutive_hits,
            involved_track_ids=active_involved if status == "CONFIRMED" else (),
            suspected_track_ids=suspected_ids if status == "SUSPECTED" else (),
        )

