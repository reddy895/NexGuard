"""Tests for AccidentAnalyzer multi-frame verification and false-positive suppression."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ai_engine.accident_analyzer import AccidentAnalyzer, ModelUnavailableError
from ai_engine.tracker import KinematicAssessment
from training.spatial_model import SpatialAccidentNet
from training.temporal_model import TemporalAccidentGRU


class _StubSpatial(SpatialAccidentNet):
    def __init__(self, prob_accident: float) -> None:
        super().__init__(pretrained=False)
        self._prob = prob_accident

    def set_prob(self, prob_accident: float) -> None:
        self._prob = prob_accident

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ones((x.shape[0], 576), dtype=torch.float32) * self._prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x))


class _StubHead(nn.Module):
    def __init__(self, parent: _StubSpatial) -> None:
        super().__init__()
        self._parent = parent

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        p = max(1e-4, min(1.0 - 1e-4, self._parent._prob))
        logit = float(np.log(p / (1.0 - p)))
        return torch.tensor([[0.0, logit]], dtype=torch.float32)


class _StubTemporal(TemporalAccidentGRU):
    def __init__(self, prob_accident: float) -> None:
        super().__init__(input_dim=576, hidden_dim=16)
        self._prob = prob_accident

    def set_prob(self, prob_accident: float) -> None:
        self._prob = prob_accident

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        p = max(1e-4, min(1.0 - 1e-4, self._prob))
        logit = float(np.log(p / (1.0 - p)))
        return torch.tensor([[0.0, logit]], dtype=torch.float32)


def _make_stub_analyzer(prob: float, confirm_frames: int = 3, cooldown: float = 30.0) -> tuple[AccidentAnalyzer, _StubSpatial, _StubTemporal]:
    sp = _StubSpatial(prob)
    sp.head = _StubHead(sp)
    tm = _StubTemporal(prob)
    analyzer = AccidentAnalyzer(
        spatial_model_path="unused.pt",
        temporal_model_path="unused_t.pt",
        device="cpu",
        threshold=0.65,
        temporal_window=6,
        confirm_frames=confirm_frames,
        cooldown_seconds=cooldown,
        spatial_model=sp,
        temporal_model=tm,
    )
    return analyzer, sp, tm


def test_missing_checkpoint_raises_explicit_error(tmp_path: Path) -> None:
    analyzer = AccidentAnalyzer(tmp_path / "missing_s.pt", tmp_path / "missing_t.pt", device="cpu")
    try:
        analyzer.load()
        assert False, "Expected ModelUnavailableError"
    except ModelUnavailableError:
        pass


def test_multiframe_confirmation_and_cooldown() -> None:
    analyzer, _, _ = _make_stub_analyzer(prob=0.92, confirm_frames=3, cooldown=60.0)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    kin = KinematicAssessment("COLLISION_CUE", collision_score=0.80, braking_detected=True, congestion_detected=False, involved_track_ids=(1, 2))

    d1 = analyzer.analyze(frame, kin, vehicle_count=2, now=1.0)
    assert d1.accident_status == "SUSPECTED"
    assert d1.confirmed_now is False

    d2 = analyzer.analyze(frame, kin, vehicle_count=2, now=2.0)
    assert d2.accident_status == "SUSPECTED"
    assert d2.confirmed_now is False

    d3 = analyzer.analyze(frame, kin, vehicle_count=2, now=3.0)
    assert d3.accident_status == "CONFIRMED"
    assert d3.confirmed_now is True

    # Subsequent frame stays CONFIRMED but does NOT re-trigger dispatch inside cooldown
    d4 = analyzer.analyze(frame, kin, vehicle_count=2, now=4.0)
    assert d4.accident_status == "CONFIRMED"
    assert d4.confirmed_now is False


def test_sudden_braking_without_collision_suppresses_false_positive() -> None:
    analyzer, _, _ = _make_stub_analyzer(prob=0.72, confirm_frames=2)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    braking_only = KinematicAssessment("SUDDEN_BRAKING", collision_score=0.0, braking_detected=True, congestion_detected=False, involved_track_ids=())

    for t in range(5):
        decision = analyzer.analyze(frame, braking_only, vehicle_count=2, now=float(t))
        assert decision.accident_status != "CONFIRMED"
        assert decision.confirmed_now is False


def test_causal_visual_kinematic_alignment_and_static_scene_suppression() -> None:
    analyzer, sp, tm = _make_stub_analyzer(prob=0.92, confirm_frames=3, cooldown=30.0)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    parked = KinematicAssessment("CONGESTION_OR_STOP", collision_score=0.0, braking_detected=False, congestion_detected=True, involved_track_ids=())

    # Stationary parked cars with noisy visual score must NOT fire SUSPECTED repeatedly
    d_parked = analyzer.analyze(frame, parked, vehicle_count=2, now=1.0)
    assert d_parked.accident_status == "NONE"

    # Real impact peak visually at t=5.0s followed 0.6s later by physical shock at t=5.6..5.8s
    moving_normal = KinematicAssessment("NORMAL", collision_score=0.0, braking_detected=False, congestion_detected=False, involved_track_ids=())
    sp.set_prob(0.94)
    tm.set_prob(0.95)
    analyzer.analyze(frame, moving_normal, vehicle_count=2, now=5.0)

    sp.set_prob(0.35)
    tm.set_prob(0.30)
    kin_shock = KinematicAssessment("COLLISION_CUE", collision_score=0.75, braking_detected=True, congestion_detected=False, involved_track_ids=(8,), has_post_impact_anomaly=True)
    d1 = analyzer.analyze(frame, kin_shock, vehicle_count=2, now=5.6)
    d2 = analyzer.analyze(frame, moving_normal, vehicle_count=2, now=5.65)
    d3 = analyzer.analyze(frame, moving_normal, vehicle_count=2, now=5.70)
    assert d1.accident_status == "SUSPECTED"
    assert d2.accident_status == "SUSPECTED"
    assert d3.accident_status == "CONFIRMED"
    assert d3.involved_track_ids == (8,)

