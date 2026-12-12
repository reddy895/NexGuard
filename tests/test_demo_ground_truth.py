"""Tests enforcing strict separation between AI model inference and scenario ground-truth metadata."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ai_engine.accident_analyzer import AccidentAnalyzer, AccidentDecision
from ai_engine.config import Settings
from ai_engine.demo_scenarios import DEFAULT_METADATA_PATH, EvaluationMode, GroundTruthEvaluator, get_scenario_by_key
from ai_engine.detector import VehicleDetector
from ai_engine.inference import InferenceEngine


class _RecordingDetector(VehicleDetector):
    def __init__(self) -> None:
        super().__init__(weights="unused.pt", device="cpu")
        self.frames_seen = 0

    def load(self) -> None:
        self._model = object()

    def detect(self, frame: np.ndarray):
        self.frames_seen += 1
        return []


class _AlwaysNoneAnalyzer(AccidentAnalyzer):
    def __init__(self) -> None:
        super().__init__("s.pt", "t.pt", device="cpu")
        self.calls = 0

    def load(self) -> None:
        self._spatial = object()  # type: ignore[assignment]
        self._temporal = object()  # type: ignore[assignment]

    def analyze(self, frame_bgr, kinematics, vehicle_count, now=None):
        self.calls += 1
        return AccidentDecision(0.18, 0.22, 0.0, 0.08, "NORMAL", "NONE", False, 0, ())


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        camera_id="CAM-GT",
        camera_location="Judge Bay",
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "storage/snapshots",
        logs_dir=tmp_path / "storage/logs",
        test_mode=True,
    )


def test_ai_evaluation_mode_never_invents_incidents_from_metadata(tmp_path: Path) -> None:
    scen = get_scenario_by_key("high", metadata_path=DEFAULT_METADATA_PATH)
    dispatched: list[dict] = []
    eng = InferenceEngine(
        settings=_settings(tmp_path),
        source=str(scen.video_path),
        headless=True,
        realtime_playback=False,
        max_frames=165,  # 6.6s @ 25 FPS crosses real HIGH clip onset (5.5s)
        detector=_RecordingDetector(),
        analyzer=_AlwaysNoneAnalyzer(),
        on_incident=lambda p: (dispatched.append(p), "NG-00001")[1],
        scenario_spec=scen,
        evaluation_mode=EvaluationMode.AI_EVALUATION,
    )
    assert eng.run() == 0
    assert eng.incidents_confirmed == 0
    assert dispatched == []
    assert eng.gt_evaluator is not None
    summary = eng.gt_evaluator.summary_dict()
    assert summary["ai_confirmed"] is False
    assert summary["expected_scenario_severity"] == "HIGH"
    assert summary["agreement_status"] == "DISAGREEMENT"
    assert summary["demo_workflow_triggered"] is False


def test_judge_scenario_mode_reports_disagreement_honestly_while_running_workflow(tmp_path: Path) -> None:
    scen = get_scenario_by_key("moderate", metadata_path=DEFAULT_METADATA_PATH)
    dispatched: list[dict] = []
    eng = InferenceEngine(
        settings=_settings(tmp_path),
        source=str(scen.video_path),
        headless=True,
        realtime_playback=False,
        max_frames=280,  # crosses real moderate event_end_timestamp (11.0s @ 24 FPS)
        detector=_RecordingDetector(),
        analyzer=_AlwaysNoneAnalyzer(),
        on_incident=lambda p: (dispatched.append(p), "NG-00001")[1],
        scenario_spec=scen,
        evaluation_mode=EvaluationMode.JUDGE_SCENARIO,
    )
    assert eng.run() == 0
    assert eng.incidents_confirmed == 1
    assert len(dispatched) == 1
    assert dispatched[0]["severity"] == "MODERATE"
    assert dispatched[0]["confidence"] == 0.08  # Honest AI model output, NOT fabricated 95%
    assert Path(str(dispatched[0]["snapshot_path"])).exists()

    summary = eng.gt_evaluator.summary_dict()
    assert summary["ai_confirmed"] is False
    assert summary["agreement_status"] == "DISAGREEMENT"
    assert summary["demo_workflow_triggered"] is True


def test_ground_truth_evaluator_reports_match_and_partial_match() -> None:
    scen = get_scenario_by_key("moderate", metadata_path=DEFAULT_METADATA_PATH)
    ev = GroundTruthEvaluator(scen, EvaluationMode.JUDGE_SCENARIO)
    ev.observe(timestamp_sec=3.5, ai_status="CONFIRMED", ai_severity="LOW", ai_confidence=0.71)
    assert ev.latest.agreement_status == "PARTIAL_MATCH"
    ev.observe(timestamp_sec=4.0, ai_status="CONFIRMED", ai_severity="MODERATE", ai_confidence=0.84)
    assert ev.latest.agreement_status == "MATCH"


def test_real_ai_confirmation_in_judge_mode_suppresses_duplicate_fallback(tmp_path: Path) -> None:
    from ai_engine.detector import Detection

    class _TwoCarDet(_RecordingDetector):
        def __init__(self) -> None:
            super().__init__()
            self._idx = 0

        def detect(self, frame: np.ndarray):
            self._idx += 1
            if self._idx <= 5:
                return [Detection((100, 200, 180, 260), 0.9, 2, "car"), Detection((150, 205, 230, 265), 0.9, 2, "car")]
            return [Detection((145, 200, 225, 260), 0.9, 2, "car"), Detection((160, 205, 240, 265), 0.9, 2, "car")]

    class _RealConfirmAnalyzer(AccidentAnalyzer):
        def __init__(self) -> None:
            super().__init__("s.pt", "t.pt", device="cpu")
            self._idx = 0

        def load(self) -> None:
            self._spatial = object()  # type: ignore[assignment]
            self._temporal = object()  # type: ignore[assignment]

        def analyze(self, frame_bgr, kinematics, vehicle_count, now=None):
            self._idx += 1
            return AccidentDecision(0.84, 0.86, 0.68, 0.79, "COLLISION_CUE", "CONFIRMED", self._idx == 1, self._idx, (1, 2))

    scen = get_scenario_by_key("low", metadata_path=DEFAULT_METADATA_PATH)
    dispatched: list[dict] = []
    eng = InferenceEngine(
        settings=_settings(tmp_path),
        source=str(scen.video_path),
        headless=True,
        realtime_playback=False,
        max_frames=170,  # crosses 4.8s onset @ 29.97 FPS
        detector=_TwoCarDet(),
        analyzer=_RealConfirmAnalyzer(),
        on_incident=lambda p: (dispatched.append(p), "NG-00001")[1],
        scenario_spec=scen,
        evaluation_mode=EvaluationMode.JUDGE_SCENARIO,
    )
    assert eng.run() == 0
    assert eng.incidents_confirmed == 1
    assert len(dispatched) == 1
    assert dispatched[0]["human_reviewed_label"] == "LOW"
    assert dispatched[0]["ai_prediction_severity"] == dispatched[0]["severity"]
    summary = eng.gt_evaluator.summary_dict()
    assert summary["ai_confirmed"] is True
    assert summary["demo_workflow_triggered"] is False
