"""Judge demonstration scenario specifications and metadata loader.

IMPORTANT: Scenario metadata (expected severity, event intervals, designations)
is used strictly for Judge Demo orchestration and post-hoc comparison.
It is NEVER passed into YOLO detection, tracking, or temporal accident models.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class EvaluationMode(str, Enum):
    AI_EVALUATION = "ai"
    JUDGE_SCENARIO = "judge"


DEFAULT_DEMO_DIR = Path("demo_videos")
DEFAULT_METADATA_PATH = DEFAULT_DEMO_DIR / "metadata.json"

MENU_CHOICE_TO_SCENARIO: dict[str, str] = {
    "1": "low",
    "2": "moderate",
    "3": "high",
}


@dataclass(frozen=True)
class ScenarioSpec:
    """Validated entry describing one realistic CCTV judge demonstration scenario."""

    scenario_id: str
    key: str  # low | moderate | high
    title: str
    video_path: Path
    human_reviewed_severity: str  # LOW | MODERATE | HIGH
    expected_severity_level: int  # 1 | 2 | 3
    event_start_timestamp: float
    event_end_timestamp: float
    accident_category: str = ""
    involved_vehicle_ids: tuple[int, ...] = ()
    annotation_confidence: str = "HIGH"
    footage_type: str = "REAL"  # REAL | SYNTHETIC
    source_dataset: str = ""
    source_video_id: str = ""
    source_license: str = ""
    expected_collision_event: str = ""
    description: str = ""
    sha256: str = ""

    @property
    def expected_severity(self) -> str:
        return self.human_reviewed_severity

    @property
    def event_interval_sec(self) -> tuple[float, float]:
        return (self.event_start_timestamp, self.event_end_timestamp)

    @property
    def known_involved_track_ids(self) -> tuple[int, ...]:
        return self.involved_vehicle_ids

    @property
    def source(self) -> str:
        return self.source_dataset

    @property
    def license(self) -> str:
        return self.source_license

    @property
    def is_real(self) -> bool:
        return self.footage_type.upper() == "REAL"

    @property
    def is_synthetic(self) -> bool:
        return self.footage_type.upper() == "SYNTHETIC"

    def is_within_event_interval(self, timestamp_sec: float) -> bool:
        return float(self.event_start_timestamp) <= float(timestamp_sec) <= float(self.event_end_timestamp)


def _builtin_fallback_scenarios(base_dir: Path = DEFAULT_DEMO_DIR) -> dict[str, ScenarioSpec]:
    return {
        "low": ScenarioSpec(
            scenario_id="CCTV-LOW-01",
            key="low",
            title="LOW — Minor Collision",
            video_path=base_dir / "low_accident.mp4",
            human_reviewed_severity="LOW",
            expected_severity_level=1,
            event_start_timestamp=3.8,
            event_end_timestamp=9.0,
            accident_category="multi_vehicle_rear_end_collision",
            footage_type="REAL",
            source_dataset="Wikimedia Commons Open Traffic Surveillance",
            description="Minor vehicle collision with limited visible damage, no apparent injuries, and vehicles remaining visible.",
        ),
        "moderate": ScenarioSpec(
            scenario_id="CCTV-MOD-02",
            key="moderate",
            title="MODERATE — Road Collision",
            video_path=base_dir / "moderate_accident.mp4",
            human_reviewed_severity="MODERATE",
            expected_severity_level=2,
            event_start_timestamp=4.5,
            event_end_timestamp=9.2,
            accident_category="highway_truck_rear_end_collision",
            footage_type="REAL",
            source_dataset="Wikimedia Commons Open Traffic Surveillance",
            description="Real highway dashcam recording: moving traffic before impact, rear-end collision into box truck with hood damage, and post-impact stop.",
        ),
        "high": ScenarioSpec(
            scenario_id="CCTV-HIGH-03",
            key="high",
            title="HIGH — Multi-Vehicle Road Accident",
            video_path=base_dir / "high_multi_vehicle_accident.mp4",
            human_reviewed_severity="HIGH",
            expected_severity_level=3,
            event_start_timestamp=5.0,
            event_end_timestamp=12.5,
            accident_category="multi_vehicle_highway_pileup",
            footage_type="REAL",
            source_dataset="Wikimedia Commons Open Traffic Surveillance",
            description="Real highway dashcam/surveillance recording: multi-vehicle chain rear-end collision involving several cars/SUVs while trailing traffic brakes and maneuvers past.",
        ),
    }


def _parse_scenario_entry(key: str, raw: dict[str, Any], root_dir: Path) -> ScenarioSpec:
    interval = raw.get("event_interval_sec", [])
    start_default = float(interval[0]) if len(interval) >= 1 else 0.0
    end_default = float(interval[1]) if len(interval) >= 2 else start_default
    start_s = float(raw.get("event_start_timestamp", start_default))
    end_s = float(raw.get("event_end_timestamp", end_default))

    video_raw = Path(str(raw["video_path"]))
    video_path = (
        video_raw
        if video_raw.is_absolute()
        else (root_dir / video_raw if video_raw.parts[:1] != (root_dir.name,) else video_raw)
    )
    if not video_path.exists() and (root_dir / video_raw.name).exists():
        video_path = root_dir / video_raw.name

    severity = str(raw.get("human_reviewed_severity", raw.get("expected_severity", key))).upper()
    involved_raw = raw.get("involved_vehicle_ids", raw.get("known_involved_track_ids", []))
    return ScenarioSpec(
        scenario_id=str(raw.get("scenario_id", f"CCTV-{key.upper()}")),
        key=str(raw.get("key", key)).lower(),
        title=str(raw.get("title", f"{severity} SEVERITY ACCIDENT")),
        video_path=video_path,
        human_reviewed_severity=severity,
        expected_severity_level=int(
            raw.get("expected_severity_level", {"LOW": 1, "MODERATE": 2, "HIGH": 3}.get(severity, 1))
        ),
        event_start_timestamp=start_s,
        event_end_timestamp=end_s,
        accident_category=str(raw.get("accident_category", "")),
        involved_vehicle_ids=tuple(int(x) for x in (involved_raw or [])),
        annotation_confidence=str(raw.get("annotation_confidence", "HIGH")).upper(),
        footage_type=str(raw.get("footage_type", "REAL")).upper(),
        source_dataset=str(raw.get("source_dataset", raw.get("source", ""))),
        source_video_id=str(raw.get("source_video_id", "")),
        source_license=str(raw.get("source_license", raw.get("license", ""))),
        expected_collision_event=str(raw.get("expected_collision_event", "")),
        description=str(raw.get("description", "")),
        sha256=str(raw.get("sha256", "")),
    )


def load_demo_metadata(metadata_path: str | Path = DEFAULT_METADATA_PATH) -> dict[str, ScenarioSpec]:
    """Load demo scenario specs from metadata.json, falling back to canonical paths if absent."""
    meta_file = Path(metadata_path)
    root_dir = meta_file.parent
    scenarios = _builtin_fallback_scenarios(base_dir=root_dir)
    if not meta_file.exists():
        return scenarios

    data = json.loads(meta_file.read_text(encoding="utf-8"))
    raw_items = data.get("scenarios", {})
    if isinstance(raw_items, list):
        for entry in raw_items:
            key = str(entry.get("key", "")).lower()
            if key:
                scenarios[key] = _parse_scenario_entry(key, entry, root_dir)
    elif isinstance(raw_items, dict):
        for key, entry in raw_items.items():
            k = str(key).lower()
            scenarios[k] = _parse_scenario_entry(k, entry, root_dir)
    return scenarios


def get_scenario_by_key(key: str, metadata_path: str | Path = DEFAULT_METADATA_PATH) -> ScenarioSpec:
    k = str(key).strip().lower()
    scenarios = load_demo_metadata(metadata_path)
    if k not in scenarios:
        raise ValueError(f"Unknown judge demo scenario {key!r}. Available: {', '.join(sorted(scenarios))}")
    return scenarios[k]


def get_scenario_by_choice(choice: str, metadata_path: str | Path = DEFAULT_METADATA_PATH) -> ScenarioSpec:
    key = MENU_CHOICE_TO_SCENARIO.get(str(choice).strip())
    if not key:
        raise ValueError(f"Menu choice {choice!r} is not a built-in scenario option (1, 2, or 3).")
    return get_scenario_by_key(key, metadata_path=metadata_path)


@dataclass(frozen=True)
class ComparisonSnapshot:
    """Honest side-by-side comparison of actual AI prediction vs expected scenario ground truth."""

    ai_status: str
    ai_severity: str
    ai_confidence: float
    expected_severity: str
    expected_severity_level: int
    agreement_status: str  # MATCH | PARTIAL_MATCH | DISAGREEMENT | MONITORING
    in_event_interval: bool


class GroundTruthEvaluator:
    """Tracks raw AI model predictions separately from ScenarioSpec ground truth labels.

    Never feeds expected labels back into detection, tracking, or classification models.
    """

    def __init__(self, scenario: ScenarioSpec, evaluation_mode: EvaluationMode) -> None:
        self.scenario = scenario
        self.evaluation_mode = evaluation_mode
        self.frames_observed = 0
        self.max_ai_confidence = 0.0
        self.ai_confirmed_ever = False
        self.ai_predicted_severities: list[str] = []
        self.demo_workflow_triggered = False
        self.latest = ComparisonSnapshot(
            ai_status="NONE",
            ai_severity="UNKNOWN",
            ai_confidence=0.0,
            expected_severity=scenario.expected_severity,
            expected_severity_level=scenario.expected_severity_level,
            agreement_status="MONITORING",
            in_event_interval=False,
        )

    def observe(
        self,
        *,
        timestamp_sec: float,
        ai_status: str,
        ai_severity: str,
        ai_confidence: float,
    ) -> ComparisonSnapshot:
        self.frames_observed += 1
        conf = max(0.0, min(1.0, float(ai_confidence)))
        self.max_ai_confidence = max(self.max_ai_confidence, conf)
        st = str(ai_status or "NONE").upper()
        sev = str(ai_severity or "UNKNOWN").upper()

        if st == "CONFIRMED":
            self.ai_confirmed_ever = True
            if sev not in self.ai_predicted_severities:
                self.ai_predicted_severities.append(sev)

        in_interval = self.scenario.is_within_event_interval(timestamp_sec)
        expected = self.scenario.expected_severity.upper()

        if self.ai_confirmed_ever:
            if expected in self.ai_predicted_severities or sev == expected:
                agreement = "MATCH"
            else:
                agreement = "PARTIAL_MATCH"
        elif timestamp_sec >= self.scenario.event_interval_sec[0]:
            agreement = "DISAGREEMENT"
        else:
            agreement = "MONITORING"

        self.latest = ComparisonSnapshot(
            ai_status=st,
            ai_severity=sev,
            ai_confidence=round(conf, 4),
            expected_severity=expected,
            expected_severity_level=self.scenario.expected_severity_level,
            agreement_status=agreement,
            in_event_interval=in_interval,
        )
        return self.latest

    def should_trigger_demo_workflow(self, timestamp_sec: float) -> bool:
        """True once playback crosses event_end_timestamp if real AI has not independently confirmed."""
        if self.evaluation_mode != EvaluationMode.JUDGE_SCENARIO:
            return False
        if self.ai_confirmed_ever or self.demo_workflow_triggered:
            return False
        if float(timestamp_sec) >= float(self.scenario.event_end_timestamp):
            self.demo_workflow_triggered = True
            return True
        return False

    def reset_for_replay(self) -> None:
        self.demo_workflow_triggered = False

    def summary_dict(self) -> dict[str, Any]:
        best_ai_sev = self.ai_predicted_severities[-1] if self.ai_predicted_severities else self.latest.ai_severity
        return {
            "scenario_id": self.scenario.scenario_id,
            "scenario_key": self.scenario.key,
            "footage_type": self.scenario.footage_type,
            "evaluation_mode": self.evaluation_mode.value,
            "frames_observed": self.frames_observed,
            "ai_confirmed": self.ai_confirmed_ever,
            "ai_prediction_severity": best_ai_sev,
            "ai_max_confidence": round(self.max_ai_confidence, 4),
            "expected_scenario_severity": self.scenario.expected_severity,
            "human_reviewed_label": self.scenario.human_reviewed_severity,
            "source_dataset": self.scenario.source_dataset,
            "source_video_id": self.scenario.source_video_id,
            "source_license": self.scenario.source_license,
            "accident_category": self.scenario.accident_category,
            "annotation_confidence": self.scenario.annotation_confidence,
            "agreement_status": self.latest.agreement_status,
            "demo_workflow_triggered": self.demo_workflow_triggered,
        }

