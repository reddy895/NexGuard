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
    """Validated entry describing one built-in judge demonstration scenario video."""

    scenario_id: str
    key: str  # low | moderate | high
    title: str
    video_path: Path
    expected_severity: str  # LOW | MODERATE | HIGH
    expected_severity_level: int  # 1 | 2 | 3
    event_interval_sec: tuple[float, float]
    known_involved_track_ids: tuple[int, ...] = ()
    expected_collision_event: str = ""
    footage_type: str = "synthetic"
    source: str = "NexGuard OpenCV procedural generator"
    license: str = "Project internal synthetic demo asset"
    description: str = ""

    @property
    def is_synthetic(self) -> bool:
        return self.footage_type.lower() == "synthetic"

    def is_within_event_interval(self, timestamp_sec: float) -> bool:
        start_s, end_s = self.event_interval_sec
        return float(start_s) <= float(timestamp_sec) <= float(end_s)


def _builtin_fallback_scenarios(base_dir: Path = DEFAULT_DEMO_DIR) -> dict[str, ScenarioSpec]:
    return {
        "low": ScenarioSpec(
            scenario_id="DEMO-LOW-01",
            key="low",
            title="LOW ACCIDENT",
            video_path=base_dir / "low_accident.mp4",
            expected_severity="LOW",
            expected_severity_level=1,
            event_interval_sec=(3.2, 5.2),
            known_involved_track_ids=(1, 2),
            expected_collision_event="Minor rear-end impact at low closing speed with limited bumper damage cues.",
            footage_type="synthetic",
            description="Synthetic demo: minor collision with vehicles remaining visible.",
        ),
        "moderate": ScenarioSpec(
            scenario_id="DEMO-MOD-02",
            key="moderate",
            title="MODERATE ACCIDENT",
            video_path=base_dir / "moderate_accident.mp4",
            expected_severity="MODERATE",
            expected_severity_level=2,
            event_interval_sec=(3.0, 5.2),
            known_involved_track_ids=(1, 2),
            expected_collision_event="Two-vehicle oblique lane-merge collision with deflection and visible impact cues.",
            footage_type="synthetic",
            description="Synthetic demo: two-vehicle collision with post-impact movement.",
        ),
        "high": ScenarioSpec(
            scenario_id="DEMO-HIGH-03",
            key="high",
            title="HIGH ACCIDENT",
            video_path=base_dir / "high_accident.mp4",
            expected_severity="HIGH",
            expected_severity_level=3,
            event_interval_sec=(2.8, 5.4),
            known_involved_track_ids=(1, 2, 3),
            expected_collision_event="High-energy multi-vehicle collision with vehicle rollover orientation shift.",
            footage_type="synthetic",
            description="Synthetic demo: severe simulated collision with rollover and debris cues.",
        ),
    }


def _parse_scenario_entry(key: str, raw: dict[str, Any], root_dir: Path) -> ScenarioSpec:
    interval = raw.get("event_interval_sec", [0.0, 0.0])
    start_s = float(interval[0]) if len(interval) >= 1 else 0.0
    end_s = float(interval[1]) if len(interval) >= 2 else start_s
    video_raw = Path(str(raw["video_path"]))
    video_path = video_raw if video_raw.is_absolute() else (root_dir / video_raw if not video_raw.parts[:1] == (root_dir.name,) else video_raw)
    if not video_path.exists() and (root_dir / video_raw.name).exists():
        video_path = root_dir / video_raw.name

    return ScenarioSpec(
        scenario_id=str(raw.get("scenario_id", f"DEMO-{key.upper()}")),
        key=str(raw.get("key", key)).lower(),
        title=str(raw.get("title", f"{key.upper()} ACCIDENT")),
        video_path=video_path,
        expected_severity=str(raw.get("expected_severity", key)).upper(),
        expected_severity_level=int(raw.get("expected_severity_level", {"low": 1, "moderate": 2, "high": 3}.get(key.lower(), 1))),
        event_interval_sec=(start_s, end_s),
        known_involved_track_ids=tuple(int(x) for x in raw.get("known_involved_track_ids", [])),
        expected_collision_event=str(raw.get("expected_collision_event", "")),
        footage_type=str(raw.get("footage_type", "synthetic")),
        source=str(raw.get("source", "NexGuard OpenCV procedural generator")),
        license=str(raw.get("license", "Project internal synthetic demo asset")),
        description=str(raw.get("description", "")),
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
