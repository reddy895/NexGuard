"""Real-footage AI evaluation script for NexGuard 2.0 realistic CCTV demo clips.

Evaluates `demo_videos/low_accident.mp4`, `demo_videos/moderate_accident.mp4`,
`demo_videos/high_multi_vehicle_accident.mp4`, and `data/samples/traffic.mp4` strictly using
real YOLO + ByteTrack + Spatial/Temporal/Kinematic AI predictions without any
scripted fallback triggers.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.config import load_settings
from ai_engine.demo_scenarios import DEFAULT_METADATA_PATH, EvaluationMode, load_demo_metadata
from ai_engine.inference import InferenceEngine


def evaluate_all(realtime: bool = False, max_frames: int | None = None) -> dict[str, Any]:
    settings = dataclasses.replace(
        load_settings(".env"),
        test_mode=True,
        whatsapp_production_dispatch=False,
        alert_cooldown_seconds=30.0,
    )
    scenarios = load_demo_metadata(DEFAULT_METADATA_PATH)
    results: list[dict[str, Any]] = []

    for key in ("low", "moderate", "high"):
        scen = scenarios[key]
        eng = InferenceEngine(
            settings=settings,
            source=str(scen.video_path),
            headless=True,
            realtime_playback=realtime,
            max_frames=max_frames,
            scenario_spec=scen,
            evaluation_mode=EvaluationMode.AI_EVALUATION,
        )
        rc = eng.run()
        stats = eng.summary()
        assert eng.gt_evaluator is not None
        gt = eng.gt_evaluator.summary_dict()
        inc_list = [
            {
                "incident_id": inc.incident_id,
                "severity": inc.severity,
                "confidence": round(inc.confidence, 4),
                "severity_confidence": round(inc.severity_confidence, 4),
                "involved_track_ids": sorted(inc.involved_track_ids),
                "damage_assessment": inc.damage_assessment,
                "escalations": inc.escalation_count,
                "snapshot_path": inc.snapshot_path,
            }
            for inc in eng.incident_manager.history
        ]
        results.append(
            {
                "exit_code": rc,
                "scenario_key": key,
                "scenario_id": scen.scenario_id,
                "source_license": scen.source_license,
                "total_tracks_created": eng.tracker.total_tracks_created,
                "ai_fps": stats.avg_fps,
                "playback_fps": stats.playback_fps,
                "avg_latency_ms": stats.avg_latency_ms,
                "ground_truth": gt,
                "incidents": inc_list,
            }
        )

    traffic_path = ROOT / "data/samples/traffic.mp4"
    normal_result: dict[str, Any] | None = None
    if traffic_path.exists():
        eng_n = InferenceEngine(
            settings=settings,
            source=str(traffic_path),
            headless=True,
            realtime_playback=realtime,
            max_frames=max_frames,
        )
        rc_n = eng_n.run()
        stats_n = eng_n.summary()
        normal_result = {
            "exit_code": rc_n,
            "video_path": str(traffic_path.relative_to(ROOT)),
            "total_tracks_created": eng_n.tracker.total_tracks_created,
            "incidents_confirmed": eng_n.incidents_confirmed,
            "ai_fps": stats_n.avg_fps,
            "avg_latency_ms": stats_n.avg_latency_ms,
        }

    return {"scenarios": results, "normal_traffic_control": normal_result}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate NexGuard AI on realistic CCTV demo videos")
    parser.add_argument("--realtime", action="store_true", help="Use realtime playback pacing + async AI")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap per video")
    parser.add_argument("--json-out", default=None, help="Optional output path for JSON metrics report")
    args = parser.parse_args(argv)

    report = evaluate_all(realtime=args.realtime, max_frames=args.max_frames)
    text = json.dumps(report, indent=2)
    print(text)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

