"""Honest AI model evaluation script across synthetic demo videos and optional real CCTV clips.

Never fabricates model accuracy from synthetic footage; explicitly separates synthetic demo runs
from real annotated/sample video runs and compares AI predictions vs scenario expectations.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.config import load_settings
from ai_engine.demo_scenarios import DEFAULT_METADATA_PATH, EvaluationMode, load_demo_metadata
from ai_engine.inference import InferenceEngine


def evaluate_all(real_clips: list[Path] | None = None, max_frames: int = 180) -> dict[str, object]:
    base = load_settings(ROOT / ".env" if (ROOT / ".env").exists() else None)
    with tempfile.TemporaryDirectory(prefix="ng-eval-") as tmp:
        tmp_path = Path(tmp)
        settings = dataclasses.replace(
            base,
            device="cpu",
            test_mode=True,
            whatsapp_production_dispatch=False,
            storage_dir=tmp_path / "storage",
            incidents_dir=tmp_path / "storage/incidents",
            snapshots_dir=tmp_path / "storage/snapshots",
            logs_dir=tmp_path / "storage/logs",
        )

        synthetic_results = []
        for key, spec in load_demo_metadata(DEFAULT_METADATA_PATH).items():
            eng = InferenceEngine(
                settings=settings,
                source=str(spec.video_path),
                headless=True,
                realtime_playback=True,
                max_frames=max_frames,
                scenario_spec=spec,
                evaluation_mode=EvaluationMode.AI_EVALUATION,
            )
            eng.run()
            st = eng.summary()
            gt = eng.gt_evaluator.summary_dict() if eng.gt_evaluator else {}
            synthetic_results.append(
                {
                    "scenario": key,
                    "footage_type": spec.footage_type,
                    "frames_processed": st.frames_processed,
                    "ai_fps": st.avg_fps,
                    "playback_fps": st.playback_fps,
                    "avg_latency_ms": st.avg_latency_ms,
                    **gt,
                }
            )

        real_results = []
        candidates = real_clips or [
            ROOT / "data/samples/traffic.mp4",
            Path("/home/reddy895/Downloads/Accident.mp4"),
        ]
        for clip in candidates:
            if not clip.exists():
                continue
            eng = InferenceEngine(
                settings=settings,
                source=str(clip),
                headless=True,
                realtime_playback=False,
                max_frames=max_frames,
            )
            eng.run()
            st = eng.summary()
            real_results.append(
                {
                    "clip": clip.name,
                    "footage_type": "real",
                    "frames_processed": st.frames_processed,
                    "ai_fps": st.avg_fps,
                    "avg_latency_ms": st.avg_latency_ms,
                    "incidents_confirmed": eng.incidents_confirmed,
                    "severities": [h.severity for h in eng.incident_manager.history],
                    "confidences": [round(h.confidence, 4) for h in eng.incident_manager.history],
                }
            )

    return {
        "synthetic_ai_evaluation": synthetic_results,
        "real_footage_evaluation": real_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate NexGuard AI models on synthetic demo and real clips")
    parser.add_argument("--max-frames", type=int, default=180)
    args = parser.parse_args()
    report = evaluate_all(max_frames=args.max_frames)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

