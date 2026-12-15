"""NexGuard 2.0 — Terminal 2 AI Surveillance Entrypoint.

Run:
    python main.py
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Callable

from ai_engine.camera import CameraError, parse_source
from ai_engine.cli_menu import MenuExitRequested, SelectedInput, prompt_input_source
from ai_engine.config import Settings, inspect_hardware, load_settings
from ai_engine.demo_scenarios import EvaluationMode, get_scenario_by_key
from ai_engine.display import check_gui_available
from ai_engine.logging_utils import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NexGuard 2.0 AI CCTV Surveillance & Judge Demo")
    parser.add_argument("--env", default=None, help="Optional path to .env file")
    parser.add_argument("--scenario", choices=["low", "moderate", "high"], default=None, help="Bypass menu with built-in judge demo scenario")
    parser.add_argument("--eval-mode", choices=["judge", "ai"], default=None, help="Evaluation mode: judge (scenario comparison) | ai (raw model predictions)")
    parser.add_argument("--source", default=None, help="Bypass menu with webcam index or RTSP URL")
    parser.add_argument("--video", default=None, help="Bypass menu with uploaded video file path")
    parser.add_argument("--device", default=None, help="Compute device override: auto | cuda | cpu")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop automatically after N processed frames")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window")
    parser.add_argument("--fullscreen", action="store_true", help="Start surveillance window in fullscreen mode")
    parser.add_argument("--fast", action="store_true", help="Process uploaded video at max 20 FPS without playback pacing")
    parser.add_argument("--test-mode", action="store_true", help="Safe test mode (disables live WhatsApp sends)")
    parser.add_argument("--check", action="store_true", help="Inspect hardware/config/display and exit")
    return parser


def _resolve_selection(args: argparse.Namespace, settings: Settings) -> SelectedInput:
    mode_override = EvaluationMode(args.eval_mode) if args.eval_mode else None
    if args.scenario is not None:
        scen = get_scenario_by_key(args.scenario)
        spec = parse_source(str(scen.video_path))
        return SelectedInput(
            spec=spec,
            mode_label=f"JUDGE DEMO ({scen.title})",
            realtime_playback=not args.fast,
            scenario_spec=scen,
            evaluation_mode=mode_override or EvaluationMode.JUDGE_SCENARIO,
        )
    if args.video is not None:
        spec = parse_source(args.video)
        return SelectedInput(
            spec=spec,
            mode_label="UPLOADED VIDEO",
            realtime_playback=not args.fast,
            evaluation_mode=mode_override or EvaluationMode.AI_EVALUATION,
        )
    if args.source is not None:
        spec = parse_source(args.source)
        return SelectedInput(
            spec=spec,
            mode_label="UPLOADED VIDEO" if not spec.is_live else "LIVE CCTV / WEBCAM",
            realtime_playback=(not spec.is_live) and (not args.fast),
            evaluation_mode=mode_override or EvaluationMode.AI_EVALUATION,
        )
    selected = prompt_input_source(
        default_camera_source=settings.camera_source,
        evaluation_mode=mode_override,
    )
    if args.fast and not selected.spec.is_live:
        selected = dataclasses.replace(selected, realtime_playback=False)
    return selected


def run_surveillance_session(
    settings: Settings,
    selected: SelectedInput,
    headless: bool = False,
    max_frames: int | None = None,
    start_fullscreen: bool = False,
) -> int:
    """Execute the surveillance session using InferenceEngine and AlertBridge."""
    from ai_engine.alert_bridge import AlertBridge
    from ai_engine.inference import InferenceEngine

    bridge = AlertBridge(settings=settings)
    bridge.refresh_health_once()
    bridge.start()
    try:
        current = selected
        while True:
            use_fs = bool(start_fullscreen or (not current.spec.is_live))
            engine = InferenceEngine(
                settings=settings,
                source=current.spec.raw,
                headless=headless,
                realtime_playback=current.realtime_playback,
                max_frames=max_frames,
                start_fullscreen=use_fs,
                alert_bridge=bridge,
                scenario_spec=current.scenario_spec,
                evaluation_mode=current.evaluation_mode,
            )
            rc = engine.run()
            if engine.gt_evaluator is not None:
                print("\n=== NEXGUARD EVALUATION SUMMARY (AI PREDICTION vs HUMAN-REVIEWED LABEL) ===")
                print(json.dumps(engine.gt_evaluator.summary_dict(), indent=2))
            if engine.next_action == "select_new" and not headless:
                bridge.drain(timeout=3.0)
                bridge.reset_session_dedup()
                try:
                    current = prompt_input_source(default_camera_source=settings.camera_source)
                    continue
                except (EOFError, KeyboardInterrupt):
                    break
            return rc
    finally:
        bridge.stop()


def main(
    argv: list[str] | None = None,
    runner: Callable[[Settings, SelectedInput, bool, int | None], int] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.env)

    overrides: dict[str, object] = {}
    if args.device is not None:
        overrides["device"] = args.device
    if args.test_mode:
        overrides["test_mode"] = True
        overrides["whatsapp_production_dispatch"] = False
    if overrides:
        settings = dataclasses.replace(settings, **overrides)

    try:
        settings.require_valid()
    except ValueError as exc:
        print(f"Configuration error:\n{exc}", file=sys.stderr)
        return 2

    setup_logging(settings.log_level, settings.logs_dir, process_name="ai_surveillance")

    if args.check:
        display = check_gui_available(probe_window=False)
        report = {
            "camera_id": settings.camera_id,
            "camera_location": settings.camera_location,
            "device_resolved": settings.resolved_device(),
            "max_fps": settings.max_fps,
            "hardware": inspect_hardware(),
            "display": {
                "available": display.available,
                "backend": display.backend,
                "reason": display.reason,
            },
            "weights": {
                "yolo_exists": Path(settings.detector_weights).exists(),
                "spatial_exists": Path(settings.spatial_model_path).exists(),
                "temporal_exists": Path(settings.temporal_model_path).exists(),
            },
            "demo_metadata_exists": Path("demo_videos/metadata.json").exists(),
        }
        print(json.dumps(report, indent=2))
        return 0

    try:
        selected = _resolve_selection(args, settings)
    except MenuExitRequested:
        return 0
    except CameraError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nExiting NexGuard.")
        return 0

    if not args.headless:
        display = check_gui_available(probe_window=True)
        if not display.available:
            print(f"[error] {display.reason}", file=sys.stderr)
            print(display.install_hint, file=sys.stderr)
            return 3

    session_fn = runner or run_surveillance_session
    try:
        if runner is not None:
            return session_fn(settings, selected, args.headless, args.max_frames)
        return run_surveillance_session(
            settings,
            selected,
            args.headless,
            args.max_frames,
            start_fullscreen=bool(args.fullscreen or (not selected.spec.is_live)),
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user; shutting down cleanly.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

