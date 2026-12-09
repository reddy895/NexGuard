"""Run the NexGuard AI engine.

Examples:
    python -m ai_engine --check
    python -m ai_engine --source 0
    python -m ai_engine --source data/samples/traffic.mp4 --max-frames 30 --dry-run
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys

from .config import load_settings
from .inference.engine import InferenceEngine
from .logging_utils import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NexGuard local AI accident engine")
    parser.add_argument("--env", default=None, help="path to a .env file")
    parser.add_argument("--source", default=None, help="override NEXGUARD_CAMERA_SOURCE")
    parser.add_argument("--device", default=None, help="override NEXGUARD_DEVICE")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--status-file", default=None)
    parser.add_argument("--dry-run", action="store_true", help="force test mode (no WhatsApp alert)")
    parser.add_argument("--check", action="store_true", help="validate config/models and exit")
    args = parser.parse_args(argv)

    settings = load_settings(args.env)
    overrides = {}
    if args.source is not None:
        overrides["camera_source"] = args.source
    if args.device is not None:
        overrides["device"] = args.device
    if args.dry_run:
        overrides["dry_run"] = True
    if overrides:
        settings = dataclasses.replace(settings, **overrides)

    setup_logging(settings.log_level, settings.storage_dir / "logs", process_name="ai_engine")
    engine = InferenceEngine(settings, status_file=args.status_file)
    try:
        if args.check:
            settings.require_valid()
            engine.setup()
            print(json.dumps(engine.status(), indent=2))
            return 0 if not engine.model_errors else 2
        engine.start()
        return 0
    except KeyboardInterrupt:
        engine.stop()
        return 130
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
