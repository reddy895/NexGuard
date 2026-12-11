"""CLI script to generate reproducible NexGuard Judge Demo videos and metadata.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.demo_generator import DEMO_FRAMES, generate_all_demo_assets


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic NexGuard Judge Demo MP4 scenarios")
    parser.add_argument("--out", default="demo_videos", help="Output directory (default: demo_videos)")
    parser.add_argument("--frames", type=int, default=DEMO_FRAMES, help="Frames per scenario at 30 FPS")
    args = parser.parse_args()

    meta_path = generate_all_demo_assets(output_dir=args.out, num_frames=args.frames)
    print(f"Generated judge demo assets and metadata: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
