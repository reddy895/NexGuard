"""Reproducible FFmpeg extractor for NexGuard 2.0 real CCTV demonstration clips.

Preserves original camera perspective, natural colors, and aspect ratio while
normalizing MP4 container compatibility (H.264 / yuv420p) without filters,
sharpening, color grading, or synthetic overlays.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.datasets.wikimedia_sources import WIKIMEDIA_CCTV_CLIPS, download_wikimedia_clip


@dataclass(frozen=True)
class ClipExtractionPlan:
    key: str
    clip_id: str
    output_filename: str
    start_sec: float
    duration_sec: float
    human_reviewed_severity: str
    event_start_timestamp: float
    event_end_timestamp: float
    accident_category: str


EXTRACTION_PLANS: dict[str, ClipExtractionPlan] = {
    "low": ClipExtractionPlan(
        key="low",
        clip_id="boxtruck_11foot8",
        output_filename="low_accident.mp4",
        start_sec=0.0,
        duration_sec=15.0,
        human_reviewed_severity="LOW",
        event_start_timestamp=4.8,
        event_end_timestamp=9.5,
        accident_category="overhead_clearance_impact",
    ),
    "moderate": ClipExtractionPlan(
        key="moderate",
        clip_id="jilin_tonghua_rear_end",
        output_filename="moderate_accident.mp4",
        start_sec=0.0,
        duration_sec=27.0,
        human_reviewed_severity="MODERATE",
        event_start_timestamp=3.8,
        event_end_timestamp=11.0,
        accident_category="multi_vehicle_rear_end_collision",
    ),
    "high": ClipExtractionPlan(
        key="high",
        clip_id="yinchuan_truck_rollover",
        output_filename="high_accident.mp4",
        start_sec=41.0,
        duration_sec=22.0,
        human_reviewed_severity="HIGH",
        event_start_timestamp=5.5,
        event_end_timestamp=14.0,
        accident_category="heavy_truck_rollover_spill",
    ),
}


def resolve_ffmpeg_binary() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "ffmpeg"
    if local_bin.exists():
        return str(local_bin)
    raise FileNotFoundError("ffmpeg binary not found on PATH or ~/.local/bin/ffmpeg")


def inspect_video_properties(video_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open extracted video via OpenCV: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = round(nf / fps, 3) if fps > 0 and nf > 0 else 0.0
    finally:
        cap.release()
    sha = hashlib.sha256(video_path.read_bytes()).hexdigest()
    return {
        "width": w,
        "height": h,
        "fps": round(fps, 3),
        "frame_count": nf,
        "duration_sec": dur,
        "size_bytes": video_path.stat().st_size,
        "sha256": sha,
    }


def extract_scenario_clip(
    plan: ClipExtractionPlan,
    source_path: Path,
    output_dir: Path,
    crf: int = 24,
) -> tuple[Path, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / plan.output_filename
    ffmpeg_bin = resolve_ffmpeg_binary()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{plan.start_sec:.3f}",
        "-i",
        str(source_path),
        "-t",
        f"{plan.duration_sec:.3f}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-movflags",
        "+faststart",
        "-an",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    props = inspect_video_properties(out_path)
    return out_path, props


def resolve_source_path(clip_id: str, raw_dir: Path, search_dirs: list[Path]) -> Path:
    clip = WIKIMEDIA_CCTV_CLIPS[clip_id]
    fname_from_title = clip.commons_title.replace("File:", "").replace(" ", "_").replace("/", "_")
    for d in [raw_dir, *search_dirs]:
        for candidate_name in (f"{clip_id}.webm", fname_from_title):
            cand = d / candidate_name
            if cand.exists():
                return cand
    return download_wikimedia_clip(clip, raw_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract real CCTV clips into demo_videos/ via FFmpeg")
    parser.add_argument("--scenario", choices=("low", "moderate", "high", "all"), default="all")
    parser.add_argument("--raw-dir", default="demo_videos/raw", help="Directory containing downloaded source clips")
    parser.add_argument("--search-dir", action="append", default=[], help="Optional additional search directories for source clips")
    parser.add_argument("--out-dir", default="demo_videos", help="Destination directory for demo MP4 clips")
    parser.add_argument("--crf", type=int, default=24, help="H.264 CRF quality (default: 24)")
    args = parser.parse_args(argv)

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    search_dirs = [Path(d) for d in args.search_dir if Path(d).exists()]

    keys = ["low", "moderate", "high"] if args.scenario == "all" else [args.scenario]
    for key in keys:
        plan = EXTRACTION_PLANS[key]
        src = resolve_source_path(plan.clip_id, raw_dir, search_dirs)
        out_p, props = extract_scenario_clip(plan, src, out_dir, crf=args.crf)
        print(
            f"[{key.upper()}] {out_p} <- {src.name} | "
            f"{props['width']}x{props['height']} @ {props['fps']}fps | "
            f"{props['duration_sec']}s ({props['size_bytes']/1e6:.2f} MB) | sha256={props['sha256'][:16]}..."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
