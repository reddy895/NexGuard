"""Annotation converters for DoTA, CCD, and DAD accident video datasets."""

from __future__ import annotations

import argparse
import ast
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ConvertedFrameAnnotation:
    """Normalized frame-level annotation emitted by dataset converters."""

    dataset: str
    video_id: str
    frame_index: int
    label: int  # 1 = Accident, 0 = Non Accident
    anomaly_class: str = "traffic_accident"
    metadata: dict[str, Any] | None = None


def convert_dota_metadata(metadata_path: str | Path) -> list[ConvertedFrameAnnotation]:
    """Convert DoTA metadata_*.json into normalized frame annotations."""
    payload = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    records: list[ConvertedFrameAnnotation] = []
    for video_id, info in sorted(payload.items()):
        num_frames = int(info.get("num_frames", 0))
        start = int(info.get("anomaly_start", -1))
        end = int(info.get("anomaly_end", -1))
        anomaly_class = str(info.get("anomaly_class", "anomaly"))
        if num_frames <= 0 and end > 0:
            num_frames = end + 1
        for idx in range(num_frames):
            is_accident = 1 if (start >= 0 and end >= start and start <= idx <= end) else 0
            records.append(
                ConvertedFrameAnnotation(
                    dataset="dota",
                    video_id=str(video_id),
                    frame_index=idx,
                    label=is_accident,
                    anomaly_class=anomaly_class if is_accident else "normal",
                )
            )
    return records


def convert_ccd_crash_txt(crash_txt_path: str | Path) -> list[ConvertedFrameAnnotation]:
    """Convert CCD Crash-1500.txt lines into normalized 50-frame annotations."""
    records: list[ConvertedFrameAnnotation] = []
    text = Path(crash_txt_path).read_text(encoding="utf-8")
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = [p.strip() for p in stripped.split(",")]
        # Format: vidname, [50 binary labels], startframe, youtubeID, timing, weather, egoinvolve
        bracket_start = stripped.find("[")
        bracket_end = stripped.find("]")
        if bracket_start == -1 or bracket_end == -1:
            raise ValueError(f"Invalid CCD annotation line (missing binlabels list): {stripped!r}")
        vidname = stripped[:bracket_start].rstrip(",").strip()
        binlabels = ast.literal_eval(stripped[bracket_start : bracket_end + 1])
        tail = [p.strip() for p in stripped[bracket_end + 1 :].lstrip(",").split(",") if p.strip()]
        meta = {
            "startframe": tail[0] if len(tail) > 0 else "",
            "youtube_id": tail[1] if len(tail) > 1 else "",
            "timing": tail[2] if len(tail) > 2 else "",
            "weather": tail[3] if len(tail) > 3 else "",
            "egoinvolve": tail[4] if len(tail) > 4 else "",
        }
        for idx, lbl in enumerate(binlabels):
            val = 1 if int(lbl) == 1 else 0
            records.append(
                ConvertedFrameAnnotation(
                    dataset="ccd",
                    video_id=vidname,
                    frame_index=idx,
                    label=val,
                    anomaly_class="crash" if val else "normal",
                    metadata=meta,
                )
            )
    return records


def convert_dad_annotations(dad_json_path: str | Path) -> list[ConvertedFrameAnnotation]:
    """Convert DAD video onset annotations JSON into normalized frame records."""
    payload = json.loads(Path(dad_json_path).read_text(encoding="utf-8"))
    records: list[ConvertedFrameAnnotation] = []
    entries = payload if isinstance(payload, list) else payload.get("videos", [])
    for entry in entries:
        video_id = str(entry["video_id"])
        num_frames = int(entry.get("num_frames", 100))
        has_accident = bool(entry.get("has_accident", entry.get("accident_frame", -1) >= 0))
        onset = int(entry.get("accident_frame", -1))
        for idx in range(num_frames):
            is_accident = 1 if (has_accident and onset >= 0 and idx >= onset) else 0
            records.append(
                ConvertedFrameAnnotation(
                    dataset="dad",
                    video_id=video_id,
                    frame_index=idx,
                    label=is_accident,
                    anomaly_class="dashcam_accident" if is_accident else "normal",
                )
            )
    return records


def write_converted_jsonl(records: list[ConvertedFrameAnnotation], output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(asdict(rec)) + "\n")
    return out


@dataclass(frozen=True)
class TemporalEventInterval:
    """Normalized clip-level temporal anomaly interval for real accident evaluation."""

    dataset: str
    video_id: str
    event_start_timestamp: float
    event_end_timestamp: float
    accident_category: str
    footage_type: str = "REAL"


def extract_dota_temporal_intervals(metadata_path: str | Path, fps: float = 10.0) -> list[TemporalEventInterval]:
    """Convert DoTA clip frame bounds into normalized temporal intervals in seconds."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    payload = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    intervals: list[TemporalEventInterval] = []
    for video_id, info in sorted(payload.items()):
        start = int(info.get("anomaly_start", -1))
        end = int(info.get("anomaly_end", -1))
        if start < 0 or end < start:
            continue
        intervals.append(
            TemporalEventInterval(
                dataset="dota",
                video_id=str(video_id),
                event_start_timestamp=round(start / fps, 3),
                event_end_timestamp=round(end / fps, 3),
                accident_category=str(info.get("anomaly_class", "traffic_anomaly")),
                footage_type="REAL",
            )
        )
    return intervals


def convert_accident_benchmark_real_to_intervals(dataset_root: str | Path) -> list[TemporalEventInterval]:
    """Normalize ACCIDENT Benchmark `metadata-real.csv` rows into temporal event intervals."""
    from training.datasets.accident_benchmark import load_accident_benchmark_real_metadata

    clips = load_accident_benchmark_real_metadata(dataset_root, require_video_files=False)
    intervals: list[TemporalEventInterval] = []
    for clip in clips:
        s_val = float(clip.event_start_sec) if clip.event_start_sec is not None else 0.0
        e_val = float(clip.event_end_sec) if clip.event_end_sec is not None else s_val
        intervals.append(
            TemporalEventInterval(
                dataset="accident_benchmark",
                video_id=clip.video_id,
                event_start_timestamp=s_val,
                event_end_timestamp=e_val,
                accident_category=clip.accident_category,
                footage_type=clip.footage_type,
            )
        )
    return intervals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert DoTA, CCD, or DAD annotations to NexGuard JSONL")
    parser.add_argument("--format", required=True, choices=("dota", "ccd", "dad"))
    parser.add_argument("--input", required=True, help="Path to source annotation file")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    args = parser.parse_args(argv)

    if args.format == "dota":
        records = convert_dota_metadata(args.input)
    elif args.format == "ccd":
        records = convert_ccd_crash_txt(args.input)
    else:
        records = convert_dad_annotations(args.input)
    write_converted_jsonl(records, args.output)
    print(f"Converted {len(records)} frame annotations -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
