"""ACCIDENT Benchmark (accidentbench/ACCIDENT, Kaggle: picekl/accident) dataset helper.

Strictly separates `real_videos/` (`metadata-real.csv`) from CARLA-based
`synthetic_videos/` (`metadata-synthetic.csv`) so synthetic scenes never masquerade
as real-world CCTV footage.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

KAGGLE_SLUG = "picekl/accident"
REAL_META_FILENAME = "metadata-real.csv"
SYNTHETIC_META_FILENAME = "metadata-synthetic.csv"
REAL_VIDEOS_DIRNAME = "real_videos"
SYNTHETIC_VIDEOS_DIRNAME = "synthetic_videos"


@dataclass(frozen=True)
class AccidentBenchmarkClip:
    """Validated metadata entry from ACCIDENT Benchmark real split."""

    video_id: str
    video_path: Path
    footage_type: str  # REAL
    accident_category: str
    event_start_sec: float | None = None
    event_end_sec: float | None = None
    extra: dict[str, str] | None = None


def check_kaggle_credentials() -> tuple[bool, str]:
    """Check whether Kaggle authentication is configured cleanly without reading secret keys."""
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True, "Kaggle environment credentials configured (KAGGLE_USERNAME/KAGGLE_KEY)"
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        return True, f"Kaggle token file present at {kaggle_json}"
    return (
        False,
        "Kaggle authentication missing. Configure ~/.kaggle/kaggle.json or set KAGGLE_USERNAME and KAGGLE_KEY "
        f"before downloading {KAGGLE_SLUG}.",
    )


def load_accident_benchmark_real_metadata(
    dataset_root: str | Path,
    require_video_files: bool = False,
) -> list[AccidentBenchmarkClip]:
    """Parse `metadata-real.csv` and explicitly reject synthetic directories or CSVs."""
    root = Path(dataset_root)
    csv_path = root / REAL_META_FILENAME
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing ACCIDENT Benchmark real metadata CSV: {csv_path}. "
            f"Run scripts/fetch_real_datasets.py --source accident-benchmark after configuring Kaggle auth."
        )

    real_dir = root / REAL_VIDEOS_DIRNAME
    clips: list[AccidentBenchmarkClip] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_name = str(
                row.get("video")
                or row.get("video_id")
                or row.get("filename")
                or row.get("file")
                or row.get("clip")
                or ""
            ).strip()
            if not raw_name:
                continue
            if "synthetic" in raw_name.lower() or str(row.get("footage_type", "")).strip().upper() == "SYNTHETIC":
                raise ValueError(f"Synthetic clip found in real metadata CSV: {raw_name!r}")

            candidate = Path(raw_name)
            video_path = candidate if candidate.is_absolute() else (real_dir / candidate)
            if require_video_files and not video_path.exists():
                raise FileNotFoundError(f"Missing real video referenced by {csv_path}: {video_path}")

            def _opt_float(keys: Iterable[str]) -> float | None:
                for k in keys:
                    val = str(row.get(k, "")).strip()
                    if val:
                        return float(val)
                return None

            category = str(row.get("category") or row.get("accident_category") or row.get("label") or "traffic_accident").strip()
            clips.append(
                AccidentBenchmarkClip(
                    video_id=Path(raw_name).stem,
                    video_path=video_path,
                    footage_type="REAL",
                    accident_category=category,
                    event_start_sec=_opt_float(("event_start", "start_sec", "accident_start", "onset")),
                    event_end_sec=_opt_float(("event_end", "end_sec", "accident_end")),
                    extra={str(k): str(v) for k, v in row.items() if k},
                )
            )
    return clips
