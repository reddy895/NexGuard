"""Reproducible dataset acquisition & license verification CLI for NexGuard 2.0."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.datasets.accident_benchmark import check_kaggle_credentials, load_accident_benchmark_real_metadata
from training.datasets.registry import DATASET_CATALOG
from training.datasets.wikimedia_sources import WIKIMEDIA_CCTV_CLIPS, download_wikimedia_clip, verify_clip_checksum

DOTA_METADATA_URLS = {
    "metadata_val.json": "https://raw.githubusercontent.com/MoonBlvd/Detection-of-Traffic-Anomaly/main/dataset/metadata_val.json",
    "metadata_train.json": "https://raw.githubusercontent.com/MoonBlvd/Detection-of-Traffic-Anomaly/main/dataset/metadata_train.json",
}


def print_catalog() -> None:
    for ds_id, spec in DATASET_CATALOG.items():
        ok, note = spec.validate_for_real_cctv_demo()
        print(f"[{ds_id}] {spec.name}")
        print(f"  License        : {spec.license_name}")
        print(f"  Footage Kind   : {spec.footage_kind} | Roadside CCTV: {spec.is_cctv_roadside}")
        print(f"  Redistributable: {spec.allows_raw_video_redistribution} | Auth Required: {spec.requires_manual_auth}")
        print(f"  Status         : {'USABLE' if ok else 'EXCLUDED'} — {note}")


def fetch_wikimedia(raw_dir: Path, verify_only: bool = False) -> int:
    failures = 0
    for clip_id, clip in WIKIMEDIA_CCTV_CLIPS.items():
        target = raw_dir / f"{clip_id}.webm"
        if verify_only:
            valid = verify_clip_checksum(clip, target)
            state = "VERIFIED" if valid else ("MISSING" if not target.exists() else "CHECKSUM_MISMATCH")
            print(f"  {clip_id}: {state} ({clip.source_license})")
            if not valid:
                failures += 1
        else:
            saved = download_wikimedia_clip(clip, raw_dir)
            print(f"  Downloaded & SHA-256 verified: {saved.name} [{clip.source_license}]")
    return 1 if (verify_only and failures) else 0


def fetch_dota_annotations(out_dir: Path, verify_only: bool = False) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in DOTA_METADATA_URLS.items():
        dest = out_dir / fname
        if verify_only:
            ok = dest.exists() and dest.stat().st_size > 0
            print(f"  DoTA {fname}: {'PRESENT' if ok else 'MISSING'}")
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "NexGuardSurveillance/2.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            json.loads(data.decode("utf-8"))
            dest.write_bytes(data)
            print(f"  Downloaded MIT DoTA annotation metadata: {dest} ({len(data)} bytes)")
        except Exception as exc:
            print(f"  Could not download {url}: {exc}", file=sys.stderr)
            return 1
    return 0


def check_accident_benchmark(dataset_root: Path) -> int:
    ok, msg = check_kaggle_credentials()
    print(f"  ACCIDENT Benchmark auth: {msg}")
    meta_csv = dataset_root / "metadata-real.csv"
    if meta_csv.exists():
        clips = load_accident_benchmark_real_metadata(dataset_root, require_video_files=False)
        print(f"  Parsed {len(clips)} real clip entries from {meta_csv}")
        return 0
    if not ok:
        print("  Real CSV not downloaded yet; configure Kaggle credentials to fetch picekl/accident.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NexGuard 2.0 real CCTV dataset fetcher and license verifier")
    parser.add_argument("--list", action="store_true", help="Print registered dataset licenses and status")
    parser.add_argument(
        "--source",
        choices=("wikimedia", "dota-annotations", "accident-benchmark"),
        help="Target dataset source",
    )
    parser.add_argument("--out", default="demo_videos/raw", help="Output directory for wikimedia raw clips")
    parser.add_argument("--dataset-dir", default="dataset", help="Root directory for benchmark annotations")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing files without downloading")
    args = parser.parse_args(argv)

    if args.list or not args.source:
        print_catalog()
        if not args.source:
            return 0

    if args.source == "wikimedia":
        return fetch_wikimedia(Path(args.out), verify_only=args.verify_only)
    if args.source == "dota-annotations":
        return fetch_dota_annotations(Path(args.dataset_dir) / "dota", verify_only=args.verify_only)
    if args.source == "accident-benchmark":
        return check_accident_benchmark(Path(args.dataset_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
