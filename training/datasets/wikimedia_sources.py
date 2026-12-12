"""Verified open-license Wikimedia Commons road traffic CCTV clips and integrity checker."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class OpenSurveillanceClip:
    """Metadata and cryptographic checksum for an open-license real traffic collision video."""

    clip_id: str
    commons_title: str
    download_url: str
    source_license: str
    author_attribution: str
    sha256: str
    resolution: tuple[int, int]
    duration_sec: float


WIKIMEDIA_CCTV_CLIPS: dict[str, OpenSurveillanceClip] = {
    "hughes_park_rear_end": OpenSurveillanceClip(
        clip_id="hughes_park_rear_end",
        commons_title="File:Hughes Park Dr Rear-Ending.webm",
        download_url="https://upload.wikimedia.org/wikipedia/commons/3/37/Hughes_Park_Dr_Rear-Ending.webm",
        source_license="CC BY-SA 3.0",
        author_attribution="Noah Wulf (Wikimedia Commons)",
        sha256="b9034aa692e83bd4de1f97ee6d0ca8809169db70d8a433ead8177c3e6339c7e5",
        resolution=(1920, 1080),
        duration_sec=30.87,
    ),
    "jones_blvd_car_accident": OpenSurveillanceClip(
        clip_id="jones_blvd_car_accident",
        commons_title="File:Jones Bouldevard and Coppper Crest Dr. Car Accident.webm",
        download_url="https://upload.wikimedia.org/wikipedia/commons/3/3d/Jones_Bouldevard_and_Coppper_Crest_Dr._Car_Accident.webm",
        source_license="CC BY-SA 4.0",
        author_attribution="Noah Wulf (Wikimedia Commons)",
        sha256="fafaa4402e6171335698a7f55357775c9e6889a8f574c1aca8c7cbdaf1a7647d",
        resolution=(1920, 1080),
        duration_sec=24.78,
    ),
    "las_vegas_blvd_4car": OpenSurveillanceClip(
        clip_id="las_vegas_blvd_4car",
        commons_title="File:Las Vegas Boulevard 4 Car Accident No.2.webm",
        download_url="https://upload.wikimedia.org/wikipedia/commons/3/37/Las_Vegas_Boulevard_4_Car_Accident_No.2.webm",
        source_license="CC BY-SA 3.0",
        author_attribution="Noah Wulf (Wikimedia Commons)",
        sha256="5af768d3d675d60e82e6315a6579d317d4d4595cd78421c7ce4b4482d620bdae",
        resolution=(1920, 1080),
        duration_sec=14.30,
    ),
    "jilin_tonghua_rear_end": OpenSurveillanceClip(
        clip_id="jilin_tonghua_rear_end",
        commons_title="File:Jilin Tonghua car rear-end collision accident, 2025-03-11.webm",
        download_url="https://upload.wikimedia.org/wikipedia/commons/3/36/Jilin_Tonghua_car_rear-end_collision_accident%2C_2025-03-11.webm",
        source_license="Public domain",
        author_attribution="Public domain CCTV footage (Wikimedia Commons)",
        sha256="f59d457b157e436fa0f27c1b32a3349aa9e20624e3f6b339820f48059075fade",
        resolution=(1280, 720),
        duration_sec=42.58,
    ),
    "multiple_cars_highway": OpenSurveillanceClip(
        clip_id="multiple_cars_highway",
        commons_title="File:Multiple cars rear-end collision on highway.webm",
        download_url="https://upload.wikimedia.org/wikipedia/commons/b/b1/Multiple_cars_rear-end_collision_on_highway.webm",
        source_license="Public domain",
        author_attribution="Public domain CCTV footage (Wikimedia Commons)",
        sha256="acc6d1af703f357968ed6947f5f9afdb4acb891266b8cffadef3192926f75122",
        resolution=(1280, 720),
        duration_sec=30.08,
    ),
    "egm_temmuz_kaza": OpenSurveillanceClip(
        clip_id="egm_temmuz_kaza",
        commons_title="File:EGM TEMMUZ 2022 Kaza 1.webm",
        download_url="https://upload.wikimedia.org/wikipedia/commons/1/11/EGM_TEMMUZ_2022_Kaza_1.webm",
        source_license="Public domain",
        author_attribution="Turkish National Police / EGM Public Domain Release (Wikimedia Commons)",
        sha256="4309f49aaa6eab1fa5e04cd09824b5b8c9880a3c9d0114c2b112bd8e5d921760",
        resolution=(1920, 1080),
        duration_sec=14.81,
    ),
    "van_building_crash": OpenSurveillanceClip(
        clip_id="van_building_crash",
        commons_title="File:The van crashed into the building.webm",
        download_url="https://upload.wikimedia.org/wikipedia/commons/9/95/The_van_crashed_into_the_building.webm",
        source_license="Public domain",
        author_attribution="Public domain CCTV footage (Wikimedia Commons)",
        sha256="146dbce67b828a86613eb74fd27f541821d1a0951fac23d4f183890358b70c2a",
        resolution=(1280, 720),
        duration_sec=17.07,
    ),
    "boxtruck_11foot8": OpenSurveillanceClip(
        clip_id="boxtruck_11foot8",
        commons_title="File:Boxtruck carnage on Friday the 13th at the 11foot8 bridge.webm",
        download_url="https://upload.wikimedia.org/wikipedia/commons/8/8a/Boxtruck_carnage_on_Friday_the_13th_at_the_11foot8_bridge.webm",
        source_license="CC BY 3.0",
        author_attribution="yovo68 / Jürgen Henn (11foot8.com, Wikimedia Commons)",
        sha256="1f7688e33e088fafdc5139adb0d7563fad4da2663d7726681bd076decb388567",
        resolution=(1280, 720),
        duration_sec=28.0,
    ),
    "yinchuan_truck_rollover": OpenSurveillanceClip(
        clip_id="yinchuan_truck_rollover",
        commons_title="File:Truck overturned in Yinchuan, 2025-03-02.webm",
        download_url="https://upload.wikimedia.org/wikipedia/commons/3/31/Truck_overturned_in_Yinchuan%2C_2025-03-02.webm",
        source_license="Public domain",
        author_attribution="Public domain CCTV footage (Wikimedia Commons)",
        sha256="8815339ebc4851060b1b0f18f3f747034edd522cf1403de4e088dcc0d1bebed5",
        resolution=(1280, 720),
        duration_sec=89.3,
    ),
}


def compute_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_clip_checksum(clip: OpenSurveillanceClip, path: str | Path) -> bool:
    file_path = Path(path)
    if not file_path.exists():
        return False
    return compute_sha256(file_path).lower() == clip.sha256.lower()


def download_wikimedia_clip(clip: OpenSurveillanceClip, output_dir: str | Path, timeout_sec: float = 60.0) -> Path:
    """Download an open-license clip from Wikimedia Commons and verify SHA-256 integrity."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{clip.clip_id}.webm"
    if target.exists() and verify_clip_checksum(clip, target):
        return target

    req = urllib.request.Request(clip.download_url, headers={"User-Agent": "NexGuardSurveillance/2.0"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp, target.open("wb") as handle:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            handle.write(chunk)

    actual = compute_sha256(target)
    if actual.lower() != clip.sha256.lower():
        target.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch for {clip.clip_id}: expected {clip.sha256}, got {actual}")
    return target

