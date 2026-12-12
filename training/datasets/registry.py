"""Dataset registry, provenance metadata, and license verification for NexGuard 2.0."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

FootageKind = Literal["REAL", "SYNTHETIC", "IN_CABIN", "MIXED"]


@dataclass(frozen=True)
class DatasetLicenseSpec:
    """Verified license, availability, and redistribution terms for an accident dataset."""

    dataset_id: str
    name: str
    homepage_url: str
    license_name: str
    footage_kind: FootageKind
    is_cctv_roadside: bool
    allows_raw_video_redistribution: bool
    requires_manual_auth: bool
    annotation_format: str
    access_instructions: str
    notes: str = ""

    def validate_for_real_cctv_demo(self) -> tuple[bool, str]:
        """Verify whether the dataset contains real roadside CCTV clips usable cleanly in demos."""
        if self.footage_kind == "SYNTHETIC":
            return False, f"{self.dataset_id}: synthetic subset excluded from realistic CCTV evaluation"
        if self.footage_kind == "IN_CABIN":
            return False, f"{self.dataset_id}: in-cabin driver dataset, not roadside CCTV accident footage"
        if not self.is_cctv_roadside:
            return False, f"{self.dataset_id}: camera viewpoint is not fixed roadside CCTV surveillance"
        if not self.allows_raw_video_redistribution:
            return True, f"{self.dataset_id}: real footage usable locally via official download scripts; do not commit raw videos to Git"
        return True, f"{self.dataset_id}: open-licensed redistributable roadside surveillance footage"


DATASET_CATALOG: dict[str, DatasetLicenseSpec] = {
    "accident_benchmark": DatasetLicenseSpec(
        dataset_id="accident_benchmark",
        name="ACCIDENT Benchmark (real_videos subset)",
        homepage_url="https://github.com/accidentbench/ACCIDENT",
        license_name="CC BY-NC-ND 4.0 (Kaggle picekl/accident)",
        footage_kind="MIXED",
        is_cctv_roadside=True,
        allows_raw_video_redistribution=False,
        requires_manual_auth=True,
        annotation_format="CSV (metadata-real.csv / metadata-synthetic.csv) + YAML classes",
        access_instructions="Configure ~/.kaggle/kaggle.json and run `kaggle datasets download -d picekl/accident` or `scripts/fetch_real_datasets.py --source accident-benchmark`.",
        notes="Contains both real_videos/ and synthetic_videos/; strictly filter to real_videos/ and metadata-real.csv. NoDerivatives license forbids committing modified clips to GitHub.",
    ),
    "dota": DatasetLicenseSpec(
        dataset_id="dota",
        name="DoTA (Detection of Traffic Anomaly)",
        homepage_url="https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly",
        license_name="MIT (code & annotations) / YouTube original terms (raw video URLs)",
        footage_kind="REAL",
        is_cctv_roadside=False,
        allows_raw_video_redistribution=False,
        requires_manual_auth=False,
        annotation_format="JSON temporal & track bounding boxes (DoTA_annotations.zip)",
        access_instructions="Download MIT-licensed annotations from GitHub releases; fetch raw clips locally from DoTA_urls.txt for research without committing copyrighted YouTube MP4s.",
        notes="Primarily dashboard/vehicle-mounted camera footage with dense anomaly onset timestamps.",
    ),
    "dad_tum": DatasetLicenseSpec(
        dataset_id="dad_tum",
        name="TUM Driver Anomaly Detection (DAD)",
        homepage_url="https://www.ce.cit.tum.de/en/mmk/dad/",
        license_name="Non-commercial research license agreement",
        footage_kind="IN_CABIN",
        is_cctv_roadside=False,
        allows_raw_video_redistribution=False,
        requires_manual_auth=True,
        annotation_format="Temporal in-cabin driver state labels",
        access_instructions="Submit signed institutional license form to TUM MMK.",
        notes="Measures in-cabin driver anomalies (drowsiness/distraction), NOT outdoor roadside CCTV collisions.",
    ),
    "dad_nthu": DatasetLicenseSpec(
        dataset_id="dad_nthu",
        name="NTHU Dashcam Accident Dataset (DAD)",
        homepage_url="https://aliensunmin.github.io/project/dashcam/",
        license_name="Academic non-commercial release",
        footage_kind="REAL",
        is_cctv_roadside=False,
        allows_raw_video_redistribution=False,
        requires_manual_auth=True,
        annotation_format="100-frame dashcam clips with accident onset frame index",
        access_instructions="Request download link via project page for academic training only.",
        notes="Dashcam ego-view perspective rather than fixed overhead CCTV.",
    ),
    "wikimedia_cctv": DatasetLicenseSpec(
        dataset_id="wikimedia_cctv",
        name="Wikimedia Commons Open Traffic Surveillance Clips",
        homepage_url="https://commons.wikimedia.org/",
        license_name="Public Domain / CC BY-SA 3.0 / CC BY-SA 4.0",
        footage_kind="REAL",
        is_cctv_roadside=True,
        allows_raw_video_redistribution=True,
        requires_manual_auth=False,
        annotation_format="Human-reviewed temporal accident intervals (metadata.json)",
        access_instructions="Fetch directly via Wikimedia Commons API with verified SHA-256 checksums using scripts/fetch_real_datasets.py --source wikimedia.",
        notes="Verified fixed roadside traffic camera and highway CCTV collision clips with explicit open licenses allowing attribution-preserved redistribution.",
    ),
}


def get_dataset_spec(dataset_id: str) -> DatasetLicenseSpec:
    key = str(dataset_id).strip().lower()
    if key not in DATASET_CATALOG:
        raise KeyError(f"Unknown dataset {dataset_id!r}. Known datasets: {', '.join(sorted(DATASET_CATALOG))}")
    return DATASET_CATALOG[key]


def verify_non_synthetic_source(footage_type: str, source_dataset: str) -> None:
    """Reject synthetic subsets or cartoon footage from realistic CCTV pipelines."""
    if str(footage_type).strip().upper() == "SYNTHETIC" or "synthetic" in str(source_dataset).lower():
        raise ValueError(f"Synthetic source rejected for real CCTV pipeline: {source_dataset!r} ({footage_type})")
