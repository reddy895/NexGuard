# NexGuard 2.0 — Public Accident Dataset Verification & Preparation

This document records verified availability, annotation formats, licenses, and acquisition procedures for the public traffic-accident datasets investigated for NexGuard 2.0.

## 1. Local CCTV Accident Frame Dataset (Verified & Active on Disk)

- **Location:** `data/raw/{train,val,test}/{Accident,Non Accident}/*.jpg`
- **Verified Counts on Disk:** 990 frame images spanning 33 distinct source video prefixes (`acc1`, `test`, `test1`–`test30`, `5`, `Pictures`).
- **Why Source-Grouped Re-Splitting Is Mandatory:** The upstream `train/val/test` folder split places frames from the same source video across multiple splits (video-level leakage). `training.preprocessing.prepare_dataset` audits SHA-256 duplicates, resolves label conflicts, and re-splits strictly by source video ID so no video appears in more than one split.
- **Limitations:** Small corpus (33 source groups), mostly daylight CCTV, sampled frames rather than full 30-FPS continuous video.

## 2. DoTA — Detection of Traffic Anomaly

- **Repository:** <https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly>
- **Paper:** Yao et al., *DoTA: Unsupervised Detection of Traffic Anomaly in Driving Videos*, IEEE TPAMI 2023.
- **Annotations:** Per-video JSON (`metadata_train.json`, `metadata_val.json`) with `anomaly_start`, `anomaly_end`, `anomaly_class`, and spatial tracklet bounding boxes.
- **License:** Repository code and annotations are MIT-licensed; underlying clips are sourced from YouTube/A3D under original video terms.
- **Acquisition:** Manual download (~55 GB extracted frames; exceeds local 8.7 GB free disk, so use external storage if training on full DoTA).
- **Converter:** `python -m training.datasets.converters --format dota --input <path/to/metadata.json>`

## 3. CCD — Car Crash Dataset

- **Repository:** <https://github.com/Cogito2012/CarCrashDataset>
- **Paper:** Bao, Yu, Kong, *Uncertainty-based Traffic Accident Anticipation with Spatio-Temporal Relational Learning*, ACM MM 2020.
- **Annotations:** `Crash-1500.txt` providing `vidname`, 50-frame binary labels (`binlabels`), `startframe`, `youtubeID`, `timing` (`Day`/`Night`), `weather` (`Normal`/`Snowy`/`Rainy`), and `egoinvolve`.
- **License:** MIT repository license; YouTube crash clips and BDD100K normal clips remain subject to upstream terms.
- **Acquisition:** Manual Google Drive download linked in the official repository README.
- **Converter:** `python -m training.datasets.converters --format ccd --input <path/to/Crash-1500.txt>`

## 4. DAD — Dashcam Accident Dataset

- **Project Page:** <https://aliensunmin.github.io/project/dashcam/>
- **Paper:** Chan et al., *Anticipating Accidents in Dashcam Videos*, ACCV 2016.
- **Annotations:** Temporal accident onset frames, object bounding boxes, and accident/normal clip labels across ~620 accident + ~1,130 normal videos.
- **License & Access:** Strictly non-commercial research-only; requires submitting a signed research agreement to VSLab @ NTHU (no public anonymous download).
- **Converter:** `python -m training.datasets.converters --format dad --input <path/to/dad_annotations.json>`
