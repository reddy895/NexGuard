# Dataset sources, licences and acquisition

NexGuard does **not** redistribute accident footage. You must obtain each dataset
from its official source and comply with its terms. This document records what
was verified, what is used by the default training path, and how to convert
additional datasets.

The default model in this repository is trained on the publicly downloadable
**Accident Detection From CCTV Footage** dataset because it fits a 4 GB GPU /
CPU-only Ubuntu machine and provides *ordered frames from the same CCTV videos*
needed for temporal training. Larger video benchmarks are documented for future
scaling.

---

## 1. Accident Detection From CCTV Footage (used by default)

- **Actual source:** <https://www.kaggle.com/datasets/ckay16/accident-detection-from-cctv-footage>
- **Author:** Charan Kumar ("ckay16")
- **Contents:** 990 JPEG frames (262 MB), split by the author into
  `train/`, `val/`, `test/`, each with `Accident/` and `Non Accident/` folders.
  Frames were extracted from YouTube CCTV clips; consecutive frames of an
  accident are included, which makes ordered temporal sequences possible.
- **Licence (Kaggle dataset card):** *"Database: Open Database, Contents: ©
  Original Authors"*. The database is offered under an open-database arrangement
  while the images remain copyright of the original video authors. It is **not**
  CC-BY-4.0. Do not redistribute the images. Use them only where your local law
  and the original rights allow; this repository only consumes them locally and
  never commits them.
- **Acquisition:** requires a free Kaggle account.
  1. Sign in to Kaggle and open the dataset page.
  2. Download the archive (or use the Kaggle CLI:
     `kaggle datasets download -d ckay16/accident-detection-from-cctv-footage`).
  3. Extract so the layout is:
     ```
     data/raw/train/Accident/*.jpg
     data/raw/train/Non Accident/*.jpg
     data/raw/val/Accident/*.jpg
     data/raw/val/Non Accident/*.jpg
     data/raw/test/Accident/*.jpg
     data/raw/test/Non Accident/*.jpg
     ```
  4. Run `python -m training.preprocessing.prepare_dataset` (see below). It
     re-groups frames by **source video**, so the original Kaggle split (which
     leaks the same video across train/val/test) is never reused blindly.

### Filename convention

Frames are named `<source>_<frame>.jpg` or `<source> (<frame>).jpg`, e.g.
`test10_57.jpg` means source video `test10`, frame 57. This is what allows
source-aware splitting and temporal sequences. Files whose source cannot be
determined are reported by the audit and excluded from temporal sequences.

### Known limitations

- Only 33 distinct source videos → group-level splits are necessarily small.
- Labels are frame-level and were produced by the dataset author; the original
  annotation protocol is not published.
- Frames are sampled, not every consecutive frame, so "temporal" sequences are
  ordered but not strictly 30 fps continuous.
- Mainly daylight CCTV; night/rain/overturned-vehicle coverage is limited. The
  model must not be presented as validated for conditions absent from the data.

---

## 2. DoTA — Detection of Traffic Anomaly

- **Source / code:** <https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly>
- **Paper:** Yao et al., *DoTA: Unsupervised Detection of Traffic Anomaly in
  Driving Videos*, IEEE TPAMI 2022.
- **Contents:** 4,677 dashcam clips, 18 anomaly categories, temporal + spatial
  tracklet + categorical annotations (JSON per video; `metadata_train.json`,
  `metadata_val.json`). ~55 GB when frames are extracted.
- **Licence:** the repository (code/annotations) is MIT. The videos are
  third-party YouTube content; their original terms still apply.
- **Acquisition:** manual — clone the repo, unzip annotations, run the provided
  YouTube downloader (may require cookies), then `video2frames.py`. It does not
  fit the 9 GB free disk on the current machine; download to external storage.
- **Conversion target for NexGuard:** each `metadata_*.json` entry has
  `anomaly_start`, `anomaly_end`, `anomaly_class`. Frames inside
  `[anomaly_start, anomaly_end]` are accident positives, frames before
  `anomaly_start` (precursor) can be used as hard negatives. Build the same
  `splits.json` + `sequences.jsonl` schema used by the default pipeline.

## 3. CCD — Car Crash Dataset

- **Source / code:** <https://github.com/Cogito2012/CarCrashDataset>
- **Paper:** Bao, Yu, Kong, *Uncertainty-based Traffic Accident Anticipation with
  Spatio-Temporal Relational Learning*, ACM MM 2020.
- **Contents:** 1,500 crash clips (50 frames each, 10 fps) + 3,000 normal clips
  sampled from BDD100K. `Crash-1500.txt` provides per-frame binary labels,
  start frame, YouTube id and environmental attributes; VGG-16 features are also
  provided.
- **Licence:** repository is MIT; the crash videos originate from YouTube and
  the normal clips inherit BDD100K terms. Verify before any redistribution.
- **Acquisition:** manual Google Drive download linked from the repository.
- **Conversion:** `binlabels` maps directly to per-frame accident labels; group
  by `vidname` (never split frames of one clip across sets).

## 4. DAD — Dashcam Accident Dataset

- **Source:** <http://aliensunmin.github.io/project/dashcam/>
- **Paper:** Chan et al., *Anticipating Accidents in Dashcam Videos*, ACCV 2016.
- **Contents:** ~620 accident videos and ~1,130 normal videos from six Taiwanese
  cities; annotations for accident/normal videos and accident start frames.
- **Licence:** research-only; downloading implies a signed agreement with the
  authors (VSLab, National Tsing Hua University). Not redistributable.
- **Acquisition:** request access from the official page. No public direct link.
- **Note:** the prompt called this "Dangerous Accident Dataset"; the actual name
  is **Dashcam Accident Dataset**. Do not mislabel it in derived work.

---

## Expected local layout

```
data/
├── raw/
│   ├── train/{Accident,Non Accident}/*.jpg
│   ├── val/{Accident,Non Accident}/*.jpg
│   └── test/{Accident,Non Accident}/*.jpg
├── processed/
│   ├── splits.json          # source-grouped train/val/test assignments
│   ├── sequences.jsonl      # ordered per-source frame windows
│   └── manifest.json        # audit + split statistics
└── samples/
    └── traffic.mp4          # optional local smoke-test video
```

Raw and processed data are git-ignored. Only manifests and documentation belong
in version control.

---

## Quick start (default dataset)

```bash
# after extracting the Kaggle archive into data/raw/
python -m training.preprocessing.audit
python -m training.preprocessing.prepare_dataset --raw data/raw --out data/processed
python -m training.preprocessing.build_sequences --processed data/processed --window 12
```

Then train the spatial and temporal models (see the top-level README).
