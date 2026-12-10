# NexGuard 2.0 — Empirical Training & Evaluation Results

All metrics below were measured directly from `bash scripts/train.sh` on the local CPU environment (`PyTorch 2.14.1+cpu`, 12-thread Intel Core i5-12450HX).

## Dataset Audit & Leakage-Free Splits

- **Raw frames scanned (`data/raw`)**: 989 frames across 32 source video groups (upstream split leaked all 32 sources across train/val/test).
- **Cleaned frames after SHA-256 deduplication & conflict removal**: 960 frames (`Non Accident`: 503, `Accident`: 457; dropped 19 exact duplicates and 10 conflicting-label frames).
- **Source-grouped splits (`data/processed/splits.json`, fingerprint `98d8659b82dd6a9ac4ec881224edb973553a3fff43a82bd173738b4838ef6145`)**:
  - `train`: 439 frames, 19 sources (`Non Accident`: 245, `Accident`: 194)
  - `val`: 254 frames, 6 sources (`Non Accident`: 119, `Accident`: 135)
  - `test`: 267 frames, 7 sources (`Non Accident`: 139, `Accident`: 128)
- **Temporal sequences (`window=12, stride=1`)**: 619 sequences (`train`: 241, `val`: 188, `test`: 190).

## Spatial Model (`models/accident_spatial.pt` — MobileNetV3-Small)

- **Best epoch**: 9 (selected by validation Macro-F1 / ROC-AUC; calibrated threshold = `0.70`)
- **Validation (`n=254`)**:
  - At threshold `0.70`: Accuracy `0.7283`, Macro-F1 `0.7195`, Precision (Accident) `0.9459`, Recall (Accident) `0.5185`, FPR `0.0336`, ROC-AUC `0.7566`, PR-AUC `0.8297`
  - At threshold `0.50`: Accuracy `0.6929`, Macro-F1 `0.6920`, FPR `0.2017`
- **Held-out Test (`n=267`, 7 unseen videos)**:
  - At threshold `0.50`: Accuracy `0.6292`, Macro-F1 `0.6179`, Precision (Accident) `0.6559`, Recall (Accident) `0.4766`, FPR `0.2302`, ROC-AUC `0.6574`, PR-AUC `0.5928`
  - At threshold `0.70`: Accuracy `0.5768`, Macro-F1 `0.5077`, FPR `0.0863`

## Temporal Model (`models/accident_temporal.pt` — Attention-Pooled GRU)

- **Best epoch**: 1 (calibrated threshold = `0.35`)
- **Validation (`n=188` sequences)**:
  - At threshold `0.35`: Macro-F1 `0.7787`, ROC-AUC `0.8463`
- **Held-out Test (`n=190` sequences, unseen videos)**:
  - At threshold `0.50`: Accuracy `0.5895`, Macro-F1 `0.5893`, Precision (Accident) `0.7838`, Recall (Accident) `0.4833`, FPR `0.2286`, ROC-AUC `0.5886`, PR-AUC `0.6987`
  - At threshold `0.35`: Accuracy `0.5842`, Macro-F1 `0.5823`, FPR `0.3000`

## Engineering Conclusion

Because the public frame corpus contains only 32 distinct source videos, single-frame/short-clip accuracy on completely unseen viewpoints is ~59–63%. NexGuard pairs these visual scores with YOLOv8n vehicle tracking (ByteTrack) and pairwise kinematic collision verification across consecutive frames (`CONFIRM_FRAMES=5`) to suppress false alarms on ordinary traffic and sudden braking.
