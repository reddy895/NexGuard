# NexGuard 2.0 — Model Architecture & Datasets

## Hybrid Accident Detection Pipeline

NexGuard deliberately separates **vehicle detection** from **accident classification**:

1. **Vehicle Detector (`models/weights/yolov8n.pt`)**: Ultralytics YOLOv8n detects COCO vehicle classes (`2: car`, `3: motorcycle`, `5: bus`, `7: truck`) locally on CUDA or CPU.
2. **Multi-Object Tracker (`ai_engine/tracker.py`)**: Two-stage ByteTrack association maintains stable vehicle IDs across partial occlusions and computes smoothed velocity, deceleration, and pairwise IoU/proximity collision cues.
3. **Spatial Classifier (`models/accident_spatial.pt`)**: MobileNetV3-Small backbone extracting 576-d frame embeddings and binary logits (`Non Accident` vs `Accident`).
4. **Temporal Classifier (`models/accident_temporal.pt`)**: LayerNorm + GRU + temporal attention pooling operating over a 12-frame sliding window of 576-d spatial embeddings.
5. **Multi-Frame Verifier (`ai_engine/accident_analyzer.py`)**: Combines spatial (`40%`), temporal (`60%`), and kinematic collision score (`25%` blend), applies false-positive damping on sudden braking/congestion without impact overlap, and requires `CONFIRM_FRAMES=5` sustained frames before generating an incident.

## Datasets Investigated

- **Kaggle CCTV Accident Frame Dataset** (active locally in `data/raw/`): 989 raw frames -> 960 deduplicated frames across 32 source videos, re-split with zero source-video leakage (`train`: 439, `val`: 254, `test`: 267).
- **DoTA** (`MoonBlvd/Detection-of-Traffic-Anomaly`): MIT code/annotations; ~55 GB extracted frames; converter implemented in `training/datasets/converters.py`.
- **CCD** (`Cogito2012/CarCrashDataset`): MIT repo, manual Google Drive download; `Crash-1500.txt` converter implemented.
- **DAD** (`aliensunmin.github.io/project/dashcam/`): Non-commercial research agreement required; annotation converter implemented.

See [training_results_snapshot.md](training_results_snapshot.md) for measured validation and held-out test metrics.
