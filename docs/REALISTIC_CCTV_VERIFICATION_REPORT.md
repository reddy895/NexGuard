# NexGuard 2.0 — Realistic CCTV Footage Evaluation & Verification Report

## 1. Selected Realistic CCTV Assets (`demo_videos/`)

All procedural cartoon generators (`ai_engine/demo_scene.py`, `ai_engine/demo_generator.py`, `scripts/generate_demo_videos.py`) and synthetic MP4 clips were permanently removed and replaced with fixed roadside / intersection CCTV accident footage under verified open redistribution licenses:

| Scenario ID | Local Clip | Wikimedia Source File | License / Attribution | Specs | SHA-256 |
|---|---|---|---|---|---|
| `CCTV-LOW-01` | `demo_videos/low_accident.mp4` | `File:Boxtruck_carnage_on_Friday_the_13th_at_the_11foot8_bridge.webm` | `CC BY 3.0` (`yovo68` / Jürgen Henn) | `1280x720`, `29.97 FPS`, `15.015s` | `facad42a7ec51196d8dde3f3cd52206ab19b0d080cd0e8a71bff395f388e3893` |
| `CCTV-MOD-02` | `demo_videos/moderate_accident.mp4` | `File:Jilin_Tonghua_car_rear-end_collision_accident,_2025-03-11.webm` | `Public domain` | `1280x720`, `24.0 FPS`, `27.0s` | `859d5527570f31494cfbfea35fb66ddee997b25f5f9c6afdbfa5d3494cdc7dbf` |
| `CCTV-HIGH-03` | `demo_videos/high_accident.mp4` | `File:Truck_overturned_in_Yinchuan,_2025-03-02.webm` | `Public domain` | `1280x720`, `25.0 FPS`, `22.0s` | `905a449e35ced2b96ba8a018abd25638c0987b633378ebe80efacaaa7ed6fd0d` |

## 2. Investigated Public Datasets & License Verification

- **ACCIDENT Benchmark (`accidentbench/ACCIDENT`, Kaggle `picekl/accident`)**: License `CC BY-NC-ND 4.0` (NonCommercial-NoDerivatives); requires Kaggle CLI credentials (`~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY`). Ships both `real_videos/` (`metadata-real.csv`) and CARLA `synthetic_videos/` (`metadata-synthetic.csv`). `training/datasets/accident_benchmark.py` strictly filters for `real_videos/` and rejects synthetic entries.
- **DoTA (`MoonBlvd/Detection-of-Traffic-Anomaly`)**: Repository/annotations are `MIT`; raw clips reside on YouTube under upstream terms and are primarily dashcam viewpoint rather than fixed CCTV.
- **DAD**: TUM DAD is **in-cabin** driver monitoring (non-commercial research agreement); NTHU DAD is dashcam viewpoint requiring academic request. Neither provides open-redistributable fixed roadside CCTV clips.

## 3. Observed Pure `AI_EVALUATION` Results (`scripts/evaluate_real_demo.py`)

Evaluated with `NEXGUARD_TEST_MODE=true` using loaded YOLOv8n + ByteTrack + `SpatialAccidentNet` (`models/accident_spatial.pt`) + `TemporalAccidentGRU` (`models/accident_temporal.pt`) + `SeverityClassifier` (`max_fps=20`, CPU):

| Scenario | Tracks Created | AI Confirmed | AI Predicted Severity | Max AI Confidence | Human-Reviewed Label | Agreement | Measured AI FPS | Avg Latency |
|---|---|---|---|---|---|---|---|---|
| `CCTV-LOW-01` (`low_accident.mp4`) | `10` | `true` (`NG-00001`, track `08`) | `LOW` | `0.8295` | `LOW` | `MATCH` | `19.97` | `43.75 ms` |
| `CCTV-MOD-02` (`moderate_accident.mp4`) | `12` | `true` (`NG-00001`, tracks `1,3,5,8,11`) | `MODERATE` (escalated to `CRITICAL` later as 5 tracks overlapped) | `0.9159` | `MODERATE` | `MATCH` | `19.97` | `36.38 ms` |
| `CCTV-HIGH-03` (`high_accident.mp4`) | `5` | `true` (`NG-00001`, tracks `1,3,4`) | `HIGH` (escalated to `CRITICAL` during rollover) | `0.9309` | `HIGH` | `MATCH` | `19.95` | `44.04 ms` |
| Negative Control (`data/samples/traffic.mp4`) | `5` | `false` (`0` incidents) | `NONE` | — | `NORMAL` | `0` false positives | `19.81` | `43.80 ms` |

## 4. Known Limitations

- **Vehicle Damage Model**: No trained `models/vehicle_damage.pt` checkpoint is bundled on disk; therefore `DamageAssessor` explicitly outputs `UNKNOWN` (`UNDER REVIEW` on HUD badges) rather than fabricating visual damage severity.
- **CPU Inference vs. Real-Time Playback**: The active Python environment provides CPU-only PyTorch (`~36–44 ms` per AI frame, `<= 20 FPS` ceiling). Under `--realtime` / live playback at `24–30 FPS`, the bounded async buffer intentionally drops stale AI frames to preserve smooth video playback; on very fast events this can defer confirmation slightly compared to deterministic sequential evaluation (`--fast`).
