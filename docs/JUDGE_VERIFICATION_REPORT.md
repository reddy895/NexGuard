# NexGuard 2.0 — Judge Demonstration Verification Report

## 1. Generated Demonstration Assets (`demo_videos/`)

All three procedural MP4 assets share consistent highway overpass geometry (`1280x720`, `30.0 FPS`, `300` frames / `10.0s`) and carry explicit `synthetic` designations in `demo_videos/metadata.json` and in-frame watermarks (`[SYNTHETIC DEMO FOOTAGE]`):

- `demo_videos/low_accident.mp4` (`DEMO-LOW-01`, `LEVEL 1 — LOW`, interval `3.2s..5.2s`, minor rear-end impact cues)
- `demo_videos/moderate_accident.mp4` (`DEMO-MOD-02`, `LEVEL 2 — MODERATE`, interval `3.0s..5.2s`, two-vehicle oblique deflection and skid marks)
- `demo_videos/high_accident.mp4` (`DEMO-HIGH-03`, `LEVEL 3 — HIGH`, interval `2.8s..5.4s`, three-vehicle broadside collision with overturned vehicle orientation shift)
- `demo_videos/metadata.json`

## 2. Measured AI Evaluation Results (`scripts/evaluate_demo_vs_real.py --max-frames 180`, CPU)

Synthetic procedural clips are NEVER claimed as proof of real-world detector accuracy. Running the unmodified loaded YOLOv8n + MobileNetV3 Spatial + Attention-GRU Temporal + SeverityClassifier models (`evaluation_mode="ai"`) observed:

### Synthetic Demo Clips (`evaluation_mode="ai"`)

| Scenario | Frames | Playback FPS | AI Inference FPS | Avg Latency | Max AI Conf | AI Confirmed | Expected | Agreement Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `low_accident.mp4` | 180 | 29.83 | 19.12 | 46.82 ms | 0.1004 | No (`UNKNOWN`) | `LOW` | `DISAGREEMENT` |
| `moderate_accident.mp4` | 180 | 30.25 | 18.76 | 48.18 ms | 0.1087 | No (`UNKNOWN`) | `MODERATE` | `DISAGREEMENT` |
| `high_accident.mp4` | 180 | 29.96 | 18.30 | 48.98 ms | 0.1383 | No (`UNKNOWN`) | `HIGH` | `DISAGREEMENT` |

Why `DISAGREEMENT` occurs honestly: `yolov8n.pt` and `SpatialAccidentNet` are trained on photographic traffic imagery rather than top-down procedural OpenCV sprites, so `AI_EVALUATION` refuses to fabricate a detection; `JUDGE_SCENARIO` displays this `DISAGREEMENT` transparently alongside the end-to-end incident workflow.

### Real Sample / Recorded Footage

| Clip | Frames | AI Inference FPS | Avg Latency | Confirmed Incidents | Severity | Peak Confidence |
| --- | --- | --- | --- | --- | --- | --- |
| `data/samples/traffic.mp4` | 171 | 19.57 | 43.18 ms | 0 (zero false positives) | — | — |
| `/home/reddy895/Downloads/Accident.mp4` | 180 | 19.96 | 42.91 ms | 1 (`MODERATE` -> `HIGH` escalation) | `HIGH` | 0.7151 |

## 3. Fullscreen GUI & E2E Dispatcher Verification

- **OpenCV Fullscreen (`DISPLAY=:0 python main.py --scenario moderate --max-frames 110 --test-mode`)**: Exited `0`, opened `1280x720 @ 30.0 FPS` (`playback_fps=30.00`, `ai_fps=16.07`), rendered HUD & target overlay, saved annotated snapshot, and emitted JSON evaluation summary (`agreement_status: "DISAGREEMENT"`, `demo_workflow_triggered: true`).
- **Node.js Safe Demo Dispatcher E2E (`tests/test_judge_e2e.py`)**: Sequentially processed `low_accident.mp4`, `moderate_accident.mp4`, and `high_accident.mp4` against live `whatsapp_service/bot.js` IPC, generating sequential IDs with image attachments and `dispatch_status: "DEMO_SAFE"`, while `WHATSAPP_PRODUCTION_DISPATCH` & `WHATSAPP_DEMO_ALLOW_LIVE` remain independently configurable.
- **Automated Test Suites (`bash scripts/test_all.sh`)**: Verified **94 Python pytest tests** passing and **15 Node.js WhatsApp tests** + syntax checks passing.
