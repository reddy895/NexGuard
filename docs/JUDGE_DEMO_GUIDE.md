# NexGuard 2.0 — Judge Demonstration Mode Guide

## Quick Start (Two Terminals)

### Terminal 1 — WhatsApp Dispatcher Backend

```bash
npm run backend
```

For demonstration runs, the dispatcher defaults safely to `WHATSAPP_DEMO_ALLOW_LIVE=false`, logging real-footage demo alerts to `storage/logs/whatsapp_dispatch.jsonl` with `[JUDGE DEMO — REAL FOOTAGE]` headers, separated `AI Prediction` / `Human-Reviewed Label` fields, and source license metadata without sending unsolicited emergency messages. To route Judge Demo drills to an authorized test phone, set:

```bash
WHATSAPP_DEMO_ALLOW_LIVE=true
# or specify WHATSAPP_DEMO_TARGET=9591152862
```

### Terminal 2 — Interactive Judge Demo Menu

```bash
python main.py
```

Menu options:

- `[1] LOW — Minor Collision` — Auto-loads `demo_videos/low_accident.mp4` (`Public domain`) in fullscreen Judge Demo mode.
- `[2] MODERATE — Road Collision` — Auto-loads `demo_videos/moderate_accident.mp4` (`Public domain`) in fullscreen Judge Demo mode.
- `[3] HIGH — Multi-Vehicle Road Accident` — Auto-loads `demo_videos/high_multi_vehicle_accident.mp4` (`Public domain`) in fullscreen Judge Demo mode.
- `[4] LIVE CCTV` — Prompts for camera index (`0`) or RTSP URL in AI Evaluation mode.
- `[5] UPLOAD VIDEO` — Opens graphical file picker (with terminal path fallback).
- `[6] EXIT` — Exits cleanly.

Direct CLI shortcuts:

```bash
python main.py --scenario moderate
python main.py --scenario high --eval-mode ai
python main.py --video data/samples/traffic.mp4
python scripts/evaluate_real_demo.py
```

## OpenCV Fullscreen Controls

- `SPACE` / `P`: Pause or resume playback
- `F`: Toggle fullscreen / windowed mode
- `LEFT` / `RIGHT`: Seek `-5s` / `+5s` in uploaded or demo videos
- `S`: Save manual snapshot
- `R`: Reset tracking (or Replay after video completion while preserving saved incidents)
- `N`: Return to scenario/video selection after video completion
- `Q`: Quit cleanly

## AI Evaluation vs. Judge Scenario Mode

- **AI Evaluation (`--eval-mode ai`)**: Runs YOLOv8n + ByteTrack + Spatial/Temporal GRU + SeverityClassifier with zero metadata injection. Displays strictly what the trained models predict.
- **Judge Scenario (`--eval-mode judge`, default for `[1]..[3]`)**: Runs the same loaded AI models concurrently (`<= 20 FPS` ceiling) while displaying **AI PREDICTION** side-by-side against **HUMAN-REVIEWED LABEL** from `demo_videos/metadata.json`. Disagreements are always displayed explicitly on the HUD and terminal summary rather than masked.
