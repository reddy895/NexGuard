# NexGuard 2.0

Local, AI-powered CCTV accident detection with WhatsApp emergency notification.

> Status: rebuilt from scratch. Installation, training, evaluation and measured
> results are documented below and in [`docs/`](docs/). No cloud inference API is
> used.

## What it does

- Ingests a USB webcam, video file or RTSP IP camera.
- Detects and tracks vehicles with a local YOLO detector and a custom tracker.
- Classifies accident evidence with a locally trained spatial model **and** a
  temporal sequence model built from real CCTV footage.
- Verifies events across consecutive frames and suppresses common false
  positives (sudden braking, congestion, parked cars).
- Saves an evidence snapshot and structured incident record.
- Sends a WhatsApp alert through an independent Node.js service after explicit
  confirmation, never on a single-frame guess.
- Caps processing at 20 FPS and reports real FPS, latency, camera, model and
  dispatch health.

## Quick start (Ubuntu)

```bash
git clone https://github.com/reddy895/NexGuard.git
cd NexGuard
bash scripts/install.sh
cp .env.example .env          # edit recipient, camera and API key
npm run whatsapp              # scan the terminal QR once
bash scripts/start.sh
```

Full instructions, dataset licensing, training and evaluation are in the
sections below (expanded in later commits).
