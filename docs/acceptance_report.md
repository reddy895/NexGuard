# NexGuard 2.0 — Verification & Acceptance Test Report

All measurements below were executed directly on this Ubuntu machine (`Linux 7.0.0-43-generic`, Intel Core i5-12450HX, 10 GiB RAM, `PyTorch 2.14.1+cpu`, OpenCV `5.0.0` QT5 GUI on `DISPLAY=:0`, Node.js `v22.14.0`, Google Chrome `157.0.8103.78`).

## 1. Automated Test Suite (`bash scripts/test_all.sh`)

- **Python (`pytest tests/ -v`)**: 56 tests collected, 56 passed (unit, preprocessing, model checkpoints, FPS cap, backend/IPC, error handling, shutdown, and two-terminal subprocess E2E).
- **Node.js (`npm run check && npm test`)**: 6/6 tests passed (recipient validation, alert formatting, `WhatsAppSessionManager` state machine, Express IPC `/health` + `/dispatch` + multipart image + dedup + 503 offline retention).

## 2. WhatsApp QR & Authentication Smoke Test (`node whatsapp_service/test/qr_smoke.js`)

- Launched real `whatsapp-web.js` (`1.34.8`) with `LocalAuth` and `/usr/bin/google-chrome`.
- Printed the `NEXGUARD WHATSAPP SERVICE` banner and an authentic scannable terminal QR code (`payload length=239`).
- Note: Physical phone scan + live WhatsApp message delivery to an external phone number require user interaction via WhatsApp Linked Devices and setting `WHATSAPP_PRODUCTION_DISPATCH=true` with a real `WHATSAPP_TARGET`. End-to-end HTTP multipart snapshot dispatch and offline retention were verified against the live Node.js Express server in safe test mode.

## 3. OpenCV Live Window, Video Upload & Live Camera Measurements (CPU)

- **Video Upload (`data/samples/traffic.mp4`, 60 frames, QT5 GUI window open)**:
  - `frames_processed = 60`, `avg_fps = 12.51` (within `MAX_FPS = 20` cap), `avg_latency_ms = 58.36`, `incidents_confirmed = 0` (no false positives on normal traffic), `wall_s = 4.88`.
- **Live Webcam (`CAMERA_SOURCE=0` `/dev/video0`, 10 frames, QT5 GUI window open)**:
  - `frames_processed = 10`, `avg_fps = 10.03` (within `MAX_FPS = 20` cap), `avg_latency_ms = 74.76`, `incidents_confirmed = 0`, `wall_s = 2.26`.
- **Two-Terminal Subprocess Test (`tests/test_two_terminal_acceptance.py`)**:
  - Terminal 1 (`npm run backend` in safe test mode) + Terminal 2 (`python main.py --video data/samples/traffic.mp4 --max-frames 20 --test-mode`) completed cleanly with exit code `0`.
