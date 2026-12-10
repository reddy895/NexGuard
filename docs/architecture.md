# NexGuard 2.0 — System Architecture

## Two-Terminal Process Design

NexGuard operates cleanly with two independent terminal processes communicating over an authenticated localhost HTTP IPC channel (`http://127.0.0.1:8001`):

1. **Terminal 1 — WhatsApp Service (`npm run backend`)**
   - `whatsapp_service/qr_auth.js`: Initializes `whatsapp-web.js` with `LocalAuth` (`whatsapp_service/session/`) and prints a scannable terminal QR code via `qrcode-terminal`.
   - `whatsapp_service/dispatcher.js`: Validates recipients, formats emergency alerts, attaches JPEG accident snapshots, logs dispatch attempts (`storage/logs/whatsapp_dispatch.jsonl`), and retains unsent incidents in `whatsapp_service/session/pending_incidents.json` if WhatsApp disconnects.
   - `whatsapp_service/bot.js`: Express localhost server exposing `/health`, `/status`, and `/dispatch` (`X-API-Key` constant-time verified).

2. **Terminal 2 — AI Surveillance (`python main.py`)**
   - `ai_engine/cli_menu.py`: Presents `[1] Live CCTV / Webcam` and `[2] Upload Video` (with optional GUI file picker and terminal path fallback).
   - `ai_engine/camera.py`: Opens USB webcams, RTSP streams (with reconnect), or local video files (read-only) with bounded frame buffering.
   - `ai_engine/detector.py`: Runs local YOLOv8n vehicle detection (`car`, `motorcycle`, `bus`, `truck`).
   - `ai_engine/tracker.py`: Two-stage ByteTrack-inspired tracker maintaining unique track IDs and evaluating motion kinematics (`NORMAL`, `CONGESTION_OR_STOP`, `SUDDEN_BRAKING`, `COLLISION_CUE`).
   - `ai_engine/accident_analyzer.py`: Fuses MobileNetV3 spatial scores, Attention-GRU temporal sequence scores, and kinematic collision cues with multi-frame confirmation (`CONFIRM_FRAMES=5`) and false-positive suppression.
   - `ai_engine/performance.py`: Enforces the hard `MAX_FPS <= 20` processing cap and tracks real rolling FPS and inference latency.
   - `ai_engine/overlay.py` & `ai_engine/inference.py`: Renders the live OpenCV HUD (`Q`/`P`/`S`/`R` keyboard controls).
   - `ai_engine/alert_bridge.py` + `backend/services/`: Persists `NG-xxxxx` incident JSON files (`storage/incidents/`), saves snapshots (`storage/snapshots/`), and dispatches asynchronously to Terminal 1 without blocking video frames.
