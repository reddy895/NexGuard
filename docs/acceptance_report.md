# NexGuard 2.0 — Verification & Acceptance Test Report

All measurements below were executed directly on this Ubuntu machine (`Linux 7.0.0-43-generic`, Intel Core i5-12450HX, 10 GiB RAM, `PyTorch 2.14.1+cpu`, OpenCV `5.0.0` QT5 GUI on `DISPLAY=:0` at `1920x1080`, Node.js `v22.14.0`, Google Chrome `157.0.8103.78`).

## 1. Automated Test Suite (`bash scripts/test_all.sh`)

- **Python (`pytest tests/ -v`)**: 72 passed (`14.32s`), including:
  - Single-frame detection spike suppression (`test_single_frame_spike_does_not_confirm_or_dispatch`)
  - Persistent red highlight across confidence drop, temporary vehicle disappearance, track recovery, and `INCIDENT_CLEARED` upon frame exit (`test_persistent_red_highlight_disappear_reappear_and_exit_lifecycle`)
  - Multiple distinct accidents in one video (`test_multiple_accidents_in_one_video`)
  - Normal braking & congestion false-positive suppression (`test_normal_braking_and_congestion_do_not_false_trigger`)
  - WhatsApp disconnect retention & automatic recovery on reconnect (`test_whatsapp_disconnect_during_dispatch_recovers_on_reconnect`)
  - Vehicle damage assessor `UNKNOWN` fallback & crop-throttled classification (`tests/test_damage_assessor.py`)
  - Aspect-ratio-preserving letterboxing & fullscreen `[F]` toggle (`tests/test_overlay.py`, `tests/test_inference.py`)
  - Two-terminal subprocess workflow (`tests/test_two_terminal_acceptance.py`)
- **Node.js (`npm run check && npm test`)**: 6/6 tests passed (Indian `+919591152862` phone normalization, Section 6 `NEXGUARD — ACCIDENT ALERT` dynamic message format, `WhatsAppSessionManager`, Express IPC multipart image dispatch, dedup, and `503` offline retention).

## 2. OpenCV Maximized/Fullscreen Display & Live Benchmarks (CPU)

- **Video Upload (Maximized Window, `data/samples/traffic.mp4`, 60 frames)**:
  - `avg_fps = 17.63` (within `MAX_FPS = 20` cap), `avg_latency_ms = 34.6`, `incidents_confirmed = 0`, `wall_s = 3.67`.
- **Video Upload (Fullscreen Mode, `data/samples/traffic.mp4`, 15 frames)**:
  - `avg_fps = 15.66` (within `MAX_FPS = 20` cap), `avg_latency_ms = 42.33`, `incidents_confirmed = 0`, `wall_s = 1.08`.
- **Live Webcam (`/dev/video0`, 10 frames)**:
  - `avg_fps = 8.25` (within `MAX_FPS = 20` cap), `avg_latency_ms = 85.3`, `dropped_frames = 2`, `incidents_confirmed = 0`, `wall_s = 2.37`.
