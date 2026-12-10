# NexGuard 2.0 — Production Rebuild Release Notes

- **Version:** 2.0.0
- **Repository:** <https://github.com/reddy895/NexGuard.git>
- **Baseline Pre-Rebuild Commit:** `264dff926b3008fd087a0dbd333f8d50126563c8`
- **Total New Rebuild Commits:** 80

## Verified Capabilities

- **Terminal 1 (`npm run backend`):** Node.js WhatsApp Web service with `LocalAuth` session persistence, genuine terminal QR code via `qrcode-terminal`, modular dispatcher (`WhatsAppWebTransport` + `CloudApiTransport` stub), image attachment, recipient validation, and offline incident retention.
- **Terminal 2 (`python main.py`):** Interactive menu (`[1] Live CCTV / Webcam`, `[2] Upload Video`), real OpenCV surveillance window with bounding boxes, ByteTrack IDs, accident status, real processing FPS (`<= 20`), `Q/P/S/R` controls, and non-blocking WhatsApp IPC alerts.
- **Automated Verification:** 59 pytest tests and 6 Node.js tests passing cleanly (`bash scripts/test_all.sh`), plus live Chrome QR smoke verification (`whatsapp_service/test/qr_smoke.js`) and live OpenCV GUI webcam/video runs.
