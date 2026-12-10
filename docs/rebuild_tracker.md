# NexGuard 2.0 — 80-Commit Rebuild Tracker

Baseline commit before rebuild: `264dff926b3008fd087a0dbd333f8d50126563c8`
Target: **80 meaningful, tested commits** on `main` (`reddy895/NexGuard`).
Supersedes the previous 72-commit target.

## Workstream Plan

- **Commits 01–08**: Repository backup, cleanup, project architecture and configuration
- **Commits 09–18**: Ubuntu environment, dependency setup, camera infrastructure and video input
- **Commits 19–30**: Dataset preparation, annotation processing, model architecture and training
- **Commits 31–40**: Model evaluation, object detection, tracking and temporal accident classification
- **Commits 41–48**: OpenCV live window, video upload, overlays, FPS control and performance
- **Commits 49–57**: Node.js WhatsApp integration, terminal QR, persistent authentication and dispatch
- **Commits 58–65**: Python/backend integration, incident storage, snapshots, retry and reliability
- **Commits 66–73**: Unit tests, integration tests, error handling and end-to-end verification
- **Commits 74–80**: Documentation, installation, security, optimization, final verification and deployment

## Preserved Assets (Outside Git Tracking / Verified)

- `models/weights/yolov8n.pt` (YOLOv8n COCO vehicle detector weights)
- `data/raw/` (990 CCTV frames across 33 source videos)
- `data/samples/traffic.mp4` (171-frame, 1920x1080 sample traffic clip)
- Prior v1 source snapshot archived locally outside repository tree prior to cleanup

## Progress Log

| # | Phase | Description | Status |
|---|---|---|---|
| 01 | Backup & Cleanup | Archive v1 files and initialize 80-commit rebuild tracker | Completed |
| 02–08 | Cleanup & Scaffold | Remove obsolete v1 modules and scaffold clean NexGuard 2.0 layout | Pending |
| 09–18 | Env & Camera | Ubuntu install, logging, camera/video input, menu and root `main.py` | Pending |
| 19–30 | Data & Training | Dataset verification, preprocessing, spatial/temporal architectures & training | Pending |
| 31–40 | Eval & AI Pipeline | Evaluation, YOLO detector, ByteTrack tracker, accident analyzer | Pending |
| 41–48 | Live Window & Perf | 20-FPS cap, OpenCV live HUD, Q/P/S/R controls, upload playback | Pending |
| 49–57 | WhatsApp Service | Node.js `npm run backend`, terminal QR, LocalAuth, modular dispatcher | Pending |
| 58–65 | Backend & IPC | Incident store, snapshots, WhatsApp bridge, background retries | Pending |
| 66–73 | QA & Verification | Unit, integration, failure-mode and two-terminal E2E tests | Pending |
| 74–80 | Docs & Release | Architecture/model docs, security audit, optimization and release | Pending |
