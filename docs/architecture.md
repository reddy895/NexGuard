# NexGuard 2.0 — Architecture

NexGuard is split into three independent local processes so that a failure in
notification delivery can never take down computer vision inference.

```
┌─────────────────────────┐        HTTP (localhost, API key)        ┌──────────────────────┐
│  AI engine (Python)     │ ───────────────────────────────────────▶│ Backend (FastAPI)    │
│                         │   POST /api/v1/incidents (multipart)     │                      │
│  camera → detector →    │                                          │  validate / dedup    │
│  tracker → temporal     │◀────────────── health ──────────────────│  persist incident    │
│  verifier → evidence    │                                          │  dispatch + retry    │
└─────────────────────────┘                                          └──────────┬───────────┘
                                                                                │ HTTP (localhost, API key)
                                                                                │ POST /dispatch (multipart)
                                                                     ┌──────────▼───────────┐
                                                                     │ WhatsApp service     │
                                                                     │ (Node.js)            │
                                                                     │ whatsapp-web.js      │
                                                                     │ QR auth + dispatch   │
                                                                     └──────────────────────┘
```

## Data flow

1. `ai_engine.camera.VideoSource` opens a USB, file or RTSP source and maintains
   a bounded latest-frame buffer. A stalled source is closed and reopened.
2. `ai_engine.detection.VehicleDetector` runs a YOLO vehicle detector on a
   downscaled frame. It reports failure explicitly instead of pretending to be
   healthy.
3. `ai_engine.tracking.MultiObjectTracker` associates detections across frames
   with IoU + velocity prediction, keeps track history and estimates speed,
   acceleration and heading changes.
4. `ai_engine.accident_analysis` combines:
   - a trained MobileNetV3 spatial accident classifier,
   - a trained GRU temporal classifier over ordered frame embeddings,
   - kinematic cues from tracked vehicles.
5. `AccidentVerifier` requires persistent, repeated evidence over consecutive
   analysed frames and applies a cooldown/dedup policy before an incident is
   confirmed.
6. `EvidenceWriter` stores the snapshot and JSON metadata under
   `storage/incidents/`.
7. `BackendClient` submits a confirmed incident to FastAPI. Delivery failures are
   logged and retried by the backend; the inference loop never blocks on them.
8. The backend forwards the incident and snapshot to the independent Node.js
   WhatsApp service. The Node service reports actual send success/failure.

## Model pipeline

- **Spatial model**: MobileNetV3-Small backbone fine-tuned on real CCTV accident
  frames (accident vs non-accident), exported to a local checkpoint.
- **Temporal model**: GRU over sequences of spatial backbone embeddings built
  from consecutive, source-grouped frames of the same CCTV videos. This learns
  temporal persistence rather than a single still frame.
- **Verification**: the final event score blends temporal probability, spatial
  probability and kinematic evidence; a fixed number of consecutive confirming
  frames is required. Sudden braking, congestion and parked vehicles are
  explicitly down-weighted.
- **Detection**: a generic YOLO detector is used only to localise/track vehicles;
  the trained NexGuard models make the accident decision.

## Repository layout

```
ai_engine/          runtime inference, camera, tracking, accident analysis
backend/            FastAPI incident intake, storage, dedup, dispatch
training/           dataset prep, training, validation, evaluation
whatsapp_service/   independent Node.js WhatsApp automation
models/             locally produced checkpoints (git-ignored)
data/               raw/processed datasets and sample media (git-ignored)
storage/            incident evidence, logs and dispatch state (git-ignored)
configs/            YAML training/runtime configuration
scripts/            install, start, train and test helpers
tests/              unit, integration and video-based tests
docs/               architecture, datasets, operations
```
