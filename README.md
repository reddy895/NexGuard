# NexGuard 2.0

Ubuntu-based CCTV Accident Detection and WhatsApp Emergency Notification System.

- **Two-Terminal Workflow:** Terminal 1 runs the Node.js WhatsApp Web QR service (`npm run backend`), and Terminal 2 runs the interactive Python AI surveillance application (`python main.py`).
- **Hybrid AI Pipeline:** Local YOLOv8n vehicle detection + ByteTrack multi-object tracking + MobileNetV3-Small spatial classifier + Attention-GRU temporal classifier + kinematic collision verification (`MAX_FPS <= 20`).
- **Offline-Capable Local Inference:** Zero paid cloud inference APIs; runs on NVIDIA CUDA or CPU fallback once weights are installed/trained.

---

## 1. Ubuntu Installation

```bash
git clone https://github.com/reddy895/NexGuard.git
cd NexGuard
bash scripts/install.sh
cp .env.example .env
```

Edit `.env` before live use:
- `WHATSAPP_TARGET=9591152862` (10-digit Indian numbers normalize automatically to `+919591152862`)
- `WHATSAPP_PRODUCTION_DISPATCH=true` (keep `false` during safe testing)
- `CAMERA_ID=CAM-01`
- `CAMERA_LOCATION=Main Road Junction`

---

## 2. Two-Terminal Operation

### Terminal 1 — WhatsApp Backend

```bash
npm run backend
```

Scan the terminal QR code once using **WhatsApp → Linked Devices**. The session persists via `LocalAuth` in `whatsapp_service/session/`.

Check status anytime:
```bash
npm run whatsapp:status
```

### Terminal 2 — AI Surveillance

```bash
python main.py
```

Choose:
- `[1] LOW — Minor Collision` (auto-loads `demo_videos/low_accident.mp4`)
- `[2] MODERATE — Road Collision` (auto-loads `demo_videos/moderate_accident.mp4`)
- `[3] HIGH — Multi-Vehicle Road Accident` (auto-loads `demo_videos/high_multi_vehicle_accident.mp4`)
- `[4] LIVE CCTV` (webcam index e.g. `0` or `rtsp://...`)
- `[5] UPLOAD VIDEO` (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm` via GUI picker or terminal path)
- `[6] EXIT`

### OpenCV Window Keyboard Controls
- `F` — Toggle Fullscreen / Maximized Window
- `Q` — Quit cleanly
- `P` — Pause / Resume
- `S` — Save manual snapshot to `storage/snapshots/`
- `R` — Reset incident tracking

---

## 3. Dataset Training & Evaluation

Place frames in `data/raw/` (see [training/datasets/README.md](training/datasets/README.md)), then run:

```bash
bash scripts/train.sh
```

Individual commands:
```bash
python -m training.preprocessing.prepare_dataset --raw data/raw --out data/processed
python -m training.preprocessing.build_sequences --manifest data/processed/splits.json --out data/processed/sequences.jsonl
python -m training.train
python -m training.evaluate
python -m training.train_temporal
python -m training.evaluate_temporal
```

---

## 4. Testing

```bash
bash scripts/test_all.sh
```

Or run individually:
```bash
python -m pytest tests/
npm test
```

---

## 5. Documentation & Limitations

- [Architecture & IPC Contract](docs/architecture.md)
- [Model Architecture & Datasets](docs/models.md)
- [Empirical Training Metrics](docs/training_results_snapshot.md)
- [Acceptance Verification Report](docs/acceptance_report.md)
- [WhatsApp Service & Cloud API Migration](docs/whatsapp.md)

