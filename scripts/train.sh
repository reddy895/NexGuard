#!/usr/bin/env bash
# NexGuard 2.0 — End-to-end dataset preparation, training, and evaluation
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-python3}"
DEVICE="${DEVICE:-auto}"
EPOCHS="${EPOCHS:-}"

echo "[train] Step 1/4: Preparing source-grouped leakage-free splits & temporal sequences"
"$PYTHON_BIN" -m training.preprocessing.prepare_dataset --raw data/raw --out data/processed
"$PYTHON_BIN" -m training.preprocessing.build_sequences \
  --manifest data/processed/splits.json \
  --out data/processed/sequences.jsonl \
  --window 12

SPATIAL_ARGS=(--config configs/spatial.yaml --device "$DEVICE")
if [ -n "$EPOCHS" ]; then
  SPATIAL_ARGS+=(--epochs "$EPOCHS")
fi

echo "[train] Step 2/4: Training MobileNetV3 spatial classifier"
"$PYTHON_BIN" -m training.train "${SPATIAL_ARGS[@]}"

echo "[train] Step 3/4: Validating & evaluating spatial classifier"
"$PYTHON_BIN" -m training.validate --checkpoint models/accident_spatial.pt --split val --device "$DEVICE"
"$PYTHON_BIN" -m training.evaluate --checkpoint models/accident_spatial.pt --device "$DEVICE"

TEMPORAL_ARGS=(--config configs/temporal.yaml --device "$DEVICE")
if [ -n "$EPOCHS" ]; then
  TEMPORAL_ARGS+=(--epochs "$EPOCHS")
fi

echo "[train] Step 4/4: Training & evaluating Temporal Attention-GRU classifier"
"$PYTHON_BIN" -m training.train_temporal "${TEMPORAL_ARGS[@]}"
"$PYTHON_BIN" -m training.evaluate_temporal --checkpoint models/accident_temporal.pt --split test --device "$DEVICE"

echo "[train] Training and evaluation complete. Reports written to storage/logs/training/."

