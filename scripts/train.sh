#!/usr/bin/env bash
# Train and evaluate the spatial and temporal accident classifiers.
# CPU training is supported but slow: set EPOCHS=1 for a smoke run.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-auto}"
EPOCHS="${EPOCHS:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
WINDOW="${WINDOW:-12}"

if [ ! -f data/processed/splits.json ]; then
  echo "[train] no prepared split found; running scripts/prepare_data.sh"
  WINDOW="$WINDOW" scripts/prepare_data.sh
fi

SPATIAL_ARGS=(--config configs/spatial.yaml --device "$DEVICE")
if [ -n "$EPOCHS" ]; then SPATIAL_ARGS+=(--epochs "$EPOCHS"); fi
if [ -n "$BATCH_SIZE" ]; then SPATIAL_ARGS+=(--batch-size "$BATCH_SIZE"); fi

echo "[train] spatial classifier"
"$PYTHON" -m training.train "${SPATIAL_ARGS[@]}"

echo "[train] spatial evaluation"
"$PYTHON" -m training.evaluate \
  --checkpoint models/accident_spatial.pt \
  --device "$DEVICE" \
  --output storage/logs/training/evaluation.json

if [ ! -f data/processed/sequences.jsonl ]; then
  echo "[train] building temporal sequences"
  "$PYTHON" -m training.preprocessing.build_sequences \
    --manifest data/processed/splits.json \
    --out data/processed/sequences.jsonl \
    --window "$WINDOW"
fi

TEMPORAL_ARGS=(--config configs/temporal.yaml --device "$DEVICE" --build-cache)
if [ -n "$EPOCHS" ]; then TEMPORAL_ARGS+=(--epochs "$EPOCHS"); fi
if [ -n "$BATCH_SIZE" ]; then TEMPORAL_ARGS+=(--batch-size "$BATCH_SIZE"); fi

echo "[train] temporal classifier"
"$PYTHON" -m training.train_temporal "${TEMPORAL_ARGS[@]}"

echo "[train] temporal evaluation"
"$PYTHON" -m training.evaluate_temporal \
  --checkpoint models/accident_temporal.pt \
  --device "$DEVICE" \
  --output storage/logs/training/temporal_evaluation.json

echo "[train] reports:"
echo "  storage/logs/training/evaluation.json"
echo "  storage/logs/training/temporal_evaluation.json"
