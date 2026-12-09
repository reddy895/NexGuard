#!/usr/bin/env bash
# Rebuild source-grouped splits and temporal sequences from data/raw.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
RAW="${RAW:-data/raw}"
OUT="${OUT:-data/processed}"
WINDOW="${WINDOW:-12}"

if [ ! -d "$RAW" ]; then
  echo "[prepare] missing raw dataset directory: $RAW" >&2
  echo "[prepare] see training/datasets/README.md for acquisition instructions" >&2
  exit 1
fi

"$PYTHON" -m training.preprocessing.prepare_dataset --raw "$RAW" --out "$OUT"
"$PYTHON" -m training.preprocessing.build_sequences \
  --manifest "$OUT/splits.json" \
  --out "$OUT/sequences.jsonl" \
  --window "$WINDOW"

echo "[prepare] splits: $OUT/splits.json"
echo "[prepare] sequences: $OUT/sequences.jsonl"
