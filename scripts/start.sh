#!/usr/bin/env bash
# NexGuard 2.0 — Start Terminal 2 AI Surveillance (run `npm run backend` in Terminal 1)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-python3}"
if [ -x "$ROOT/.venv/bin/python" ] && [ -z "${PYTHON:-}" ]; then
  PYTHON_BIN="$ROOT/.venv/bin/python"
fi

echo "Note: Ensure Terminal 1 is running: npm run backend"
exec "$PYTHON_BIN" main.py "$@"
