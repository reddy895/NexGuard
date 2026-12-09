#!/usr/bin/env bash
# Install Python and Node dependencies for a local NexGuard deployment.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
VENV="${VENV:-$ROOT/.venv}"

if [ ! -d "$VENV" ]; then
  echo "[install] creating virtual environment at $VENV"
  "$PYTHON" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -r requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo "[install] created .env from .env.example; edit credentials and camera source"
fi

if command -v npm >/dev/null 2>&1; then
  echo "[install] installing WhatsApp service dependencies"
  (
    cd whatsapp_service
    PUPPETEER_SKIP_DOWNLOAD="${PUPPETEER_SKIP_DOWNLOAD:-1}" npm install --no-audit --no-fund
  )
else
  echo "[install] npm not found; WhatsApp service dependencies were not installed" >&2
fi

echo "[install] done. Activate with: source $VENV/bin/activate"
