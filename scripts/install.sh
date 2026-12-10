#!/usr/bin/env bash
# NexGuard 2.0 — Ubuntu Installation Script
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-python3}"
VENV_DIR="${VENV:-$ROOT/.venv}"
USE_SYSTEM_PYTHON="${USE_SYSTEM_PYTHON:-0}"

echo "=== NexGuard 2.0 Ubuntu Setup ==="

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[error] $PYTHON_BIN not found. Install with: sudo apt update && sudo apt install -y python3 python3-venv python3-pip" >&2
  exit 1
fi

if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "[error] Node.js (>=20) and npm are required. Install Node.js 20+ before continuing." >&2
  exit 1
fi

# Check system browser for whatsapp-web.js / Puppeteer
CHROME_BIN=""
for candidate in /usr/bin/google-chrome /usr/bin/chromium /usr/bin/chromium-browser; do
  if [ -x "$candidate" ]; then
    CHROME_BIN="$candidate"
    break
  fi
done

if [ -z "$CHROME_BIN" ]; then
  echo "[warn] Chrome/Chromium not detected; Puppeteer will download Chromium unless WHATSAPP_CHROME_PATH is set."
fi

if [ "$USE_SYSTEM_PYTHON" = "1" ]; then
  echo "[install] Installing Python dependencies into system Python ($PYTHON_BIN)"
  "$PYTHON_BIN" -m pip install -r requirements.txt
else
  if [ ! -d "$VENV_DIR" ]; then
    echo "[install] Creating Python virtual environment at $VENV_DIR"
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/python" -m pip install -r requirements.txt
fi

echo "[install] Installing Node.js WhatsApp dependencies at project root"
if [ -n "$CHROME_BIN" ]; then
  PUPPETEER_SKIP_DOWNLOAD="${PUPPETEER_SKIP_DOWNLOAD:-1}" npm install --no-audit --no-fund
else
  npm install --no-audit --no-fund
fi

mkdir -p storage/incidents storage/snapshots storage/logs whatsapp_service/session models/weights

if [ ! -f .env ]; then
  cp .env.example .env
  echo "[install] Created .env from .env.example — edit WHATSAPP_TARGET, CAMERA_ID, and CAMERA_LOCATION."
fi

echo "[install] Complete."
if [ "$USE_SYSTEM_PYTHON" != "1" ]; then
  echo "[install] Activate venv with: source $VENV_DIR/bin/activate"
fi
echo "[install] Terminal 1: npm run backend"
echo "[install] Terminal 2: python main.py"
