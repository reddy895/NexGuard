#!/usr/bin/env bash
# Start the local backend, optional WhatsApp bridge, and the AI engine.
#
# Usage:
#   scripts/run.sh [--source PATH|INDEX|RTSP] [--max-frames N] [--dry-run]
#                  [--live] [--no-whatsapp] [--no-backend] [--check]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
SOURCE="${NEXGUARD_CAMERA_SOURCE:-0}"
MAX_FRAMES=""
NO_WHATSAPP=0
NO_BACKEND=0
CHECK=0
BACKEND_PID=""
WHATSAPP_PID=""

while [ $# -gt 0 ]; do
  case "$1" in
    --source) SOURCE="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --dry-run) export NEXGUARD_DRY_RUN=true WHATSAPP_DRY_RUN=true; shift ;;
    --live) export NEXGUARD_DRY_RUN=false WHATSAPP_DRY_RUN=false; shift ;;
    --no-whatsapp) NO_WHATSAPP=1; shift ;;
    --no-backend) NO_BACKEND=1; shift ;;
    --check) CHECK=1; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

cleanup() {
  [ -n "$WHATSAPP_PID" ] && kill "$WHATSAPP_PID" 2>/dev/null || true
  [ -n "$BACKEND_PID" ] && kill "$BACKEND_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

mkdir -p storage/logs
mkdir -p "${NEXGUARD_EVIDENCE_DIR:-storage/evidence}" "${NEXGUARD_INCIDENTS_DIR:-storage/incidents}"

if [ "$CHECK" = "1" ]; then
  "$PYTHON" -m ai_engine --check --source "$SOURCE"
  exit $?
fi

if [ "$NO_BACKEND" = "0" ]; then
  echo "[run] starting backend on ${NEXGUARD_BACKEND_HOST:-127.0.0.1}:${NEXGUARD_BACKEND_PORT:-8000}"
  "$PYTHON" -m backend.main >storage/logs/backend.log 2>&1 &
  BACKEND_PID=$!
  BACKEND_URL="${NEXGUARD_BACKEND_URL:-http://127.0.0.1:8000}"
  ready=0
  for _ in $(seq 1 50); do
    if "$PYTHON" - "$BACKEND_URL/health" <<'PY'
import sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=1) as response:
        raise SystemExit(0 if response.status < 500 else 1)
except Exception:
    raise SystemExit(1)
PY
    then ready=1; break; fi
    sleep 0.2
  done
  if [ "$ready" = "0" ]; then
    echo "[run] backend failed to start; see storage/logs/backend.log" >&2
    exit 1
  fi
fi

LIVE=0
if [ "${NEXGUARD_DRY_RUN:-true}" = "false" ] && [ "${WHATSAPP_ENABLED:-true}" = "true" ] && [ "$NO_WHATSAPP" = "0" ]; then
  LIVE=1
fi

if [ "$LIVE" = "1" ]; then
  if [ ! -d whatsapp_service/node_modules ]; then
    echo "[run] whatsapp_service/node_modules missing; run scripts/install.sh" >&2
    exit 1
  fi
  echo "[run] starting WhatsApp service; scan the QR code if prompted"
  (cd whatsapp_service && npm start) >storage/logs/whatsapp.log 2>&1 &
  WHATSAPP_PID=$!
  WHATSAPP_URL="${WHATSAPP_DISPATCH_URL:-http://127.0.0.1:8001}"
  ready=0
  for _ in $(seq 1 50); do
    if "$PYTHON" - "$WHATSAPP_URL/health" <<'PY'
import sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=1) as response:
        raise SystemExit(0 if response.status < 500 else 1)
except Exception:
    raise SystemExit(1)
PY
    then ready=1; break; fi
    sleep 0.2
  done
  if [ "$ready" = "0" ]; then
    echo "[run] WhatsApp service failed to start; see storage/logs/whatsapp.log" >&2
    exit 1
  fi
fi

ENGINE_ARGS=(--source "$SOURCE")
if [ -n "$MAX_FRAMES" ]; then ENGINE_ARGS+=(--max-frames "$MAX_FRAMES"); fi
if [ "${NEXGUARD_DRY_RUN:-true}" = "true" ]; then ENGINE_ARGS+=(--dry-run); fi

echo "[run] starting engine with source: $SOURCE"
"$PYTHON" -m ai_engine "${ENGINE_ARGS[@]}"
