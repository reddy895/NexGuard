#!/usr/bin/env bash
# Run every automated check that does not need a camera or a linked phone.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"

echo "[test] python unit and integration tests"
"$PYTHON" -m pytest -q

if [ -d whatsapp_service/node_modules ]; then
  echo "[test] WhatsApp service checks"
  (cd whatsapp_service && npm run check && npm test)
else
  echo "[test] skipping WhatsApp tests: run scripts/install.sh first" >&2
fi

echo "[test] all available checks passed"
