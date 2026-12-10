#!/usr/bin/env bash
# NexGuard 2.0 — Full Automated Test Runner (Safe Test Mode)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-python3}"
export NEXGUARD_TEST_MODE=true
export WHATSAPP_PRODUCTION_DISPATCH=false

echo "=== [1/3] Python Unit & Integration Suite ==="
"$PYTHON_BIN" -m pytest tests/ -v

echo "=== [2/3] Node.js Syntax Verification ==="
npm run check

echo "=== [3/3] Node.js WhatsApp Service Tests ==="
npm test

echo "=== All NexGuard 2.0 automated checks passed ==="
