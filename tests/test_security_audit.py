"""Security hygiene audit tests for secrets, gitignore, and constant-time auth."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_gitignore_protects_secrets_sessions_and_runtime_artifacts() -> None:
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".env", "whatsapp_service/session/*", "storage/incidents/*", "storage/snapshots/*", "storage/logs/*"):
        assert pattern in gi


def test_no_env_or_whatsapp_session_files_tracked_by_git() -> None:
    proc = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    tracked = proc.stdout.splitlines()
    assert ".env" not in tracked
    assert not any(p.startswith("whatsapp_service/session/") and not p.endswith(".gitkeep") for p in tracked)
    assert not any(p.startswith("storage/incidents/") and not p.endswith(".gitkeep") for p in tracked)


def test_constant_time_api_key_checks_present() -> None:
    py_routes = (ROOT / "backend/routes/incidents.py").read_text(encoding="utf-8")
    js_bot = (ROOT / "whatsapp_service/bot.js").read_text(encoding="utf-8")
    assert "hmac.compare_digest" in py_routes
    assert "crypto.timingSafeEqual" in js_bot
