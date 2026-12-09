"""Local API-key authentication for mutating backend routes."""

from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, Request, status


async def require_api_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    expected = getattr(request.app.state.settings, "api_key", "")
    if not x_api_key or not expected or not hmac.compare_digest(str(x_api_key), str(expected)):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing X-API-Key",
        )
