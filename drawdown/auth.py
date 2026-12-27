"""Small, environment-configured role gate for the institutional simulation."""
from __future__ import annotations

import os
from fastapi import HTTPException, Request


def _configured_keys() -> dict[str, str]:
    raw = os.getenv("DRAWDOWN_API_KEYS", "")
    keys = {}
    for entry in raw.split(","):
        if ":" in entry:
            key, role = entry.split(":", 1)
            if key and role:
                keys[key] = role
    return keys


def current_role(request: Request) -> str:
    keys = _configured_keys()
    if not keys:
        return "local"
    key = request.headers.get("X-API-Key")
    if not key or key not in keys:
        raise HTTPException(401, "Authentication is required for this environment.")
    return keys[key]


def require_role(request: Request, allowed: set[str]) -> str:
    role = current_role(request)
    if role != "local" and role not in allowed:
        raise HTTPException(403, "This role cannot perform that action.")
    return role
