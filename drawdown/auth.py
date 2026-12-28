"""Small, environment-configured role gate for the institutional simulation."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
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


def _configured_users() -> dict[str, tuple[str, str]]:
    users = {}
    for entry in os.getenv("DRAWDOWN_USERS", "").split(","):
        parts = entry.split(":", 2)
        if len(parts) == 3 and all(parts):
            users[parts[0]] = (parts[1], parts[2])
    return users


def login(username: str, password: str) -> dict:
    user = _configured_users().get(username)
    if not user or not hmac.compare_digest(user[0], password):
        raise HTTPException(401, "Invalid username or password.")
    secret = os.getenv("DRAWDOWN_SESSION_SECRET")
    if not secret:
        raise HTTPException(503, "Session authentication is not configured securely.")
    payload = {"sub": username, "role": user[1], "exp": int(time.time()) + 3600}
    encoded = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
    signature = hmac.new(secret.encode(), encoded.encode(), hashlib.sha256).hexdigest()
    return {"access_token": f"{encoded}.{signature}", "token_type": "bearer", "expires_in": 3600, "role": user[1]}


def _session_role(token: str) -> str | None:
    secret = os.getenv("DRAWDOWN_SESSION_SECRET")
    if not secret or "." not in token:
        return None
    encoded, signature = token.rsplit(".", 1)
    expected = hmac.new(secret.encode(), encoded.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(signature, expected):
        return None
    try:
        payload = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
    except (ValueError, json.JSONDecodeError):
        return None
    return payload["role"] if payload.get("exp", 0) > time.time() else None


def current_role(request: Request) -> str:
    keys = _configured_keys()
    users = _configured_users()
    if not keys and not users:
        return "local"
    key = request.headers.get("X-API-Key")
    if key and key in keys:
        return keys[key]
    bearer = request.headers.get("Authorization", "")
    role = _session_role(bearer[7:]) if bearer.startswith("Bearer ") else None
    if role:
        return role
    raise HTTPException(401, "Authentication is required for this environment.")


def require_role(request: Request, allowed: set[str]) -> str:
    role = current_role(request)
    if role != "local" and role not in allowed:
        raise HTTPException(403, "This role cannot perform that action.")
    return role
