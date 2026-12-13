"""
Lightweight authentication, PBKDF2 password hashing, signed HttpOnly session
cookies, and CSRF protection for public deployment.
"""

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any

from app.config import Settings

SESSION_COOKIE_NAME = "joveo_session"
CSRF_COOKIE_NAME = "joveo_csrf"
SESSION_TTL_SECONDS = 60 * 60 * 12  # 12 hours

DEFAULT_DEMO_USERS: dict[str, str] = {
    "demo": "joveo-demo-2026",
    "recruiter": "joveo-recruiter-2026",
}


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    actual_salt = salt if salt is not None else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), actual_salt, 120_000)
    return f"{actual_salt.hex()}:{digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification of a password against a PBKDF2-HMAC-SHA256 hash."""
    try:
        salt_hex, digest_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except ValueError:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return hmac.compare_digest(actual, expected)


def load_user_hashes(settings: Settings) -> dict[str, str]:
    """Load configured users from `DEMO_USERS_JSON` (or defaults) and hash them."""
    raw_users = dict(DEFAULT_DEMO_USERS)
    if settings.demo_users_json:
        try:
            parsed = json.loads(settings.demo_users_json)
            if isinstance(parsed, dict) and parsed:
                raw_users = {
                    str(k).strip(): str(v)
                    for k, v in parsed.items()
                    if str(k).strip() and str(v)
                }
        except ValueError:
            pass
    return {user: hash_password(pwd) for user, pwd in raw_users.items()}


def _sign(payload_b64: str, secret_key: str) -> str:
    sig = hmac.new(
        secret_key.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256
    ).digest()
    return base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")


def create_session_token(user_id: str, secret_key: str, ttl_seconds: int = SESSION_TTL_SECONDS) -> str:
    """Create a signed, expiring session token."""
    payload = {"sub": user_id, "exp": int(time.time()) + ttl_seconds}
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    payload_b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"{payload_b64}.{_sign(payload_b64, secret_key)}"


def verify_session_token(token: str | None, secret_key: str) -> str | None:
    """Verify signature and expiration; return `user_id` or `None`."""
    if not token or "." not in token:
        return None
    try:
        payload_b64, sig = token.split(".", 1)
        expected_sig = _sign(payload_b64, secret_key)
        if not hmac.compare_digest(sig, expected_sig):
            return None
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        data: dict[str, Any] = json.loads(base64.urlsafe_b64decode(padded))
        if int(data.get("exp", 0)) < int(time.time()):
            return None
        sub = str(data.get("sub") or "").strip()
        return sub if sub else None
    except Exception:  # noqa: BLE001
        return None


def generate_csrf_token() -> str:
    return secrets.token_urlsafe(24)
