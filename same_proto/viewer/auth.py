"""Zero-dependency session authentication for SAMe 3D Live Simulator.

Uses Python stdlib only:
  - Salted `hashlib.scrypt` password verification (constant-time via `hmac.compare_digest`)
  - HMAC-SHA256 signed `HttpOnly` + `SameSite=Lax` (+ `Secure` on HTTPS) session cookie
  - In-memory per-IP brute-force rate limiting (5 failed attempts -> 60s lockout)

Activation (env vars — NEVER hardcode credentials in code or git!):
  - `SAME_AUTH_USER`          : required username
  - `SAME_AUTH_PASSWORD_HASH` : preferred salted scrypt hash (`scrypt$<salt_hex>$<hash_hex>`)
  - `SAME_AUTH_PASSWORD`      : plaintext secret (hashed immediately into scrypt in memory)
  - `SAME_SESSION_SECRET`     : signing secret (auto-generated random if omitted)
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from collections import defaultdict

COOKIE_NAME = "same_session"
SESSION_TTL_SEC = 7 * 24 * 3600  # 7 days (convenient on phone!)
MAX_FAILS = 5
LOCKOUT_SEC = 60.0


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt_b = salt if salt is not None else secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt_b, n=16384, r=8, p=1, dklen=32)
    return f"scrypt${salt_b.hex()}${dk.hex()}"


def verify_password(password: str, encoded_hash: str) -> bool:
    try:
        scheme, salt_hex, hash_hex = encoded_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=len(expected))
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


class AuthManager:
    def __init__(self) -> None:
        self.username = os.environ.get("SAME_AUTH_USER", "").strip()
        pw_hash = os.environ.get("SAME_AUTH_PASSWORD_HASH", "").strip()
        pw_plain = os.environ.get("SAME_AUTH_PASSWORD", "")
        if pw_hash:
            self._pw_hash = pw_hash
        elif pw_plain:
            # Immediately convert env secret into salted scrypt hash in memory
            self._pw_hash = hash_password(pw_plain)
        else:
            self._pw_hash = ""
        self.enabled = bool(self.username and self._pw_hash)
        secret_env = os.environ.get("SAME_SESSION_SECRET", "").strip()
        self._secret = secret_env.encode("utf-8") if secret_env else secrets.token_bytes(32)
        self._fails: dict[str, list[float]] = defaultdict(list)

    def _prune_fails(self, ip: str) -> list[float]:
        now = time.monotonic()
        recent = [t for t in self._fails.get(ip, []) if now - t < LOCKOUT_SEC]
        self._fails[ip] = recent
        return recent

    def is_locked(self, ip: str) -> int:
        recent = self._prune_fails(ip)
        if len(recent) >= MAX_FAILS:
            return max(1, int(LOCKOUT_SEC - (time.monotonic() - recent[0])))
        return 0

    def check_credentials(self, username: str, password: str, ip: str) -> tuple[bool, str]:
        wait = self.is_locked(ip)
        if wait > 0:
            return False, f"Too many attempts. Try again in {wait}s."
        user_ok = hmac.compare_digest(username.strip().encode("utf-8"), self.username.encode("utf-8"))
        pass_ok = verify_password(password, self._pw_hash)
        if user_ok and pass_ok:
            self._fails.pop(ip, None)
            return True, ""
        self._fails[ip].append(time.monotonic())
        return False, "Invalid username or password."

    def create_token(self, username: str) -> str:
        payload = {"u": username, "exp": int(time.time()) + SESSION_TTL_SEC, "n": secrets.token_hex(8)}
        raw = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")
        sig = hmac.new(self._secret, raw.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{raw}.{sig}"

    def verify_token(self, token: str | None) -> bool:
        if not token or "." not in token:
            return False
        try:
            raw, sig = token.rsplit(".", 1)
            expected = hmac.new(self._secret, raw.encode("ascii"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected):
                return False
            pad = "=" * (-len(raw) % 4)
            payload = json.loads(base64.urlsafe_b64decode((raw + pad).encode("ascii")).decode("utf-8"))
            if int(payload.get("exp", 0)) < int(time.time()):
                return False
            return hmac.compare_digest(str(payload.get("u", "")).encode("utf-8"), self.username.encode("utf-8"))
        except Exception:
            return False


LOGIN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sign In · SAMe 3D Simulator</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
      background: radial-gradient(circle at 50% 35%, #111d30 0%, #060a11 75%);
      color: #e6edf7; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      padding: 18px;
    }
    .card {
      width: 100%; max-width: 370px; background: #0d1420;
      border: 1px solid #1e2d45; border-radius: 14px; padding: 26px 24px;
      box-shadow: 0 18px 50px rgba(0,0,0,0.55);
    }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 16px; margin-bottom: 6px; }
    .dot { width: 10px; height: 10px; border-radius: 50%; background: #2dd4bf; box-shadow: 0 0 10px #2dd4bf; }
    .sub { font-size: 12.5px; color: #8ea0ba; margin-bottom: 20px; line-height: 1.45; }
    label { display: block; font-size: 11.5px; color: #9db0ca; margin: 12px 0 5px; font-weight: 600; }
    input {
      width: 100%; padding: 11px 12px; border-radius: 8px; border: 1px solid #1e2d45;
      background: #070d16; color: #e6edf7; font-size: 15px; outline: none;
    }
    input:focus { border-color: #2dd4bf; }
    button {
      width: 100%; margin-top: 18px; padding: 12px; border-radius: 9px; border: none;
      background: linear-gradient(135deg, #14b8a6, #0ea5e9); color: #031317;
      font-weight: 700; font-size: 14.5px; cursor: pointer;
    }
    .err {
      margin-top: 14px; padding: 9px 11px; border-radius: 8px; font-size: 12.5px;
      background: rgba(244,63,94,0.14); border: 1px solid rgba(244,63,94,0.45); color: #fecdd3;
    }
  </style>
</head>
<body>
  <form class="card" method="POST" action="/login" autocomplete="on">
    <div class="brand"><span class="dot"></span>SAMe · 3D Simulator</div>
    <div class="sub">Sign in to access the private ultrasound initialization simulator.</div>
    <label for="username">Username</label>
    <input id="username" name="username" type="text" required autocomplete="username" autofocus />
    <label for="password">Password</label>
    <input id="password" name="password" type="password" required autocomplete="current-password" />
    <button type="submit">Sign In</button>
    __ERROR__
  </form>
</body>
</html>
"""
