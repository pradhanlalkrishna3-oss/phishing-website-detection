"""Secure per-user identity, salted PBKDF2 accounts, and admin archive verification."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
from pathlib import Path
import re
import secrets
import sqlite3
from typing import Any

LEGACY_OWNER_ID = "legacy_archive"
ADMIN_ENV_VAR = "PHISHSHIELD_ADMIN_PASSCODE"
PBKDF2_ITERATIONS = 200_000
SESSION_TTL_DAYS = 7
_USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,31}$")


def new_anonymous_owner_id() -> str:
    """Return a fresh CSPRNG opaque owner ID for an isolated anonymous visitor session."""
    digest = hashlib.sha256(secrets.token_bytes(32)).hexdigest()[:24]
    return f"anon_{digest}"


def hash_password(password: str, salt: bytes | None = None) -> tuple[str, str]:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random 16-byte salt."""
    raw_salt = salt if salt is not None else secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        raw_salt,
        PBKDF2_ITERATIONS,
    )
    return raw_salt.hex(), derived.hex()


def verify_password(password: str, salt_hex: str, expected_hash_hex: str) -> bool:
    """Verify a password in constant time using the stored hex salt and hash."""
    try:
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(expected_hash_hex)
    except (TypeError, ValueError):
        return False
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return hmac.compare_digest(derived, expected)


def hash_session_token(raw_token: str) -> str:
    """Return SHA-256 hex digest of a raw session token for storage."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def is_admin_passcode_configured() -> bool:
    """Return True when the admin archive passcode environment variable is set."""
    return bool(os.environ.get(ADMIN_ENV_VAR, "").strip())


def verify_admin_passcode(candidate: str) -> bool:
    """Verify admin archive passcode against PHISHSHIELD_ADMIN_PASSCODE in constant time."""
    expected = os.environ.get(ADMIN_ENV_VAR, "").strip()
    if not expected or not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


class UserAccountManager:
    """Lightweight SQLite account & persistent session manager sharing scan_history.db."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_tables()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_tables(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_salt TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at TEXT NOT NULL,
                    last_login_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                )
                """
            )
            conn.commit()

    def register_user(self, username: str, password: str) -> tuple[dict[str, Any] | None, str | None]:
        """Register a new standard user account. Never grants admin role automatically."""
        clean_user = (username or "").strip()
        if not _USERNAME_RE.match(clean_user):
            return None, "Username must be 3–32 characters (letters, digits, '.', '_', or '-')."
        if clean_user.lower() in {"legacy_archive", "admin", "all", "system"}:
            return None, "That username is reserved."
        if len(password or "") < 6:
            return None, "Password must be at least 6 characters."

        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        user_id = f"usr_{hashlib.sha256(secrets.token_bytes(32)).hexdigest()[:24]}"
        salt_hex, hash_hex = hash_password(password)
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO users (user_id, username, password_salt, password_hash, role, created_at, last_login_at)
                    VALUES (?, ?, ?, ?, 'user', ?, ?)
                    """,
                    (user_id, clean_user, salt_hex, hash_hex, now_iso, now_iso),
                )
                conn.commit()
        except sqlite3.IntegrityError:
            return None, "That username is already registered."
        return {"user_id": user_id, "username": clean_user, "role": "user"}, None

    def authenticate_user(self, username: str, password: str) -> tuple[dict[str, Any] | None, str | None]:
        """Authenticate an existing account using constant-time PBKDF2 comparison."""
        clean_user = (username or "").strip()
        if not clean_user or not password:
            return None, "Enter both username and password."
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, username, password_salt, password_hash, role FROM users WHERE username = ?",
                (clean_user,),
            ).fetchone()
            if row is None or not verify_password(password, row["password_salt"], row["password_hash"]):
                return None, "Invalid username or password."
            now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
            conn.execute("UPDATE users SET last_login_at = ? WHERE user_id = ?", (now_iso, row["user_id"]))
            conn.commit()
        return {
            "user_id": str(row["user_id"]),
            "username": str(row["username"]),
            "role": str(row["role"]),
        }, None

    def create_session(self, user_id: str, ttl_days: int = SESSION_TTL_DAYS) -> str:
        """Create a persistent random bearer token and store only its SHA-256 digest."""
        raw_token = secrets.token_urlsafe(32)
        tok_hash = hash_session_token(raw_token)
        now = datetime.now(timezone.utc)
        exp = now + timedelta(days=int(ttl_days))
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO user_sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (tok_hash, user_id, now.isoformat(timespec="seconds"), exp.isoformat(timespec="seconds")),
            )
            conn.commit()
        return raw_token

    def resolve_session(self, raw_token: str | None) -> dict[str, Any] | None:
        """Look up a non-expired session token and return the associated user dict."""
        if not raw_token:
            return None
        tok_hash = hash_session_token(raw_token)
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.user_id, u.username, u.role, s.expires_at
                FROM user_sessions s
                JOIN users u ON u.user_id = s.user_id
                WHERE s.token_hash = ?
                """,
                (tok_hash,),
            ).fetchone()
            if row is None:
                return None
            if str(row["expires_at"]) <= now_iso:
                conn.execute("DELETE FROM user_sessions WHERE token_hash = ?", (tok_hash,))
                conn.commit()
                return None
        return {
            "user_id": str(row["user_id"]),
            "username": str(row["username"]),
            "role": str(row["role"]),
        }

    def revoke_session(self, raw_token: str | None) -> None:
        """Revoke a session token by deleting its stored hash."""
        if not raw_token:
            return
        tok_hash = hash_session_token(raw_token)
        with self._connect() as conn:
            conn.execute("DELETE FROM user_sessions WHERE token_hash = ?", (tok_hash,))
            conn.commit()
