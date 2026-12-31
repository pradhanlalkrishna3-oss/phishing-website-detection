"""Automated tests for per-user scan isolation, accounts, and admin archive gating."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import app as psx_app
from src.auth_session import (
    ADMIN_ENV_VAR,
    LEGACY_OWNER_ID,
    UserAccountManager,
    hash_password,
    new_anonymous_owner_id,
    verify_admin_passcode,
    verify_password,
)
from src.history_store import HistoryStore


def _add(store: HistoryStore, url: str, verdict: str, owner_id: str | None = None, model_version: str = "v3", risk: float | None = 10.0) -> int:
    return store.add_scan(
        url=url,
        final_url=url,
        verdict=verdict,
        risk_score=risk if verdict in ("Legitimate", "Phishing") else None,
        risk_level="Low Risk" if verdict == "Legitimate" else ("High Risk" if verdict == "Phishing" else "Inconclusive"),
        phishing_probability=0.1 if verdict == "Legitimate" else (0.9 if verdict == "Phishing" else None),
        legitimate_probability=0.9 if verdict == "Legitimate" else (0.1 if verdict == "Phishing" else None),
        threshold=0.539709,
        fetch_status="ok" if verdict in ("Legitimate", "Phishing") else "reserved_ip",
        http_status=200 if verdict in ("Legitimate", "Phishing") else None,
        extracted_count=61 if verdict in ("Legitimate", "Phishing") else 25,
        total_features=61,
        scan_duration_ms=100,
        error_message=None,
        features={"IsHTTPS": 1},
        model_version=model_version,
        owner_id=owner_id,
    )


def test_legacy_db_migration_preserves_rows_and_isolates_new_guests(tmp_path: Path):
    db_file = tmp_path / "legacy_pre_owner.db"
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute(
            """
            CREATE TABLE scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scanned_at TEXT NOT NULL, url TEXT NOT NULL, final_url TEXT,
                verdict TEXT NOT NULL, risk_score REAL, risk_level TEXT NOT NULL,
                phishing_probability REAL, legitimate_probability REAL,
                threshold REAL NOT NULL, fetch_status TEXT NOT NULL, http_status INTEGER,
                extracted_count INTEGER NOT NULL, total_features INTEGER NOT NULL,
                scan_duration_ms INTEGER NOT NULL, error_message TEXT,
                features_json TEXT NOT NULL, model_version TEXT NOT NULL DEFAULT 'v3',
                completeness_pct REAL, confidence_score REAL,
                explanation_summary TEXT, missing_features_json TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO scans (
                scanned_at, url, final_url, verdict, risk_score, risk_level,
                phishing_probability, legitimate_probability, threshold, fetch_status,
                http_status, extracted_count, total_features, scan_duration_ms,
                error_message, features_json, model_version, completeness_pct,
                confidence_score, explanation_summary, missing_features_json
            ) VALUES (
                '2026-12-27T10:00:00+05:30', 'https://legacy.example', 'https://legacy.example',
                'Legitimate', 4.6, 'Low Risk', 0.05, 0.95, 0.539709, 'ok', 200,
                61, 61, 200, NULL, '{}', 'v3', 100.0, 0.95, 'Legacy row', '[]'
            )
            """
        )
        conn.commit()

    store = HistoryStore(db_file)
    # Legacy row preserved under legacy_archive
    legacy_rows = store.get_scans(owner_id=LEGACY_OWNER_ID)
    assert len(legacy_rows) == 1
    assert legacy_rows[0]["url"] == "https://legacy.example"

    # Two distinct anonymous users start at ZERO and cannot see legacy or each other
    u1 = new_anonymous_owner_id()
    u2 = new_anonymous_owner_id()
    assert u1 != u2
    assert store.get_summary_stats(owner_id=u1)["total"] == 0
    assert store.get_summary_stats(owner_id=u2)["total"] == 0
    assert store.get_scans(owner_id=u1) == []

    id1 = _add(store, "https://user1.example", "Legitimate", owner_id=u1, risk=2.0)
    id2 = _add(store, "https://user2.example", "Phishing", owner_id=u2, risk=88.0)

    assert [r["url"] for r in store.get_scans(owner_id=u1)] == ["https://user1.example"]
    assert [r["url"] for r in store.get_scans(owner_id=u2)] == ["https://user2.example"]
    assert store.get_summary_stats(owner_id=u1)["legitimate"] == 1
    assert store.get_summary_stats(owner_id=u1)["phishing"] == 0
    assert store.get_summary_stats(owner_id=u2)["phishing"] == 1
    assert store.get_summary_stats(owner_id=u2)["legitimate"] == 0

    # Cross-user deletion and clear_all are strictly blocked
    assert store.delete_scan(id2, owner_id=u1) is False
    assert len(store.get_scans(owner_id=u2)) == 1
    assert store.delete_scan(legacy_rows[0]["id"], owner_id=u1) is False
    assert len(store.get_scans(owner_id=LEGACY_OWNER_ID)) == 1
    assert store.clear_all(owner_id=u1) == 1
    assert store.get_scans(owner_id=u1) == []
    assert len(store.get_scans(owner_id=u2)) == 1
    assert len(store.get_scans(owner_id=LEGACY_OWNER_ID)) == 1
    # Admin unfiltered view sees remaining 2 rows (user2 + legacy)
    assert len(store.get_scans(owner_id=None)) == 2
    # claim_owner_scans must refuse to reassign legacy_archive
    assert store.claim_owner_scans(LEGACY_OWNER_ID, u1) == 0
    assert len(store.get_scans(owner_id=LEGACY_OWNER_ID)) == 1
    # CSV export isolates owner and optionally includes owner_id column for admin
    df_u2 = store.export_dataframe(owner_id=u2)
    assert list(df_u2["url"]) == ["https://user2.example"]
    assert "owner_id" not in df_u2.columns
    df_adm = store.export_dataframe(owner_id=None, include_owner=True)
    assert set(df_adm["owner_id"]) == {u2, LEGACY_OWNER_ID}
    assert id1 > 0 and id2 > 0


def test_accounts_pbkdf2_sessions_claim_and_admin_env_guard(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "acct.db"
    store = HistoryStore(db_file)
    mgr = UserAccountManager(db_file)

    salt, h = hash_password("S3cur3Pass!")
    assert verify_password("S3cur3Pass!", salt, h) is True
    assert verify_password("wrong", salt, h) is False

    # Validation & registration
    bad_u, bad_err = mgr.register_user("admin", "secret123")
    assert bad_u is None and bad_err is not None
    bad_p, bad_perr = mgr.register_user("alice", "123")
    assert bad_p is None and bad_perr is not None

    alice, err = mgr.register_user("alice_01", "StrongPass99")
    assert err is None and alice is not None and alice["role"] == "user"
    dup, dup_err = mgr.register_user("ALICE_01", "OtherPass99")
    assert dup is None and dup_err is not None

    # Authentication & persistent token
    _, auth_err = mgr.authenticate_user("alice_01", "badpass")
    assert auth_err is not None
    auth_u, auth_ok_err = mgr.authenticate_user("alice_01", "StrongPass99")
    assert auth_ok_err is None and auth_u["user_id"] == alice["user_id"]
    tok = mgr.create_session(alice["user_id"])
    resolved = mgr.resolve_session(tok)
    assert resolved is not None and resolved["username"] == "alice_01"

    # Raw token is NOT stored in SQLite (SHA-256 hashed only)
    with sqlite3.connect(str(db_file)) as conn:
        raw_hits = conn.execute("SELECT COUNT(*) FROM user_sessions WHERE token_hash = ?", (tok,)).fetchone()[0]
    assert raw_hits == 0

    # Claim anonymous guest scans into Alice's account
    guest_id = new_anonymous_owner_id()
    _add(store, "https://guest-before-signup.example", "Legitimate", owner_id=guest_id)
    assert store.claim_owner_scans(guest_id, alice["user_id"]) == 1
    assert store.get_scans(owner_id=guest_id) == []
    assert [r["url"] for r in store.get_scans(owner_id=alice["user_id"])] == ["https://guest-before-signup.example"]

    # Revoke session
    mgr.revoke_session(tok)
    assert mgr.resolve_session(tok) is None

    # Admin passcode verification strictly requires env var
    monkeypatch.delenv(ADMIN_ENV_VAR, raising=False)
    assert verify_admin_passcode("anything") is False
    monkeypatch.setenv(ADMIN_ENV_VAR, "DemoAdmin#2026")
    assert verify_admin_passcode("wrong") is False
    assert verify_admin_passcode("DemoAdmin#2026") is True

    # Scope resolution never leaks archive to non-admin session
    state: dict = {"psx_is_admin": False, "psx_admin_scope": "all"}
    ident = psx_app.resolve_active_identity(state, mgr)
    owner_filter, _, is_arch = psx_app.resolve_history_scope(state, ident)
    assert owner_filter == ident["owner_id"]
    assert is_arch is False

    state["psx_is_admin"] = True
    state["psx_admin_scope"] = "legacy"
    ident_adm = psx_app.resolve_active_identity(state, mgr)
    owner_filter_leg, _, is_arch_leg = psx_app.resolve_history_scope(state, ident_adm)
    assert owner_filter_leg == LEGACY_OWNER_ID and is_arch_leg is True

    state["psx_admin_scope"] = "all"
    owner_filter_all, _, is_arch_all = psx_app.resolve_history_scope(state, ident_adm)
    assert owner_filter_all is None and is_arch_all is True
