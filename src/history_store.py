"""SQLite persistence layer for PhishShield-X scan history."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

import pandas as pd

from src.auth_session import LEGACY_OWNER_ID
from src.config import DATA_DIR, HISTORY_DB_PATH


def _sanitize_for_json(obj: Any) -> Any:
    """Replace NaN/Inf floats with None for standards-compliant JSON storage."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def _normalize_model_version(version: str | None) -> str | None:
    if version is None:
        return None
    norm = str(version).strip().lower()
    if norm in ("", "all"):
        return None
    if norm in ("v1", "model v1"):
        return "v1"
    if norm in ("v2", "model v2"):
        return "v2"
    if norm in ("v2.1", "v2_1", "model v2.1"):
        return "v2.1"
    if norm in ("v3", "model v3"):
        return "v3"
    return norm


def infer_model_version(total_features: int | None, threshold: float | None) -> str:
    """Deterministically infer legacy scan model version from recorded metadata.

    Only labels records when feature count and threshold match known signatures
    unambiguously; otherwise returns `'unknown'` without guessing.
    """
    if total_features is None or threshold is None:
        return "unknown"
    try:
        tf = int(total_features)
        thr = float(threshold)
    except (TypeError, ValueError):
        return "unknown"
    if tf == 61:
        return "v3"
    if tf == 56 and thr >= 0.05:
        return "v2"
    if tf == 60 and thr < 0.01:
        return "v1"
    return "unknown"


class HistoryStore:
    """Thread-safe lightweight SQLite store for URL scan records."""

    def __init__(self, db_path: Path | str = HISTORY_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scanned_at TEXT NOT NULL,
                    url TEXT NOT NULL,
                    final_url TEXT,
                    verdict TEXT NOT NULL,
                    risk_score REAL,
                    risk_level TEXT NOT NULL,
                    phishing_probability REAL,
                    legitimate_probability REAL,
                    threshold REAL NOT NULL,
                    fetch_status TEXT NOT NULL,
                    http_status INTEGER,
                    extracted_count INTEGER NOT NULL,
                    total_features INTEGER NOT NULL,
                    scan_duration_ms INTEGER NOT NULL,
                    error_message TEXT,
                    features_json TEXT NOT NULL,
                    model_version TEXT NOT NULL DEFAULT 'unknown',
                    completeness_pct REAL,
                    confidence_score REAL,
                    explanation_summary TEXT,
                    missing_features_json TEXT,
                    owner_id TEXT NOT NULL DEFAULT 'legacy_archive'
                )
                """
            )
            # Non-destructive migration for pre-versioned or NOT-NULL-constrained databases
            info_rows = conn.execute("PRAGMA table_info(scans)").fetchall()
            cols = {row[1]: row for row in info_rows}
            needs_nullable_rebuild = any(
                c in cols and int(cols[c][3]) == 1
                for c in ("risk_score", "phishing_probability", "legitimate_probability")
            )

            if needs_nullable_rebuild:
                # Rebuild table with nullable score/prob columns while preserving ALL rows & IDs
                conn.execute("DROP TABLE IF EXISTS scans_new")
                conn.execute(
                    """
                    CREATE TABLE scans_new (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        scanned_at TEXT NOT NULL,
                        url TEXT NOT NULL,
                        final_url TEXT,
                        verdict TEXT NOT NULL,
                        risk_score REAL,
                        risk_level TEXT NOT NULL,
                        phishing_probability REAL,
                        legitimate_probability REAL,
                        threshold REAL NOT NULL,
                        fetch_status TEXT NOT NULL,
                        http_status INTEGER,
                        extracted_count INTEGER NOT NULL,
                        total_features INTEGER NOT NULL,
                        scan_duration_ms INTEGER NOT NULL,
                        error_message TEXT,
                        features_json TEXT NOT NULL,
                        model_version TEXT NOT NULL DEFAULT 'unknown',
                        completeness_pct REAL,
                        confidence_score REAL,
                        explanation_summary TEXT,
                        missing_features_json TEXT,
                        owner_id TEXT NOT NULL DEFAULT 'legacy_archive'
                    )
                    """
                )
                mv_expr = "model_version" if "model_version" in cols else "'unknown'"
                comp_expr = (
                    "completeness_pct"
                    if "completeness_pct" in cols
                    else "ROUND(CASE WHEN total_features > 0 THEN 100.0 * extracted_count / total_features ELSE 0.0 END, 1)"
                )
                conf_expr = (
                    "confidence_score"
                    if "confidence_score" in cols
                    else "CASE WHEN phishing_probability IS NOT NULL AND legitimate_probability IS NOT NULL THEN MAX(phishing_probability, legitimate_probability) ELSE NULL END"
                )
                exp_expr = "explanation_summary" if "explanation_summary" in cols else "NULL"
                miss_expr = "missing_features_json" if "missing_features_json" in cols else "'[]'"
                owner_expr = "owner_id" if "owner_id" in cols else f"'{LEGACY_OWNER_ID}'"
                conn.execute(
                    f"""
                    INSERT INTO scans_new (
                        id, scanned_at, url, final_url, verdict, risk_score, risk_level,
                        phishing_probability, legitimate_probability, threshold, fetch_status,
                        http_status, extracted_count, total_features, scan_duration_ms,
                        error_message, features_json, model_version, completeness_pct,
                        confidence_score, explanation_summary, missing_features_json, owner_id
                    )
                    SELECT
                        id, scanned_at, url, final_url, verdict, risk_score, risk_level,
                        phishing_probability, legitimate_probability, threshold, fetch_status,
                        http_status, extracted_count, total_features, scan_duration_ms,
                        error_message, features_json, {mv_expr}, {comp_expr},
                        {conf_expr}, {exp_expr}, {miss_expr}, {owner_expr}
                    FROM scans
                    """
                )
                conn.execute("DROP TABLE scans")
                conn.execute("ALTER TABLE scans_new RENAME TO scans")
            else:
                for col_name, col_def in (
                    ("model_version", "TEXT NOT NULL DEFAULT 'unknown'"),
                    ("completeness_pct", "REAL"),
                    ("confidence_score", "REAL"),
                    ("explanation_summary", "TEXT"),
                    ("missing_features_json", "TEXT"),
                    ("owner_id", f"TEXT NOT NULL DEFAULT '{LEGACY_OWNER_ID}'"),
                ):
                    if col_name not in cols:
                        conn.execute(f"ALTER TABLE scans ADD COLUMN {col_name} {col_def}")

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_scans_owner_mv ON scans(owner_id, model_version, id DESC)"
            )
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
            conn.execute(
                "UPDATE scans SET owner_id = ? WHERE owner_id IS NULL OR TRIM(owner_id) = ''",
                (LEGACY_OWNER_ID,),
            )

            # Backfill legacy model_version, completeness_pct, confidence_score deterministically
            legacy_rows = conn.execute(
                "SELECT id, total_features, extracted_count, threshold, phishing_probability, "
                "legitimate_probability, model_version, completeness_pct, confidence_score FROM scans"
            ).fetchall()
            for r in legacy_rows:
                mv = r["model_version"]
                if not mv or str(mv).strip() == "" or mv == "unknown":
                    inferred = infer_model_version(r["total_features"], r["threshold"])
                    if inferred != "unknown":
                        conn.execute("UPDATE scans SET model_version = ? WHERE id = ?", (inferred, int(r["id"])))
                if r["completeness_pct"] is None and r["total_features"]:
                    pct = round(100.0 * float(r["extracted_count"]) / float(r["total_features"]), 1)
                    conn.execute("UPDATE scans SET completeness_pct = ? WHERE id = ?", (pct, int(r["id"])))
                if (
                    r["confidence_score"] is None
                    and r["phishing_probability"] is not None
                    and r["legitimate_probability"] is not None
                ):
                    conf = round(max(float(r["phishing_probability"]), float(r["legitimate_probability"])), 6)
                    conn.execute("UPDATE scans SET confidence_score = ? WHERE id = ?", (conf, int(r["id"])))
            conn.commit()

    def add_scan(
        self,
        *,
        url: str,
        final_url: str | None,
        verdict: str,
        risk_score: float | None,
        risk_level: str,
        phishing_probability: float | None,
        legitimate_probability: float | None,
        threshold: float,
        fetch_status: str,
        http_status: int | None,
        extracted_count: int,
        total_features: int,
        scan_duration_ms: int,
        error_message: str | None,
        features: dict[str, Any],
        model_version: str | None = None,
        completeness_pct: float | None = None,
        confidence_score: float | None = None,
        explanation_summary: str | None = None,
        missing_features: list[str] | None = None,
        owner_id: str | None = None,
    ) -> int:
        """Insert a scan record (Legitimate, Phishing, Unable to Assess, or Website Not Found) and return its row ID."""
        scanned_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        features_json = json.dumps(_sanitize_for_json(features))
        missing_json = json.dumps(list(missing_features or []))
        mv = _normalize_model_version(model_version) or infer_model_version(
            total_features, threshold
        )
        resolved_owner = (owner_id or "").strip() or LEGACY_OWNER_ID
        comp = (
            round(float(completeness_pct), 1)
            if completeness_pct is not None
            else (round(100.0 * float(extracted_count) / float(total_features), 1) if total_features else 0.0)
        )
        conf = (
            round(float(confidence_score), 6)
            if confidence_score is not None
            else (
                round(max(float(phishing_probability), float(legitimate_probability)), 6)
                if (phishing_probability is not None and legitimate_probability is not None)
                else None
            )
        )
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scans (
                    scanned_at, url, final_url, verdict, risk_score, risk_level,
                    phishing_probability, legitimate_probability, threshold,
                    fetch_status, http_status, extracted_count, total_features,
                    scan_duration_ms, error_message, features_json, model_version,
                    completeness_pct, confidence_score, explanation_summary, missing_features_json,
                    owner_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scanned_at,
                    url,
                    final_url,
                    verdict,
                    None if risk_score is None else float(risk_score),
                    risk_level,
                    None if phishing_probability is None else float(phishing_probability),
                    None if legitimate_probability is None else float(legitimate_probability),
                    float(threshold),
                    fetch_status,
                    http_status,
                    int(extracted_count),
                    int(total_features),
                    int(scan_duration_ms),
                    error_message,
                    features_json,
                    mv,
                    comp,
                    conf,
                    explanation_summary,
                    missing_json,
                    resolved_owner,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_scans(
        self,
        *,
        limit: int = 200,
        verdict_filter: str | None = None,
        search_query: str | None = None,
        model_version_filter: str | None = None,
        owner_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve scan records newest-first with owner, verdict, URL, and model-version filters."""
        clauses: list[str] = []
        params: list[Any] = []

        if owner_id is not None:
            clauses.append("owner_id = ?")
            params.append(str(owner_id))
        mv = _normalize_model_version(model_version_filter)
        if mv is not None:
            clauses.append("LOWER(model_version) = ?")
            params.append(mv)
        if verdict_filter and verdict_filter in ("Legitimate", "Phishing", "Unable to Assess", "Website Not Found"):
            clauses.append("verdict = ?")
            params.append(verdict_filter)
        if search_query and search_query.strip():
            clauses.append("(url LIKE ? OR COALESCE(final_url, '') LIKE ?)")
            term = f"%{search_query.strip()}%"
            params.extend([term, term])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM scans {where_sql} ORDER BY id DESC LIMIT ?"
        params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["features"] = json.loads(item["features_json"])
            except Exception:
                item["features"] = {}
            try:
                item["missing_features"] = json.loads(item.get("missing_features_json") or "[]")
            except Exception:
                item["missing_features"] = []
            results.append(item)
        return results

    def get_summary_stats(
        self,
        *,
        model_version: str | None = None,
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        """Compute aggregate KPI metrics scoped by owner_id and model_version."""
        mv = _normalize_model_version(model_version)
        clauses: list[str] = []
        params: list[Any] = []
        if owner_id is not None:
            clauses.append("owner_id = ?")
            params.append(str(owner_id))
        if mv is not None:
            clauses.append("LOWER(model_version) = ?")
            params.append(mv)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN verdict = 'Phishing' THEN 1 ELSE 0 END) AS phishing,
                    SUM(CASE WHEN verdict = 'Legitimate' THEN 1 ELSE 0 END) AS legitimate,
                    SUM(CASE WHEN verdict = 'Unable to Assess' THEN 1 ELSE 0 END) AS unable_to_assess,
                    SUM(CASE WHEN verdict = 'Website Not Found' THEN 1 ELSE 0 END) AS website_not_found,
                    AVG(CASE WHEN verdict IN ('Phishing', 'Legitimate') THEN risk_score ELSE NULL END) AS avg_risk,
                    AVG(completeness_pct) AS avg_completeness
                FROM scans
                {where_sql}
                """,
                params,
            ).fetchone()

        total = int(row["total"] or 0)
        phishing = int(row["phishing"] or 0)
        legitimate = int(row["legitimate"] or 0)
        unable = int(row["unable_to_assess"] or 0)
        not_found = int(row["website_not_found"] or 0)
        assessed_total = phishing + legitimate
        avg_risk = round(float(row["avg_risk"]), 1) if row["avg_risk"] is not None else 0.0
        avg_comp = round(float(row["avg_completeness"]), 1) if row["avg_completeness"] is not None else 0.0
        return {
            "total": total,
            "assessed_total": assessed_total,
            "phishing": phishing,
            "legitimate": legitimate,
            "unable_to_assess": unable,
            "website_not_found": not_found,
            "avg_risk": avg_risk,
            "avg_risk_available": row["avg_risk"] is not None,
            "avg_completeness": avg_comp,
        }

    def get_stats_by_version(self, *, owner_id: str | None = None) -> dict[str, dict[str, Any]]:
        """Return separate KPI stats for V3, V2.1, V2, V1, and combined All scoped to owner_id."""
        return {
            "v3": self.get_summary_stats(model_version="v3", owner_id=owner_id),
            "v2.1": self.get_summary_stats(model_version="v2.1", owner_id=owner_id),
            "v2": self.get_summary_stats(model_version="v2", owner_id=owner_id),
            "v1": self.get_summary_stats(model_version="v1", owner_id=owner_id),
            "all": self.get_summary_stats(model_version=None, owner_id=owner_id),
        }

    def claim_owner_scans(self, from_owner_id: str, to_owner_id: str) -> int:
        """Migrate an anonymous session's own scans into a registered account.

        Refuses to reassign the preserved legacy archive or empty IDs.
        """
        src = (from_owner_id or "").strip()
        dst = (to_owner_id or "").strip()
        if not src or not dst or src == dst or src == LEGACY_OWNER_ID:
            return 0
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE scans SET owner_id = ? WHERE owner_id = ?",
                (dst, src),
            )
            conn.commit()
            return int(cur.rowcount or 0)

    def count_scans_by_owner(self) -> list[dict[str, Any]]:
        """Return owner-level scan counts for admin audit views."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT owner_id, COUNT(*) AS total
                FROM scans
                GROUP BY owner_id
                ORDER BY total DESC, owner_id ASC
                """
            ).fetchall()
        return [{"owner_id": str(r["owner_id"]), "total": int(r["total"])} for r in rows]

    def delete_scan(self, scan_id: int, *, owner_id: str | None = None) -> bool:
        """Delete a single scan entry by ID, optionally restricted to owner_id."""
        with self._connect() as conn:
            if owner_id is not None:
                cur = conn.execute(
                    "DELETE FROM scans WHERE id = ? AND owner_id = ?",
                    (int(scan_id), str(owner_id)),
                )
            else:
                cur = conn.execute("DELETE FROM scans WHERE id = ?", (int(scan_id),))
            conn.commit()
            return bool(cur.rowcount and cur.rowcount > 0)

    def clear_all(self, *, owner_id: str | None = None) -> int:
        """Remove scan history entries, optionally restricted strictly to owner_id."""
        with self._connect() as conn:
            if owner_id is not None:
                cur = conn.execute("DELETE FROM scans WHERE owner_id = ?", (str(owner_id),))
            else:
                cur = conn.execute("DELETE FROM scans")
            conn.commit()
            return int(cur.rowcount or 0)

    def export_dataframe(
        self,
        *,
        model_version_filter: str | None = None,
        owner_id: str | None = None,
        include_owner: bool = False,
    ) -> pd.DataFrame:
        """Return scan history as a flat DataFrame suitable for CSV download."""
        records = self.get_scans(
            limit=1000,
            model_version_filter=model_version_filter,
            owner_id=owner_id,
        )
        cols = [
            "id", "scanned_at", "model_version",
            *(["owner_id"] if include_owner else []),
            "url", "final_url", "verdict",
            "risk_score", "risk_level", "confidence_score", "phishing_probability",
            "legitimate_probability", "threshold", "completeness_pct", "fetch_status",
            "http_status", "extracted_count", "total_features", "scan_duration_ms",
            "explanation_summary", "missing_features", "error_message",
        ]
        if not records:
            return pd.DataFrame(columns=cols)
        rows = []
        for rec in records:
            drop_keys = ("features_json", "features", "missing_features_json") + (() if include_owner else ("owner_id",))
            row = {k: v for k, v in rec.items() if k not in drop_keys}
            row["missing_features"] = ", ".join(rec.get("missing_features") or [])
            rows.append(row)
        df = pd.DataFrame(rows)
        ordered = [c for c in cols if c in df.columns]
        return df[ordered]
