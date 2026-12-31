"""Tests for model-versioned scan history migration, filtering, KPIs, and chart accuracy."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from src.history_store import HistoryStore, infer_model_version
from src.ui_components import build_history_chart


def test_legacy_db_migration_preserves_all_records(tmp_path: Path):
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scanned_at TEXT NOT NULL,
                url TEXT NOT NULL,
                final_url TEXT,
                verdict TEXT NOT NULL,
                risk_score REAL NOT NULL,
                risk_level TEXT NOT NULL,
                phishing_probability REAL NOT NULL,
                legitimate_probability REAL NOT NULL,
                threshold REAL NOT NULL,
                fetch_status TEXT NOT NULL,
                http_status INTEGER,
                extracted_count INTEGER NOT NULL,
                total_features INTEGER NOT NULL,
                scan_duration_ms INTEGER NOT NULL,
                error_message TEXT,
                features_json TEXT NOT NULL
            )
            """
        )
        # V1 legacy record
        conn.execute(
            "INSERT INTO scans (scanned_at,url,final_url,verdict,risk_score,risk_level,"
            "phishing_probability,legitimate_probability,threshold,fetch_status,http_status,"
            "extracted_count,total_features,scan_duration_ms,error_message,features_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("2026-12-27T00:59:57+05:30", "https://www.google.com", "https://www.google.com",
             "Phishing", 100.0, "Critical", 0.999997, 0.000003, 2.149824953952052e-05,
             "ok", 200, 60, 60, 800, None, json.dumps({"URLLength": 22})),
        )
        # V2 records
        for url in ("https://www.google.com", "https://www.wikipedia.org"):
            conn.execute(
                "INSERT INTO scans (scanned_at,url,final_url,verdict,risk_score,risk_level,"
                "phishing_probability,legitimate_probability,threshold,fetch_status,http_status,"
                "extracted_count,total_features,scan_duration_ms,error_message,features_json) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("2026-12-27T01:15:16+05:30", url, url, "Legitimate", 0.0, "Low",
                 0.0001, 0.9999, 0.3, "ok", 200, 56, 56, 700, None, json.dumps({"URLLength": 22})),
            )
        # Ambiguous record should NOT be guessed
        conn.execute(
            "INSERT INTO scans (scanned_at,url,final_url,verdict,risk_score,risk_level,"
            "phishing_probability,legitimate_probability,threshold,fetch_status,http_status,"
            "extracted_count,total_features,scan_duration_ms,error_message,features_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("2026-12-27T01:20:00+05:30", "https://example.org", None, "Legitimate", 10.0, "Low",
             0.05, 0.95, 0.5, "url_only", None, 20, 42, 50, None, json.dumps({})),
        )
        conn.commit()

    store = HistoryStore(db_path)
    all_rows = store.get_scans()
    assert len(all_rows) == 4  # ZERO records deleted!
    by_id = {r["id"]: r for r in all_rows}
    assert by_id[1]["model_version"] == "v1"
    assert by_id[2]["model_version"] == "v2"
    assert by_id[3]["model_version"] == "v2"
    assert by_id[4]["model_version"] == "unknown"


def test_version_filtering_kpis_export_and_chart(tmp_path: Path):
    store = HistoryStore(tmp_path / "ver.db")
    store.add_scan(
        url="https://www.google.com", final_url="https://www.google.com",
        verdict="Phishing", risk_score=100.0, risk_level="Critical",
        phishing_probability=0.999997, legitimate_probability=0.000003,
        threshold=2.15e-5, fetch_status="ok", http_status=200,
        extracted_count=60, total_features=60, scan_duration_ms=900,
        error_message=None, features={"URLLength": 22}, model_version="v1",
    )
    for url, score in [("https://www.google.com", 0.0), ("https://github.com", 0.0), ("https://bad.xyz", 80.0)]:
        verdict = "Phishing" if score >= 50 else "Legitimate"
        store.add_scan(
            url=url, final_url=url, verdict=verdict, risk_score=score,
            risk_level="High" if score >= 50 else "Low",
            phishing_probability=0.75 if score >= 50 else 0.0001,
            legitimate_probability=0.25 if score >= 50 else 0.9999,
            threshold=0.3, fetch_status="ok", http_status=200,
            extracted_count=56, total_features=56, scan_duration_ms=650,
            error_message=None, features={"URLLength": 18}, model_version="v2",
        )

    # Separate KPI stats
    by_ver = store.get_stats_by_version()
    assert by_ver["v1"]["total"] == 1
    assert by_ver["v1"]["phishing"] == 1
    assert by_ver["v1"]["legitimate"] == 0
    assert by_ver["v1"]["unable_to_assess"] == 0
    assert by_ver["v1"]["assessed_total"] == 1
    assert by_ver["v1"]["avg_risk"] == 100.0

    assert by_ver["v2"]["total"] == 3
    assert by_ver["v2"]["phishing"] == 1
    assert by_ver["v2"]["legitimate"] == 2
    assert by_ver["v2"]["unable_to_assess"] == 0
    assert by_ver["v2"]["assessed_total"] == 3
    assert by_ver["v2"]["avg_risk"] == 26.7

    assert by_ver["all"]["total"] == 4
    assert by_ver["all"]["phishing"] == 2
    assert by_ver["all"]["legitimate"] == 2
    assert by_ver["all"]["unable_to_assess"] == 0

    # Filtering combinations
    v2_legit = store.get_scans(model_version_filter="v2", verdict_filter="Legitimate")
    assert len(v2_legit) == 2
    assert all(r["model_version"] == "v2" and r["verdict"] == "Legitimate" for r in v2_legit)
    v1_google = store.get_scans(model_version_filter="v1", search_query="google")
    assert len(v1_google) == 1 and v1_google[0]["verdict"] == "Phishing"

    # CSV export respects version filter and includes model_version
    df_v2 = store.export_dataframe(model_version_filter="v2")
    assert "model_version" in df_v2.columns
    assert len(df_v2) == 3
    assert set(df_v2["model_version"]) == {"v2"}

    # Chart respects filtered records and includes version label
    v2_rows = store.get_scans(model_version_filter="v2")
    fig_v2 = build_history_chart(v2_rows, version_label="Model V2 Only")
    assert "Model V2 Only" in fig_v2.layout.title.text
    assert list(fig_v2.data[0].y) == [0.0, 0.0, 80.0]
    assert all("Model: V2" in h for h in fig_v2.data[0].hovertext)

    v1_rows = store.get_scans(model_version_filter="v1")
    fig_v1 = build_history_chart(v1_rows, version_label="Model V1 Only")
    assert list(fig_v1.data[0].y) == [100.0]
    assert all("Model: V1" in h for h in fig_v1.data[0].hovertext)


def test_infer_model_version_rules():
    assert infer_model_version(56, 0.3) == "v2"
    assert infer_model_version(60, 2.15e-5) == "v1"
    assert infer_model_version(40, 0.5) == "unknown"
    assert infer_model_version(None, 0.3) == "unknown"
