"""Comprehensive tests for 3-outcome verdicts, completeness gates, SSRF/reserved-IP
guards, nullable SQLite migration, chart separation, and V1/V2/V2.1 isolation."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from unittest.mock import MagicMock

import pytest
from requests.exceptions import ConnectionError as ReqConnectionError, SSLError, Timeout

from src.config import MODEL_PATH, MODEL_V2_1_PATH, MODEL_V2_PATH
from src.feature_extractor import extract_live_features, validate_and_normalize_url
from src.history_store import HistoryStore
from src.model_loader import load_model_bundle
from src.risk_assessment import (
    assess_risk,
    assess_unable_to_assess,
    evaluate_scan_readiness,
)
from src.ui_components import build_history_chart


@pytest.fixture(scope="module")
def active_bundle():
    path = MODEL_V2_1_PATH if MODEL_V2_1_PATH.is_file() else MODEL_V2_PATH
    return load_model_bundle(path)


@pytest.mark.parametrize(
    "url",
    [
        "http://192.0.2.10/login",
        "http://198.51.100.7/webscr",
        "http://203.0.113.5",
        "http://127.0.0.1:8080",
        "http://10.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.1.1",
        "http://localhost/test",
    ],
)
def test_reserved_and_private_ips_return_unable_to_assess(active_bundle, url):
    ext = extract_live_features(url, active_bundle.features, fetch_live=True)
    assert ext.fetch_status == "reserved_ip"
    ok, pct, _, reason = evaluate_scan_readiness(
        ext.features, active_bundle.features, fetch_status=ext.fetch_status, error_message=ext.error_message
    )
    assert ok is False
    assert pct < 95.0
    assert reason is not None

    ar = assess_unable_to_assess(
        ext.features, active_bundle, fetch_status=ext.fetch_status,
        error_message=ext.error_message, missing_features=ext.missing_features, reason=reason,
    )
    assert ar.verdict == "Unable to Assess"
    assert ar.is_assessable is False
    assert ar.predicted_class is None
    assert ar.risk_score is None
    assert ar.phishing_probability is None
    assert ar.legitimate_probability is None
    assert ar.model_confidence is None
    assert ar.risk_level == "Inconclusive"


@pytest.mark.parametrize(
    "exc, expected_status",
    [
        (ReqConnectionError("DNS resolution failed"), "connection_error"),
        (Timeout("read timed out"), "timeout"),
        (SSLError("certificate verify failed"), "ssl_error"),
    ],
)
def test_network_failures_never_classified_as_phishing(active_bundle, exc, expected_status):
    mock_sess = MagicMock()
    mock_sess.get.side_effect = exc
    ext = extract_live_features("https://unreachable.example", active_bundle.features, fetch_live=True, session=mock_sess)
    assert ext.fetch_status == expected_status

    ok, _, _, reason = evaluate_scan_readiness(
        ext.features, active_bundle.features, fetch_status=ext.fetch_status, error_message=ext.error_message
    )
    assert ok is False
    ar = assess_unable_to_assess(
        ext.features, active_bundle, fetch_status=ext.fetch_status,
        error_message=ext.error_message, missing_features=ext.missing_features, reason=reason,
    )
    assert ar.verdict == "Unable to Assess"
    assert ar.risk_score is None


@pytest.mark.parametrize("http_code", [403, 429, 500, 503])
def test_http_errors_return_unable_to_assess(active_bundle, http_code):
    mock_resp = MagicMock()
    mock_resp.status_code = http_code
    mock_resp.url = "https://rate-limited.example"
    mock_resp.headers = {"Content-Type": "text/html"}
    mock_resp.history = []
    mock_sess = MagicMock()
    mock_sess.get.return_value = mock_resp

    ext = extract_live_features("https://rate-limited.example", active_bundle.features, fetch_live=True, session=mock_sess)
    assert ext.fetch_status == "http_error"
    ok, _, _, _ = evaluate_scan_readiness(ext.features, active_bundle.features, fetch_status=ext.fetch_status)
    assert ok is False


def test_url_only_and_partial_critical_features_gate(active_bundle):
    # fetch_live=False -> incomplete -> Unable to Assess
    ext = extract_live_features("https://www.wikipedia.org", active_bundle.features, fetch_live=False)
    ok, pct, missing_crit, _ = evaluate_scan_readiness(ext.features, active_bundle.features, fetch_status=ext.fetch_status)
    assert ok is False
    assert pct < 60.0
    assert "TotalRefs" in missing_crit

    # Missing a critical feature even when fetch_status == "ok"
    feats = {f: 1.0 for f in active_bundle.features}
    feats["TLD"] = "com"
    feats["TotalRefs"] = None
    ok2, _, mc2, _ = evaluate_scan_readiness(feats, active_bundle.features, fetch_status="ok")
    assert ok2 is False
    assert "TotalRefs" in mc2

    # Missing only non-critical Robots + TrustSignals (54/56 ~ 96.4% or 49/51 ~ 96.1%) -> assessable with warning
    feats2 = {f: 1.0 for f in active_bundle.features}
    feats2["TLD"] = "com"
    feats2["Robots"] = None
    feats2["TrustSignals"] = None
    ok3, pct3, mc3, _ = evaluate_scan_readiness(feats2, active_bundle.features, fetch_status="ok")
    assert ok3 is True
    assert pct3 >= 95.0
    assert mc3 == []


def test_invalid_urls_rejected():
    for bad in ["", "   ", "javascript:alert(1)", "file:///etc/passwd", "ftp://example.com", "https://bad host.com", "notadomain"]:
        with pytest.raises(ValueError):
            validate_and_normalize_url(bad)


def test_nullable_sqlite_migration_and_three_outcome_stats(tmp_path: Path):
    db_path = tmp_path / "old_notnull.db"
    # Create pre-upgrade NOT NULL schema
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
                features_json TEXT NOT NULL,
                model_version TEXT NOT NULL DEFAULT 'unknown'
            )
            """
        )
        conn.execute(
            "INSERT INTO scans (scanned_at,url,final_url,verdict,risk_score,risk_level,"
            "phishing_probability,legitimate_probability,threshold,fetch_status,http_status,"
            "extracted_count,total_features,scan_duration_ms,error_message,features_json,model_version) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("2026-12-27T01:00:00+05:30", "https://www.google.com", "https://www.google.com",
             "Phishing", 100.0, "Critical", 0.999997, 3e-6, 2.15e-5,
             "ok", 200, 60, 60, 800, None, json.dumps({"URLLength": 22}), "v1"),
        )
        conn.execute(
            "INSERT INTO scans (scanned_at,url,final_url,verdict,risk_score,risk_level,"
            "phishing_probability,legitimate_probability,threshold,fetch_status,http_status,"
            "extracted_count,total_features,scan_duration_ms,error_message,features_json,model_version) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("2026-12-27T01:15:00+05:30", "https://www.google.com", "https://www.google.com",
             "Legitimate", 0.0, "Low", 0.0001, 0.9999, 0.3,
             "ok", 200, 56, 56, 700, None, json.dumps({"URLLength": 22}), "v2"),
        )
        conn.commit()

    store = HistoryStore(db_path)
    # Add an Unable to Assess record with real NULL risk/probability/confidence
    store.add_scan(
        url="http://192.0.2.10/login", final_url=None,
        verdict="Unable to Assess", risk_score=None, risk_level="Inconclusive",
        phishing_probability=None, legitimate_probability=None, threshold=0.5,
        fetch_status="reserved_ip", http_status=None, extracted_count=20,
        total_features=51, scan_duration_ms=2, error_message="Reserved IP",
        features={"IsDomainIP": 1}, model_version="v2.1",
        completeness_pct=39.2, confidence_score=None,
        explanation_summary="Reserved/non-global IP skipped.", missing_features=["TotalRefs"],
    )
    store.add_scan(
        url="https://www.python.org", final_url="https://www.python.org",
        verdict="Legitimate", risk_score=1.0, risk_level="Low",
        phishing_probability=0.01, legitimate_probability=0.99, threshold=0.5,
        fetch_status="ok", http_status=200, extracted_count=51,
        total_features=51, scan_duration_ms=400, error_message=None,
        features={"IsHTTPS": 1}, model_version="v2.1",
        completeness_pct=100.0, confidence_score=0.99,
        explanation_summary="Strong trust signals.", missing_features=[],
    )

    all_rows = store.get_scans()
    assert len(all_rows) == 4  # ZERO records lost during table rebuild!

    stats_21 = store.get_summary_stats(model_version="v2.1")
    assert stats_21["total"] == 2
    assert stats_21["assessed_total"] == 1
    assert stats_21["legitimate"] == 1
    assert stats_21["phishing"] == 0
    assert stats_21["unable_to_assess"] == 1
    assert stats_21["avg_risk"] == 1.0  # Inconclusive excluded from avg_risk!

    # Verdict filter for Unable to Assess
    inc_rows = store.get_scans(verdict_filter="Unable to Assess")
    assert len(inc_rows) == 1
    assert inc_rows[0]["risk_score"] is None
    assert inc_rows[0]["confidence_score"] is None

    # CSV export contains new audit columns
    df = store.export_dataframe(model_version_filter="v2.1")
    for col in ("model_version", "verdict", "risk_score", "confidence_score", "completeness_pct", "explanation_summary", "missing_features"):
        assert col in df.columns

    # Chart separates Bar (assessed) and Scatter diamond (Unable to Assess)
    fig = build_history_chart(store.get_scans(model_version_filter="v2.1"), version_label="Model V2.1 Only")
    trace_names = [t.name for t in fig.data]
    assert "Assessed Scans" in trace_names
    assert "Unable to Assess (N/A)" in trace_names


def test_model_versions_isolated():
    b1 = load_model_bundle(MODEL_PATH)
    b2 = load_model_bundle(MODEL_V2_PATH)
    assert b1.version == "v1" and len(b1.features) == 60
    assert b2.version == "v2" and len(b2.features) == 56
    if MODEL_V2_1_PATH.is_file():
        b21 = load_model_bundle(MODEL_V2_1_PATH)
        assert b21.version == "v2.1"
        assert b21.features != b1.features
