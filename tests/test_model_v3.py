"""Integration, preservation, isolation, and regression tests for Model V3."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile

import pytest

from src.config import MODEL_PATH, MODEL_V2_1_PATH, MODEL_V2_PATH, MODEL_V3_PATH
from src.feature_extractor import extract_live_features
from src.features_v3 import V3_ALL_FEATURES, extract_v3_features_from_html
from src.history_store import HistoryStore
from src.model_loader import (
    compute_feature_contributions,
    load_model_bundle,
    predict_from_features,
)
from src.risk_assessment import assess_risk, assess_unable_to_assess, evaluate_scan_readiness
from training.train_v2 import HELD_OUT_PHISHING_FIXTURES
from training.train_v2_1 import EXTRA_PHISHING_FIXTURES


def _sha256_upper(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def test_legacy_model_hashes_strictly_unchanged():
    assert _sha256_upper(MODEL_PATH) == "803384B57A2DC3E4E0CABA1AAB1874EC483DDC91C75F70A70FD2506B1C9EB26C"
    assert _sha256_upper(MODEL_V2_PATH) == "77917A0E3EA562F0BDF4B9BFBFF40854846C5BC1026361C13812C770BF3A0D69"
    assert _sha256_upper(MODEL_V2_1_PATH) == "D06008912802CA859876D770DCC84756F256E178D16515F8FAF15C11A7538C36"


def test_v3_bundle_loads_with_ensemble_and_calibrator():
    assert MODEL_V3_PATH.is_file()
    b3 = load_model_bundle(MODEL_V3_PATH)
    assert b3.version == "v3"
    assert len(b3.features) == 61
    assert b3.features == V3_ALL_FEATURES
    assert b3.model_class == "SoftVoteEnsemble"
    assert b3.calibrator is not None
    assert 0.2 <= b3.threshold <= 0.8


def test_v3_catches_all_12_offline_phishing_fixtures():
    b3 = load_model_bundle(MODEL_V3_PATH)
    fixtures = list(HELD_OUT_PHISHING_FIXTURES) + EXTRA_PHISHING_FIXTURES
    missed = []
    for lbl, url, html in fixtures:
        feats, _ = extract_v3_features_from_html(url, html, required_features=b3.features)
        p1, p0, cls, fdf = predict_from_features(feats, b3)
        assert abs((p1 + p0) - 1.0) < 1e-6
        if cls != 1:
            missed.append((lbl, p1))
    assert missed == [], f"V3 missed fixtures: {missed}"

    # Verify TreeSHAP fallback works via SoftVoteBinaryEnsemble's LightGBM sub-model
    sample_feats, _ = extract_v3_features_from_html(fixtures[0][1], fixtures[0][2], required_features=b3.features)
    _, _, _, fdf = predict_from_features(sample_feats, b3)
    contrib = compute_feature_contributions(fdf, b3)
    assert contrib is not None
    assert len(contrib[0]) == len(b3.features)


def test_v3_http_benign_vs_credential_directionality():
    b3 = load_model_bundle(MODEL_V3_PATH)
    # Rich informational page: flipping HTTPS -> HTTP must NOT trigger massive phishing jump
    info_html = (
        "<html><head><title>Open Research Archive</title>"
        "<meta name='description' content='Public research articles and guides.'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<link rel='icon' href='/fav.ico'><link rel='stylesheet' href='/site.css'></head><body>"
        + "".join(f"<a href='/article/{i}'>Article {i}</a>" for i in range(45))
        + "<img src='/banner.png'><img src='/chart.png'><footer>© 2026 Open Research Archive</footer></body></html>"
    )
    f_https, _ = extract_v3_features_from_html("https://research-archive.org/docs/overview", info_html, required_features=b3.features)
    f_http, _ = extract_v3_features_from_html("http://research-archive.org/docs/overview", info_html, required_features=b3.features)
    assert f_http["InsecurePasswordOrForm"] == 0
    p_https, _, c_https, _ = predict_from_features(f_https, b3)
    p_http, _, c_http, _ = predict_from_features(f_http, b3)
    assert c_https == 0
    assert c_http == 0
    assert (p_http - p_https) < 0.25

    # HTTP credential-harvesting login page MUST remain Phishing
    login_html = (
        "<html><head><title>Account Login</title></head><body>"
        "<form action='http://drop-zone.xyz/steal'><input type='password'><input type='submit' value='Sign In'></form>"
        "<p>Verify your bank account payment.</p></body></html>"
    )
    f_bad, _ = extract_v3_features_from_html("http://account-verify-portal.xyz/login", login_html, required_features=b3.features)
    assert f_bad["InsecurePasswordOrForm"] == 1
    p_bad, _, c_bad, _ = predict_from_features(f_bad, b3)
    assert c_bad == 1 and p_bad >= b3.threshold


def test_v3_unable_to_assess_gate_blocks_reserved_ip_and_url_only():
    b3 = load_model_bundle(MODEL_V3_PATH)
    res_ip = extract_live_features("http://192.0.2.10/login", b3.features, fetch_live=True)
    ok_ip, _, _, reason_ip = evaluate_scan_readiness(res_ip.features, b3.features, fetch_status=res_ip.fetch_status, error_message=res_ip.error_message)
    assert not ok_ip
    a_ip = assess_unable_to_assess(res_ip.features, b3, fetch_status=res_ip.fetch_status, error_message=res_ip.error_message, missing_features=res_ip.missing_features, reason=reason_ip or "blocked")
    assert a_ip.verdict == "Unable to Assess"
    assert a_ip.risk_score is None and a_ip.phishing_probability is None

    res_u = extract_live_features("https://example.org", b3.features, fetch_live=False)
    ok_u, _, _, _ = evaluate_scan_readiness(res_u.features, b3.features, fetch_status=res_u.fetch_status)
    assert not ok_u


def test_history_store_isolates_v3_from_other_versions(tmp_path: Path):
    store = HistoryStore(tmp_path / "hist_v3.db")
    store.add_scan(
        url="https://www.google.com", final_url="https://www.google.com", verdict="Legitimate",
        risk_score=4.5, risk_level="Low", phishing_probability=0.05, legitimate_probability=0.95,
        threshold=0.54, fetch_status="ok", http_status=200, extracted_count=61, total_features=61,
        scan_duration_ms=210, error_message=None, features={"TLD": "com"}, model_version="v3",
    )
    store.add_scan(
        url="https://www.google.com", final_url="https://www.google.com", verdict="Legitimate",
        risk_score=0.2, risk_level="Low", phishing_probability=0.002, legitimate_probability=0.998,
        threshold=0.90, fetch_status="ok", http_status=200, extracted_count=51, total_features=51,
        scan_duration_ms=190, error_message=None, features={"TLD": "com"}, model_version="v2.1",
    )
    store.add_scan(
        url="http://192.0.2.10", final_url=None, verdict="Unable to Assess",
        risk_score=None, risk_level="Inconclusive", phishing_probability=None, legitimate_probability=None,
        threshold=0.54, fetch_status="reserved_ip", http_status=None, extracted_count=20, total_features=61,
        scan_duration_ms=3, error_message="reserved IP", features={"TLD": "10"}, model_version="v3",
    )
    stats = store.get_stats_by_version()
    assert stats["v3"]["total"] == 2
    assert stats["v3"]["legitimate"] == 1
    assert stats["v3"]["unable_to_assess"] == 1
    assert stats["v3"]["avg_risk"] == pytest.approx(4.5)
    assert stats["v2.1"]["total"] == 1
    assert stats["v1"]["total"] == 0
    assert stats["all"]["total"] == 3
    assert len(store.get_scans(model_version_filter="v3")) == 2
    assert len(store.get_scans(model_version_filter="v2.1")) == 1
