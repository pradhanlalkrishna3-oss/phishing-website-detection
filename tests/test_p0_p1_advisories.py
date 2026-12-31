"""Automated tests for P0 (Unable to Assess URL/TLS advisories) and P1 (TreeSHAP vs Ensemble divergence notice)."""

from __future__ import annotations

import json
import sqlite3
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from src.config import HISTORY_DB_PATH, MODEL_V2_1_PATH, MODEL_V3_PATH
from src.model_loader import ModelBundleInfo, compute_ensemble_breakdown, load_model_bundle
from src.model_v3_utils import SoftVoteBinaryEnsemble
from src.risk_assessment import build_incomplete_guidance, build_inconclusive_url_advisories
from src.ui_components import render_ensemble_breakdown_card, render_incomplete_guidance_card


def _capture_st_markdown(fn):
    captured = []
    orig_md = st.markdown
    st.markdown = lambda body, **kw: captured.append((body, kw))
    try:
        fn()
    finally:
        st.markdown = orig_md
    assert len(captured) == 1
    body, kw = captured[0]
    assert kw.get("unsafe_allow_html") is True
    for line in body.splitlines():
        assert line.strip() != ""
        assert line == line.lstrip()
    return body


def test_p0_typosquat_and_tls_advisories():
    # High typosquat advisory on timeout (non-verdict)
    g_typo = build_incomplete_guidance(
        fetch_status="timeout",
        reason="Timed out",
        error_message="Connection or read timed out after 5s/10s.",
        features={"DomainBrandTyposquatScore": 90.0},
    )
    assert len(g_typo["advisories"]) == 1
    assert g_typo["advisories"][0]["severity"] == "high"
    assert "DomainBrandTyposquatScore = 90" in g_typo["advisories"][0]["title"]
    assert "Unable to Assess" in g_typo["advisories"][0]["detail"]

    # Medium typosquat advisory (0 < score < 85)
    adv_med = build_inconclusive_url_advisories("timeout", "timeout", {"DomainBrandTyposquatScore": 70.0})
    assert len(adv_med) == 1 and adv_med[0]["severity"] == "medium"

    # Zero/None typosquat -> no advisory
    assert build_inconclusive_url_advisories("timeout", "timeout", {"DomainBrandTyposquatScore": 0.0}) == []
    assert build_inconclusive_url_advisories("timeout", "timeout", {"DomainBrandTyposquatScore": None}) == []

    # TLS hostname mismatch
    adv_ssl = build_inconclusive_url_advisories(
        "ssl_error",
        "SSLCertVerificationError: Hostname mismatch, certificate is not valid for 'www.instagram.help'.",
        {"DomainBrandTyposquatScore": 0.0},
    )
    assert len(adv_ssl) == 1
    assert adv_ssl[0]["severity"] == "high"
    assert "Hostname Mismatch" in adv_ssl[0]["title"]

    # Other TLS error variants
    assert "Expired" in build_inconclusive_url_advisories("ssl_error", "certificate has expired", {})[0]["title"]
    assert "Self-Signed" in build_inconclusive_url_advisories("ssl_error", "self-signed certificate in chain", {})[0]["title"]
    assert "Verification Failed" in build_inconclusive_url_advisories("ssl_error", "generic ssl failure", {})[0]["title"]

    # HTML hygiene of rendered card with both advisories
    g_both = build_incomplete_guidance(
        fetch_status="ssl_error",
        reason="SSL error",
        error_message="Hostname mismatch, certificate is not valid for 'www.example.test'.",
        missing_critical=["TotalRefs"],
        features={"DomainBrandTyposquatScore": 92.0},
    )
    html_body = _capture_st_markdown(lambda: render_incomplete_guidance_card(g_both, "ssl_error", None))
    assert "Pre-Failure Signals" in html_body
    assert "DomainBrandTyposquatScore = 92" in html_body
    assert "TLS Hostname Mismatch Detected" in html_body


@pytest.mark.skipif(not HISTORY_DB_PATH.is_file(), reason="scan_history.db not present")
def test_p0_readonly_against_real_db_rows_44_and_45():
    conn = sqlite3.connect(f"file:{HISTORY_DB_PATH.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    r44 = conn.execute("SELECT fetch_status, error_message, features_json FROM scans WHERE id = 44").fetchone()
    r45 = conn.execute("SELECT fetch_status, error_message, features_json FROM scans WHERE id = 45").fetchone()
    conn.close()
    if r44 is not None:
        adv44 = build_inconclusive_url_advisories(r44["fetch_status"], r44["error_message"], json.loads(r44["features_json"]))
        assert any("DomainBrandTyposquatScore = 90" in a["title"] for a in adv44)
    if r45 is not None:
        adv45 = build_inconclusive_url_advisories(r45["fetch_status"], r45["error_message"], json.loads(r45["features_json"]))
        assert any("TLS Hostname Mismatch Detected" in a["title"] for a in adv45)


def test_p1_single_model_returns_none_and_v3_returns_members():
    b21 = load_model_bundle(MODEL_V2_1_PATH)
    df21 = pd.DataFrame([{f: ("com" if f == "TLD" else 1.0) for f in b21.features}], columns=b21.features)
    assert compute_ensemble_breakdown(df21, b21, ensemble_prob=0.1, predicted_class=0) is None

    b3 = load_model_bundle(MODEL_V3_PATH)
    df3 = pd.DataFrame([{f: ("com" if f == "TLD" else 0.0) for f in b3.features}], columns=b3.features)
    bd = compute_ensemble_breakdown(df3, b3, ensemble_prob=0.05, predicted_class=0)
    assert bd is not None
    assert [m["name"] for m in bd["members"]] == ["lgbm", "xgb", "hgb"]
    assert abs(sum(m["weight"] for m in bd["members"]) - 1.0) < 1e-6
    assert bd["explained_member"] == "lgbm"


def _make_fake_ensemble_bundle(p_lgbm: float, p_xgb: float, p_hgb: float) -> ModelBundleInfo:
    def make_pipe(prob: float, with_booster: bool = False):
        pipe = MagicMock()
        pipe.predict_proba.return_value = np.array([[1.0 - prob, prob]])
        model_obj = MagicMock()
        if not with_booster:
            del model_obj.booster_
        pipe.named_steps = {"model": model_obj}
        return pipe

    ens = SoftVoteBinaryEnsemble(
        [("lgbm", make_pipe(p_lgbm, True)), ("xgb", make_pipe(p_xgb)), ("hgb", make_pipe(p_hgb))],
        weights=[0.45, 0.35, 0.20],
    )
    return ModelBundleInfo(
        pipeline=ens,
        threshold=0.5397,
        features=["IsHTTPS"],
        model_class="SoftVoteEnsemble",
        classes=[0, 1],
        n_trees=100,
        tld_categories_count=0,
        tld_target_mean=None,
        tld_encodings={},
        feature_importances={},
        numeric_features=["IsHTTPS"],
        categorical_features=[],
        dropped_fit_features=[],
        sklearn_version="1.6.1",
        compat_shim_applied=False,
        model_path="fake",
        model_size_bytes=0,
        version="v3",
        calibrator=None,
    )


def test_p1_divergence_mixed_and_aligned_cards():
    df = pd.DataFrame([{"IsHTTPS": 1.0}])

    # 1. TreeSHAP (LGBM=0.42 -> Legit) diverges from Ensemble (0.577 -> Phishing)
    b_div = _make_fake_ensemble_bundle(0.42, 0.72, 0.68)
    bd_div = compute_ensemble_breakdown(df, b_div, ensemble_prob=0.577, predicted_class=1)
    assert bd_div is not None
    assert bd_div["treeshap_diverges"] is True
    assert bd_div["members_disagree"] is True
    body_div = _capture_st_markdown(lambda: render_ensemble_breakdown_card(bd_div))
    assert "TreeSHAP vs. Ensemble Divergence Notice" in body_div
    assert "LGBM (45%): 42.00%" in body_div
    assert "XGB (35%): 72.00%" in body_div
    assert "HGB (20%): 68.00%" in body_div

    # 2. Mixed vote where LGBM aligns with final verdict
    b_mix = _make_fake_ensemble_bundle(0.62, 0.42, 0.65)
    bd_mix = compute_ensemble_breakdown(df, b_mix, ensemble_prob=0.556, predicted_class=1)
    assert bd_mix is not None
    assert bd_mix["treeshap_diverges"] is False
    assert bd_mix["members_disagree"] is True
    body_mix = _capture_st_markdown(lambda: render_ensemble_breakdown_card(bd_mix))
    assert "Mixed Sub-Model Vote" in body_mix

    # 3. All aligned
    b_ok = _make_fake_ensemble_bundle(0.01, 0.02, 0.015)
    bd_ok = compute_ensemble_breakdown(df, b_ok, ensemble_prob=0.0508, predicted_class=0)
    assert bd_ok is not None
    assert bd_ok["treeshap_diverges"] is False
    assert bd_ok["members_disagree"] is False
    body_ok = _capture_st_markdown(lambda: render_ensemble_breakdown_card(bd_ok))
    assert "Sub-Models Aligned" in body_ok
