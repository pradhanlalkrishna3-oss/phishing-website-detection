"""Tests for Unable to Assess guidance, HTML card hygiene, and Retry Scan behavior."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from requests.exceptions import Timeout
import streamlit as st

import app as psx_app
from src.config import MODEL_V2_1_PATH
from src.history_store import HistoryStore
from src.model_loader import load_model_bundle
from src.risk_assessment import build_incomplete_guidance
from src.ui_components import render_incomplete_guidance_card


@pytest.mark.parametrize(
    "fetch_status, expected_phrase, expected_label",
    [
        ("timeout", "timeout", "🔄 Retry Scan"),
        ("connection_error", "DNS", "🔄 Retry Scan"),
        ("ssl_error", "certificate", "🔄 Retry Scan"),
        ("http_error", "bot-protection", "🔄 Retry Scan"),
        ("non_html", "non-HTML", "🔄 Retry Scan"),
        ("redirect_error", "redirect limit", "🔄 Retry Scan"),
        ("reserved_ip", "non-public", "🔄 Retry Scan"),
        ("url_only", "disabled", "🔄 Retry Live Scan"),
    ],
)
def test_incomplete_guidance_explicitly_warns_not_safe(fetch_status, expected_phrase, expected_label):
    g = build_incomplete_guidance(
        fetch_status=fetch_status,
        reason="Fallback reason",
        error_message="Exact failure detail here",
        missing_critical=["TotalRefs", "ResourceCount"],
    )
    assert "does NOT mean this website is safe" in g["safety_warning"]
    assert g["exact_reason"] == "Exact failure detail here"
    assert expected_phrase.lower() in g["action_tip"].lower()
    assert g["retry_label"] == expected_label
    assert g["missing_critical"] == ["TotalRefs", "ResourceCount"]


def test_guidance_card_html_is_markdown_safe():
    captured = []
    orig_md = st.markdown
    st.markdown = lambda body, **kw: captured.append((body, kw))
    try:
        g = build_incomplete_guidance(
            fetch_status="http_error",
            reason="HTTP 403",
            error_message="Server returned HTTP 403.",
            missing_critical=["TotalRefs"],
        )
        render_incomplete_guidance_card(g, "http_error", 403)
    finally:
        st.markdown = orig_md

    assert len(captured) == 1
    body, kw = captured[0]
    assert kw.get("unsafe_allow_html") is True
    assert "does NOT mean this website is safe" in body
    assert "Server returned HTTP 403." in body
    assert "HTTP 403" in body
    for line in body.splitlines():
        assert line.strip() != ""
        assert line == line.lstrip()


def test_retry_preserves_history_and_never_forces_binary_verdict(tmp_path: Path, monkeypatch):
    bundle = load_model_bundle(MODEL_V2_1_PATH)
    store = HistoryStore(tmp_path / "retry_test.db")

    # First scan: live fetch disabled -> Unable to Assess saved in history
    ext1, ar1, _, _ = psx_app.run_scan("https://retry-example.org", bundle, store, fetch_live=False)
    assert ar1.verdict == "Unable to Assess"
    assert ar1.risk_score is None
    assert ext1.fetch_status == "url_only"
    assert len(store.get_scans()) == 1

    # Second scan (Retry with fetch_live=True): simulate timeout -> STILL Unable to Assess, prior row preserved!
    mock_sess = MagicMock()
    mock_sess.get.side_effect = Timeout("timed out again")
    orig_extract = psx_app.extract_live_features

    def patched_extract(raw_url, expected_features, *, fetch_live=True, session=None):
        return orig_extract(raw_url, expected_features, fetch_live=fetch_live, session=mock_sess)

    monkeypatch.setattr(psx_app, "extract_live_features", patched_extract)
    ext2, ar2, _, _ = psx_app.run_scan("https://retry-example.org", bundle, store, fetch_live=True)
    assert ar2.verdict == "Unable to Assess"
    assert ar2.risk_score is None
    assert ar2.phishing_probability is None
    assert ext2.fetch_status == "timeout"
    assert "timed out" in (ext2.error_message or "").lower()

    rows = store.get_scans()
    assert len(rows) == 2  # Original incomplete record preserved!
    assert {r["fetch_status"] for r in rows} == {"url_only", "timeout"}
    stats = store.get_summary_stats(model_version="v2.1")
    assert stats["total"] == 2
    assert stats["unable_to_assess"] == 2
    assert stats["assessed_total"] == 0
    assert stats["avg_risk_available"] is False
