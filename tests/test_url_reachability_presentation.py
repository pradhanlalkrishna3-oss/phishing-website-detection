"""Targeted tests for URL reachability vs. domain legitimacy presentation:
HTTP 200, HTTP 404, DNS NXDOMAIN, timeout, and TLS failure (100% offline)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import dns.resolver
import pytest
from requests.exceptions import SSLError, Timeout
import streamlit as st

import app as psx_app
from src.config import MODEL_V3_PATH
from src.history_store import HistoryStore
from src.model_loader import load_model_bundle
from src.risk_assessment import build_incomplete_guidance, build_not_found_guidance
from src.ui_components import render_incomplete_guidance_card, render_not_found_guidance_card


@pytest.fixture(scope="module")
def v3_bundle():
    return load_model_bundle(MODEL_V3_PATH)


def _mock_dns_ok(monkeypatch):
    r = MagicMock()
    r.resolve.return_value = MagicMock()
    monkeypatch.setattr(dns.resolver, "Resolver", lambda configure=True: r)


def _make_resp(url: str, html_body: str, status: int = 200):
    resp = MagicMock()
    resp.status_code = status
    resp.url = url
    resp.headers = {"Content-Type": "text/html; charset=utf-8"}
    resp.history = []
    resp.encoding = "utf-8"
    resp.apparent_encoding = "utf-8"
    resp.iter_content.return_value = [html_body.encode("utf-8")]
    resp.close.return_value = None
    return resp


def _capture_md(fn) -> str:
    out = []
    orig = st.markdown
    st.markdown = lambda body, **kw: out.append((body, kw))
    try:
        fn()
    finally:
        st.markdown = orig
    assert len(out) == 1
    body, kw = out[0]
    assert kw.get("unsafe_allow_html") is True
    for line in body.splitlines():
        assert line.strip() != ""
        assert line == line.lstrip()
    return body


def test_http_200_legitimate_is_assessed_and_scored(tmp_path: Path, monkeypatch, v3_bundle):
    _mock_dns_ok(monkeypatch)
    legit_html = (
        "<!doctype html><html><head>"
        "<title>AcmeDocs — Official Documentation</title>"
        "<meta name='description' content='Official AcmeDocs API reference.'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<link rel='icon' href='/favicon.ico'><link rel='stylesheet' href='/app.css'>"
        "<script src='/app.js'></script></head><body>"
        "<img src='/logo.png' alt='Logo'>"
        "<a href='/docs'>Docs</a><a href='/about'>About</a><a href='/contact'>Contact</a>"
        "<a href='https://github.com/acmedocs'>GitHub</a>"
        "<footer>&copy; 2026 AcmeDocs Inc. All rights reserved.</footer></body></html>"
    )
    monkeypatch.setattr(
        "requests.Session.get",
        lambda self, url, *a, **kw: (
            _make_resp(url, "", 404) if str(url).endswith("/robots.txt")
            else _make_resp("https://www.acmedocs.org", legit_html, 200)
        ),
    )
    store = HistoryStore(tmp_path / "r200.db")
    ext, ar, _, _ = psx_app.run_scan("https://www.acmedocs.org", v3_bundle, store, fetch_live=True)
    assert ext.fetch_status == "ok"
    assert ext.http_status == 200
    assert ar.verdict == "Legitimate"
    assert ar.is_assessable is True
    assert ar.risk_score is not None and ar.risk_score < 50.0


def test_http_404_distinguishes_domain_reachability_from_page_availability(tmp_path: Path, monkeypatch, v3_bundle):
    _mock_dns_ok(monkeypatch)
    monkeypatch.setattr(
        "requests.Session.get",
        lambda self, url, *a, **kw: _make_resp(url, "<h1>404 Not Found</h1>", 404),
    )
    store = HistoryStore(tmp_path / "r404.db")
    ext, ar, _, _ = psx_app.run_scan("https://play.google.com/nonexistent-path", v3_bundle, store, fetch_live=True)

    # Outcome stays Unable to Assess — NEVER automatically Phishing or NXDOMAIN
    assert ext.fetch_status == "http_error"
    assert ext.http_status == 404
    assert ar.verdict == "Unable to Assess"
    assert ar.verdict != "Phishing"
    assert ar.verdict != "Website Not Found"
    assert ar.risk_score is None
    assert ar.phishing_probability is None

    guidance = build_incomplete_guidance(
        fetch_status=ext.fetch_status,
        reason=ar.explanation_summary,
        error_message=ext.error_message,
        features=ext.features,
        http_status=ext.http_status,
    )
    assert guidance["page_availability_note"] is not None
    assert "HTTP 404" in guidance["page_availability_note"]
    assert "legitimate domain may return HTTP 404" in guidance["action_tip"]
    assert "NOT a nonexistent domain (NXDOMAIN)" in guidance["action_tip"]
    assert "does NOT mean the website is phishing" in guidance["action_tip"]

    body = _capture_md(lambda: render_incomplete_guidance_card(guidance, ext.fetch_status, ext.http_status))
    assert "Page Availability:" in body
    assert "Domain reachable" in body
    assert "HTTP 404" in body

    # Non-404 HTTP error (e.g. 403) retains bot-protection guidance without 404 page-availability banner
    g403 = build_incomplete_guidance(fetch_status="http_error", reason="HTTP 403", http_status=403)
    assert g403["page_availability_note"] is None
    assert "bot-protection" in g403["action_tip"].lower()


def test_nxdomain_returns_website_not_found_and_not_permanently_safe(tmp_path: Path, monkeypatch, v3_bundle):
    r = MagicMock()
    r.resolve.side_effect = dns.resolver.NXDOMAIN()
    monkeypatch.setattr(dns.resolver, "Resolver", lambda configure=True: r)

    store = HistoryStore(tmp_path / "nx.db")
    ext, ar, _, _ = psx_app.run_scan("https://unregistered-lookalike-google.invalid", v3_bundle, store, fetch_live=True)
    assert ext.fetch_status == "nxdomain"
    assert ar.verdict == "Website Not Found"
    assert ar.risk_score is None
    assert ar.phishing_probability is None

    nf = build_not_found_guidance(
        reason=ar.explanation_summary,
        error_message=ext.error_message,
        features=ext.features,
    )
    assert "does NOT mean this URL is permanently safe" in nf["safety_warning"]
    body = _capture_md(lambda: render_not_found_guidance_card(nf, ext.fetch_status))
    assert "permanently safe" in body
    assert "NXDOMAIN (RCODE 3)" in body


def test_timeout_remains_unable_to_assess(tmp_path: Path, monkeypatch, v3_bundle):
    _mock_dns_ok(monkeypatch)
    monkeypatch.setattr("requests.Session.get", lambda self, *a, **kw: (_ for _ in ()).throw(Timeout("read timed out")))

    store = HistoryStore(tmp_path / "to.db")
    ext, ar, _, _ = psx_app.run_scan("https://slow-host.example", v3_bundle, store, fetch_live=True)
    assert ext.fetch_status == "timeout"
    assert ar.verdict == "Unable to Assess"
    assert ar.verdict != "Phishing"
    assert ar.verdict != "Website Not Found"
    assert ar.risk_score is None


def test_tls_failure_remains_unable_to_assess_with_advisory(tmp_path: Path, monkeypatch, v3_bundle):
    _mock_dns_ok(monkeypatch)
    monkeypatch.setattr(
        "requests.Session.get",
        lambda self, *a, **kw: (_ for _ in ()).throw(
            SSLError("Hostname mismatch, certificate is not valid for 'wrong-host.example'.")
        ),
    )

    store = HistoryStore(tmp_path / "tls.db")
    ext, ar, _, _ = psx_app.run_scan("https://wrong-host.example", v3_bundle, store, fetch_live=True)
    assert ext.fetch_status == "ssl_error"
    assert ar.verdict == "Unable to Assess"
    assert ar.verdict != "Phishing"
    assert ar.verdict != "Website Not Found"
    assert ar.risk_score is None

    g = build_incomplete_guidance(
        fetch_status=ext.fetch_status,
        reason=ar.explanation_summary,
        error_message=ext.error_message,
        features=ext.features,
    )
    assert any("TLS Hostname Mismatch Detected" in a["title"] for a in g["advisories"])
