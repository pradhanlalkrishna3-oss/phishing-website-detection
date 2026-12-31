"""Cybersecurity SaaS CSS design system, charts, badges, and UI components."""

from __future__ import annotations

import html
import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    APP_NAME,
    APP_TAGLINE,
    ENGINEERED_FEATURES,
    FEATURE_DESCRIPTIONS,
    HTML_CONTENT_FEATURES,
    URL_LEXICAL_FEATURES,
)
from src.risk_assessment import RiskAssessment

# Model V3 compromise & transport-risk feature groupings for clean UI filtering
_V3_COMPROMISE_FEATURES = frozenset({
    "InsecurePasswordOrForm",
    "HasSuspiciousCMSPath",
    "HasDynamicScriptInAssetDir",
    "BrandInPathMismatch",
    "PathCredentialKeyword",
    "HasOpenRedirectParam",
    "DomainBrandTyposquatScore",
    "TitleHostBrandMismatch",
    "HasMetaRefreshExternal",
    "HasObfuscatedJS",
    "PasswordExternalForm",
    "ExternalAssetRatio",
    "CrossDomainLinkSkew",
})
_V3_EXTRA_ENGINEERED_FEATURES = frozenset({"PageTrustSignals"})


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
    --psx-bg: #060b14;
    --psx-surface: rgba(12, 21, 36, 0.90);
    --psx-surface-elevated: rgba(16, 28, 48, 0.92);
    --psx-border: rgba(148, 163, 184, 0.16);
    --psx-border-accent: rgba(0, 229, 255, 0.28);
    --psx-text: #e6edf7;
    --psx-muted: #8aa0bd;
    --psx-subtle: #64748b;
    --psx-cyan: #00e5ff;
    --psx-sky: #38bdf8;
    --psx-green: #10b981;
    --psx-amber: #f59e0b;
    --psx-red: #ef4444;
    --psx-violet: #a78bfa;
    --psx-radius: 12px;
    --psx-radius-lg: 16px;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse 60% 45% at 10% 0%, rgba(0, 229, 255, 0.085), transparent 55%),
        radial-gradient(ellipse 50% 40% at 92% 6%, rgba(16, 185, 129, 0.06), transparent 50%),
        radial-gradient(ellipse 55% 40% at 50% 100%, rgba(56, 189, 248, 0.05), transparent 60%),
        var(--psx-bg);
    color: var(--psx-text);
}

/* Subtle SOC dot-grid backdrop */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    background-image:
        linear-gradient(rgba(148, 163, 184, 0.022) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148, 163, 184, 0.022) 1px, transparent 1px);
    background-size: 48px 48px;
    pointer-events: none;
    z-index: 0;
}

.block-container {
    max-width: 1280px;
    padding-top: 3.1rem;
    padding-bottom: 2.75rem;
    padding-left: 1.5rem;
    padding-right: 1.5rem;
}

/* Tabular numerals everywhere numbers align */
.psx-mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
    font-variant-numeric: tabular-nums;
}

/* Hero Command Header */
.psx-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
    padding: 1.1rem 1.4rem;
    border-radius: var(--psx-radius-lg);
    background: linear-gradient(135deg, rgba(13, 24, 42, 0.96) 0%, rgba(8, 15, 28, 0.94) 100%);
    border: 1px solid rgba(0, 229, 255, 0.22);
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    margin-bottom: 0.9rem;
}

.psx-brand {
    display: flex;
    align-items: center;
    gap: 0.95rem;
    min-width: 240px;
}

.psx-logo-title {
    margin: 0;
    font-size: 1.62rem;
    line-height: 1.15;
    font-weight: 800;
    letter-spacing: -0.025em;
    background: linear-gradient(90deg, #ffffff 0%, #9ef3ff 55%, #00e5ff 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.psx-subtitle {
    margin: 0.18rem 0 0 0;
    font-size: 0.83rem;
    color: #93a7c4;
    line-height: 1.3;
}

.psx-hero-right {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    flex-wrap: wrap;
}

.psx-model-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.42rem 0.85rem;
    border-radius: 999px;
    background: rgba(0, 229, 255, 0.08);
    border: 1px solid rgba(0, 229, 255, 0.28);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-variant-numeric: tabular-nums;
    color: #aef5ff;
    white-space: nowrap;
}

.psx-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--psx-green);
    box-shadow: 0 0 8px rgba(16, 185, 129, 0.85);
}

/* Section header & surface frame */
.psx-section-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin: 1.05rem 0 0.55rem 0;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
}

.psx-section-hdr .psx-section-title {
    font-size: 0.76rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #9fb3cf !important;
    margin: 0 !important;
    line-height: 1.2 !important;
}

.psx-section-meta {
    font-size: 0.74rem;
    color: var(--psx-subtle);
    font-family: 'JetBrains Mono', monospace;
}

/* Primary 6-card KPI Grid */
.psx-kpi-grid {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 0.7rem;
    margin: 0.35rem 0 1.0rem 0;
    align-items: stretch;
}

.psx-kpi {
    position: relative;
    overflow: hidden;
    padding: 0.82rem 1rem 0.78rem 1rem;
    border-radius: var(--psx-radius);
    background: var(--psx-surface);
    border: 1px solid var(--psx-border);
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.24);
    transition: border-color 0.18s ease, transform 0.18s ease, background 0.18s ease;
}

.psx-kpi::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: var(--kpi-accent, rgba(148, 163, 184, 0.35));
    opacity: 0.9;
}

.psx-kpi:hover {
    border-color: rgba(0, 229, 255, 0.36);
    background: var(--psx-surface-elevated);
    transform: translateY(-1px);
}

.psx-kpi-label {
    font-size: 0.69rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--psx-muted);
    margin-bottom: 0.28rem;
}

.psx-kpi-value {
    font-size: 1.52rem;
    line-height: 1.1;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    color: #f1f5f9;
}

.psx-kpi-sub {
    font-size: 0.69rem;
    color: var(--psx-subtle);
    margin-top: 0.26rem;
}

/* Equal-height 5-version History Strip */
.psx-ver-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.7rem;
    margin: 0.45rem 0 0.95rem 0;
    align-items: stretch;
}

.psx-ver-card {
    padding: 0.8rem 0.9rem;
    border-radius: var(--psx-radius);
    background: var(--psx-surface);
    border: 1px solid var(--psx-border);
    border-top: 2px solid var(--ver-accent, #38bdf8);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.42rem;
}

.psx-ver-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.35rem;
}

.psx-ver-name {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--psx-muted);
}

.psx-ver-total {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.25rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1;
}

.psx-ver-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.28rem;
}

.psx-mini-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.14rem 0.42rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.68rem;
    font-weight: 600;
    border: 1px solid transparent;
    white-space: nowrap;
}

/* Equal-height 4-card Metadata & Confusion Matrix Grids */
.psx-meta-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.45rem 0 0.85rem 0;
    align-items: stretch;
}

.psx-cm-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.65rem;
    margin: 0.55rem 0 0.5rem 0;
    align-items: stretch;
}

.psx-cm-card {
    padding: 0.72rem 0.85rem;
    border-radius: var(--psx-radius);
    background: var(--psx-surface);
    border: 1px solid var(--psx-border);
}

.psx-cm-title {
    font-size: 0.69rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #93a7c4;
    margin-bottom: 0.35rem;
}

.psx-cm-vals {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.28rem 0.55rem;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.74rem;
}

/* Model Specification Card */
.psx-spec-card {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.55rem 1.25rem;
    padding: 0.9rem 1.1rem;
    border-radius: var(--psx-radius);
    background: var(--psx-surface);
    border: 1px solid var(--psx-border);
    margin-bottom: 0.85rem;
}

.psx-spec-item {
    display: flex;
    flex-direction: column;
    gap: 0.12rem;
    min-width: 0;
}

.psx-spec-k {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--psx-subtle);
}

.psx-spec-v {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #dbeafe;
    overflow-wrap: anywhere;
}

/* Verdict Banner */
.psx-verdict {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
    padding: 1.1rem 1.35rem;
    border-radius: var(--psx-radius-lg);
    margin-bottom: 0.85rem;
}

.psx-verdict-legit {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(6, 78, 59, 0.24));
    border: 1px solid rgba(16, 185, 129, 0.52);
    box-shadow: 0 8px 28px rgba(16, 185, 129, 0.10);
}

.psx-verdict-phish {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.20), rgba(127, 29, 29, 0.26));
    border: 1px solid rgba(239, 68, 68, 0.58);
    box-shadow: 0 8px 28px rgba(239, 68, 68, 0.14);
}

.psx-verdict-unable {
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.13), rgba(30, 41, 59, 0.55));
    border: 1px solid rgba(245, 158, 11, 0.52);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.24);
}

.psx-verdict-notfound {
    background: linear-gradient(135deg, rgba(168, 85, 247, 0.16), rgba(30, 41, 59, 0.58));
    border: 1px solid rgba(192, 132, 252, 0.55);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.26);
}

.psx-verdict-kicker {
    font-size: 0.67rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    opacity: 0.88;
    margin-bottom: 0.18rem;
}

.psx-verdict-title {
    margin: 0;
    font-size: 1.32rem;
    font-weight: 800;
    letter-spacing: -0.015em;
    line-height: 1.2;
}

.psx-verdict-url {
    margin-top: 0.26rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #cbd5e1;
    overflow-wrap: anywhere;
}

.psx-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.34rem 0.72rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    letter-spacing: 0.01em;
    white-space: nowrap;
}

.psx-badge-partial {
    background: rgba(245, 158, 11, 0.16);
    color: #fcd34d;
    border: 1px solid rgba(245, 158, 11, 0.45);
}

.psx-badge-full {
    background: rgba(0, 229, 255, 0.11);
    color: #8eeeff;
    border: 1px solid rgba(0, 229, 255, 0.35);
}

/* Explanation Callout Card */
.psx-callout {
    padding: 0.8rem 1.05rem;
    border-radius: var(--psx-radius);
    background: rgba(12, 22, 38, 0.88);
    border: 1px solid var(--psx-border);
    border-left: 3px solid var(--callout-accent, var(--psx-cyan));
    margin-bottom: 0.9rem;
}

.psx-callout-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--callout-accent, var(--psx-cyan));
    margin-bottom: 0.2rem;
}

.psx-callout-text {
    font-size: 0.85rem;
    color: #e2e8f0;
    line-height: 1.45;
}

/* Probability Split Bar */
.psx-prob-card {
    padding: 0.9rem 1.05rem;
    border-radius: var(--psx-radius);
    background: var(--psx-surface);
    border: 1px solid var(--psx-border);
    margin-bottom: 0.7rem;
}

.psx-prob-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.75rem;
    margin-bottom: 0.48rem;
    flex-wrap: wrap;
}

.psx-prob-track {
    width: 100%;
    height: 12px;
    border-radius: 999px;
    background: rgba(30, 41, 59, 0.9);
    overflow: hidden;
    display: flex;
    border: 1px solid rgba(148, 163, 184, 0.16);
}

.psx-prob-legit {
    background: linear-gradient(90deg, #059669, #10b981);
    height: 100%;
    transition: width 0.35s ease;
}

.psx-prob-phish {
    background: linear-gradient(90deg, #ef4444, #f97316);
    height: 100%;
    transition: width 0.35s ease;
}

.psx-prob-legend {
    display: flex;
    justify-content: space-between;
    margin-top: 0.42rem;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.76rem;
    gap: 0.5rem;
    flex-wrap: wrap;
}

/* Info Card / Stat Tile */
.psx-card {
    padding: 0.88rem 1.05rem;
    border-radius: var(--psx-radius);
    background: var(--psx-surface);
    border: 1px solid var(--psx-border);
    margin-bottom: 0.65rem;
    height: 100%;
    box-sizing: border-box;
}

.psx-mini-label {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--psx-muted);
}

.psx-mini-val {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.94rem;
    font-weight: 600;
    color: #f1f5f9;
    margin-top: 0.24rem;
    line-height: 1.3;
    word-break: normal;
    overflow-wrap: break-word;
}

/* Compact Inline Summary Pills Row */
.psx-summary-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.48rem;
    margin: 0.3rem 0 0.65rem 0;
}

.psx-pill-stat {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.28rem 0.58rem;
    border-radius: 999px;
    background: var(--psx-surface);
    border: 1px solid var(--psx-border);
    font-size: 0.72rem;
    color: #cbd5e1;
    white-space: nowrap;
}

.psx-pill-stat strong {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-weight: 700;
}

/* Risk & Trust Signal Cards */
.psx-signal {
    padding: 0.68rem 0.88rem;
    border-radius: 10px;
    background: rgba(13, 22, 38, 0.86);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-left: 3px solid #64748b;
    margin-bottom: 0.48rem;
}

.psx-signal-high { border-left-color: #ef4444; }
.psx-signal-medium { border-left-color: #f59e0b; }
.psx-signal-low { border-left-color: #38bdf8; }
.psx-signal-positive { border-left-color: #10b981; }

.psx-signal-top {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    flex-wrap: wrap;
}

.psx-sev-tag {
    display: inline-block;
    padding: 0.08rem 0.42rem;
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.64rem;
    font-weight: 700;
    letter-spacing: 0.05em;
}

.psx-sev-high { background: rgba(239, 68, 68, 0.18); color: #fca5a5; }
.psx-sev-medium { background: rgba(245, 158, 11, 0.18); color: #fcd34d; }
.psx-sev-low { background: rgba(56, 189, 248, 0.18); color: #7dd3fc; }
.psx-sev-positive { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; }

.psx-signal-title {
    font-size: 0.84rem;
    font-weight: 600;
    color: #f1f5f9;
}

.psx-signal-detail {
    font-size: 0.77rem;
    color: #94a3b8;
    margin-top: 0.2rem;
    line-height: 1.38;
}

/* Primary & Secondary Buttons */
div.stButton > button[kind="primary"],
div.stFormSubmitButton > button[kind="primary"] {
    background: linear-gradient(90deg, #00b4d8 0%, #00e5ff 100%) !important;
    color: #03111d !important;
    border: none !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 16px rgba(0, 229, 255, 0.26) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}

div.stButton > button[kind="primary"]:hover,
div.stFormSubmitButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 22px rgba(0, 229, 255, 0.40) !important;
}

div.stButton > button[kind="secondary"] {
    background: rgba(15, 25, 42, 0.85) !important;
    border: 1px solid rgba(148, 163, 184, 0.20) !important;
    color: #cbd5e1 !important;
    border-radius: 9px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    transition: border-color 0.15s ease, color 0.15s ease !important;
}

div.stButton > button[kind="secondary"]:hover {
    border-color: rgba(0, 229, 255, 0.45) !important;
    color: #e6edf7 !important;
}

/* Form Container Card */
div[data-testid="stForm"] {
    background: rgba(11, 20, 35, 0.84) !important;
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 14px !important;
    padding: 0.95rem 1.15rem 0.7rem 1.15rem !important;
}

/* Inputs & Selectboxes */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background-color: #091222 !important;
    border: 1px solid rgba(148, 163, 184, 0.26) !important;
    border-radius: 10px !important;
}

div[data-baseweb="input"] > div:focus-within {
    border-color: #00e5ff !important;
    box-shadow: 0 0 0 2px rgba(0, 229, 255, 0.16) !important;
}

div[data-baseweb="input"] input {
    color: #f1f5f9 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.88rem !important;
}

/* Segmented SaaS Navigation Tabs */
div[data-baseweb="tab-list"] {
    gap: 0.35rem !important;
    background: rgba(11, 20, 35, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
    padding: 0.3rem;
    margin-bottom: 0.8rem;
}

button[data-baseweb="tab"] {
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    color: #93a7c4 !important;
    border-radius: 9px !important;
    padding: 0.5rem 0.95rem !important;
    border: none !important;
    transition: background 0.15s ease, color 0.15s ease !important;
}

button[data-baseweb="tab"]:hover {
    color: #e6edf7 !important;
    background: rgba(148, 163, 184, 0.08) !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #00e5ff !important;
    background: rgba(0, 229, 255, 0.11) !important;
    box-shadow: inset 0 -2px 0 #00e5ff !important;
}

div[data-baseweb="tab-highlight"] {
    display: none !important;
}

/* Expanders & Dataframes */
details[data-testid="stExpander"],
div[data-testid="stExpander"] {
    background: rgba(11, 20, 35, 0.78) !important;
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 12px !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    overflow: hidden;
}

/* Progress bar accent */
div[data-testid="stProgress"] > div > div > div {
    background: linear-gradient(90deg, #00b4d8, #10b981) !important;
}

/* Responsive breakpoints */
@media (max-width: 1024px) {
    .psx-kpi-grid {
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }
}

@media (max-width: 880px) {
    .psx-kpi-grid,
    .psx-ver-grid {
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }
    .psx-meta-grid,
    .psx-cm-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 640px) {
    .block-container {
        padding-left: 0.9rem;
        padding-right: 0.9rem;
    }
    .psx-kpi-grid,
    .psx-ver-grid,
    .psx-meta-grid,
    .psx-cm-grid,
    .psx-spec-card {
        grid-template-columns: 1fr;
    }
    .psx-model-chip {
        white-space: normal;
    }
}

/* Hide Streamlit footer clutter */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
</style>
"""


def _render_html(markup: str) -> None:
    """Render raw HTML without CommonMark blank-line or 4-space code-block issues."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_css() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_section_header(title: str, meta: str | None = None) -> None:
    meta_html = f'<span class="psx-section-meta">{html.escape(meta)}</span>' if meta else ""
    _render_html(
        f"""
        <div class="psx-section-hdr">
            <div class="psx-section-title">{html.escape(title)}</div>
            {meta_html}
        </div>
        """
    )


def render_hero(
    model_class: str,
    n_features: int,
    n_trees: int | None,
    threshold: float,
    *,
    version_tag: str | None = None,
) -> None:
    tree_txt = f"{n_trees} Trees" if n_trees is not None else "Ensemble"
    thr_txt = f"{threshold:.3f}" if threshold >= 0.01 else f"{threshold:.2e}"
    ver_prefix = f"{version_tag.upper()} &middot; " if version_tag else ""
    shield_svg = (
        '<svg width="44" height="44" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<defs>'
        '<linearGradient id="psxGrad" x1="6" y1="4" x2="42" y2="44" gradientUnits="userSpaceOnUse">'
        '<stop stop-color="#00E5FF"/>'
        '<stop offset="1" stop-color="#10B981"/>'
        '</linearGradient>'
        '</defs>'
        '<path d="M24 4L8 10.5V22.5C8 33.1 14.8 41.9 24 44.5C33.2 41.9 40 33.1 40 22.5V10.5L24 4Z" '
        'fill="rgba(0,229,255,0.12)" stroke="url(#psxGrad)" stroke-width="2.6"/>'
        '<path d="M17.5 24.5L22 29L31.5 18.5" stroke="#00E5FF" stroke-width="2.8" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )
    _render_html(
        f"""
        <div class="psx-hero">
            <div class="psx-brand">
                {shield_svg}
                <div>
                    <h1 class="psx-logo-title">{html.escape(APP_NAME)}</h1>
                    <p class="psx-subtitle">{html.escape(APP_TAGLINE)}</p>
                </div>
            </div>
            <div class="psx-hero-right">
                <div class="psx-model-chip">
                    <span class="psx-dot"></span>
                    <span>{ver_prefix}{html.escape(model_class)} &middot; {n_features} feat &middot; {html.escape(tree_txt)} &middot; thr {thr_txt}</span>
                </div>
            </div>
        </div>
        """
    )


def render_kpi_strip(stats: dict[str, Any], *, scope_label: str | None = None) -> None:
    total = int(stats.get("total", 0))
    legit = int(stats.get("legitimate", 0))
    phish = int(stats.get("phishing", 0))
    unable = int(stats.get("unable_to_assess", 0))
    not_found = int(stats.get("website_not_found", 0))
    assessed = int(stats.get("assessed_total", legit + phish))
    avg_avail = stats.get("avg_risk_available", assessed > 0)
    avg_txt = (
        f"{stats.get('avg_risk', 0.0):.1f}<span style='font-size:0.82rem;color:#64748b;'>/100</span>"
        if avg_avail
        else "N/A"
    )
    header_html = (
        f'<div style="font-size:0.71rem;letter-spacing:0.07em;text-transform:uppercase;'
        f'color:#7ceeff;margin:0.55rem 0 0.15rem 0;font-weight:700;">{html.escape(scope_label)}</div>'
        if scope_label
        else ""
    )
    _render_html(
        f"""
        {header_html}
        <div class="psx-kpi-grid">
            <div class="psx-kpi" style="--kpi-accent:#00e5ff;">
                <div class="psx-kpi-label">Total Scans</div>
                <div class="psx-kpi-value" style="color:#00e5ff;">{total}</div>
                <div class="psx-kpi-sub">{assessed} binary assessed</div>
            </div>
            <div class="psx-kpi" style="--kpi-accent:#10b981;">
                <div class="psx-kpi-label">Legitimate</div>
                <div class="psx-kpi-value" style="color:#10b981;">{legit}</div>
                <div class="psx-kpi-sub">{f'{100*legit/assessed:.0f}% of assessed' if assessed else 'No assessed scans'}</div>
            </div>
            <div class="psx-kpi" style="--kpi-accent:#ef4444;">
                <div class="psx-kpi-label">Phishing</div>
                <div class="psx-kpi-value" style="color:#ef4444;">{phish}</div>
                <div class="psx-kpi-sub">{f'{100*phish/assessed:.0f}% of assessed' if assessed else 'No assessed scans'}</div>
            </div>
            <div class="psx-kpi" style="--kpi-accent:#f59e0b;">
                <div class="psx-kpi-label">Unable to Assess</div>
                <div class="psx-kpi-value" style="color:#f59e0b;">{unable}</div>
                <div class="psx-kpi-sub">Excluded from avg risk</div>
            </div>
            <div class="psx-kpi" style="--kpi-accent:#c084fc;">
                <div class="psx-kpi-label">Website Not Found</div>
                <div class="psx-kpi-value" style="color:#c084fc;">{not_found}</div>
                <div class="psx-kpi-sub">DNS NXDOMAIN &middot; N/A</div>
            </div>
            <div class="psx-kpi" style="--kpi-accent:#64748b;">
                <div class="psx-kpi-label">Avg Risk (Assessed)</div>
                <div class="psx-kpi-value" style="color:#cbd5e1;">{avg_txt}</div>
                <div class="psx-kpi-sub">Threshold boundary = 50</div>
            </div>
        </div>
        """
    )


def render_verdict_banner(url: str, assessment: RiskAssessment, fetch_status: str) -> None:
    if assessment.verdict == "Website Not Found":
        css_cls = "psx-verdict-notfound"
        icon = "🔎"
        title_color = "#d8b4fe"
        kicker = "DOMAIN NOT FOUND"
        label_text = "WEBSITE NOT FOUND"
        risk_pill = (
            '<span class="psx-badge" style="background:rgba(168,85,247,0.18);'
            'color:#e9d5ff;border:1px solid rgba(192,132,252,0.52);">'
            'Not Found &middot; Risk N/A'
            '</span>'
        )
    elif assessment.verdict == "Unable to Assess":
        css_cls = "psx-verdict-unable"
        icon = "⚠️"
        title_color = "#fbbf24"
        kicker = "INCONCLUSIVE SCAN"
        label_text = "UNABLE TO ASSESS"
        risk_pill = (
            '<span class="psx-badge psx-badge-partial">'
            'Inconclusive &middot; Risk N/A'
            '</span>'
        )
    elif assessment.verdict == "Phishing":
        css_cls = "psx-verdict-phish"
        icon = "🚨"
        title_color = "#ff6b6b"
        kicker = "THREAT DETECTED"
        label_text = "PHISHING DETECTED"
        risk_pill = (
            f'<span class="psx-badge" style="background:{assessment.risk_color}22;'
            f'color:{assessment.risk_color};border:1px solid {assessment.risk_color}88;">'
            f'{html.escape(assessment.risk_level)} Risk &middot; {assessment.risk_score:.1f}/100'
            f'</span>'
        )
    else:
        css_cls = "psx-verdict-legit"
        icon = "🛡️"
        title_color = "#34d399"
        kicker = "VERIFIED ASSESSMENT"
        label_text = "LEGITIMATE WEBSITE"
        risk_pill = (
            f'<span class="psx-badge" style="background:{assessment.risk_color}22;'
            f'color:{assessment.risk_color};border:1px solid {assessment.risk_color}88;">'
            f'{html.escape(assessment.risk_level)} Risk &middot; {assessment.risk_score:.1f}/100'
            f'</span>'
        )

    if assessment.is_partial_scan:
        badge_html = (
            f'<span class="psx-badge psx-badge-partial">'
            f'&#9888; {assessment.extracted_count}/{assessment.total_features} Features ({assessment.completeness_pct:.0f}%)'
            f'</span>'
        )
    else:
        badge_html = (
            f'<span class="psx-badge psx-badge-full">'
            f'&#10003; Complete &middot; {assessment.extracted_count}/{assessment.total_features} Features'
            f'</span>'
        )

    status_chip = (
        f'<span class="psx-badge" style="background:rgba(15,23,42,0.65);color:#cbd5e1;'
        f'border:1px solid rgba(148,163,184,0.28);font-family:\'JetBrains Mono\',monospace;">'
        f'{html.escape(fetch_status.upper())}'
        f'</span>'
    )

    safe_url = html.escape(url)
    _render_html(
        f"""
        <div class="psx-verdict {css_cls}">
            <div style="min-width:220px;flex:1;">
                <div class="psx-verdict-kicker" style="color:{title_color};">{kicker}</div>
                <p class="psx-verdict-title" style="color:{title_color};">{icon} {label_text}</p>
                <div class="psx-verdict-url">{safe_url}</div>
            </div>
            <div style="display:flex;gap:0.5rem;flex-wrap:wrap;align-items:center;">
                {risk_pill}
                {badge_html}
                {status_chip}
            </div>
        </div>
        """
    )


def render_explanation_callout(title: str, text: str, accent: str = "#00e5ff") -> None:
    _render_html(
        f"""
        <div class="psx-callout" style="--callout-accent:{accent};">
            <div class="psx-callout-label">{html.escape(title)}</div>
            <div class="psx-callout-text">{html.escape(text)}</div>
        </div>
        """
    )


def render_probability_split_bar(
    legit_prob: float | None,
    phish_prob: float | None,
    threshold: float,
    *,
    unavailable_note: str | None = None,
) -> None:
    if legit_prob is None or phish_prob is None:
        note_text = unavailable_note or (
            "Not scored — binary ML inference was skipped because required webpage features were unavailable."
        )
        _render_html(
            f"""
            <div class="psx-prob-card">
                <div class="psx-mini-label">Model Probability Split</div>
                <div style="font-size:0.84rem;color:#94a3b8;margin-top:0.3rem;">
                    {html.escape(note_text)}
                </div>
            </div>
            """
        )
        return

    l_pct = max(0.0, min(100.0, float(legit_prob) * 100.0))
    p_pct = max(0.0, min(100.0, float(phish_prob) * 100.0))
    thr_txt = f"{threshold:.3f}" if threshold >= 0.01 else f"{threshold:.2e}"
    _render_html(
        f"""
        <div class="psx-prob-card">
            <div class="psx-prob-head">
                <span class="psx-mini-label">Class Probability Distribution</span>
                <span class="psx-section-meta">Decision threshold: {thr_txt}</span>
            </div>
            <div class="psx-prob-track">
                <div class="psx-prob-legit" style="width:{l_pct:.2f}%;"></div>
                <div class="psx-prob-phish" style="width:{p_pct:.2f}%;"></div>
            </div>
            <div class="psx-prob-legend">
                <span style="color:#34d399;">&#9679; Legitimate P(y=0): {l_pct:.4f}%</span>
                <span style="color:#f87171;">&#9679; Phishing P(y=1): {p_pct:.4f}%</span>
            </div>
        </div>
        """
    )


def render_summary_pills(pills: list[tuple[str, str, str]]) -> None:
    """Render compact horizontal pill badges: [(label, value, hex_color), ...]."""
    inner = "".join(
        f'<span class="psx-pill-stat">{html.escape(lbl)} <strong style="color:{col};">{html.escape(val)}</strong></span>'
        for lbl, val, col in pills
    )
    _render_html(f'<div class="psx-summary-pills">{inner}</div>')


def render_version_stats_grid(by_ver: dict[str, dict[str, Any]]) -> None:
    """Render equal-height 5-version scan history summary grid."""
    items = [
        ("v3", "Model V3", "#a78bfa"),
        ("v2.1", "Model V2.1", "#00e5ff"),
        ("v2", "Model V2", "#10b981"),
        ("v1", "Model V1", "#f59e0b"),
        ("all", "All Versions", "#38bdf8"),
    ]
    cards = []
    for key, title, accent in items:
        s = by_ver.get(key, {})
        tot = int(s.get("total", 0))
        lg = int(s.get("legitimate", 0))
        ph = int(s.get("phishing", 0))
        un = int(s.get("unable_to_assess", 0))
        nf = int(s.get("website_not_found", 0))
        cards.append(
            f'<div class="psx-ver-card" style="--ver-accent:{accent};">'
            f'<div class="psx-ver-head">'
            f'<span class="psx-ver-name">{html.escape(title)}</span>'
            f'<span class="psx-ver-total" style="color:{accent};">{tot}</span>'
            f'</div>'
            f'<div class="psx-ver-pills">'
            f'<span class="psx-mini-pill" style="background:rgba(16,185,129,0.14);color:#6ee7b7;border-color:rgba(16,185,129,0.28);">{lg} L</span>'
            f'<span class="psx-mini-pill" style="background:rgba(239,68,68,0.14);color:#fca5a5;border-color:rgba(239,68,68,0.28);">{ph} P</span>'
            f'<span class="psx-mini-pill" style="background:rgba(245,158,11,0.14);color:#fcd34d;border-color:rgba(245,158,11,0.28);">{un} U</span>'
            f'<span class="psx-mini-pill" style="background:rgba(168,85,247,0.16);color:#e9d5ff;border-color:rgba(192,132,252,0.32);">{nf} NF</span>'
            f'</div>'
            f'</div>'
        )
    _render_html(f'<div class="psx-ver-grid">{"".join(cards)}</div>')


def render_model_meta_grid(items: list[tuple[str, str, str]]) -> None:
    """Render equal-height 4-card metadata strip: [(label, value, color), ...]."""
    cards = "".join(
        f'<div class="psx-card" style="margin-bottom:0;">'
        f'<div class="psx-mini-label">{html.escape(lbl)}</div>'
        f'<div class="psx-mini-val" style="color:{col};">{html.escape(val)}</div>'
        f'</div>'
        for lbl, val, col in items
    )
    _render_html(f'<div class="psx-meta-grid">{cards}</div>')


def render_model_spec_card(rows: list[tuple[str, str]]) -> None:
    """Render clean two-column artifact/runtime spec card."""
    items = "".join(
        f'<div class="psx-spec-item">'
        f'<span class="psx-spec-k">{html.escape(k)}</span>'
        f'<span class="psx-spec-v">{html.escape(v)}</span>'
        f'</div>'
        for k, v in rows
    )
    _render_html(f'<div class="psx-spec-card">{items}</div>')


def render_confusion_matrix_grid(entries: list[tuple[str, dict[str, int], str]]) -> None:
    """Render equal-height confusion matrix cards: [(title, cm_dict, note), ...]."""
    cards = []
    for title, cm, note in entries:
        cards.append(
            f'<div class="psx-cm-card">'
            f'<div class="psx-cm-title">{html.escape(title)}</div>'
            f'<div class="psx-cm-vals">'
            f'<span style="color:#6ee7b7;">TN {cm["tn"]:,}</span>'
            f'<span style="color:#fca5a5;">FP {cm["fp"]:,}</span>'
            f'<span style="color:#fcd34d;">FN {cm["fn"]:,}</span>'
            f'<span style="color:#7ceeff;">TP {cm["tp"]:,}</span>'
            f'</div>'
            f'<div style="font-size:0.68rem;color:#64748b;margin-top:0.28rem;">{html.escape(note)}</div>'
            f'</div>'
        )
    _render_html(f'<div class="psx-cm-grid">{"".join(cards)}</div>')


def build_risk_gauge(risk_score: float, risk_color: str, risk_level: str) -> go.Figure:
    """Create a dark cybersecurity Plotly gauge anchored at decision boundary 50."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            number={"suffix": " / 100", "font": {"color": "#f1f5f9", "size": 32, "family": "JetBrains Mono"}},
            title={
                "text": (
                    f"<b>{risk_level.upper()} RISK</b><br>"
                    "<span style='font-size:11px;color:#8aa0bd;'>Threshold boundary = 50</span>"
                ),
                "font": {"color": risk_color, "size": 14},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#64748b",
                    "tickvals": [0, 30, 50, 70, 85, 100],
                    "tickfont": {"color": "#94a3b8", "size": 11},
                },
                "bar": {"color": risk_color, "thickness": 0.28},
                "bgcolor": "rgba(15, 23, 42, 0.85)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.20)",
                "steps": [
                    {"range": [0, 30], "color": "rgba(16, 185, 129, 0.20)"},
                    {"range": [30, 50], "color": "rgba(56, 189, 248, 0.20)"},
                    {"range": [50, 70], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [70, 85], "color": "rgba(249, 115, 22, 0.24)"},
                    {"range": [85, 100], "color": "rgba(239, 68, 68, 0.26)"},
                ],
                "threshold": {
                    "line": {"color": "#ffffff", "width": 3},
                    "thickness": 0.82,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(12,21,36,0.75)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=265,
        margin=dict(l=30, r=34, t=54, b=14),
        font={"family": "Inter, sans-serif"},
    )
    return fig


def build_feature_importance_chart(
    importances: dict[str, float],
    *,
    top_n: int = 20,
    title: str = "Top Features by LightGBM Gain",
    current_values: dict[str, Any] | None = None,
) -> go.Figure:
    """Horizontal bar chart of saved LightGBM feature importances (gain)."""
    items = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:top_n]
    items.reverse()
    names = [k for k, _ in items]
    vals = [v for _, v in items]

    hover_text = []
    for name, gain in items:
        if current_values is not None and name in current_values:
            cv = current_values[name]
            cv_str = "N/A (not fetched)" if _is_missing(cv) else f"{cv}"
            hover_text.append(f"<b>{name}</b><br>Gain: {gain:,.2f}<br>Site Value: {cv_str}")
        else:
            hover_text.append(f"<b>{name}</b><br>Gain: {gain:,.2f}")

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(
                color=vals,
                colorscale=[[0, "#0ea5e9"], [0.55, "#00e5ff"], [1, "#10b981"]],
                line=dict(width=0),
            ),
            hovertext=hover_text,
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color="#e6edf7", size=14)),
        paper_bgcolor="rgba(12,21,36,0.70)",
        plot_bgcolor="rgba(6,11,20,0.45)",
        height=max(320, 25 * len(items) + 74),
        margin=dict(l=14, r=22, t=46, b=34),
        xaxis=dict(
            title=dict(text="Total Gain (log scale)", font=dict(color="#94a3b8", size=11)),
            type="log",
            gridcolor="rgba(148,163,184,0.12)",
            tickfont=dict(color="#94a3b8", size=11),
        ),
        yaxis=dict(
            tickfont=dict(color="#dbeafe", size=11, family="JetBrains Mono"),
        ),
        font={"family": "Inter, sans-serif"},
    )
    return fig


def build_local_contributions_chart(
    contributions: list[tuple[str, float, Any]],
    *,
    top_n: int = 12,
) -> go.Figure:
    """Diverging horizontal bar chart of per-scan LightGBM log-odds contributions."""
    top = [item for item in contributions if abs(item[1]) > 1e-6][:top_n]
    top.reverse()
    names = [name for name, _, _ in top]
    vals = [c for _, c, _ in top]
    colors = ["#ef4444" if c > 0 else "#10b981" for c in vals]
    hover = []
    for name, c, raw in top:
        raw_str = "N/A (not fetched)" if _is_missing(raw) else f"{raw}"
        direction = "Toward Phishing (+)" if c > 0 else "Toward Legitimate (−)"
        hover.append(f"<b>{name}</b><br>Value: {raw_str}<br>Contribution: {c:+.3f} logit<br>{direction}")

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(color=colors),
            hovertext=hover,
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#64748b", line_width=1.5)
    fig.update_layout(
        title=dict(
            text="Why the Model Decided This — Per-Feature Log-Odds Contributions",
            font=dict(color="#e6edf7", size=14),
        ),
        paper_bgcolor="rgba(12,21,36,0.70)",
        plot_bgcolor="rgba(6,11,20,0.45)",
        height=max(320, 25 * len(top) + 78),
        margin=dict(l=14, r=22, t=48, b=36),
        xaxis=dict(
            title=dict(
                text="← Legitimate (−)  |  Contribution (Log-Odds)  |  Phishing (+) →",
                font=dict(color="#94a3b8", size=11),
            ),
            gridcolor="rgba(148,163,184,0.12)",
            tickfont=dict(color="#94a3b8", size=11),
            zeroline=False,
        ),
        yaxis=dict(tickfont=dict(color="#dbeafe", size=11, family="JetBrains Mono")),
        font={"family": "Inter, sans-serif"},
    )
    return fig


def build_history_chart(
    records: list[dict[str, Any]],
    *,
    version_label: str = "All Versions",
) -> go.Figure:
    """Plot risk score timeline for filtered scan records (separating Unable to Assess and Website Not Found)."""
    chronological = list(reversed(records[:50]))
    assessed = [r for r in chronological if r["verdict"] in ("Legitimate", "Phishing") and r.get("risk_score") is not None]
    not_found = [r for r in chronological if r["verdict"] == "Website Not Found"]
    inconclusive = [
        r for r in chronological
        if r["verdict"] == "Unable to Assess"
        or (r["verdict"] not in ("Legitimate", "Phishing", "Website Not Found") and r.get("risk_score") is None)
    ]

    fig = go.Figure()
    if assessed:
        labels = [f"#{r['id']}" for r in assessed]
        scores = [float(r["risk_score"]) for r in assessed]
        colors = ["#ef4444" if r["verdict"] == "Phishing" else "#10b981" for r in assessed]
        hover = [
            f"<b>{html.escape(r['url'])}</b><br>"
            f"Model: {str(r.get('model_version', 'unknown')).upper()}<br>"
            f"Verdict: {r['verdict']}<br>"
            f"Risk Score: {float(r['risk_score']):.1f}/100 ({r['risk_level']})<br>"
            f"Phishing Prob: {float(r['phishing_probability']):.3e}<br>"
            f"Scanned: {r['scanned_at']}"
            for r in assessed
        ]
        fig.add_trace(
            go.Bar(
                name="Assessed Scans",
                x=labels,
                y=scores,
                marker_color=colors,
                hovertext=hover,
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )

    if inconclusive:
        u_labels = [f"#{r['id']}" for r in inconclusive]
        u_hover = [
            f"<b>{html.escape(r['url'])}</b><br>"
            f"Model: {str(r.get('model_version', 'unknown')).upper()}<br>"
            f"Verdict: Unable to Assess<br>"
            f"Risk Score: N/A (not scored)<br>"
            f"Fetch: {r.get('fetch_status', 'unknown')} ({r.get('extracted_count')}/{r.get('total_features')} features)<br>"
            f"Scanned: {r['scanned_at']}"
            for r in inconclusive
        ]
        fig.add_trace(
            go.Scatter(
                name="Unable to Assess (N/A)",
                x=u_labels,
                y=[3.0] * len(inconclusive),
                mode="markers",
                marker=dict(color="#f59e0b", symbol="diamond", size=12, line=dict(color="#fef3c7", width=1)),
                hovertext=u_hover,
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )

    if not_found:
        nf_labels = [f"#{r['id']}" for r in not_found]
        nf_hover = [
            f"<b>{html.escape(r['url'])}</b><br>"
            f"Model: {str(r.get('model_version', 'unknown')).upper()}<br>"
            f"Verdict: Website Not Found<br>"
            f"Risk Score: N/A (domain not found)<br>"
            f"Fetch: {r.get('fetch_status', 'nxdomain')} ({r.get('extracted_count')}/{r.get('total_features')} features)<br>"
            f"Scanned: {r['scanned_at']}"
            for r in not_found
        ]
        fig.add_trace(
            go.Scatter(
                name="Website Not Found (N/A)",
                x=nf_labels,
                y=[3.0] * len(not_found),
                mode="markers",
                marker=dict(color="#c084fc", symbol="x", size=12, line=dict(color="#f3e8ff", width=1.2)),
                hovertext=nf_hover,
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )

    fig.add_hline(
        y=50,
        line_dash="dash",
        line_color="#f8fafc",
        annotation_text="Threshold (50)",
        annotation_font_color="#cbd5e1",
        annotation_position="top left",
    )
    fig.update_layout(
        title=dict(
            text=f"Recent Scan Risk Scores — {version_label} ({len(chronological)} shown)",
            font=dict(color="#e6edf7", size=14),
        ),
        showlegend=True,
        paper_bgcolor="rgba(12,21,36,0.70)",
        plot_bgcolor="rgba(6,11,20,0.45)",
        height=290,
        margin=dict(l=18, r=18, t=46, b=34),
        yaxis=dict(range=[0, 105], title="Risk Score", gridcolor="rgba(148,163,184,0.12)", tickfont=dict(color="#94a3b8")),
        xaxis=dict(title="Scan ID", tickfont=dict(color="#94a3b8", family="JetBrains Mono")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(color="#cbd5e1", size=11)),
        font={"family": "Inter, sans-serif"},
    )
    return fig


def render_signal_cards(items: list[dict[str, str]], empty_text: str) -> None:
    if not items:
        _render_html(
            f'<div class="psx-signal" style="border-left-color:rgba(148,163,184,0.28);color:#8aa0bd;font-size:0.82rem;">'
            f'{html.escape(empty_text)}</div>'
        )
        return
    for item in items:
        sev = item.get("severity", "low")
        sev_key = sev if sev in ("high", "medium", "low", "positive") else "low"
        sev_label = "MED" if sev_key == "medium" else ("TRUST" if sev_key == "positive" else sev_key.upper())
        _render_html(
            f"""
            <div class="psx-signal psx-signal-{html.escape(sev_key)}">
                <div class="psx-signal-top">
                    <span class="psx-sev-tag psx-sev-{html.escape(sev_key)}">{sev_label}</span>
                    <span class="psx-signal-title">{html.escape(item['title'])}</span>
                </div>
                <div class="psx-signal-detail">{html.escape(item['detail'])}</div>
            </div>
            """
        )


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return False


def feature_category(name: str) -> str:
    if name in _V3_COMPROMISE_FEATURES:
        return "Compromise & Risk"
    if name in _V3_EXTRA_ENGINEERED_FEATURES or name in ENGINEERED_FEATURES:
        return "Engineered"
    if name in URL_LEXICAL_FEATURES:
        return "URL & Lexical"
    if name in HTML_CONTENT_FEATURES:
        return "HTML & Content"
    return "Other"


def build_features_table(
    features: dict[str, Any],
    ordered_features: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(ordered_features, 1):
        val = features.get(name)
        missing = _is_missing(val)
        if missing:
            display_val = "N/A"
            status = "Unavailable"
        elif isinstance(val, float):
            display_val = f"{val:.6g}"
            status = "Extracted"
        else:
            display_val = str(val)
            status = "Extracted"
        rows.append(
            {
                "#": idx,
                "Feature": name,
                "Category": feature_category(name),
                "Value": display_val,
                "Status": status,
                "Description": FEATURE_DESCRIPTIONS.get(name, ""),
            }
        )
    return pd.DataFrame(rows)


def render_stat_tile(label: str, value: str, color: str = "#f1f5f9") -> None:
    _render_html(
        f"""
        <div class="psx-card">
            <div class="psx-mini-label">{html.escape(label)}</div>
            <div class="psx-mini-val" style="color:{color};">{html.escape(value)}</div>
        </div>
        """
    )


def render_incomplete_guidance_card(guidance: dict[str, Any], fetch_status: str, http_status: int | None) -> None:
    """Render unmistakable safety guidance, exact failure reason, and non-verdict URL/TLS advisories."""
    status_display = f"{fetch_status.upper()} (HTTP {http_status})" if http_status is not None else fetch_status.upper()
    advisories = guidance.get("advisories") or []
    adv_items_html = []
    for adv in advisories:
        sev = adv.get("severity", "medium")
        if sev == "high":
            border_col, bg_col, badge_bg, badge_col, badge_txt = (
                "#ef4444", "rgba(127,29,29,0.28)", "rgba(239,68,68,0.22)", "#fca5a5", "HIGH ADVISORY"
            )
        else:
            border_col, bg_col, badge_bg, badge_col, badge_txt = (
                "#f59e0b", "rgba(120,53,15,0.26)", "rgba(245,158,11,0.22)", "#fcd34d", "ADVISORY"
            )
        adv_items_html.append(
            f'<div style="margin-top:0.5rem;padding:0.52rem 0.72rem;border-radius:8px;'
            f'background:{bg_col};border:1px solid {border_col}66;border-left:3px solid {border_col};">'
            f'<div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;">'
            f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:0.63rem;font-weight:700;'
            f'padding:0.08rem 0.4rem;border-radius:4px;background:{badge_bg};color:{badge_col};">{badge_txt}</span>'
            f'<span style="font-size:0.83rem;font-weight:700;color:#f8fafc;">{html.escape(str(adv.get("title", "")))}</span>'
            f'</div>'
            f'<div style="font-size:0.78rem;color:#e2e8f0;margin-top:0.2rem;line-height:1.38;">'
            f'{html.escape(str(adv.get("detail", "")))}</div>'
            f'</div>'
        )
    adv_html = (
        f'<div style="margin-top:0.55rem;">'
        f'<div style="font-size:0.68rem;font-weight:700;text-transform:uppercase;letter-spacing:0.07em;color:#fca5a5;">'
        f'Pre-Failure Signals (Non-Verdict &middot; Scan Remains Unable to Assess)</div>'
        f'{"".join(adv_items_html)}</div>'
        if adv_items_html
        else ""
    )
    page_avail_note = guidance.get("page_availability_note")
    avail_html = (
        f'<div style="margin-top:0.45rem;padding:0.42rem 0.68rem;border-radius:8px;'
        f'background:rgba(14,116,144,0.22);border:1px solid rgba(56,189,248,0.42);'
        f'border-left:3px solid #38bdf8;font-size:0.81rem;color:#bae6fd;line-height:1.38;">'
        f'<strong>Page Availability:</strong> {html.escape(str(page_avail_note))}</div>'
        if page_avail_note
        else ""
    )
    missing_crit = guidance.get("missing_critical") or []
    crit_html = (
        f'<div style="margin-top:0.5rem;font-size:0.8rem;color:#fcd34d;">'
        f'<strong>Missing critical features ({len(missing_crit)}):</strong> '
        f'{html.escape(", ".join(missing_crit))}</div>'
        if missing_crit
        else ""
    )
    _render_html(
        f"""
        <div class="psx-card" style="border:1px solid rgba(245,158,11,0.52);border-left:4px solid #f59e0b;background:rgba(120,53,15,0.18);">
            <div class="psx-mini-label" style="color:#fbbf24;">Important Safety Guidance &middot; {html.escape(status_display)}</div>
            <div style="font-size:0.93rem;font-weight:700;color:#fef3c7;margin-top:0.32rem;line-height:1.38;">
                {html.escape(guidance["safety_warning"])}
            </div>
            {avail_html}
            {adv_html}
            <div style="font-size:0.83rem;color:#e2e8f0;margin-top:0.5rem;line-height:1.42;">
                <strong>Reason scan could not complete:</strong> {html.escape(guidance["exact_reason"])}
            </div>
            <div style="font-size:0.81rem;color:#cbd5e1;margin-top:0.35rem;line-height:1.42;">
                <strong>Recommended next step:</strong> {html.escape(guidance["action_tip"])}
            </div>
            {crit_html}
        </div>
        """
    )


def render_ensemble_breakdown_card(breakdown: dict[str, Any]) -> None:
    """Render SoftVoteEnsemble member probabilities and TreeSHAP divergence notice."""
    diverges = bool(breakdown.get("treeshap_diverges") or breakdown.get("treeshap_cal_diverges"))
    members_disagree = bool(breakdown.get("members_disagree"))
    ens_verdict = str(breakdown.get("ensemble_verdict", ""))
    ens_cal_pct = float(breakdown.get("ensemble_calibrated_prob", 0.0)) * 100.0
    ens_raw_pct = float(breakdown.get("ensemble_raw_prob", 0.0)) * 100.0
    thr_pct = float(breakdown.get("threshold", 0.5397)) * 100.0
    exp_name = str(breakdown.get("explained_member", "lgbm")).upper()
    exp_raw_pct = float(breakdown.get("explained_raw_prob", 0.0)) * 100.0
    exp_cal_pct = float(breakdown.get("explained_cal_prob", 0.0)) * 100.0

    pills_html = []
    for m in breakdown.get("members", []):
        m_name = str(m["name"]).upper()
        m_w = int(round(float(m["weight"]) * 100))
        m_p = float(m["raw_prob"]) * 100.0
        m_col = "#fca5a5" if m["raw_class"] == 1 else "#6ee7b7"
        m_bg = "rgba(239,68,68,0.14)" if m["raw_class"] == 1 else "rgba(16,185,129,0.14)"
        m_bd = "rgba(239,68,68,0.34)" if m["raw_class"] == 1 else "rgba(16,185,129,0.30)"
        pills_html.append(
            f'<span class="psx-mini-pill" style="background:{m_bg};color:{m_col};border-color:{m_bd};padding:0.2rem 0.52rem;">'
            f'{html.escape(m_name)} ({m_w}%): {m_p:.2f}%</span>'
        )
    pills_html.append(
        f'<span class="psx-mini-pill" style="background:rgba(0,229,255,0.12);color:#9ef3ff;border-color:rgba(0,229,255,0.32);padding:0.2rem 0.52rem;">'
        f'Ensemble Raw: {ens_raw_pct:.2f}% &rarr; Cal: {ens_cal_pct:.2f}%</span>'
    )

    if diverges:
        border_col = "#f59e0b"
        bg_col = "rgba(120,53,15,0.22)"
        label_col = "#fbbf24"
        label_txt = f"TreeSHAP vs. Ensemble Divergence Notice ({exp_name} Differs from Final Verdict)"
        exp_raw_side = "Phishing" if breakdown.get("explained_raw_class") == 1 else "Legitimate"
        exp_cal_side = "Phishing" if breakdown.get("explained_cal_class") == 1 else "Legitimate"
        note_txt = (
            f"The TreeSHAP chart below explains only the {exp_name} sub-model "
            f"(raw {exp_raw_pct:.2f}% -> {exp_raw_side} at 50%; calibrated {exp_cal_pct:.2f}% -> {exp_cal_side} at {thr_pct:.2f}%), "
            f"which diverges from the final 3-model isotonic SoftVoteEnsemble verdict "
            f"({ens_verdict}, calibrated {ens_cal_pct:.2f}% vs. {thr_pct:.2f}% threshold). "
            "Always treat the ensemble verdict as authoritative."
        )
    elif members_disagree:
        border_col = "#38bdf8"
        bg_col = "rgba(14,116,144,0.18)"
        label_col = "#7dd3fc"
        label_txt = f"Mixed Sub-Model Vote · TreeSHAP Matches Final Verdict ({exp_name})"
        note_txt = (
            f"At least one non-TreeSHAP ensemble member differed at raw 50%, while {exp_name} "
            f"({exp_raw_pct:.2f}%) aligned with the final {ens_verdict} ensemble verdict "
            f"(calibrated {ens_cal_pct:.2f}% vs. {thr_pct:.2f}% threshold)."
        )
    else:
        border_col = "#10b981"
        bg_col = "rgba(6,78,59,0.16)"
        label_col = "#6ee7b7"
        label_txt = f"Sub-Models Aligned · TreeSHAP Explains {exp_name} Member"
        note_txt = (
            f"All 3 SoftVoteEnsemble members agree with the {ens_verdict} verdict at raw 50%. "
            f"TreeSHAP reflects the {exp_name} member (raw {exp_raw_pct:.2f}%); the final verdict uses the "
            f"calibrated ensemble probability ({ens_cal_pct:.2f}% vs. {thr_pct:.2f}% threshold)."
        )

    _render_html(
        f"""
        <div class="psx-callout" style="--callout-accent:{border_col};background:{bg_col};border-color:{border_col}66;">
            <div class="psx-callout-label" style="color:{label_col};">{html.escape(label_txt)}</div>
            <div class="psx-callout-text" style="margin-bottom:0.45rem;">{html.escape(note_txt)}</div>
            <div style="display:flex;flex-wrap:wrap;gap:0.4rem;">{"".join(pills_html)}</div>
        </div>
        """
    )


def render_not_found_guidance_card(guidance: dict[str, Any], fetch_status: str) -> None:
    """Render structured DNS NXDOMAIN explanation and neutral URL notes for Website Not Found scans."""
    brand_note = guidance.get("brand_note")
    brand_html = (
        f'<div style="margin-top:0.5rem;padding:0.45rem 0.65rem;border-radius:8px;'
        f'background:rgba(15,23,42,0.55);border:1px solid rgba(192,132,252,0.28);'
        f'font-size:0.8rem;color:#e9d5ff;line-height:1.4;">'
        f'{html.escape(brand_note)}</div>'
        if brand_note
        else ""
    )
    _render_html(
        f"""
        <div class="psx-card" style="border:1px solid rgba(192,132,252,0.52);border-left:4px solid #c084fc;background:rgba(88,28,135,0.20);">
            <div class="psx-mini-label" style="color:#d8b4fe;">Domain Resolution Notice &middot; {html.escape(fetch_status.upper())} (RCODE 3)</div>
            <div style="font-size:0.93rem;font-weight:700;color:#f3e8ff;margin-top:0.32rem;line-height:1.38;">
                {html.escape(guidance["safety_warning"])}
            </div>
            <div style="font-size:0.83rem;color:#e2e8f0;margin-top:0.5rem;line-height:1.42;">
                <strong>Reason:</strong> {html.escape(guidance["exact_reason"])}
            </div>
            <div style="font-size:0.81rem;color:#cbd5e1;margin-top:0.35rem;line-height:1.42;">
                <strong>Recommended next step:</strong> {html.escape(guidance["action_tip"])}
            </div>
            {brand_html}
        </div>
        """
    )
