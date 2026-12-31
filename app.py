"""PhishShield-X — Streamlit Cybersecurity Dashboard."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Callable, MutableMapping

import pandas as pd
import streamlit as st

from src.auth_session import (
    ADMIN_ENV_VAR,
    LEGACY_OWNER_ID,
    UserAccountManager,
    is_admin_passcode_configured,
    new_anonymous_owner_id,
    verify_admin_passcode,
)
from src.config import (
    APP_NAME,
    APP_TAGLINE,
    APP_VERSION,
    MODEL_PATH,
    MODEL_V2_1_PATH,
    MODEL_V2_PATH,
    MODEL_V3_PATH,
    V2_1_REPORT_PATH,
    V2_REPORT_PATH,
    V3_REPORT_PATH,
)
from src.feature_extractor import ExtractionResult, extract_live_features
from src.features_v2 import apply_v2_transforms_to_live_features
from src.features_v3 import apply_v3_transforms_to_live_features
from src.history_store import HistoryStore
from src.model_loader import (
    ModelBundleInfo,
    build_feature_frame,
    compute_ensemble_breakdown,
    compute_feature_contributions,
    load_model_bundle,
    predict_from_features,
)
from src.risk_assessment import (
    RiskAssessment,
    assess_risk,
    assess_unable_to_assess,
    assess_website_not_found,
    build_incomplete_guidance,
    build_inconclusive_url_advisories,
    build_not_found_guidance,
    evaluate_scan_readiness,
)
from src.ui_components import (
    build_feature_importance_chart,
    build_features_table,
    build_history_chart,
    build_local_contributions_chart,
    build_risk_gauge,
    inject_css,
    render_confusion_matrix_grid,
    render_ensemble_breakdown_card,
    render_explanation_callout,
    render_hero,
    render_incomplete_guidance_card,
    render_kpi_strip,
    render_model_meta_grid,
    render_model_spec_card,
    render_not_found_guidance_card,
    render_probability_split_bar,
    render_section_header,
    render_signal_cards,
    render_stat_tile,
    render_summary_pills,
    render_verdict_banner,
    render_version_stats_grid,
)


st.set_page_config(
    page_title=f"{APP_NAME} | Phishing Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading saved PhishShield-X pipeline...")
def get_model_bundle(model_key: str = "v3") -> ModelBundleInfo:
    if model_key == "v3" and MODEL_V3_PATH.is_file():
        return load_model_bundle(MODEL_V3_PATH)
    if model_key == "v2.1" and MODEL_V2_1_PATH.is_file():
        return load_model_bundle(MODEL_V2_1_PATH)
    if model_key == "v2" and MODEL_V2_PATH.is_file():
        return load_model_bundle(MODEL_V2_PATH)
    return load_model_bundle(MODEL_PATH)


@st.cache_resource
def get_report(path_str: str) -> dict[str, Any] | None:
    from pathlib import Path

    p = Path(path_str)
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


@st.cache_resource
def get_history_store() -> HistoryStore:
    return HistoryStore()


@st.cache_resource
def get_account_manager() -> UserAccountManager:
    return UserAccountManager(get_history_store().db_path)


def resolve_active_identity(
    state: MutableMapping[str, Any],
    acct_mgr: UserAccountManager | None = None,
) -> dict[str, Any]:
    """Return a unique, isolated identity for the active session (never a shared global counter)."""
    raw_tok = state.get("psx_session_token")
    if raw_tok and acct_mgr is not None:
        user = acct_mgr.resolve_session(str(raw_tok))
        if user is not None:
            return {
                "owner_id": user["user_id"],
                "username": user["username"],
                "display_label": f"@{user['username']}",
                "is_authenticated": True,
                "is_admin": bool(state.get("psx_is_admin", False)),
            }
        # Expired or revoked token — fall back to a fresh anonymous session ID
        state.pop("psx_session_token", None)
    anon_id = state.get("psx_anon_owner_id")
    if not anon_id or not str(anon_id).startswith("anon_"):
        anon_id = new_anonymous_owner_id()
        state["psx_anon_owner_id"] = anon_id
    return {
        "owner_id": str(anon_id),
        "username": None,
        "display_label": f"Guest ({str(anon_id)[5:11]})",
        "is_authenticated": False,
        "is_admin": bool(state.get("psx_is_admin", False)),
    }


def resolve_history_scope(
    state: MutableMapping[str, Any],
    identity: dict[str, Any],
) -> tuple[str | None, str, bool]:
    """Return (owner_id_filter, scope_label, is_admin_archive_view).

    Non-admin sessions are ALWAYS strictly locked to their own owner_id.
    """
    if not identity.get("is_admin"):
        state["psx_admin_scope"] = "personal"
        return identity["owner_id"], f"Personal Session ({identity['display_label']})", False
    scope = str(state.get("psx_admin_scope", "personal"))
    if scope == "legacy":
        return LEGACY_OWNER_ID, "Admin View · Legacy Pre-Isolation Archive", True
    if scope == "all":
        return None, "Admin View · All Users & Legacy Archive", True
    return identity["owner_id"], f"Admin Personal ({identity['display_label']})", False


def _format_prob(prob: float) -> str:
    if prob >= 0.001:
        return f"{prob * 100:.4f}% ({prob:.4e})"
    return f"{prob * 100:.6f}% ({prob:.3e})"


def _norm_compare_url(url: str | None) -> str:
    return (url or "").strip().rstrip("/").lower()


def _url_matches_committed_scan(candidate_url: str | None, state: MutableMapping[str, Any]) -> bool:
    cand = _norm_compare_url(candidate_url)
    if not cand:
        return False
    prev_raw = _norm_compare_url(state.get("last_submitted_url"))
    prev_norm = _norm_compare_url(state.get("last_scan_url"))
    return cand in {prev_raw, prev_norm} - {""}


def _set_sample_url(url: str) -> None:
    st.session_state["url_input"] = url
    reset_active_scan_state(st.session_state)


def _on_url_input_change() -> None:
    new_url = st.session_state.get("url_input", "")
    if not _url_matches_committed_scan(new_url, st.session_state):
        reset_active_scan_state(st.session_state)


def is_scan_display_ready(state: MutableMapping[str, Any], active_model_version: str) -> bool:
    """Return True only when a completed scan matches the active sequence and model version."""
    if bool(state.get("scan_in_progress", False)):
        return False
    active_seq = int(state.get("active_scan_seq", 0))
    committed_seq = state.get("last_committed_seq")
    if committed_seq is None or int(committed_seq) != active_seq:
        return False
    last_model = state.get("last_scan_model")
    if last_model is not None and last_model != active_model_version:
        return False
    return True


def _sanitize_export_features(features: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for k, v in features.items():
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            clean[k] = None
        else:
            clean[k] = v
    return clean


_ACTIVE_SCAN_STATE_KEYS = (
    "last_extraction",
    "last_assessment",
    "last_contribs",
    "last_base_logit",
    "last_scan_error",
    "last_scan_url",
    "last_submitted_url",
    "last_scan_model",
    "last_committed_seq",
    "pending_retry_toast",
)
_FEATURE_FILTER_KEY_PREFIXES = ("feat_cat_filter", "feat_status_filter", "feat_search")


def reset_active_scan_state(
    state: MutableMapping[str, Any],
    *,
    new_url: str | None = None,
    model_version: str | None = None,
    scan_in_progress: bool = False,
) -> int:
    """Clear active-scanner results, metrics, errors, and feature filters without touching DB history."""
    for key in _ACTIVE_SCAN_STATE_KEYS:
        state.pop(key, None)
    for key in list(state.keys()):
        if isinstance(key, str) and key.startswith(_FEATURE_FILTER_KEY_PREFIXES):
            state.pop(key, None)
    next_seq = int(state.get("active_scan_seq", 0)) + 1
    state["active_scan_seq"] = next_seq
    state["scan_in_progress"] = bool(scan_in_progress)
    if new_url is not None:
        state["active_scan_url"] = new_url.strip()
    else:
        state.pop("active_scan_url", None)
    if model_version is not None:
        state["active_scan_model"] = model_version
    else:
        state.pop("active_scan_model", None)
    return next_seq


def _emit_progress(
    progress_callback: Callable[[float, str], None] | None,
    pct: float,
    message: str,
) -> None:
    if progress_callback is not None:
        progress_callback(max(0.0, min(1.0, float(pct))), message)


def run_scan(
    raw_url: str,
    bundle: ModelBundleInfo,
    store: HistoryStore,
    *,
    fetch_live: bool,
    progress_callback: Callable[[float, str], None] | None = None,
    should_abort: Callable[[], bool] | None = None,
    owner_id: str | None = None,
) -> tuple[ExtractionResult, RiskAssessment, list[tuple[str, float, Any]] | None, float | None]:
    _emit_progress(progress_callback, 0.20, f"Resolving DNS and fetching {(raw_url or '').strip() or 'URL'}...")
    if bundle.version == "v3":
        extraction = extract_live_features(
            raw_url,
            expected_features=bundle.features,
            fetch_live=fetch_live,
            store_raw_html=True,
        )
    else:
        extraction = extract_live_features(
            raw_url,
            expected_features=bundle.features,
            fetch_live=fetch_live,
        )
    _emit_progress(progress_callback, 0.60, f"Transforming features and checking completeness (Model {bundle.version.upper()})...")
    if bundle.version == "v3":
        model_features = apply_v3_transforms_to_live_features(
            extraction.normalized_url,
            extraction.features,
            extraction.raw_html,
            bundle.features,
            page_title=extraction.page_title,
        )
        extraction.features = model_features
        extraction.missing_features = [f for f in bundle.features if model_features.get(f) is None]
        extraction.raw_html = None
    elif bundle.version.startswith("v2"):
        model_features = apply_v2_transforms_to_live_features(
            extraction.normalized_url,
            extraction.features,
            bundle.features,
        )
        extraction.features = model_features
        extraction.missing_features = [f for f in bundle.features if model_features.get(f) is None]

    # Strict feature-completeness gate BEFORE running binary ML inference
    is_assessable, _, _, inconclusive_reason = evaluate_scan_readiness(
        extraction.features,
        bundle.features,
        fetch_status=extraction.fetch_status,
        error_message=extraction.error_message,
    )

    if not is_assessable:
        local_contribs = None
        base_logit = None
        if extraction.fetch_status == "nxdomain":
            _emit_progress(progress_callback, 0.85, "Domain not found in DNS (NXDOMAIN); preparing Website Not Found result...")
            assessment = assess_website_not_found(
                extraction.features,
                bundle,
                error_message=extraction.error_message,
                missing_features=extraction.missing_features,
                reason=inconclusive_reason or "DNS returned NXDOMAIN (RCODE 3): domain does not exist.",
            )
        else:
            _emit_progress(progress_callback, 0.85, "Insufficient live features; preparing Unable to Assess result...")
            assessment = assess_unable_to_assess(
                extraction.features,
                bundle,
                fetch_status=extraction.fetch_status,
                error_message=extraction.error_message,
                missing_features=extraction.missing_features,
                reason=inconclusive_reason or "Insufficient live webpage features.",
            )
    else:
        _emit_progress(progress_callback, 0.85, f"Scoring {len(bundle.features)} features with Model {bundle.version.upper()}...")
        phish_prob, legit_prob, pred_class, feature_df = predict_from_features(
            extraction.features,
            bundle,
        )
        contrib_result = compute_feature_contributions(feature_df, bundle)
        local_contribs = contrib_result[0] if contrib_result is not None else None
        base_logit = contrib_result[1] if contrib_result is not None else None

        assessment = assess_risk(
            phish_prob,
            legit_prob,
            pred_class,
            extraction.features,
            bundle,
            missing_features=extraction.missing_features,
            local_contribs=local_contribs,
        )

    if should_abort is not None and should_abort():
        return extraction, assessment, local_contribs, base_logit

    _emit_progress(progress_callback, 0.95, "Saving scan record to history...")
    store.add_scan(
        url=extraction.normalized_url,
        final_url=extraction.final_url,
        verdict=assessment.verdict,
        risk_score=assessment.risk_score,
        risk_level=assessment.risk_level,
        phishing_probability=assessment.phishing_probability,
        legitimate_probability=assessment.legitimate_probability,
        threshold=assessment.threshold,
        fetch_status=extraction.fetch_status,
        http_status=extraction.http_status,
        extracted_count=assessment.extracted_count,
        total_features=assessment.total_features,
        scan_duration_ms=extraction.duration_ms,
        error_message=extraction.error_message,
        features=extraction.features,
        model_version=bundle.version,
        completeness_pct=assessment.completeness_pct,
        confidence_score=assessment.model_confidence,
        explanation_summary=assessment.explanation_summary,
        missing_features=assessment.missing_features,
        owner_id=owner_id,
    )
    _emit_progress(progress_callback, 1.00, "Scan complete.")
    return extraction, assessment, local_contribs, base_logit


def execute_fresh_scan(
    raw_url: str,
    bundle: ModelBundleInfo,
    store: HistoryStore,
    state: MutableMapping[str, Any],
    *,
    fetch_live: bool = True,
    progress_callback: Callable[[float, str], None] | None = None,
    dedupe_window_sec: float = 0.0,
    is_retry: bool = False,
    owner_id: str | None = None,
) -> tuple[ExtractionResult | None, RiskAssessment | None, str | None]:
    """Reset active scanner state before running a new scan, blocking duplicates and stale commits."""
    cleaned_url = (raw_url or "").strip()
    norm_cmp = _norm_compare_url(cleaned_url)
    now_mono = time.monotonic()

    # Duplicate submission guards:
    # 1) Same URL already in flight.
    if bool(state.get("scan_in_progress", False)) and norm_cmp and _norm_compare_url(state.get("active_scan_url")) == norm_cmp:
        return None, None, None
    # 2) Rapid double-click on the exact same URL within dedupe window (never blocks explicit retries).
    if not is_retry and dedupe_window_sec > 0.0 and norm_cmp:
        last_sub_cmp = _norm_compare_url(state.get("last_submit_url"))
        last_sub_ts = float(state.get("last_submit_ts", 0.0))
        if last_sub_cmp == norm_cmp and (now_mono - last_sub_ts) < dedupe_window_sec:
            return None, None, None

    request_seq = reset_active_scan_state(
        state,
        new_url=raw_url,
        model_version=bundle.version,
        scan_in_progress=True,
    )
    state["last_submit_url"] = cleaned_url
    state["last_submit_ts"] = now_mono

    def _is_stale() -> bool:
        return int(state.get("active_scan_seq", 0)) != request_seq

    _emit_progress(progress_callback, 0.05, f"Clearing previous results and validating {cleaned_url or 'URL'}...")
    try:
        extraction, assessment, local_contribs, base_logit = run_scan(
            raw_url,
            bundle,
            store,
            fetch_live=fetch_live,
            progress_callback=progress_callback,
            should_abort=_is_stale,
            owner_id=owner_id,
        )
        if _is_stale():
            return None, None, None
        state["last_extraction"] = extraction
        state["last_assessment"] = assessment
        state["last_contribs"] = local_contribs
        state["last_base_logit"] = base_logit
        state["last_scan_error"] = None
        state["last_scan_url"] = extraction.normalized_url
        state["last_submitted_url"] = cleaned_url
        state["last_scan_model"] = bundle.version
        state["last_committed_seq"] = request_seq
        return extraction, assessment, None
    except ValueError as exc:
        if _is_stale():
            return None, None, None
        err_msg = f"Invalid URL: {exc}"
        state["last_scan_error"] = err_msg
        state["last_scan_url"] = cleaned_url
        state["last_submitted_url"] = cleaned_url
        state["last_scan_model"] = bundle.version
        state["last_committed_seq"] = request_seq
        return None, None, err_msg
    except Exception as exc:
        if _is_stale():
            return None, None, None
        err_msg = f"Scan failed unexpectedly: {exc}"
        state["last_scan_error"] = err_msg
        state["last_scan_url"] = cleaned_url
        state["last_submitted_url"] = cleaned_url
        state["last_scan_model"] = bundle.version
        state["last_committed_seq"] = request_seq
        return None, None, err_msg
    finally:
        if not _is_stale():
            state["scan_in_progress"] = False


def render_scan_result_tab(
    extraction: ExtractionResult | None,
    assessment: RiskAssessment | None,
    bundle: ModelBundleInfo,
    local_contribs: list[tuple[str, float, Any]] | None = None,
    base_logit: float | None = None,
    *,
    scan_error: str | None = None,
    failed_url: str | None = None,
    scan_seq: int = 0,
) -> None:
    if scan_error and (extraction is None or assessment is None):
        label_url = (failed_url or "").strip() or "Submitted URL"
        render_explanation_callout(
            f"Scan Did Not Complete · {label_url}",
            scan_error,
            accent="#ef4444",
        )
        e1, e2, e3, e4 = st.columns(4, gap="small")
        with e1:
            render_stat_tile("Current Verdict", "None (Scan Failed)", "#ef4444")
        with e2:
            render_stat_tile("Risk Score", "N/A", "#94a3b8")
        with e3:
            render_stat_tile("Phishing Prob.", "N/A", "#94a3b8")
        with e4:
            render_stat_tile("Features Extracted", f"0/{len(bundle.features)} (0.0%)", "#94a3b8")
        st.caption(
            "Previous scan results were cleared before starting this scan. Fix the URL and click Scan Website to try again."
        )
        return

    if extraction is None or assessment is None:
        render_explanation_callout(
            "Ready for Inspection",
            (
                f"Enter any http:// or https:// URL above and click Scan Website to execute "
                f"live {len(bundle.features)}-feature extraction and risk scoring with "
                f"Model {bundle.version.upper()} ({bundle.model_class})."
            ),
            accent="#00e5ff",
        )
        st.progress(0.0, text="Scan progress: 0% · Ready for a new URL")
        i1, i2, i3, i4 = st.columns(4, gap="small")
        with i1:
            render_stat_tile("Current Verdict", "—", "#94a3b8")
        with i2:
            render_stat_tile("Risk Score", "—", "#94a3b8")
        with i3:
            render_stat_tile("Phishing Prob.", "—", "#94a3b8")
        with i4:
            render_stat_tile("Features Extracted", f"0/{len(bundle.features)} (0.0%)", "#94a3b8")
        col_a, col_b, col_c = st.columns(3, gap="medium")
        with col_a:
            render_stat_tile(
                "Stage 1 · Parse URL",
                "Lexical, TLD & Compromise Signals" if bundle.version == "v3" else ("www.-normalized Lexical & TLD" if bundle.version.startswith("v2") else "26 Lexical & TLD Features"),
                "#00e5ff",
            )
        with col_b:
            render_stat_tile("Stage 2 · Inspect HTML", "Static DOM, Forms, Links & robots.txt", "#38bdf8")
        with col_c:
            render_stat_tile("Stage 3 · Assess Risk", f"Model {bundle.version.upper()} · {len(bundle.features)} Features", "#10b981")
        return

    render_verdict_banner(extraction.normalized_url, assessment, extraction.fetch_status)

    if assessment.verdict == "Website Not Found":
        nf_guidance = build_not_found_guidance(
            reason=assessment.explanation_summary,
            error_message=extraction.error_message,
            features=extraction.features,
        )
        render_not_found_guidance_card(nf_guidance, extraction.fetch_status)
        r_col1, r_col2 = st.columns([1.25, 2.75], vertical_alignment="center")
        with r_col1:
            if st.button(
                nf_guidance["retry_label"],
                key=f"retry_current_scan_{scan_seq}",
                type="primary",
                width="stretch",
                disabled=bool(st.session_state.get("scan_in_progress", False)),
            ):
                st.session_state["pending_retry_url"] = extraction.normalized_url
                st.session_state["pending_retry_model"] = bundle.version
                st.rerun()
        with r_col2:
            st.caption(
                "Retrying performs a fresh DNS lookup and live fetch while preserving this Website Not Found record in history."
            )
    elif not assessment.is_assessable:
        _, _, missing_crit, inconclusive_reason = evaluate_scan_readiness(
            extraction.features,
            bundle.features,
            fetch_status=extraction.fetch_status,
            error_message=extraction.error_message,
        )
        guidance = build_incomplete_guidance(
            fetch_status=extraction.fetch_status,
            reason=inconclusive_reason or assessment.explanation_summary,
            error_message=extraction.error_message,
            missing_critical=missing_crit,
            features=extraction.features,
            http_status=extraction.http_status,
        )
        render_incomplete_guidance_card(guidance, extraction.fetch_status, extraction.http_status)
        r_col1, r_col2 = st.columns([1.25, 2.75], vertical_alignment="center")
        with r_col1:
            if st.button(
                guidance["retry_label"],
                key=f"retry_current_scan_{scan_seq}",
                type="primary",
                width="stretch",
                disabled=bool(st.session_state.get("scan_in_progress", False)),
            ):
                st.session_state["pending_retry_url"] = extraction.normalized_url
                st.session_state["pending_retry_model"] = bundle.version
                st.rerun()
        with r_col2:
            st.caption(
                "Retrying runs a fresh live scan (HTML & robots.txt) and preserves this incomplete scan record in history."
            )
    else:
        accent = "#ef4444" if assessment.verdict == "Phishing" else "#10b981"
        if assessment.explanation_summary:
            render_explanation_callout(
                f"Detection Explanation · {assessment.verdict}",
                assessment.explanation_summary,
                accent=accent,
            )
        if assessment.is_partial_scan:
            st.warning(assessment.confidence_note)
        elif assessment.dataset_shift_warning:
            st.warning(assessment.dataset_shift_warning)
        elif bundle.version == "v1" and extraction.features.get("PathLength", 0) and float(extraction.features.get("PathLength", 0)) > 0:
            st.info(assessment.confidence_note)
        else:
            st.caption(assessment.confidence_note)

    render_section_header(
        "Risk Assessment & Telemetry",
        meta=f"Model {bundle.version.upper()} · {assessment.extracted_count}/{assessment.total_features} features",
    )
    left, right = st.columns([1.02, 1.38], gap="large")
    with left:
        if assessment.is_assessable and assessment.risk_score is not None:
            st.plotly_chart(
                build_risk_gauge(assessment.risk_score, assessment.risk_color, assessment.risk_level),
                width="stretch",
                config={"displayModeBar": False},
                key=f"risk_gauge_{scan_seq}",
            )
            scale_desc = (
                f"linearly anchored at threshold ({assessment.threshold:.3g} → 50)"
                if assessment.threshold >= 0.05
                else f"log-anchored at saved threshold ({assessment.threshold:.3e} → 50)"
            )
            st.caption(f"Risk Score (0–100) is {scale_desc}. Below 50 = Legitimate; 50+ = Phishing.")
        elif assessment.verdict == "Website Not Found":
            render_stat_tile("Assessment Status", "Website Not Found (ML skipped)", "#d8b4fe")
            render_stat_tile("DNS Resolution", "NXDOMAIN (RCODE 3)", "#c084fc")
            render_stat_tile("Safety Gate", "Domain does not exist in DNS", "#94a3b8")
            st.caption(
                "Risk score and probability are withheld because DNS explicitly reported that this domain does not exist."
            )
        else:
            render_stat_tile("Assessment Status", "Unable to Assess (ML skipped)", "#fbbf24")
            render_stat_tile("Failure Mode", extraction.fetch_status.upper(), "#f59e0b")
            render_stat_tile("Safety Gate", "Abstained (< 95% complete / fetch error)", "#94a3b8")
            st.caption(
                "Risk score and probability are withheld when required live webpage features cannot be extracted reliably."
            )

    with right:
        prob_note = (
            "Not scored — domain not found in DNS (NXDOMAIN)."
            if assessment.verdict == "Website Not Found"
            else None
        )
        render_probability_split_bar(
            assessment.legitimate_probability,
            assessment.phishing_probability,
            assessment.threshold,
            unavailable_note=prob_note,
        )
        m1, m2 = st.columns(2, gap="small")
        with m1:
            conf_txt = (
                f"{assessment.model_confidence * 100:.4f}%"
                if assessment.model_confidence is not None
                else "N/A (inconclusive)"
            )
            render_stat_tile("Model Confidence", conf_txt, "#38bdf8" if assessment.is_assessable else "#94a3b8")
            tld_val = extraction.features.get("TLD") or "N/A"
            tld_enc_txt = (
                f".{tld_val} ({assessment.tld_encoding:.3f} · {'seen' if assessment.tld_known else 'fb'})"
                if assessment.tld_encoding is not None
                else f".{tld_val}"
            )
            render_stat_tile("TLD Target Encoding", tld_enc_txt)
        with m2:
            http_txt = f"HTTP {extraction.http_status}" if extraction.http_status is not None else extraction.fetch_status.upper()
            render_stat_tile(
                "Fetch Status & Latency",
                f"{http_txt} · {extraction.duration_ms} ms",
                "#f59e0b" if not assessment.is_assessable else "#38bdf8",
            )
            render_stat_tile(
                "Scan Completeness",
                f"{assessment.extracted_count}/{assessment.total_features} ({assessment.completeness_pct:.1f}%)",
                "#f59e0b" if assessment.is_partial_scan else "#10b981",
            )

    if extraction.page_title or extraction.final_url or extraction.notes:
        with st.expander("Scan Diagnostics & Redirect Trace", expanded=bool(extraction.error_message)):
            if extraction.page_title:
                st.markdown(f"**Page Title:** `{extraction.page_title}`")
            if extraction.final_url:
                st.markdown(f"**Final URL:** `{extraction.final_url}`")
            if extraction.content_type:
                st.markdown(f"**Content-Type:** `{extraction.content_type}` ({extraction.html_bytes_read:,} bytes read)")
            if len(extraction.redirect_chain) > 1:
                st.markdown("**Redirect Chain:**")
                for i, hop in enumerate(extraction.redirect_chain, 1):
                    st.code(f"{i}. {hop}", language=None)
            if extraction.notes:
                st.markdown("**Extraction Notes:**")
                for note in extraction.notes:
                    st.markdown(f"- {note}")

    render_section_header(
        "Key Indicators Observed",
        meta=f"{len(assessment.risk_factors)} risk · {len(assessment.trust_factors)} trust",
    )
    sig_l, sig_r = st.columns(2, gap="medium")
    with sig_l:
        st.caption("Risk Factors")
        render_signal_cards(assessment.risk_factors, "No notable risk indicators triggered.")
    with sig_r:
        st.caption("Trust Signals")
        render_signal_cards(assessment.trust_factors, "No strong positive trust signals observed.")

    if not assessment.is_assessable:
        render_section_header(
            "Incomplete Scan Coverage & Extracted Features",
            meta=f"{assessment.extracted_count}/{assessment.total_features} extracted",
        )
        st.progress(
            assessment.completeness_pct / 100.0,
            text=(
                f"Extracted {assessment.extracted_count} / {assessment.total_features} features "
                f"({assessment.completeness_pct:.1f}%) — {len(assessment.missing_features)} unavailable (never fabricated)"
            ),
        )
        with st.expander(
            f"Inspect Extracted vs. Unavailable Features ({assessment.extracted_count} extracted, {len(assessment.missing_features)} unavailable)",
            expanded=True,
        ):
            inc_df = build_features_table(extraction.features, bundle.features)
            st.dataframe(inc_df, width="stretch", hide_index=True, height=320, key=f"inc_df_{scan_seq}")

    if local_contribs:
        render_section_header("Feature Contribution Breakdown (TreeSHAP)", meta="Log-odds impact")
        if assessment.is_assessable and assessment.phishing_probability is not None and assessment.predicted_class is not None:
            try:
                fdf = build_feature_frame(extraction.features, bundle)
                breakdown = compute_ensemble_breakdown(
                    fdf,
                    bundle,
                    ensemble_prob=assessment.phishing_probability,
                    predicted_class=assessment.predicted_class,
                )
            except Exception:
                breakdown = None
            if breakdown is not None:
                render_ensemble_breakdown_card(breakdown)
        st.plotly_chart(
            build_local_contributions_chart(local_contribs, top_n=12),
            width="stretch",
            config={"displayModeBar": False},
            key=f"shap_chart_{scan_seq}",
        )
        if base_logit is not None:
            total_logit = base_logit + sum(c for _, c, _ in local_contribs)
            if bundle.version == "v3":
                st.caption(
                    f"Base LightGBM sub-model log-odds = `{base_logit:+.3f}` · Total log-odds = `{total_logit:+.3f}` "
                    "(V3 verdict uses the 3-model SoftVoteEnsemble probability; TreeSHAP explains the LightGBM member). "
                    "Red pushes toward Phishing; green pushes toward Legitimate."
                )
            else:
                st.caption(
                    f"Base model log-odds = `{base_logit:+.3f}` · Total log-odds = `{total_logit:+.3f}` "
                    "(computed directly via LightGBM `pred_contrib=True`). Red pushes toward Phishing; green pushes toward Legitimate."
                )
    elif assessment.is_assessable and bundle.feature_importances:
        render_section_header("Global Model Importance", meta="Top 10 by gain")
        st.plotly_chart(
            build_feature_importance_chart(
                bundle.feature_importances,
                top_n=10,
                title="Top 10 Model Features (Hover to Compare Current Scan Values)",
                current_values=extraction.features,
            ),
            width="stretch",
            config={"displayModeBar": False},
            key=f"global_imp_chart_{scan_seq}",
        )


def render_features_tab(
    extraction: ExtractionResult | None,
    bundle: ModelBundleInfo,
    *,
    scan_seq: int = 0,
) -> None:
    if extraction is None:
        render_explanation_callout(
            "No Scan Loaded",
            f"Run a scan to inspect all {len(bundle.features)} extracted features in exact model order with category filters and JSON/CSV export.",
            accent="#38bdf8",
        )
        return

    total = len(bundle.features)
    missing_count = len(extraction.missing_features)
    extracted_count = total - missing_count
    pct = (extracted_count / total * 100.0) if total else 0.0

    df_full = build_features_table(extraction.features, bundle.features)
    cat_counts = df_full["Category"].value_counts().to_dict()

    render_section_header(
        f"Extracted Feature Vector · Model {bundle.version.upper()}",
        meta=f"{extraction.fetch_status.upper()} · {extraction.normalized_url[:64]}",
    )
    pills = [
        ("Extracted", f"{extracted_count}/{total}", "#10b981" if missing_count == 0 else "#f59e0b"),
        ("Unavailable", str(missing_count), "#94a3b8" if missing_count == 0 else "#f59e0b"),
        ("Coverage", f"{pct:.1f}%", "#00e5ff"),
    ]
    for cat_name in ("URL & Lexical", "HTML & Content", "Compromise & Risk", "Engineered"):
        if cat_counts.get(cat_name, 0) > 0:
            pills.append((cat_name, str(cat_counts[cat_name]), "#38bdf8"))
    render_summary_pills(pills)

    st.progress(extracted_count / total if total else 0.0, text=f"Feature coverage: {extracted_count} / {total} extracted ({missing_count} unavailable / NaN)")

    ordered_cats = [c for c in ("URL & Lexical", "HTML & Content", "Compromise & Risk", "Engineered", "Other") if cat_counts.get(c, 0) > 0]
    cat_options = [f"All ({total})"] + ordered_cats

    f1, f2, f3 = st.columns([1.2, 0.95, 1.45])
    with f1:
        cat_choice = st.selectbox("Filter by Category", cat_options, key=f"feat_cat_filter_{scan_seq}")
    with f2:
        status_choice = st.selectbox("Filter by Status", ["All", "Extracted", "Unavailable"], key=f"feat_status_filter_{scan_seq}")
    with f3:
        search = st.text_input("Search feature name or description", placeholder="e.g., TitleHostBrandMismatch, TLD, SSL...", key=f"feat_search_{scan_seq}")

    df = df_full
    if cat_choice != cat_options[0]:
        df = df[df["Category"] == cat_choice]
    if status_choice != "All":
        df = df[df["Status"] == status_choice]
    if search.strip():
        q = search.strip().lower()
        df = df[
            df["Feature"].str.lower().str.contains(q, na=False)
            | df["Description"].str.lower().str.contains(q, na=False)
        ]

    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        height=470,
        key=f"feat_df_{scan_seq}",
        column_config={
            "#": st.column_config.NumberColumn("#", width="small"),
            "Feature": st.column_config.TextColumn("Feature", width="medium"),
            "Category": st.column_config.TextColumn("Category", width="small"),
            "Value": st.column_config.TextColumn("Value", width="small"),
            "Status": st.column_config.TextColumn("Status", width="small"),
            "Description": st.column_config.TextColumn("Description", width="large"),
        },
    )

    render_section_header("Export Feature Snapshot", meta=f"{len(df)} rows in current view")
    exp1, exp2 = st.columns(2, gap="medium")
    with exp1:
        st.download_button(
            f"Download {total}-Feature Vector (JSON)",
            data=json.dumps(
                {
                    "url": extraction.normalized_url,
                    "fetch_status": extraction.fetch_status,
                    "extracted_count": extracted_count,
                    "missing_features": extraction.missing_features,
                    "features": _sanitize_export_features(extraction.features),
                },
                indent=2,
            ),
            file_name="phishshield_features.json",
            mime="application/json",
            width="stretch",
            key=f"dl_feat_json_{scan_seq}",
        )
    with exp2:
        st.download_button(
            "Download Feature Table (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="phishshield_features.csv",
            mime="text/csv",
            width="stretch",
            key=f"dl_feat_csv_{scan_seq}",
        )


def render_history_tab(
    store: HistoryStore,
    bundle: ModelBundleInfo,
    *,
    owner_id: str | None = None,
    scope_label: str = "Personal History",
    read_only_archive: bool = False,
    is_admin: bool = False,
    include_owner: bool = False,
) -> None:
    by_ver = store.get_stats_by_version(owner_id=owner_id)
    render_section_header(
        f"Model-Separated Scan Statistics · {scope_label}",
        meta="L = Legitimate · P = Phishing · U = Unable to Assess · NF = Not Found (U & NF excluded from avg risk)",
    )
    render_version_stats_grid(by_ver)

    if is_admin and read_only_archive:
        owner_rows = store.count_scans_by_owner()
        if owner_rows:
            with st.expander("Admin Owner Distribution (Audit)", expanded=False):
                st.dataframe(pd.DataFrame(owner_rows), width="stretch", hide_index=True)

    render_section_header("History Filters & Timeline")
    c0, c1, c2, c3 = st.columns([1.2, 1.0, 1.4, 0.85], vertical_alignment="bottom")
    ver_options = ["Model V3 Only", "Model V2.1 Only", "Model V2 Only", "Model V1 Only", "All Versions"]
    default_map = {"v3": 0, "v2.1": 1, "v2": 2, "v1": 3}
    with c0:
        version_choice = st.selectbox(
            "Model Version",
            ver_options,
            index=default_map.get(bundle.version, 4),
            key="hist_model_version",
        )
    with c1:
        verdict_filter = st.selectbox(
            "Verdict Filter",
            ["All", "Legitimate", "Phishing", "Unable to Assess", "Website Not Found"],
            key="hist_verdict",
        )
    with c2:
        search_q = st.text_input("Search URL", placeholder="Filter by domain or keyword...", key="hist_search")

    mv_map = {
        "Model V3 Only": "v3",
        "Model V2.1 Only": "v2.1",
        "Model V2 Only": "v2",
        "Model V1 Only": "v1",
        "All Versions": None,
    }
    mv_filter = mv_map[version_choice]

    with c3:
        export_df = store.export_dataframe(
            model_version_filter=mv_filter,
            owner_id=owner_id,
            include_owner=include_owner,
        )
        st.download_button(
            "Export CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"phishshield_history_{mv_filter or 'all'}.csv",
            mime="text/csv",
            disabled=export_df.empty,
            width="stretch",
        )

    records = store.get_scans(
        limit=200,
        verdict_filter=None if verdict_filter == "All" else verdict_filter,
        search_query=search_q,
        model_version_filter=mv_filter,
        owner_id=owner_id,
    )

    if not records:
        if read_only_archive:
            st.info("No archived scan records match the current filter.")
        else:
            st.info(
                "No personal scan history yet for this filter. Scan a URL above to populate your private history "
                "(other users' and historical archive records remain isolated)."
            )
        return

    st.plotly_chart(
        build_history_chart(records, version_label=version_choice),
        width="stretch",
        config={"displayModeBar": False},
    )

    table_rows = [
        {
            "ID": r["id"],
            "Model": str(r.get("model_version", "unknown")).upper(),
            **({"Owner": str(r.get("owner_id", "unknown"))} if include_owner else {}),
            "Timestamp": r["scanned_at"],
            "URL": r["url"],
            "Verdict": r["verdict"],
            "Risk": f"{float(r['risk_score']):.1f}" if r.get("risk_score") is not None else "N/A",
            "Confidence": f"{float(r['confidence_score']) * 100:.2f}%" if r.get("confidence_score") is not None else "N/A",
            "Complete": f"{r['extracted_count']}/{r['total_features']} ({float(r.get('completeness_pct') or 0):.0f}%)",
            "Fetch": r["fetch_status"],
            "Explanation": r.get("explanation_summary") or r.get("error_message") or "—",
        }
        for r in records
    ]
    st.dataframe(
        pd.DataFrame(table_rows),
        width="stretch",
        hide_index=True,
        height=340,
        column_config={
            "ID": st.column_config.NumberColumn("ID", width="small"),
            "Model": st.column_config.TextColumn("Model", width="small"),
            "Timestamp": st.column_config.TextColumn("Timestamp", width="medium"),
            "URL": st.column_config.TextColumn("URL", width="large"),
            "Verdict": st.column_config.TextColumn("Verdict", width=148),
            "Risk": st.column_config.TextColumn("Risk", width="small"),
            "Confidence": st.column_config.TextColumn("Conf.", width="small"),
            "Complete": st.column_config.TextColumn("Complete", width=102),
            "Fetch": st.column_config.TextColumn("Fetch", width="small"),
            "Explanation": st.column_config.TextColumn("Explanation", width="large"),
        },
    )

    with st.expander("Inspect or Manage a Scan Record"):
        options = {}
        for r in records:
            r_score_txt = "N/A" if r.get("risk_score") is None else f"{float(r['risk_score']):.1f}"
            r_mv = str(r.get("model_version", "unknown")).upper()
            options[f"#{r['id']} · {r_mv} · {r['verdict']} ({r_score_txt}) · {r['url'][:56]}"] = r
        sel_label = st.selectbox("Select scan entry", list(options.keys()), key="hist_inspect_sel")
        selected = options[sel_label]

        col_l, col_r = st.columns([2.65, 1.35], vertical_alignment="top")
        with col_l:
            render_summary_pills([
                ("Model", str(selected.get("model_version", "unknown")).upper(), "#00e5ff"),
                ("Status", str(selected["fetch_status"]).upper(), "#38bdf8"),
                ("Features", f"{selected['extracted_count']}/{selected['total_features']}", "#10b981"),
                ("Scanned", str(selected["scanned_at"])[:19], "#94a3b8"),
            ])
            if selected.get("explanation_summary"):
                callout_accent = (
                    "#c084fc"
                    if selected["verdict"] == "Website Not Found"
                    else ("#f59e0b" if selected["verdict"] == "Unable to Assess" else ("#ef4444" if selected["verdict"] == "Phishing" else "#10b981"))
                )
                render_explanation_callout(
                    f"Recorded Explanation · {selected['verdict']}",
                    str(selected["explanation_summary"]),
                    accent=callout_accent,
                )
            if selected.get("error_message"):
                st.warning(selected["error_message"])
            if selected["verdict"] == "Unable to Assess":
                if str(selected.get("fetch_status", "")) == "http_error" and selected.get("http_status") == 404:
                    g404 = build_incomplete_guidance(
                        fetch_status="http_error",
                        reason=str(selected.get("explanation_summary") or ""),
                        error_message=selected.get("error_message"),
                        features=selected.get("features") or {},
                        http_status=404,
                    )
                    render_explanation_callout(
                        "Page Availability · Domain Reachable (HTTP 404)",
                        g404["action_tip"],
                        accent="#38bdf8",
                    )
                hist_advisories = build_inconclusive_url_advisories(
                    str(selected.get("fetch_status", "")),
                    selected.get("error_message"),
                    selected.get("features") or {},
                )
                for adv in hist_advisories:
                    render_explanation_callout(
                        f"Pre-Failure Advisory (Non-Verdict) · {adv['title']}",
                        adv["detail"],
                        accent="#ef4444" if adv.get("severity") == "high" else "#f59e0b",
                    )
            elif (
                selected["verdict"] in ("Legitimate", "Phishing")
                and str(selected.get("model_version", "")).lower() == bundle.version
                and selected.get("phishing_probability") is not None
                and all(f in (selected.get("features") or {}) for f in bundle.features)
            ):
                try:
                    h_fdf = build_feature_frame(selected["features"], bundle)
                    h_cls = 1 if selected["verdict"] == "Phishing" else 0
                    h_breakdown = compute_ensemble_breakdown(
                        h_fdf,
                        bundle,
                        ensemble_prob=float(selected["phishing_probability"]),
                        predicted_class=h_cls,
                    )
                except Exception:
                    h_breakdown = None
                if h_breakdown is not None:
                    render_ensemble_breakdown_card(h_breakdown)
        with col_r:
            if selected["verdict"] in ("Unable to Assess", "Website Not Found"):
                if st.button("🔄 Retry Scan", key=f"retry_hist_{selected['id']}", type="primary", width="stretch"):
                    st.session_state["pending_retry_url"] = selected["url"]
                    sel_mv = str(selected.get("model_version") or bundle.version).lower()
                    if sel_mv in ("v3", "v2.1", "v2", "v1"):
                        st.session_state["pending_retry_model"] = sel_mv
                    st.rerun()
            if st.button(
                "Delete Selected",
                key=f"del_{selected['id']}",
                width="stretch",
                disabled=read_only_archive,
                help="Archived and cross-user records are read-only." if read_only_archive else "Delete this personal scan record.",
            ):
                store.delete_scan(selected["id"], owner_id=owner_id)
                st.rerun()

        if selected.get("features"):
            feat_order = list(selected["features"].keys())
            hist_feat_df = build_features_table(selected["features"], feat_order)
            st.dataframe(hist_feat_df, width="stretch", hide_index=True, height=280)

    if read_only_archive:
        st.caption("Historical archive and all-users audit views are read-only; stored records cannot be cleared here.")
    else:
        with st.expander("Clear My Personal Scan History"):
            confirm = st.checkbox("I confirm I want to permanently delete my personal scan history only.", key="confirm_clear")
            if st.button("Clear My History", disabled=not confirm, type="secondary"):
                store.clear_all(owner_id=owner_id)
                st.rerun()


def render_model_tab(bundle: ModelBundleInfo) -> None:
    ver_tag = f"Model {bundle.version.upper()}" + (f" · {bundle.variant_name}" if bundle.variant_name else "")
    render_section_header(f"Active Pipeline Inspection · {ver_tag}")

    n_tld = 1 if "TLD" in bundle.features else 0
    render_model_meta_grid([
        ("Classifier", bundle.model_class, "#00e5ff"),
        ("Boosting Trees", str(bundle.n_trees or "N/A"), "#38bdf8"),
        ("Decision Threshold", f"{bundle.threshold:.4g}" if bundle.threshold >= 0.01 else f"{bundle.threshold:.6e}", "#f59e0b"),
        ("Active Features", f"{len(bundle.features)} ({len(bundle.features) - n_tld} num + {n_tld} TLD)", "#10b981"),
    ])

    cal_label = (
        bundle.calibrator.get("type", "custom")
        if bundle.calibrator
        else ("platt" if bundle.platt_params else "none (raw)")
    )
    render_model_spec_card([
        ("Artifact Path", bundle.model_path),
        ("Artifact Size", f"{bundle.model_size_bytes:,} bytes"),
        ("Class Encoding", "0 = Legitimate, 1 = Phishing"),
        ("Probability Calibration", str(cal_label).capitalize()),
        ("Runtime scikit-learn", f"{bundle.sklearn_version} (compat shim: {bundle.compat_shim_applied})"),
        ("Dropped Fit Columns (V1)", str(bundle.dropped_fit_features) if bundle.dropped_fit_features else "None"),
    ])

    rep_v2 = get_report(str(V2_REPORT_PATH))
    rep_v21 = get_report(str(V2_1_REPORT_PATH))
    rep_v3 = get_report(str(V3_REPORT_PATH))
    if rep_v2:
        render_section_header("Model Version Benchmark Comparison", meta="Domain-grouped held-out test splits")
        v1m = rep_v2["v1_baseline"]["test_metrics"]
        v1e = rep_v2["v1_baseline"]["external_eval"]
        w2 = rep_v2["winner"]
        v2m = rep_v2["v2_candidates"][w2]["test_metrics"]
        v2e = rep_v2["v2_candidates"][w2]["external_eval"]
        comp_rows = [
            {
                "Model": "V1 · Legacy",
                "Feat": 60,
                "Thr": f"{rep_v2['v1_baseline']['threshold']:.2e}",
                "Prec": f"{v1m['precision']:.4f}",
                "Rec": f"{v1m['recall']:.4f}",
                "F1": f"{v1m['f1']:.4f}",
                "FPR": f"{v1m['fpr']:.4f}",
                "Brier/ECE": "—",
                "Live FP": f"{v1e['live_legit_fp']}/{v1e['live_legit_total']}",
                "Phish TP": f"{v1e['phish_tp']}/{v1e['phish_total']}",
            },
            {
                "Model": "V2 · Core Aug",
                "Feat": rep_v2["v2_candidates"][w2]["n_features"],
                "Thr": f"{v2m['threshold']:.4f}",
                "Prec": f"{v2m['precision']:.4f}",
                "Rec": f"{v2m['recall']:.4f}",
                "F1": f"{v2m['f1']:.4f}",
                "FPR": f"{v2m['fpr']:.4f}",
                "Brier/ECE": f"{rep_v21['v2_baseline']['test_metrics']['brier_score']:.4f}/{rep_v21['v2_baseline']['test_metrics']['ece']:.4f}" if rep_v21 else "—",
                "Live FP": f"{rep_v21['v2_baseline']['external_eval']['live_legit_fp']}/{rep_v21['v2_baseline']['external_eval']['live_legit_total']}" if rep_v21 else f"{v2e['live_legit_fp']}/{v2e['live_legit_total']}",
                "Phish TP": f"{rep_v21['v2_baseline']['external_eval']['phish_tp']}/{rep_v21['v2_baseline']['external_eval']['phish_total']}" if rep_v21 else f"{v2e['phish_tp']}/{v2e['phish_total']}",
            },
        ]
        cm_entries: list[tuple[str, dict[str, int], str]] = [
            ("Model V1 · PhiUSIIL", v1m["confusion_matrix"], "Legacy baseline"),
            ("Model V2 · PhiUSIIL", v2m["confusion_matrix"], w2),
        ]
        if rep_v21:
            w21 = rep_v21["winner"]
            m21 = rep_v21["v2_1_candidates"][w21]["test_metrics"]
            e21 = rep_v21["v2_1_candidates"][w21]["external_eval"]
            comp_rows.append({
                "Model": "V2.1 · Deep-Link Safe",
                "Feat": rep_v21["v2_1_candidates"][w21]["n_features"],
                "Thr": f"{m21['threshold']:.4f}",
                "Prec": f"{m21['precision']:.4f}",
                "Rec": f"{m21['recall']:.4f}",
                "F1": f"{m21['f1']:.4f}",
                "FPR": f"{m21['fpr']:.4f}",
                "Brier/ECE": f"{m21['brier_score']:.4f}/{m21['ece']:.4f}",
                "Live FP": f"{e21['live_legit_fp']}/{e21['live_legit_total']}",
                "Phish TP": f"{e21['phish_tp']}/{e21['phish_total']}",
            })
            cm_entries.append(("Model V2.1 · PhiUSIIL", m21["confusion_matrix"], "51 feat · Platt"))
        if rep_v3:
            w3 = rep_v3["winner"]
            e3_obj = rep_v3["experiments"][w3]
            m3_pp = e3_obj["pp_doubly_disjoint_test"]
            comp_rows.append({
                "Model": "V3 · Modern Web ★",
                "Feat": e3_obj["n_features"],
                "Thr": f"{e3_obj['threshold']:.4f}",
                "Prec": f"{m3_pp['precision']:.4f}",
                "Rec": f"{m3_pp['recall']:.4f}",
                "F1": f"{m3_pp['f1']:.4f}",
                "FPR": f"{m3_pp['fpr']:.4f}",
                "Brier/ECE": f"{m3_pp['brier_score']:.4f}/{m3_pp['ece']:.4f}",
                "Live FP": f"{e3_obj['live_legit_fp']}/{e3_obj['live_legit_total']}",
                "Phish TP": f"{e3_obj['phish_fixtures_tp']}/{e3_obj['phish_fixtures_total']}",
            })
            cm_entries.append(("Model V3 · PhreshPhish", m3_pp["confusion_matrix"], "2025-09→12 future test"))

        st.dataframe(
            pd.DataFrame(comp_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "Model": st.column_config.TextColumn("Model", width=165),
                "Feat": st.column_config.NumberColumn("Feat", width=52),
                "Thr": st.column_config.TextColumn("Thr", width=80),
                "Prec": st.column_config.TextColumn("Prec", width=66),
                "Rec": st.column_config.TextColumn("Rec", width=66),
                "F1": st.column_config.TextColumn("F1", width=66),
                "FPR": st.column_config.TextColumn("FPR", width=66),
                "Brier/ECE": st.column_config.TextColumn("Brier/ECE", width=112),
                "Live FP": st.column_config.TextColumn("Live FP", width=70),
                "Phish TP": st.column_config.TextColumn("Phish TP", width=80),
            },
        )
        render_confusion_matrix_grid(cm_entries)
        ds = rep_v2["dataset_summary"]
        st.caption(
            f"V1/V2/V2.1 rows report PhiUSIIL UCI #967 (`sha256:{ds['csv_sha256'][:12]}...`) held-out test splits. "
            "V3 row reports future doubly-disjoint PhreshPhish (2025-09 → 2025-12) metrics where V2.1 scored F1=0.7435, FPR=0.1611 "
            "(full report: `reports/v3_evaluation_report.md`)."
        )

    if bundle.feature_importances:
        render_section_header(f"Global Feature Importance · Model {bundle.version.upper()}", meta="Top 25 by gain")
        st.plotly_chart(
            build_feature_importance_chart(
                bundle.feature_importances,
                top_n=25,
                title=f"Top 25 Saved LightGBM Features by Total Gain (Model {bundle.version.upper()})",
            ),
            width="stretch",
            config={"displayModeBar": False},
        )

    if bundle.tld_encodings:
        render_section_header("TLD TargetEncoder Lookup", meta=f"{bundle.tld_categories_count} learned categories")
        tld_l, tld_r = st.columns([1.2, 2.8], vertical_alignment="bottom")
        with tld_l:
            tld_q = st.text_input("Check a TLD suffix", value="com", placeholder="e.g., gov, edu, xyz, top, tk, in", key="tld_lookup")
        with tld_r:
            if tld_q.strip():
                norm = tld_q.strip().lower().lstrip(".")
                if norm in bundle.tld_encodings:
                    rate = bundle.tld_encodings[norm]
                    st.success(f"`.{norm}` was **seen during training** — Target-Encoded phishing rate: **{rate:.2%}** (`{rate:.6f}`)")
                else:
                    st.warning(
                        f"`.{norm}` was **not seen during training** — TargetEncoder falls back to "
                        f"training target mean: **{bundle.tld_target_mean:.2%}** (`{bundle.tld_target_mean:.6f}`)"
                    )


def main() -> None:
    inject_css()

    model_options = []
    if MODEL_V3_PATH.is_file():
        model_options.append("v3")
    if MODEL_V2_1_PATH.is_file():
        model_options.append("v2.1")
    if MODEL_V2_PATH.is_file():
        model_options.append("v2")
    model_options.append("v1")

    # Handle Retry Scan queued from Result or History tabs BEFORE instantiating widgets
    pending_retry_url: str | None = st.session_state.pop("pending_retry_url", None)
    pending_retry_model: str | None = st.session_state.pop("pending_retry_model", None)
    pending_retry_toast: str | None = st.session_state.pop("pending_retry_toast", None)
    if pending_retry_toast:
        st.toast(pending_retry_toast, icon="🔄")
    if pending_retry_url:
        st.session_state["url_input"] = pending_retry_url
    if pending_retry_model and pending_retry_model in model_options:
        st.session_state["selected_model_key"] = pending_retry_model

    selected_model = st.session_state.get("selected_model_key", model_options[0])
    if selected_model not in model_options:
        selected_model = model_options[0]

    model_labels = {
        "v3": "Model V3 · Modern Web (Default)",
        "v2.1": "Model V2.1 · Deep-Link Safe (51 feat)",
        "v2": "Model V2 · Core Aug (56 feat)",
        "v1": "Model V1 · Legacy (60 feat)",
    }

    # Compact top command bar: scope note + account/history popover + active model selector
    store = get_history_store()
    acct_mgr = get_account_manager()
    identity = resolve_active_identity(st.session_state, acct_mgr)
    personal_total = store.get_summary_stats(owner_id=identity["owner_id"])["total"]

    sw_l, sw_acct, sw_r = st.columns([1.85, 1.25, 2.00], vertical_alignment="center")
    with sw_l:
        st.caption(
            f"PhishShield-X v{APP_VERSION} · Private per-user stats & history · All models & archive preserved."
        )
    with sw_acct:
        pop_label = (
            f"🛡 Admin · {identity['display_label']}"
            if identity["is_admin"]
            else f"👤 {identity['display_label']} ({personal_total})"
        )
        with st.popover(pop_label, width="stretch"):
            st.markdown(f"**Active Identity:** `{identity['display_label']}`")
            st.caption(
                "Guest sessions start with 0 personal scans and cannot view other users' scans or the pre-isolation archive. "
                "Register/sign in to keep personal scans across reloads."
            )
            acc_t1, acc_t2, acc_t3 = st.tabs(["Sign In", "Register", "Admin Archive"])
            with acc_t1:
                if identity["is_authenticated"]:
                    st.success(f"Signed in as **@{identity['username']}**")
                    if st.button("Sign Out", key="btn_sign_out", width="stretch"):
                        acct_mgr.revoke_session(st.session_state.pop("psx_session_token", None))
                        st.session_state["psx_is_admin"] = False
                        st.session_state["psx_admin_scope"] = "personal"
                        st.session_state["psx_anon_owner_id"] = new_anonymous_owner_id()
                        reset_active_scan_state(st.session_state)
                        st.rerun()
                else:
                    si_user = st.text_input("Username", key="si_user")
                    si_pw = st.text_input("Password", type="password", key="si_pw")
                    si_claim = st.checkbox("Move my current guest scans into this account", value=True, key="si_claim")
                    if st.button("Sign In", key="btn_sign_in", type="primary", width="stretch"):
                        user, err = acct_mgr.authenticate_user(si_user, si_pw)
                        if err or user is None:
                            st.error(err or "Sign in failed.")
                        else:
                            if si_claim and identity["owner_id"].startswith("anon_"):
                                store.claim_owner_scans(identity["owner_id"], user["user_id"])
                            st.session_state["psx_session_token"] = acct_mgr.create_session(user["user_id"])
                            reset_active_scan_state(st.session_state)
                            st.rerun()
            with acc_t2:
                rg_user = st.text_input("New Username", key="rg_user", placeholder="3–32 chars (letters/digits/._-)")
                rg_pw = st.text_input("New Password", type="password", key="rg_pw", placeholder="At least 6 characters")
                rg_claim = st.checkbox("Keep my current guest scans", value=True, key="rg_claim")
                if st.button("Create Account", key="btn_register", type="primary", width="stretch"):
                    user, err = acct_mgr.register_user(rg_user, rg_pw)
                    if err or user is None:
                        st.error(err or "Registration failed.")
                    else:
                        if rg_claim and identity["owner_id"].startswith("anon_"):
                            store.claim_owner_scans(identity["owner_id"], user["user_id"])
                        st.session_state["psx_session_token"] = acct_mgr.create_session(user["user_id"])
                        reset_active_scan_state(st.session_state)
                        st.rerun()
            with acc_t3:
                if identity["is_admin"]:
                    st.success("Admin Archive Access Unlocked")
                    scope_opts = {
                        "personal": "My Personal Scans",
                        "legacy": "Legacy Archive (Pre-Isolation)",
                        "all": "All Users (Admin Audit)",
                    }
                    cur_scope = st.session_state.get("psx_admin_scope", "personal")
                    keys = list(scope_opts.keys())
                    sel_scope = st.radio(
                        "History & KPI Scope",
                        options=keys,
                        index=keys.index(cur_scope) if cur_scope in keys else 0,
                        format_func=lambda k: scope_opts[k],
                        key="admin_scope_radio",
                    )
                    if sel_scope != cur_scope:
                        st.session_state["psx_admin_scope"] = sel_scope
                        st.rerun()
                    if st.button("Lock Admin Archive", key="btn_admin_lock", width="stretch"):
                        st.session_state["psx_is_admin"] = False
                        st.session_state["psx_admin_scope"] = "personal"
                        st.rerun()
                elif not is_admin_passcode_configured():
                    st.info(
                        f"Admin archive is locked. Set the `{ADMIN_ENV_VAR}` environment variable "
                        "before launching Streamlit to unlock legacy/all-user audit views."
                    )
                else:
                    adm_pw = st.text_input("Admin Passcode", type="password", key="adm_passcode")
                    if st.button("Unlock Archive", key="btn_admin_unlock", type="primary", width="stretch"):
                        if verify_admin_passcode(adm_pw):
                            st.session_state["psx_is_admin"] = True
                            st.session_state["psx_admin_scope"] = "legacy"
                            st.rerun()
                        else:
                            st.error("Invalid admin passcode.")
    with sw_r:
        selected_model = st.selectbox(
            "Active Model",
            options=model_options,
            index=model_options.index(selected_model),
            format_func=lambda k: model_labels.get(k, k),
            key="selected_model_key",
            label_visibility="collapsed",
        )

    try:
        bundle = get_model_bundle(selected_model)
    except Exception as exc:
        st.error(f"Failed to load model `{selected_model}`: {exc}")
        st.stop()

    view_owner_id, view_scope_label, is_archive_view = resolve_history_scope(st.session_state, identity)

    render_hero(
        bundle.model_class,
        len(bundle.features),
        bundle.n_trees,
        bundle.threshold,
        version_tag=bundle.version,
    )

    # Scan Command Panel (outside st.form so entering a new URL clears previous results immediately)
    is_busy = bool(st.session_state.get("scan_in_progress", False))
    c_url, c_btn = st.columns([4.3, 1.05], vertical_alignment="bottom")
    with c_url:
        url_input = st.text_input(
            "Target Website URL",
            key="url_input",
            placeholder="https://example.com  or  www.wikipedia.org",
            on_change=_on_url_input_change,
        )
    with c_btn:
        submitted = st.button(
            "🔍 Scan Website",
            key="scan_website_btn",
            type="primary",
            width="stretch",
            disabled=is_busy,
        )
    fetch_live = True

    # Quick-fill demo URL bar (clears previous scan immediately on target change)
    q_cols = st.columns([1.15, 0.95, 1.05, 0.95, 1.30], vertical_alignment="center")
    with q_cols[0]:
        st.caption("Quick test targets:")
    with q_cols[1]:
        st.button("google.com", on_click=_set_sample_url, args=("https://www.google.com",), width="stretch", disabled=is_busy)
    with q_cols[2]:
        st.button("wikipedia.org", on_click=_set_sample_url, args=("https://www.wikipedia.org",), width="stretch", disabled=is_busy)
    with q_cols[3]:
        st.button("github.com", on_click=_set_sample_url, args=("https://github.com",), width="stretch", disabled=is_busy)
    with q_cols[4]:
        st.button("Reserved IP demo", on_click=_set_sample_url, args=("http://192.0.2.10/login/verify?account=1",), width="stretch", disabled=is_busy)

    is_starting_scan = bool(pending_retry_url) or bool(submitted)
    target_scan_url = pending_retry_url if pending_retry_url else url_input
    if not is_starting_scan:
        if st.session_state.get("last_scan_model") and st.session_state.get("last_scan_model") != bundle.version:
            reset_active_scan_state(st.session_state)
        elif (
            st.session_state.get("last_committed_seq") is not None
            and not _url_matches_committed_scan(url_input, st.session_state)
        ):
            reset_active_scan_state(st.session_state)

    kpi_slot = st.empty()
    active_scanner_slot = st.empty()

    if is_starting_scan:
        with kpi_slot.container():
            render_kpi_strip(
                store.get_summary_stats(model_version=bundle.version, owner_id=view_owner_id),
                scope_label=f"{view_scope_label} · Model {bundle.version.upper()} (preserved during scan)",
            )
        safe_target = (target_scan_url or "").strip() or "(empty URL)"
        header_label = "Retrying Fresh Scan" if pending_retry_url else "Fresh Scan In Progress"
        with active_scanner_slot.container():
            render_explanation_callout(
                f"{header_label} · Model {bundle.version.upper()}",
                f"All previous scan results cleared. Scanning: {safe_target}",
                accent="#00e5ff",
            )
            progress_ph = st.empty()
            p1, p2, p3, p4 = st.columns(4, gap="small")
            with p1:
                render_stat_tile("Current Verdict", "Pending...", "#94a3b8")
            with p2:
                render_stat_tile("Risk Score", "—", "#94a3b8")
            with p3:
                render_stat_tile("Phishing Prob.", "—", "#94a3b8")
            with p4:
                render_stat_tile("Features Extracted", f"0/{len(bundle.features)} (0.0%)", "#38bdf8")

        def _update_progress(pct: float, message: str) -> None:
            progress_ph.progress(pct, text=message)

        _, new_assessment, scan_err = execute_fresh_scan(
            target_scan_url,
            bundle,
            store,
            st.session_state,
            fetch_live=True if pending_retry_url else fetch_live,
            progress_callback=_update_progress,
            dedupe_window_sec=1.5,
            is_retry=bool(pending_retry_url),
            owner_id=identity["owner_id"],
        )
        if pending_retry_url and scan_err is None and new_assessment is not None:
            st.session_state["pending_retry_toast"] = f"Retry complete: {new_assessment.verdict}"
        st.rerun()

    # KPI strip strictly counts ONLY the active user/scope and model version
    with kpi_slot.container():
        render_kpi_strip(
            store.get_summary_stats(model_version=bundle.version, owner_id=view_owner_id),
            scope_label=f"{view_scope_label} · Model {bundle.version.upper()}",
        )

    active_scan_seq = int(st.session_state.get("active_scan_seq", 0))
    if is_scan_display_ready(st.session_state, bundle.version):
        last_extraction: ExtractionResult | None = st.session_state.get("last_extraction")
        last_assessment: RiskAssessment | None = st.session_state.get("last_assessment")
        last_contribs: list[tuple[str, float, Any]] | None = st.session_state.get("last_contribs")
        last_base_logit: float | None = st.session_state.get("last_base_logit")
        last_scan_error: str | None = st.session_state.get("last_scan_error")
        last_scan_url: str | None = st.session_state.get("last_scan_url")
    else:
        last_extraction = None
        last_assessment = None
        last_contribs = None
        last_base_logit = None
        last_scan_error = None
        last_scan_url = None

    with active_scanner_slot.container():
        if last_scan_error:
            st.error(last_scan_error)
        tab_result, tab_features, tab_history, tab_model = st.tabs(
            ["🔍 Scan Result", f"🧬 Extracted Features ({len(bundle.features)})", "🕘 Scan History", "🧠 Model & Pipeline"]
        )
        with tab_result:
            render_scan_result_tab(
                last_extraction,
                last_assessment,
                bundle,
                last_contribs,
                last_base_logit,
                scan_error=last_scan_error,
                failed_url=last_scan_url,
                scan_seq=active_scan_seq,
            )
        with tab_features:
            render_features_tab(last_extraction, bundle, scan_seq=active_scan_seq)
        with tab_history:
            render_history_tab(
                store,
                bundle,
                owner_id=view_owner_id,
                scope_label=view_scope_label,
                read_only_archive=is_archive_view,
                is_admin=identity["is_admin"],
                include_owner=is_archive_view,
            )
        with tab_model:
            render_model_tab(bundle)

    st.markdown(
        f"<div style='text-align:center;color:#475569;font-size:0.74rem;margin-top:2.2rem;padding-top:0.9rem;"
        f"border-top:1px solid rgba(148,163,184,0.12);'>"
        f"{APP_NAME} &middot; {APP_TAGLINE} &middot; Saved model artifacts preserved unmodified."
        f"</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
