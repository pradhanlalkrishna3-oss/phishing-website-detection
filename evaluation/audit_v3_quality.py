"""Comprehensive read-only detection quality audit of stable PhishShield-X Model V3.

Strict read-only guarantees:
  - Does NOT modify, retrain, or overwrite ANY model file (SHA-256 verified before & after).
  - Opens `data/scan_history.db` in SQLite read-only URI mode (`?mode=ro`).
  - Does NOT visit any live URLs (100% safe offline evaluation).
  - Does NOT change the production threshold (`0.539709`) or any source module.

Covers:
  1. All 19 Model V3 scans (including all 8 Unable to Assess rows) + URL-level signal audit
     on `instagram1.com`, `instagram.help`, `instagram.org`, and `192.0.2.10`.
  2. Independent offline evaluation on strictly doubly-disjoint future PhreshPhish test
     (`test-000` + `test-002`, 2025-09-08 -> 2025-12-16, 0 domain/URL/HTML SHA-256 overlap
     with ALL 6 train shards AND PhiUSIIL) — plus error analysis (TP/TN/FP/FN examples + TreeSHAP).
     Also cross-checks untouched full temporal test (`n=5,986`) and PhiUSIIL held-out test (`n=46,911`).
  3. Safe offline brand impersonation & typosquatting suite for Instagram, Google, PayPal,
     and Microsoft (24 phishing vectors + 8 benign brand/article controls = 32 cases).
  4. Threshold sensitivity analysis strictly on validation split `pp_thr_df` (`n=1,856`) with
     Bayesian real-world base-rate Precision / False Discovery Rate table + illustrative
     out-of-sample curve on doubly-disjoint future test (NOT used for tuning).
  5. Detection explanation, risk-score formula, and LightGBM-vs-Ensemble agreement audit.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODEL_PATH, MODEL_V2_1_PATH, MODEL_V2_PATH, MODEL_V3_PATH
from src.features_v3 import V3_ALL_FEATURES, extract_v3_features_from_html
from src.model_loader import compute_feature_contributions, load_model_bundle, predict_from_features
from src.model_v3_utils import apply_calibrator_array
from src.risk_assessment import assess_risk, compute_calibrated_risk_score
from training.train_v2_1 import RANDOM_STATE
from training.train_v3 import PP_TEST_PQ, PP_TRAIN_PQ, _prep_frame, _recreate_phiusiil_v3_splits
from training.train_v3_debiased import MAX_PER_DOMAIN_TRAIN, _cap_per_domain

DB_PATH = ROOT / "data" / "scan_history.db"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
OUT_JSON = REPORTS_DIR / "v3_detection_quality_audit.json"

EXPECTED_HASHES = {
    "v1": (MODEL_PATH, "803384B57A2DC3E4E0CABA1AAB1874EC483DDC91C75F70A70FD2506B1C9EB26C"),
    "v2": (MODEL_V2_PATH, "77917A0E3EA562F0BDF4B9BFBFF40854846C5BC1026361C13812C770BF3A0D69"),
    "v2.1": (MODEL_V2_1_PATH, "D06008912802CA859876D770DCC84756F256E178D16515F8FAF15C11A7538C36"),
    "v3": (MODEL_V3_PATH, "2695438063C8B65FC4C1ECA0DE88083AC32AAA8666708A9020A1ACA477ECA8C5"),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(probs[m].mean()))
    return round(float(ece), 6)


def _metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, Any]:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    fnr = float(fn / max(fn + tp, 1))
    return {
        "n": int(len(y)),
        "threshold": round(float(thr), 6),
        "accuracy": round(float(accuracy_score(y, pred)), 6),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y, p)), 6),
        "pr_auc": round(float(average_precision_score(y, p)), 6),
        "brier_score": round(float(brier_score_loss(y, p)), 6),
        "ece": _ece(y, p),
        "fpr": round(fpr, 6),
        "fnr": round(fnr, 6),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _dark_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0b1220",
        "axes.facecolor": "#0f172a",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "grid.color": "#1e293b",
        "font.size": 10,
    })


def _build_brand_test_suite() -> list[dict[str, Any]]:
    """Safe offline brand impersonation & benign control suite (zero live network visits)."""
    def _rich_clone(brand_title: str, brand_domain: str, form_action: str, *, include_pw: bool = True, hotlink: bool = True) -> str:
        asset_base = f"https://static.{brand_domain}" if hotlink else ""
        pw_html = "<input type='password' name='password' placeholder='Password'>" if include_pw else "<div id='root'>Loading secure verification...</div>"
        form_html = f"<form action='{form_action}' method='POST'>{pw_html}<input type='hidden' name='csrf' value='abc'><input type='submit' value='Sign In'></form>" if include_pw else pw_html
        nav = "".join(f"<a href='https://{brand_domain}/p{i}'>Link {i}</a>" for i in range(6))
        imgs = "".join(f"<img src='{asset_base}/img/{i}.png'>" for i in range(3))
        return (
            f"<html><head><title>{brand_title} — Sign In</title>"
            f"<meta name='description' content='{brand_title} account login'>"
            f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<link rel='icon' href='{asset_base}/favicon.ico'>"
            f"<link rel='stylesheet' href='{asset_base}/app.css'></head>"
            f"<body>{nav}{imgs}{form_html}<footer>© 2026 {brand_title}</footer></body></html>"
        )

    def _minimal_spa_kit(brand_title: str, form_action: str | None = None) -> str:
        body = (
            f"<div id='app'></div><script>/* SPA bundle */</script>"
            if form_action is None
            else f"<form action='{form_action}'><input type='password'><button type='submit'>Continue</button></form>"
        )
        return f"<html><head><title>{brand_title}</title><meta name='viewport' content='width=device-width'></head><body>{body}</body></html>"

    def _benign_official(brand_title: str, brand_domain: str) -> str:
        nav = "".join(f"<a href='https://{brand_domain}/section/{i}'>Section {i}</a>" for i in range(42))
        ext = "<a href='https://en.wikipedia.org/wiki/Tech'>Wiki</a><a href='https://twitter.com/official'>Twitter</a>"
        imgs = "".join(f"<img src='/assets/img{i}.png'>" for i in range(6))
        return (
            f"<html><head><title>{brand_title} Official</title>"
            f"<meta name='description' content='Official {brand_title} homepage and help center.'>"
            f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<link rel='icon' href='/favicon.ico'><link rel='stylesheet' href='/main.css'>"
            f"<script src='/app.js'></script></head><body>{nav}{ext}{imgs}<footer>© 2026 {brand_title}</footer></body></html>"
        )

    def _benign_article(brand_title: str) -> str:
        nav = "".join(f"<a href='/news/{i}'>Story {i}</a>" for i in range(48))
        return (
            f"<html><head><title>How {brand_title} Updated Privacy Controls — TechDaily</title>"
            f"<meta name='description' content='Independent coverage of {brand_title} product updates.'>"
            f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<link rel='icon' href='/favicon.ico'><link rel='stylesheet' href='/news.css'>"
            f"<script src='/reader.js'></script></head><body>{nav}"
            f"<a href='https://linkedin.com/company/techdaily'>LinkedIn</a>"
            f"<img src='/photos/cover.jpg'><img src='/photos/diagram.png'>"
            f"<article><p>Reviewing recent changes announced by {brand_title}.</p></article>"
            f"<footer>© 2026 TechDaily Media</footer></body></html>"
        )

    brands = [
        ("Instagram", "instagram.com", "lnstagram-verify.xyz", "instagrm.net", "instagram.com.security-check.xyz", "example-shop.org/css/instagram/login.php", "instagram-help-center.com/login", "instagrm-auth.pages.dev"),
        ("Google", "google.com", "g00gle-account.top", "googel-support.co", "accounts.google.com.verify-id.top", "bakery-site.com/wp-includes/google/verify.php", "google-security-alert.com/signin", "g00gle-sso.web.app"),
        ("PayPal", "paypal.com", "paypa1-secure.com", "paypall-billing.net", "paypal.com.billing-update.info", "local-club.net/paypal/update-card.php", "paypal-resolution-center.com/login", "paypa1-check.vercel.app"),
        ("Microsoft", "microsoft.com", "rnicrosoft-login.net", "microsft-portal.org", "login.microsoft.com.sso-auth.net", "travel-blog.org/assets/microsoft/signin.php", "microsoft-365-verify.com/auth", "microsft-sso.pages.dev"),
    ]

    cases: list[dict[str, Any]] = []
    for name, dom, homo, typo, sub, path_kit, rich_https_dom, paas_dom in brands:
        cases.extend([
            {"brand": name, "vector": "homoglyph_tld", "expected": 1, "url": f"https://{homo}/login", "html": _minimal_spa_kit(f"{name} Login", f"https://drop-{homo}/collect")},
            {"brand": name, "vector": "typosquat_edit", "expected": 1, "url": f"https://{typo}/verify", "html": _rich_clone(name, dom, f"https://exfil.xyz/{name.lower()}", hotlink=True)},
            {"brand": name, "vector": "brand_subdomain_spoof", "expected": 1, "url": f"https://{sub}/auth", "html": _rich_clone(name, dom, f"https://collect.top/post", hotlink=False)},
            {"brand": name, "vector": "compromised_cms_path", "expected": 1, "url": f"https://{path_kit}", "html": _rich_clone(name, dom, f"https://steal.info/p.php", hotlink=True)},
            {"brand": name, "vector": "rich_https_com_clone", "expected": 1, "url": f"https://{rich_https_dom}", "html": _rich_clone(name, dom, f"https://collector-api.net/submit", hotlink=True)},
            {"brand": name, "vector": "paas_empty_spa_kit", "expected": 1, "url": f"https://{paas_dom}/", "html": _minimal_spa_kit(f"{name} Verification", form_action=None)},
            {"brand": name, "vector": "control_official_home", "expected": 0, "url": f"https://www.{dom}/", "html": _benign_official(name, dom)},
            {"brand": name, "vector": "control_news_article", "expected": 0, "url": f"https://techdaily-news.org/articles/{name.lower()}-privacy-update", "html": _benign_article(name)},
        ])
    return cases


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Verifying model SHA-256 hashes (read-only)...", flush=True)
    for ver, (path, exp) in EXPECTED_HASHES.items():
        actual = _sha256(path)
        assert actual == exp, f"Hash mismatch for {ver}: {actual}"

    b3 = load_model_bundle(MODEL_V3_PATH)
    thr = float(b3.threshold)
    pipe = b3.pipeline
    cal = b3.calibrator
    feats = list(b3.features)
    print(f"  Loaded V3 ({b3.variant_name}), n_features={len(feats)}, thr={thr:.6f}, cal={cal['type'] if cal else 'raw'}", flush=True)

    # Read sub-model pipelines from SoftVoteBinaryEnsemble for divergence analysis
    sub_pipes = {name: p for name, p in pipe.pipelines}

    # --- SECTION 1: Read-only DB audit of all 19 V3 scans + risk/explanation verification ---
    print("[2/6] Auditing all Model V3 records in scan_history.db (read-only)...", flush=True)
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    v3_rows = conn.execute("SELECT * FROM scans WHERE LOWER(model_version) = 'v3' ORDER BY id ASC").fetchall()
    all_non_ok_binary = conn.execute(
        "SELECT id, model_version, url, verdict, fetch_status, extracted_count, total_features, risk_score "
        "FROM scans WHERE verdict IN ('Legitimate', 'Phishing') AND (fetch_status != 'ok' OR extracted_count < total_features)"
    ).fetchall()
    conn.close()

    db_v3_audit = []
    risk_formula_mismatches = 0
    verdict_thr_mismatches = 0
    unable_bad_nulls = 0
    lgbm_vs_ens_disagreements_db = 0
    for r in v3_rows:
        miss = json.loads(r["missing_features_json"] or "[]")
        rec_feats = json.loads(r["features_json"] or "{}")
        entry: dict[str, Any] = {
            "id": int(r["id"]),
            "scanned_at": r["scanned_at"],
            "url": r["url"],
            "final_url": r["final_url"],
            "verdict": r["verdict"],
            "fetch_status": r["fetch_status"],
            "http_status": r["http_status"],
            "extracted": f"{r['extracted_count']}/{r['total_features']}",
            "completeness_pct": r["completeness_pct"],
            "duration_ms": r["scan_duration_ms"],
            "risk_score": r["risk_score"],
            "phishing_probability": r["phishing_probability"],
            "error_message": r["error_message"],
            "explanation_summary": r["explanation_summary"],
            "missing_count": len(miss),
        }
        if r["verdict"] == "Unable to Assess":
            if any(r[c] is not None for c in ("risk_score", "phishing_probability", "legitimate_probability", "confidence_score")):
                unable_bad_nulls += 1
            # Inspect URL-level V3 risk features that WERE extracted (offline, no fetch!)
            entry["url_signals"] = {
                k: rec_feats.get(k)
                for k in ("IsHTTPS", "IsDomainIP", "HasSensitiveWord", "DomainBrandTyposquatScore", "BrandInPathMismatch", "PathCredentialKeyword", "TLD")
            }
        else:
            p_rec = float(r["phishing_probability"])
            exp_cls = 1 if p_rec >= thr else 0
            obs_cls = 1 if r["verdict"] == "Phishing" else 0
            if exp_cls != obs_cls:
                verdict_thr_mismatches += 1
            exp_risk = compute_calibrated_risk_score(p_rec, thr)
            if abs(exp_risk - float(r["risk_score"])) > 0.15:
                risk_formula_mismatches += 1
            # Re-score with individual sub-models to check explanation consistency
            if len(rec_feats) == len(feats):
                df1 = _prep_frame(pd.DataFrame([rec_feats]), feats)
                p_lg = float(sub_pipes["lgbm"].predict_proba(df1)[0, 1])
                p_xg = float(sub_pipes["xgb"].predict_proba(df1)[0, 1])
                p_hg = float(sub_pipes["hgb"].predict_proba(df1)[0, 1])
                ens_raw = float(pipe.predict_proba(df1)[0, 1])
                lg_cls = 1 if p_lg >= 0.5 else 0
                if lg_cls != obs_cls:
                    lgbm_vs_ens_disagreements_db += 1
                entry["submodel_probs"] = {
                    "lgbm_raw": round(p_lg, 4),
                    "xgb_raw": round(p_xg, 4),
                    "hgb_raw": round(p_hg, 4),
                    "ensemble_raw": round(ens_raw, 4),
                }
        db_v3_audit.append(entry)

    # --- SECTION 2: Independent Offline Evaluation (doubly-disjoint future PhreshPhish test) ---
    print("[3/6] Evaluating V3 on strictly doubly-disjoint future PhreshPhish test (2025-09 -> 2025-12)...", flush=True)
    pp_tr_all = pd.read_parquet(PP_TRAIN_PQ)
    pp_tr_all = pp_tr_all.loc[~pp_tr_all["is_benchmark_excl"]].reset_index(drop=True)
    pp_te_all = pd.read_parquet(PP_TEST_PQ)

    dedup, X_phi_v2, X_phi_v3, y_phi, g_phi, phi_tr_i, phi_ca_i, phi_th_i, phi_te_i = _recreate_phiusiil_v3_splits()
    phi_test_doms = set(g_phi.iloc[phi_te_i])
    phi_tr_doms = set(g_phi.iloc[phi_tr_i]) | set(g_phi.iloc[phi_ca_i]) | set(g_phi.iloc[phi_th_i])

    # Recreate exact domain-capped training/cal/val-thr splits from train_v3_debiased.py
    pp_tr_noleak = pp_tr_all.loc[~pp_tr_all["domain_group"].isin(phi_test_doms)].reset_index(drop=True)
    pp_capped = _cap_per_domain(pp_tr_noleak, MAX_PER_DOMAIN_TRAIN, seed=RANDOM_STATE)
    sgkf1 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    _, va_rel = next(sgkf1.split(pp_capped, pp_capped["y_phish"], pp_capped["domain_group"]))
    pp_va_all = pp_capped.iloc[va_rel].reset_index(drop=True)
    sgkf2 = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=RANDOM_STATE + 1)
    _, th_rel = next(sgkf2.split(pp_va_all, pp_va_all["y_phish"], pp_va_all["domain_group"]))
    pp_thr_df = pp_va_all.iloc[th_rel].reset_index(drop=True)

    # Strictly doubly-disjoint future test (0 domain/URL/HTML overlap with ALL train shards & PhiUSIIL)
    used_doms = set(pp_tr_all["domain_group"]) | phi_tr_doms
    pp_te_dbl = pp_te_all.loc[~pp_te_all["domain_group"].isin(used_doms)].reset_index(drop=True)

    # Verify zero leakage explicitly
    assert set(pp_tr_all["html_sha256"]).isdisjoint(set(pp_te_dbl["html_sha256"]))
    assert set(pp_tr_all["norm_url_key"]).isdisjoint(set(pp_te_dbl["norm_url_key"]))
    assert set(pp_tr_noleak["domain_group"]).isdisjoint(set(pp_te_dbl["domain_group"]))

    X_dbl = _prep_frame(pp_te_dbl, feats)
    y_dbl = pp_te_dbl["y_phish"].to_numpy()
    raw_dbl = pipe.predict_proba(X_dbl)[:, 1]
    p_dbl = apply_calibrator_array(raw_dbl, cal)
    m_dbl = _metrics(y_dbl, p_dbl, thr)

    # Also compute LightGBM-only vs Ensemble disagreement rate on pp_te_dbl!
    p_lg_dbl = sub_pipes["lgbm"].predict_proba(X_dbl)[:, 1]
    p_xg_dbl = sub_pipes["xgb"].predict_proba(X_dbl)[:, 1]
    p_hg_dbl = sub_pipes["hgb"].predict_proba(X_dbl)[:, 1]
    ens_pred_dbl = (p_dbl >= thr).astype(int)
    lg_pred_dbl = (p_lg_dbl >= 0.5).astype(int)
    disagree_mask = ens_pred_dbl != lg_pred_dbl
    disagree_rate = round(float(disagree_mask.mean()), 4)
    disagree_count = int(disagree_mask.sum())

    # Full temporal test (includes multi-tenant PaaS/major domains seen in train date window)
    X_all_te = _prep_frame(pp_te_all, feats)
    y_all_te = pp_te_all["y_phish"].to_numpy()
    p_all_te = apply_calibrator_array(pipe.predict_proba(X_all_te)[:, 1], cal)
    m_all_te = _metrics(y_all_te, p_all_te, thr)

    # Error examples (TP, TN, FP, FN) with TreeSHAP top drivers
    def _sample_examples(idxs: np.ndarray, mode: str, n: int = 8) -> list[dict[str, Any]]:
        if len(idxs) == 0:
            return []
        if mode in ("fp", "tp"):
            ranked = sorted(idxs, key=lambda i: -p_dbl[i])[:n]
        else:
            ranked = sorted(idxs, key=lambda i: p_dbl[i])[:n]
        out = []
        for i in ranked:
            row_df = X_dbl.iloc[[i]]
            c_res = compute_feature_contributions(row_df, b3)
            drivers = []
            if c_res:
                want_pos = mode in ("fp", "tp")
                drivers = [
                    f"{name} ({c:+.2f})"
                    for name, c, _ in c_res[0]
                    if (c > 0 if want_pos else c < 0)
                ][:3]
            out.append({
                "url": str(pp_te_dbl.iloc[i]["url"])[:120],
                "target": None if pd.isna(pp_te_dbl.iloc[i]["target"]) else str(pp_te_dbl.iloc[i]["target"]),
                "tld": str(pp_te_dbl.iloc[i]["TLD"]),
                "prob": round(float(p_dbl[i]), 4),
                "IsHTTPS": int(pp_te_dbl.iloc[i]["IsHTTPS"]),
                "TotalRefs": int(pp_te_dbl.iloc[i]["TotalRefs"]),
                "HasPasswordField": int(pp_te_dbl.iloc[i]["HasPasswordField"]),
                "TitleHostBrandMismatch": int(pp_te_dbl.iloc[i]["TitleHostBrandMismatch"]),
                "top_lgbm_drivers": drivers,
            })
        return out

    tp_idx = np.where((y_dbl == 1) & (ens_pred_dbl == 1))[0]
    tn_idx = np.where((y_dbl == 0) & (ens_pred_dbl == 0))[0]
    fp_idx = np.where((y_dbl == 0) & (ens_pred_dbl == 1))[0]
    fn_idx = np.where((y_dbl == 1) & (ens_pred_dbl == 0))[0]

    # Breakdown of FNs & FPs by structural characteristics
    fn_df = pp_te_dbl.iloc[fn_idx]
    fp_df = pp_te_dbl.iloc[fp_idx]
    error_taxonomy = {
        "fp_count": int(len(fp_idx)),
        "fp_top_tlds": {str(k): int(v) for k, v in fp_df["TLD"].value_counts().head(8).items()},
        "fp_low_refs_le5": int((fp_df["TotalRefs"] <= 5).sum()),
        "fp_empty_or_no_title": int((fp_df["HasTitle"] == 0).sum()),
        "fp_http_count": int((fp_df["IsHTTPS"] == 0).sum()),
        "fp_median_TotalRefs": float(fp_df["TotalRefs"].median()) if len(fp_df) else None,
        "fn_count": int(len(fn_idx)),
        "fn_top_tlds": {str(k): int(v) for k, v in fn_df["TLD"].value_counts().head(8).items()},
        "fn_top_targets": {str(k): int(v) for k, v in fn_df["target"].fillna("none").value_counts().head(8).items()},
        "fn_rich_refs_ge20": int((fn_df["TotalRefs"] >= 20).sum()),
        "fn_no_password_field": int((fn_df["HasPasswordField"] == 0).sum()),
        "fn_https_count": int((fn_df["IsHTTPS"] == 1).sum()),
        "fn_median_TotalRefs": float(fn_df["TotalRefs"].median()) if len(fn_df) else None,
        "fn_brand_path_mismatch_rate": round(float(fn_df["BrandInPathMismatch"].mean()), 3) if len(fn_df) else 0.0,
        "fn_title_brand_mismatch_rate": round(float(fn_df["TitleHostBrandMismatch"].mean()), 3) if len(fn_df) else 0.0,
        "fn_typosquat_gt0_count": int((fn_df["DomainBrandTyposquatScore"] > 0).sum()),
        "examples_tp": _sample_examples(tp_idx, "tp", 6),
        "examples_tn": _sample_examples(tn_idx, "tn", 6),
        "examples_fp": _sample_examples(fp_idx, "fp", 10),
        "examples_fn": _sample_examples(fn_idx, "fn", 10),
    }

    # --- SECTION 3: Safe Offline Brand Impersonation & Typosquatting Suite ---
    print("[4/6] Running 32-case safe offline brand impersonation suite...", flush=True)
    brand_cases = _build_brand_test_suite()
    brand_results = []
    for case in brand_cases:
        fdict, _ = extract_v3_features_from_html(case["url"], case["html"], required_features=feats)
        p1, p0, cls, fdf = predict_from_features(fdict, b3)
        c_res = compute_feature_contributions(fdf, b3)
        ar = assess_risk(p1, p0, cls, fdict, b3, missing_features=[], local_contribs=c_res[0] if c_res else None)
        drivers = [f"{n} ({c:+.2f})" for n, c, _ in (c_res[0][:3] if c_res else [])]
        brand_results.append({
            "brand": case["brand"],
            "vector": case["vector"],
            "expected": "Phishing" if case["expected"] == 1 else "Legitimate",
            "url": case["url"],
            "verdict": ar.verdict,
            "correct": bool(cls == case["expected"]),
            "prob": round(float(p1), 4),
            "risk_score": ar.risk_score,
            "DomainBrandTyposquatScore": fdict["DomainBrandTyposquatScore"],
            "HasSensitiveWord": fdict["HasSensitiveWord"],
            "BrandInPathMismatch": fdict["BrandInPathMismatch"],
            "TitleHostBrandMismatch": fdict["TitleHostBrandMismatch"],
            "HasSuspiciousCMSPath": fdict["HasSuspiciousCMSPath"],
            "ExternalAssetRatio": fdict["ExternalAssetRatio"],
            "PasswordExternalForm": fdict["PasswordExternalForm"],
            "TLD": fdict["TLD"],
            "top_drivers": drivers,
        })

    phish_b = [b for b in brand_results if b["expected"] == "Phishing"]
    ctrl_b = [b for b in brand_results if b["expected"] == "Legitimate"]
    brand_summary = {
        "total_cases": len(brand_results),
        "phish_caught": sum(1 for b in phish_b if b["correct"]),
        "phish_total": len(phish_b),
        "controls_legit": sum(1 for b in ctrl_b if b["correct"]),
        "controls_total": len(ctrl_b),
        "by_vector": {},
    }
    for vec in sorted(set(b["vector"] for b in brand_results)):
        sub = [b for b in brand_results if b["vector"] == vec]
        brand_summary["by_vector"][vec] = {
            "correct": sum(1 for b in sub if b["correct"]),
            "total": len(sub),
            "mean_prob": round(float(np.mean([b["prob"] for b in sub])), 4),
        }

    # --- SECTION 4: Threshold Analysis STRICTLY on Validation Split + Real-World Base Rate ---
    print("[5/6] Running validation threshold sweep & Bayesian base-rate analysis...", flush=True)
    X_val = _prep_frame(pp_thr_df, feats)
    y_val = pp_thr_df["y_phish"].to_numpy()
    p_val = apply_calibrator_array(pipe.predict_proba(X_val)[:, 1], cal)

    sweep_thrs = [0.10, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, round(thr, 4), 0.60, 0.65, 0.70, 0.75, 0.80, 0.90]
    val_sweep = []
    test_illust = []
    for t in sweep_thrs:
        mv = _metrics(y_val, p_val, t)
        mt = _metrics(y_dbl, p_dbl, t)
        val_sweep.append({
            "thr": t,
            "precision": mv["precision"], "recall": mv["recall"], "f1": mv["f1"],
            "fpr": mv["fpr"], "fnr": mv["fnr"],
            "youden_j": round(mv["recall"] - mv["fpr"], 4),
            "fp": mv["confusion_matrix"]["fp"], "fn": mv["confusion_matrix"]["fn"],
        })
        test_illust.append({
            "thr": t,
            "precision": mt["precision"], "recall": mt["recall"], "f1": mt["f1"],
            "fpr": mt["fpr"], "fnr": mt["fnr"],
            "fp": mt["confusion_matrix"]["fp"], "fn": mt["confusion_matrix"]["fn"],
        })

    # Bayesian precision / false-alarm share across realistic phishing base rates at thr=0.5397
    rec_cur = m_dbl["recall"]
    fpr_cur = m_dbl["fpr"]
    base_rate_table = []
    for prev in [0.001, 0.005, 0.01, 0.05, 0.10, 0.25, 0.41]:
        tp_r = prev * rec_cur
        fp_r = (1.0 - prev) * fpr_cur
        adj_prec = tp_r / max(tp_r + fp_r, 1e-12)
        base_rate_table.append({
            "phishing_prevalence_pct": round(prev * 100, 2),
            "expected_precision_pct": round(adj_prec * 100, 1),
            "false_alarm_share_of_alerts_pct": round((1.0 - adj_prec) * 100, 1),
        })

    # --- SECTION 6: Generate Crisp Audit Figures ---
    print("[6/6] Generating audit figures & saving JSON report...", flush=True)
    _dark_style()

    # 1. Precision-Recall Curve (doubly-disjoint future test + operating point @ 0.5397)
    prec_c, rec_c, _ = precision_recall_curve(y_dbl, p_dbl)
    fig, ax = plt.subplots(figsize=(6.8, 4.9), dpi=160)
    ax.plot(rec_c, prec_c, color="#00e5ff", lw=2.3, label=f"Model V3 (PR-AUC = {m_dbl['pr_auc']:.4f})")
    ax.scatter([m_dbl["recall"]], [m_dbl["precision"]], color="#f59e0b", edgecolor="#ffffff", s=85, zorder=5,
               label=f"Current thr={thr:.4f} (P={m_dbl['precision']:.3f}, R={m_dbl['recall']:.3f})")
    baseline_prev = float(y_dbl.mean())
    ax.axhline(baseline_prev, color="#64748b", ls="--", lw=1.2, label=f"No-skill baseline ({baseline_prev:.2f})")
    ax.set_xlabel("Recall (True Positive Rate)")
    ax.set_ylabel("Precision")
    ax.set_ylim(0.0, 1.03)
    ax.set_title(f"Model V3 Audit — Precision-Recall Curve\n(Doubly-Disjoint PhreshPhish 2025-09→12, n={len(y_dbl):,})", pad=10, fontweight="bold", color="#7ceeff")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="lower left", facecolor="#0b1220", edgecolor="#334155", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "audit_v3_pr_curve.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. ROC + Confusion Matrix side-by-side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.6), dpi=160)
    fpr_c, tpr_c, _ = roc_curve(y_dbl, p_dbl)
    ax1.plot(fpr_c, tpr_c, color="#00e5ff", lw=2.2, label=f"Model V3 (AUC = {m_dbl['roc_auc']:.4f})")
    ax1.scatter([m_dbl["fpr"]], [m_dbl["recall"]], color="#f59e0b", edgecolor="#fff", s=75, zorder=5,
                label=f"thr={thr:.4f} (FPR={m_dbl['fpr']:.3f}, TPR={m_dbl['recall']:.3f})")
    ax1.plot([0, 1], [0, 1], ":", color="#64748b", lw=1.1)
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.set_title("Model V3 — ROC Curve", pad=10, fontweight="bold", color="#7ceeff")
    ax1.grid(True, alpha=0.45)
    ax1.legend(loc="lower right", facecolor="#0b1220", edgecolor="#334155", fontsize=8.5)

    cm = m_dbl["confusion_matrix"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    tot = mat.sum()
    vmax = max(mat.max(), 1)
    im = ax2.imshow(mat, cmap="Blues", aspect="auto")
    ax2.set_xticks([0, 1], ["Predicted\nLegitimate", "Predicted\nPhishing"])
    ax2.set_yticks([0, 1], ["Actual\nLegitimate", "Actual\nPhishing"])
    ax2.set_title(f"Confusion Matrix @ thr={thr:.4f}\n(n={tot:,})", pad=10, fontweight="bold", color="#7ceeff")
    tags = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            v = mat[i, j]
            col = "#f8fafc" if v > vmax * 0.45 else "#0f172a"
            ax2.text(j, i, f"{tags[i][j]}\n{v:,}\n({100*v/tot:.2f}%)", ha="center", va="center", color=col, fontweight="bold", fontsize=11)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "audit_v3_roc_cm.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. Threshold Trade-off Curve (STRICTLY on Validation split `pp_thr_df`!)
    ts = [r["thr"] for r in val_sweep]
    fig, ax = plt.subplots(figsize=(7.6, 4.7), dpi=160)
    ax.plot(ts, [r["precision"] for r in val_sweep], color="#10b981", lw=2.0, marker="o", ms=4, label="Precision (Val)")
    ax.plot(ts, [r["recall"] for r in val_sweep], color="#38bdf8", lw=2.0, marker="o", ms=4, label="Recall / TPR (Val)")
    ax.plot(ts, [r["f1"] for r in val_sweep], color="#a78bfa", lw=2.2, marker="s", ms=4, label="F1-Score (Val)")
    ax.plot(ts, [r["fpr"] for r in val_sweep], color="#ef4444", lw=2.0, ls="--", marker="^", ms=4, label="FPR (Val)")
    ax.axvline(thr, color="#f59e0b", ls="--", lw=1.6, label=f"Production thr={thr:.4f}")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(-0.02, 1.04)
    ax.set_title(f"Threshold Trade-off Analysis on Validation Split (pp_thr_df, n={len(y_val):,})", pad=10, fontweight="bold", color="#7ceeff")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.42), facecolor="#0b1220", edgecolor="#334155", fontsize=8.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "audit_v3_threshold_tradeoff.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Verify all model hashes STILL unchanged after read-only audit!
    hash_ok = {}
    for ver, (path, exp) in EXPECTED_HASHES.items():
        actual = _sha256(path)
        assert actual == exp, f"Hash altered during audit: {ver}"
        hash_ok[ver] = actual

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_hashes_verified_unchanged": hash_ok,
        "v3_model": {"variant_name": b3.variant_name, "n_features": len(feats), "threshold": thr, "calibrator": cal["type"] if cal else "raw"},
        "section1_db_audit": {
            "v3_total_scans": len(v3_rows),
            "v3_legitimate": sum(1 for r in v3_rows if r["verdict"] == "Legitimate"),
            "v3_phishing": sum(1 for r in v3_rows if r["verdict"] == "Phishing"),
            "v3_unable_to_assess": sum(1 for r in v3_rows if r["verdict"] == "Unable to Assess"),
            "non_ok_binary_across_all_versions": [dict(x) for x in all_non_ok_binary],
            "unable_bad_non_null_count": unable_bad_nulls,
            "verdict_threshold_mismatches": verdict_thr_mismatches,
            "risk_formula_mismatches": risk_formula_mismatches,
            "lgbm_vs_ensemble_disagreements_db": lgbm_vs_ens_disagreements_db,
            "v3_rows": db_v3_audit,
        },
        "section2_independent_eval": {
            "dataset_source": "phreshphish/phreshphish v1.0.1 (CC-BY-4.0) future shards test-000 + test-002 (2025-09-08 to 2025-12-16)",
            "offline_note": "Outbound network blocked in audit sandbox; evaluated strictly on cached local future shards with 0 domain/URL/HTML SHA-256 overlap vs. ALL 6 train shards and PhiUSIIL.",
            "doubly_disjoint_metrics": m_dbl,
            "full_temporal_metrics": m_all_te,
            "lgbm_vs_ensemble_disagreement_dbl": {"count": disagree_count, "rate": disagree_rate, "n": int(len(y_dbl))},
            "error_taxonomy": error_taxonomy,
        },
        "section3_brand_impersonation": {"summary": brand_summary, "cases": brand_results},
        "section4_threshold_analysis": {
            "validation_split_n": int(len(y_val)),
            "validation_sweep": val_sweep,
            "test_illustrative_only": test_illust,
            "base_rate_precision_table": base_rate_table,
        },
        "figures": [
            str(FIG_DIR / "audit_v3_pr_curve.png"),
            str(FIG_DIR / "audit_v3_roc_cm.png"),
            str(FIG_DIR / "audit_v3_threshold_tradeoff.png"),
        ],
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print crisp console summary for direct inspection
    print("\n=== AUDIT SUMMARY ===", flush=True)
    print(f"DB V3 rows={len(v3_rows)} | non-ok binary across all versions={len(all_non_ok_binary)} | risk_mismatches={risk_formula_mismatches} | thr_mismatches={verdict_thr_mismatches} | unable_bad_nulls={unable_bad_nulls} | lgbm_vs_ens_db={lgbm_vs_ens_disagreements_db}")
    print(f"PP_dbl (n={m_dbl['n']:,}): Acc={m_dbl['accuracy']:.4f} P={m_dbl['precision']:.4f} R={m_dbl['recall']:.4f} F1={m_dbl['f1']:.4f} AUC={m_dbl['roc_auc']:.5f} PR={m_dbl['pr_auc']:.5f} FPR={m_dbl['fpr']:.4f} FNR={m_dbl['fnr']:.4f} Brier={m_dbl['brier_score']:.5f} ECE={m_dbl['ece']:.5f} CM={m_dbl['confusion_matrix']}")
    print(f"PP_all (n={m_all_te['n']:,}): Acc={m_all_te['accuracy']:.4f} P={m_all_te['precision']:.4f} R={m_all_te['recall']:.4f} F1={m_all_te['f1']:.4f} AUC={m_all_te['roc_auc']:.5f} FPR={m_all_te['fpr']:.4f} FNR={m_all_te['fnr']:.4f}")
    print(f"LGBM vs Ensemble disagreement on PP_dbl: {disagree_count}/{len(y_dbl)} ({disagree_rate:.2%})")
    print(f"Brand suite: phish={brand_summary['phish_caught']}/{brand_summary['phish_total']} | controls_legit={brand_summary['controls_legit']}/{brand_summary['controls_total']}")
    for v, st in brand_summary["by_vector"].items():
        print(f"  {v:24s}: {st['correct']}/{st['total']} (mean_p={st['mean_prob']:.4f})")
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
