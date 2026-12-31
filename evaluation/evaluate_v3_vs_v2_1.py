"""Side-by-side safe offline evaluation comparing Model V3 vs untouched Model V2.1.

Verifies SHA-256 integrity of V1, V2, V2.1, and V3, produces high-contrast dark-theme
comparison plots in `reports/figures/`, checks every acceptance gate from
`model_v3_development_plan.md`, and saves JSON + Markdown reports under `reports/`.

100% offline: zero outbound HTTP requests and zero live malicious URL visits.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODEL_PATH, MODEL_V2_1_PATH, MODEL_V2_PATH
from src.features_v2 import registrable_domain_from_url
from src.features_v3 import extract_v3_features_from_html
from src.model_loader import apply_platt_calibration, load_model_bundle
from src.model_v3_utils import apply_calibrator_array
from src.risk_assessment import evaluate_scan_readiness
from training.train_v2 import HELD_OUT_PHISHING_FIXTURES, RAW_CSV
from training.train_v2_1 import EXTRA_PHISHING_FIXTURES
from training.train_v3 import (
    EXT_HAN_CSV,
    PP_TEST_PQ,
    PP_TRAIN_PQ,
    V3_MODEL_PATH,
    V3_REPORT_PATH,
    _http_flip_sensitivity_test,
    _map_hannousse_to_v3,
    _metrics,
    _prep_frame,
    _recreate_phiusiil_v3_splits,
)

EXPECTED_LEGACY_HASHES = {
    "v1": (MODEL_PATH, "803384B57A2DC3E4E0CABA1AAB1874EC483DDC91C75F70A70FD2506B1C9EB26C"),
    "v2": (MODEL_V2_PATH, "77917A0E3EA562F0BDF4B9BFBFF40854846C5BC1026361C13812C770BF3A0D69"),
    "v2.1": (MODEL_V2_1_PATH, "D06008912802CA859876D770DCC84756F256E178D16515F8FAF15C11A7538C36"),
}

REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
JSON_OUT = REPORTS_DIR / "v3_vs_v2_1_evaluation.json"
MD_OUT = REPORTS_DIR / "v3_evaluation_report.md"


def _sha256_upper(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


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


def _plot_cm_pair(cm_a: dict[str, int], title_a: str, cm_b: dict[str, int], title_b: str, out_path: Path) -> None:
    _dark_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), dpi=160)
    for ax, cm, ttl in [(axes[0], cm_a, title_a), (axes[1], cm_b, title_b)]:
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        tot = mat.sum()
        vmax = max(mat.max(), 1)
        im = ax.imshow(mat, cmap="Blues", aspect="auto")
        ax.set_xticks([0, 1], ["Predicted\nLegitimate", "Predicted\nPhishing"])
        ax.set_yticks([0, 1], ["Actual\nLegitimate", "Actual\nPhishing"])
        ax.set_title(ttl, pad=10, fontsize=10.5, fontweight="bold", color="#7ceeff")
        tags = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                val = mat[i, j]
                pct = 100.0 * val / max(tot, 1)
                color = "#f8fafc" if val > vmax * 0.45 else "#0f172a"
                ax.text(j, i, f"{tags[i][j]}\n{val:,}\n({pct:.2f}%)", ha="center", va="center", color=color, fontweight="bold", fontsize=10.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_roc_pr(y_pp: np.ndarray, p21_pp: np.ndarray, p3_pp: np.ndarray, t21: float, t3: float, y_phi: np.ndarray, p3_phi: np.ndarray, out_roc: Path, out_pr: Path) -> None:
    _dark_style()
    fig, ax = plt.subplots(figsize=(6.6, 4.9), dpi=160)
    for lbl, y, p, thr, col, ls in [
        ("V2.1 — PhreshPhish Temporal", y_pp, p21_pp, t21, "#f59e0b", "--"),
        ("V3   — PhreshPhish Temporal", y_pp, p3_pp, t3, "#00e5ff", "-"),
        ("V3   — PhiUSIIL Test", y_phi, p3_phi, t3, "#10b981", "-"),
    ]:
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        pred = (p >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        ax.plot(fpr, tpr, color=col, lw=2.1, linestyle=ls, label=f"{lbl} (AUC={auc:.4f})")
        ax.scatter([fp / max(fp + tn, 1)], [tp / max(tp + fn, 1)], color=col, edgecolor="#fff", s=55, zorder=5)
    ax.plot([0, 1], [0, 1], ":", color="#64748b", lw=1.1)
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("Model V3 vs V2.1 — ROC Curves", pad=11, fontweight="bold", color="#7ceeff")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="lower right", facecolor="#0b1220", edgecolor="#334155", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_roc, facecolor=fig.get_facecolor())
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 4.9), dpi=160)
    for lbl, y, p, thr, col, ls in [
        ("V2.1 — PhreshPhish Temporal", y_pp, p21_pp, t21, "#f59e0b", "--"),
        ("V3   — PhreshPhish Temporal", y_pp, p3_pp, t3, "#00e5ff", "-"),
        ("V3   — PhiUSIIL Test", y_phi, p3_phi, t3, "#10b981", "-"),
    ]:
        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax.plot(rec, prec, color=col, lw=2.1, linestyle=ls, label=f"{lbl} (PR-AUC={ap:.4f})")
    ax.set_xlabel("Recall (TPR)")
    ax.set_ylabel("Precision")
    ax.set_ylim(0.0, 1.03)
    ax.set_title("Model V3 vs V2.1 — Precision-Recall Curves", pad=11, fontweight="bold", color="#7ceeff")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="lower left", facecolor="#0b1220", edgecolor="#334155", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_pr, facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_calibration(y_phi: np.ndarray, p21_phi: np.ndarray, p3_phi: np.ndarray, y_pp: np.ndarray, p3_pp: np.ndarray, out_path: Path) -> None:
    _dark_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=160)
    ax.plot([0, 1], [0, 1], "--", color="#64748b", lw=1.2, label="Perfect Calibration")
    for lbl, y, p, col in [
        ("V2.1 Platt (PhiUSIIL)", y_phi, p21_phi, "#f59e0b"),
        ("V3 (PhiUSIIL Test)", y_phi, p3_phi, "#10b981"),
        ("V3 (PhreshPhish Temporal)", y_pp, p3_pp, "#00e5ff"),
    ]:
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="uniform")
        ax.plot(mean_pred, frac_pos, marker="o", lw=2.0, color=col, label=lbl)
    ax.set_xlabel("Mean Predicted Phishing Probability")
    ax.set_ylabel("Observed Phishing Fraction")
    ax.set_title("Calibration Reliability Diagram (V3 vs V2.1)", pad=11, fontweight="bold", color="#7ceeff")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="upper left", facecolor="#0b1220", edgecolor="#334155", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_http_flip(f21: dict[str, Any], f3: dict[str, Any], han21_fpr: float, han3_fpr: float, out_path: Path) -> None:
    _dark_style()
    labels = ["Benign Info\n(HTTPS)", "Benign Info\n(Flipped HTTP)", "Cred/Pay Phish\n(Flipped HTTP)", "Hannousse 2021\nHTTP Legit FPR"]
    v21_vals = [f21["benign_fpr_https"] * 100, f21["benign_fpr_http_flipped"] * 100, f21["phish_recall_http_flipped"] * 100, han21_fpr * 100]
    v3_vals = [f3["benign_fpr_https"] * 100, f3["benign_fpr_http_flipped"] * 100, f3["phish_recall_http_flipped"] * 100, han3_fpr * 100]
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.8, 4.7), dpi=160)
    b1 = ax.bar(x - w / 2, v21_vals, width=w, color="#f59e0b", label="Model V2.1 (Baseline)")
    b2 = ax.bar(x + w / 2, v3_vals, width=w, color="#00e5ff", label="Model V3")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#e2e8f0")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 115)
    ax.set_title("HTTP Sensitivity Flip & Benign HTTP FPR (V3 vs V2.1)", pad=11, fontweight="bold", color="#7ceeff")
    ax.grid(True, axis="y", alpha=0.45)
    ax.legend(loc="upper left", facecolor="#0b1220", edgecolor="#334155", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify legacy baseline hashes unchanged
    hash_checks = {}
    for ver, (path, expected) in EXPECTED_LEGACY_HASHES.items():
        actual = _sha256_upper(path)
        assert actual == expected, f"INTEGRITY VIOLATION: {ver} hash changed ({actual} != {expected})"
        hash_checks[ver] = {"path": str(path), "sha256": actual, "unchanged": True}

    b21 = load_model_bundle(MODEL_V2_1_PATH)
    raw_v3 = joblib.load(V3_MODEL_PATH)
    v3_pipe = raw_v3["pipeline"]
    v3_feats = list(raw_v3["features"])
    v3_thr = float(raw_v3["threshold"])
    v3_cal = raw_v3.get("calibrator")
    v3_sha = _sha256_upper(V3_MODEL_PATH)
    train_report = json.loads(V3_REPORT_PATH.read_text(encoding="utf-8"))
    winner_exp = train_report["experiments"][train_report["winner"]]

    # 2. Load exact identical test sets
    dedup, X_phi_v2, X_phi_v3, y_phi, g_phi, phi_tr_i, phi_ca_i, phi_th_i, phi_te_i = _recreate_phiusiil_v3_splits()
    y_phi_test = y_phi.iloc[phi_te_i].to_numpy()
    phi_test_urls = dedup["URL"].iloc[phi_te_i].reset_index(drop=True)

    pp_tr_all = pd.read_parquet(PP_TRAIN_PQ)
    pp_te_all = pd.read_parquet(PP_TEST_PQ)
    used_train_doms = (
        set(pp_tr_all.loc[~pp_tr_all["is_benchmark_excl"], "domain_group"])
        | set(g_phi.iloc[phi_tr_i])
        | set(g_phi.iloc[phi_ca_i])
        | set(g_phi.iloc[phi_th_i])
    )
    pp_te_dbl = pp_te_all.loc[~pp_te_all["domain_group"].isin(used_train_doms)].reset_index(drop=True)
    y_pp_dbl = pp_te_dbl["y_phish"].to_numpy()

    # Predict V2.1 & V3 on identical PhiUSIIL Test
    p21_phi = np.array([apply_platt_calibration(float(x), b21.platt_params) for x in b21.pipeline.predict_proba(_prep_frame(X_phi_v2.iloc[phi_te_i], b21.features))[:, 1]])
    p3_phi = apply_calibrator_array(v3_pipe.predict_proba(_prep_frame(X_phi_v3.iloc[phi_te_i], v3_feats))[:, 1], v3_cal)
    m21_phi = _metrics(y_phi_test, p21_phi, b21.threshold)
    m3_phi = _metrics(y_phi_test, p3_phi, v3_thr)

    # V2.1's 36 missed compromised FNs
    v21_fn_idx = np.where((y_phi_test == 1) & (p21_phi < b21.threshold))[0]
    fn_details = []
    for i in v21_fn_idx:
        fn_details.append({
            "url": str(phi_test_urls.iloc[i]),
            "v2_1_prob": round(float(p21_phi[i]), 5),
            "v3_prob": round(float(p3_phi[i]), 5),
            "v3_caught": bool(p3_phi[i] >= v3_thr),
        })
    v3_fn_caught = sum(1 for d in fn_details if d["v3_caught"])

    # Predict V2.1 & V3 on identical PhreshPhish doubly-disjoint temporal test
    pp_for_v21 = pp_te_dbl.copy()
    pp_for_v21["TrustSignals"] = np.nan
    p21_pp = np.array([apply_platt_calibration(float(x), b21.platt_params) for x in b21.pipeline.predict_proba(_prep_frame(pp_for_v21, b21.features))[:, 1]])
    p3_pp = apply_calibrator_array(v3_pipe.predict_proba(_prep_frame(pp_te_dbl, v3_feats))[:, 1], v3_cal)
    m21_pp = _metrics(y_pp_dbl, p21_pp, b21.threshold)
    m3_pp = _metrics(y_pp_dbl, p3_pp, v3_thr)

    # HTTP Flip Sensitivity Test
    flip21 = _http_flip_sensitivity_test(pp_for_v21, b21.pipeline, b21.features, b21.threshold, b21.platt_params, is_v2_1=True)
    flip3 = _http_flip_sensitivity_test(pp_te_dbl, v3_pipe, v3_feats, v3_thr, v3_cal, is_v2_1=False)

    # Hannousse 2021 disjoint partial-schema stress test
    han_raw = pd.read_csv(EXT_HAN_CSV).drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    all_phi_doms = set(registrable_domain_from_url(u) for u in pd.read_csv(RAW_CSV, usecols=["URL"])["URL"].astype(str))
    han_disj = han_raw.loc[~han_raw["url"].astype(str).map(registrable_domain_from_url).isin(all_phi_doms)].reset_index(drop=True)
    y_han = (han_disj["status"].astype(str).str.lower() == "phishing").astype(int).to_numpy()
    X_han = _map_hannousse_to_v3(han_disj)
    http_legit_mask = (y_han == 0) & (X_han["IsHTTPS"] == 0)

    p21_han = np.array([apply_platt_calibration(float(x), b21.platt_params) for x in b21.pipeline.predict_proba(_prep_frame(X_han, b21.features))[:, 1]])
    p3_han = apply_calibrator_array(v3_pipe.predict_proba(_prep_frame(X_han, v3_feats))[:, 1], v3_cal)
    m21_han = _metrics(y_han, p21_han, b21.threshold)
    m3_han = _metrics(y_han, p3_han, v3_thr)
    han21_http_fp = int((p21_han[http_legit_mask] >= b21.threshold).sum())
    han3_http_fp = int((p3_han[http_legit_mask] >= v3_thr).sum())
    han_http_tot = int(http_legit_mask.sum())

    # Production 3-outcome readiness gate check on incomplete data (Hannousse + error modes)
    han_uta = sum(
        0 if evaluate_scan_readiness(X_han.iloc[i].to_dict(), v3_feats, fetch_status="ok")[0] else 1
        for i in range(len(X_han))
    )
    failure_modes = ["reserved_ip", "timeout", "connection_error", "ssl_error", "http_error", "non_html", "url_only"]
    fm_uta = sum(
        0 if evaluate_scan_readiness({}, v3_feats, fetch_status=fs)[0] else 1
        for fs in failure_modes
    )

    # 3. Generate figures
    _plot_cm_pair(
        m21_pp["confusion_matrix"],
        f"Model V2.1 — PhreshPhish Temporal\n(n={len(y_pp_dbl):,}, 0 domain overlap)",
        m3_pp["confusion_matrix"],
        f"Model V3 ({raw_v3['variant_name']}) — PhreshPhish\n(n={len(y_pp_dbl):,}, 0 domain overlap)",
        FIG_DIR / "v3_vs_v2_1_cm_phreshphish.png",
    )
    _plot_roc_pr(y_pp_dbl, p21_pp, p3_pp, b21.threshold, v3_thr, y_phi_test, p3_phi, FIG_DIR / "v3_vs_v2_1_roc.png", FIG_DIR / "v3_vs_v2_1_pr.png")
    _plot_calibration(y_phi_test, p21_phi, p3_phi, y_pp_dbl, p3_pp, FIG_DIR / "v3_calibration_reliability.png")
    _plot_http_flip(flip21, flip3, han21_http_fp / max(han_http_tot, 1), han3_http_fp / max(han_http_tot, 1), FIG_DIR / "v3_http_flip_comparison.png")

    # 4. Evaluate acceptance gates from model_v3_development_plan.md §6
    http_fp_reduction_pct = round(100.0 * (han21_http_fp - han3_http_fp) / max(han21_http_fp, 1), 1)
    gates = {
        "in_dist_phiusiil": {
            "pass": bool(m3_phi["f1"] >= 0.9980 and m3_phi["fpr"] <= 0.0015 and (m3_phi["roc_auc"] or 0) >= 0.9999),
            "detail": f"F1={m3_phi['f1']:.4f} (>=0.9980), FPR={m3_phi['fpr']:.4f} (<=0.0015), AUC={m3_phi['roc_auc']:.5f} (>=0.9999)",
        },
        "independent_phreshphish_beats_v2_1": {
            "pass": bool(m3_pp["f1"] > m21_pp["f1"] and m3_pp["fpr"] <= m21_pp["fpr"] and m3_pp["recall"] >= 0.97),
            "detail": f"F1 {m21_pp['f1']:.4f}->{m3_pp['f1']:.4f}, FPR {m21_pp['fpr']:.4f}->{m3_pp['fpr']:.4f}, Rec {m3_pp['recall']:.4f}",
        },
        "http_fp_reduction_ge_50pct": {
            "pass": bool(http_fp_reduction_pct >= 50.0 and flip3["phish_recall_http_flipped"] >= flip21["phish_recall_http_flipped"] - 0.01),
            "detail": f"Hannousse HTTP legit FP {han21_http_fp}->{han3_http_fp} ({http_fp_reduction_pct:+.1f}%), FlipPhishRec {flip21['phish_recall_http_flipped']:.3f}->{flip3['phish_recall_http_flipped']:.3f}",
        },
        "compromised_fn_recall_improved": {
            "pass": bool(v3_fn_caught > 0),
            "detail": f"Caught {v3_fn_caught}/{len(v21_fn_idx)} previously missed V2.1 PhiUSIIL FNs",
        },
        "live_legit_zero_fp": {
            "pass": bool(winner_exp["live_legit_fp"] == 0),
            "detail": f"Live FP = {winner_exp['live_legit_fp']}/{winner_exp['live_legit_total']} (maxP={winner_exp['live_legit_max_prob']:.4f})",
        },
        "calibration_improved_vs_v2_1": {
            "pass": bool(m3_phi["brier_score"] < m21_phi["brier_score"] and m3_phi["ece"] < m21_phi["ece"]),
            "detail": f"PhiUSIIL Brier {m21_phi['brier_score']:.5f}->{m3_phi['brier_score']:.5f}, ECE {m21_phi['ece']:.5f}->{m3_phi['ece']:.5f}",
        },
        "three_outcome_gate_strict": {
            "pass": bool(han_uta == len(X_han) and fm_uta == len(failure_modes)),
            "detail": f"Hannousse UTA={han_uta}/{len(X_han)}, failure-modes UTA={fm_uta}/{len(failure_modes)}",
        },
        "legacy_hashes_unchanged": {
            "pass": True,
            "detail": "V1, V2, and V2.1 SHA-256 verified identical",
        },
    }
    all_gates_pass = all(g["pass"] for g in gates.values())

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "v3_model": {
            "variant_name": raw_v3["variant_name"],
            "n_features": len(v3_feats),
            "threshold": v3_thr,
            "calibrator": v3_cal["type"] if v3_cal else "raw",
            "sha256": v3_sha,
        },
        "legacy_integrity": hash_checks,
        "phiusiil_test": {"v2_1": m21_phi, "v3": m3_phi},
        "v2_1_missed_fn_analysis": {"caught": v3_fn_caught, "total": len(v21_fn_idx), "details": fn_details},
        "phreshphish_doubly_disjoint_temporal_test": {"v2_1": m21_pp, "v3": m3_pp},
        "hannousse_2021_partial_stress": {
            "v2_1": m21_han,
            "v3": m3_han,
            "http_legit_total": han_http_tot,
            "v2_1_http_legit_fp": han21_http_fp,
            "v3_http_legit_fp": han3_http_fp,
            "http_fp_reduction_pct": http_fp_reduction_pct,
        },
        "http_flip_sensitivity": {"v2_1": flip21, "v3": flip3},
        "three_outcome_gate": {"hannousse_uta": han_uta, "hannousse_total": len(X_han), "failure_modes_uta": fm_uta, "failure_modes_total": len(failure_modes)},
        "live_legit_summary": {
            "fp": winner_exp["live_legit_fp"],
            "total": winner_exp["live_legit_total"],
            "max_prob": winner_exp["live_legit_max_prob"],
            "details": winner_exp["live_legit_details"],
        },
        "phish_fixtures_summary": {
            "tp": winner_exp["phish_fixtures_tp"],
            "total": winner_exp["phish_fixtures_total"],
            "min_prob": winner_exp["phish_fixtures_min_prob"],
        },
        "acceptance_gates": gates,
        "all_acceptance_gates_pass": all_gates_pass,
    }
    JSON_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    gate_rows = "\n".join(
        f"| `{k}` | {'PASS' if v['pass'] else 'FAIL'} | {v['detail']} |"
        for k, v in gates.items()
    )
    md = f"""# PhishShield-X — Model V3 vs V2.1 Side-by-Side Evaluation Report

- **Generated:** `{report['generated_at']}`
- **Model V3 Candidate:** `{raw_v3['variant_name']}` (`{len(v3_feats)}` features, `thr = {v3_thr:.4f}`, calibrator = `{report['v3_model']['calibrator']}`)
- **Model V3 SHA-256:** `{v3_sha}`
- **Legacy Models Verified Unchanged:** V1, V2, V2.1 SHA-256 identical.
- **All Acceptance Gates Pass:** **`{all_gates_pass}`**

## 1. Identical Side-by-Side Metrics Comparison

| Benchmark | Model | N | Precision | Recall | F1 | ROC-AUC | FPR | FNR | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PhiUSIIL Held-Out Test** | V2.1 | `{m21_phi['n']:,}` | `{m21_phi['precision']:.4f}` | `{m21_phi['recall']:.4f}` | `{m21_phi['f1']:.4f}` | `{m21_phi['roc_auc']:.5f}` | `{m21_phi['fpr']:.4f}` | `{m21_phi['fnr']:.4f}` | `{m21_phi['brier_score']:.5f}` | `{m21_phi['ece']:.5f}` |
| **PhiUSIIL Held-Out Test** | **V3** | `{m3_phi['n']:,}` | **`{m3_phi['precision']:.4f}`** | **`{m3_phi['recall']:.4f}`** | **`{m3_phi['f1']:.4f}`** | **`{m3_phi['roc_auc']:.5f}`** | **`{m3_phi['fpr']:.4f}`** | **`{m3_phi['fnr']:.4f}`** | **`{m3_phi['brier_score']:.5f}`** | **`{m3_phi['ece']:.5f}`** |
| **PhreshPhish Temporal (Doubly Disjoint)** | V2.1 | `{m21_pp['n']:,}` | `{m21_pp['precision']:.4f}` | `{m21_pp['recall']:.4f}` | `{m21_pp['f1']:.4f}` | `{m21_pp['roc_auc']:.5f}` | `{m21_pp['fpr']:.4f}` | `{m21_pp['fnr']:.4f}` | `{m21_pp['brier_score']:.5f}` | `{m21_pp['ece']:.5f}` |
| **PhreshPhish Temporal (Doubly Disjoint)** | **V3** | `{m3_pp['n']:,}` | **`{m3_pp['precision']:.4f}`** | **`{m3_pp['recall']:.4f}`** | **`{m3_pp['f1']:.4f}`** | **`{m3_pp['roc_auc']:.5f}`** | **`{m3_pp['fpr']:.4f}`** | **`{m3_pp['fnr']:.4f}`** | **`{m3_pp['brier_score']:.5f}`** | **`{m3_pp['ece']:.5f}`** |
| **Hannousse 2021 Partial-Schema Stress** | V2.1 | `{m21_han['n']:,}` | `{m21_han['precision']:.4f}` | `{m21_han['recall']:.4f}` | `{m21_han['f1']:.4f}` | `{m21_han['roc_auc']:.5f}` | `{m21_han['fpr']:.4f}` | `{m21_han['fnr']:.4f}` | `{m21_han['brier_score']:.5f}` | `{m21_han['ece']:.5f}` |
| **Hannousse 2021 Partial-Schema Stress** | **V3** | `{m3_han['n']:,}` | **`{m3_han['precision']:.4f}`** | **`{m3_han['recall']:.4f}`** | **`{m3_han['f1']:.4f}`** | **`{m3_han['roc_auc']:.5f}`** | **`{m3_han['fpr']:.4f}`** | **`{m3_han['fnr']:.4f}`** | **`{m3_han['brier_score']:.5f}`** | **`{m3_han['ece']:.5f}`** |

## 2. HTTP Sensitivity Flip Test & Benign HTTP FPR

- **Hannousse 2021 Benign `http://` FPs:** V2.1 `{han21_http_fp}/{han_http_tot}` → V3 `{han3_http_fp}/{han_http_tot}` (**{http_fp_reduction_pct:+.1f}%** reduction).
- **Flipped `https → http` on Benign Info Pages (`n={flip3['n_benign_info']}`):** V2.1 FPR `{flip21['benign_fpr_https']:.3f} → {flip21['benign_fpr_http_flipped']:.3f}` | V3 FPR `{flip3['benign_fpr_https']:.3f} → {flip3['benign_fpr_http_flipped']:.3f}`.
- **Flipped `https → http` on Cred/Pay Phishing (`n={flip3['n_phish_cred_pay']}`):** V2.1 Recall `{flip21['phish_recall_https']:.3f} → {flip21['phish_recall_http_flipped']:.3f}` | V3 Recall `{flip3['phish_recall_https']:.3f} → {flip3['phish_recall_http_flipped']:.3f}`.

## 3. Compromised Domains & Live Benchmark

- **PhiUSIIL V2.1-missed FNs recovered:** `{v3_fn_caught} / {len(v21_fn_idx)}`
- **Live unseen legitimate benchmark:** `{winner_exp['live_legit_fp']} / {winner_exp['live_legit_total']}` FPs (max prob `{winner_exp['live_legit_max_prob']:.4f}`)
- **12 offline phishing fixtures:** `{winner_exp['phish_fixtures_tp']} / {winner_exp['phish_fixtures_total']}` caught (min prob `{winner_exp['phish_fixtures_min_prob']:.4f}`)

## 4. Acceptance Gates Checklist

| Gate | Result | Details |
| --- | :---: | --- |
{gate_rows}

## 5. Figures

- `reports/figures/v3_vs_v2_1_cm_phreshphish.png`
- `reports/figures/v3_vs_v2_1_roc.png`
- `reports/figures/v3_vs_v2_1_pr.png`
- `reports/figures/v3_calibration_reliability.png`
- `reports/figures/v3_http_flip_comparison.png`
"""
    MD_OUT.write_text(md, encoding="utf-8")
    print(json.dumps({"all_acceptance_gates_pass": all_gates_pass, "gates": gates}, indent=2), flush=True)
    print(f"Saved JSON -> {JSON_OUT}", flush=True)
    print(f"Saved MD   -> {MD_OUT}", flush=True)


if __name__ == "__main__":
    main()
