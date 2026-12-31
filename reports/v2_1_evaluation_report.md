# PhishShield-X Model V2.1 — Comprehensive Offline Evaluation Report

- **Generated:** `2026-12-27T03:59:45+00:00`
- **Evaluated Model:** `v2.1` (`v2_1_deeplink_safe_no_urllen_platt`, `51` features, `thr = 0.9`, Platt-calibrated)
- **Model SHA-256 (verified unmodified):** `d06008912802ca859876d770dcc84756f256e178d16515f8faf15c11a7538c36`
- **Safety:** 100% offline — zero live malicious URLs visited, zero model retraining or overwrite.

## 1. Dataset Provenance & Zero-Leakage Audit

| Dataset | Source | Rows Evaluated | Class Balance | Overlap w/ Training | Schema Coverage |
| --- | --- | ---: | --- | --- | --- |
| **PhiUSIIL Held-Out Test** | UCI ML Repository #967 (`sha256:a236549cd369...`) | `46,911` | `26,964` Legit / `19,947` Phish | **0 domains, 0 URLs** across all 4 splits | `51 / 51` (100%) |
| **Hannousse & Yahiouche (2021)** | Mendeley DOI `10.17632/c2gw7fy2j4` (`sha256:21093e2902e5...`) | `8,281` *(after removing `3,148` overlapping domains & dupes)* | `4,307` Legit / `3,974` Phish | **0 domains, 0 URLs** vs full PhiUSIIL | `33 / 51` (64.7%; `18` `NaN`) |

## 2. Classification Metrics Summary

| Metric | PhiUSIIL Held-Out Test (`51/51`, Exact Schema) | Hannousse 2021 Disjoint (`33/51` Partial-Schema Stress Test) |
| --- | ---: | ---: |
| **Accuracy** | `0.9986` | `0.6557` |
| **Precision** | `0.9985` | `0.5862` |
| **Recall (TPR)** | `0.9982` | `0.9610` |
| **F1-Score** | `0.9983` | `0.7282` |
| **ROC-AUC** | `0.99997` | `0.84473` |
| **PR-AUC** | `0.99997` | `0.82678` |
| **False Positive Rate (FPR)** | `0.0011` | `0.6260` |
| **False Negative Rate (FNR)** | `0.0018` | `0.0390` |
| **Brier Score / ECE** | `0.00144 / 0.00169` | `0.34441 / 0.34042` |
| **Confusion Matrix** | `TN=26,934, FP=30, FN=36, TP=19,911` | `TN=1,611, FP=2,696, FN=155, TP=3,819` |

> **Important Scientific Note:** Hannousse (2021) does **not** supply `18` of V2.1's HTML features (e.g., `ResourceCount`, `NoOfImage`, `NoOfJS`, `HasSocialNet`, `HasDescription`, `HasFavicon`, `IsResponsive`, `HasPasswordField`, `HasExternalFormSubmit`, `Robots`). Those features were left strictly as `NaN` (never fabricated). Track 2b measures cross-dataset **stress-test degradation** with missing HTML features, NOT full 51/51 live accuracy.

## 3. Three-Outcome Evaluation (`Legitimate`, `Phishing`, `Unable to Assess`)

- **PhiUSIIL Held-Out Test (`51/51` complete):** `Legitimate = 26,970`, `Phishing = 19,941`, `Unable to Assess = 0` (0% abstention).
- **Hannousse 2021 via Production Gate (`33/51` incomplete):** **`Unable to Assess = 8,281 / 8,281` (`100.0%`)** — confirms the system refuses to guess when critical webpage features are absent.
- **Hannousse 2021 URL-only check (`n = 200`):** **`Unable to Assess = 200 / 200`**.
- **Offline failure modes (`reserved_ip`, `timeout`, `connection_error`, `ssl_error`, `http_error`, `non_html`, `url_only`):** **`9 / 9` → `Unable to Assess`** (0 falsely labeled Phishing).
- **Disjoint offline phishing fixtures (`51/51` complete):** **`12 / 12` → `Phishing` (`100%` recall)**.

## 4. Error Analysis Summary

- **PhiUSIIL Test False Positives (`FP = 30`, `FPR = 0.0011`):** Median `TotalRefs = 5.0` (ultra-sparse legitimate pages such as `listofcountriesoftheworld.com` with `TotalRefs=2`, `riograndevirtual.com.br` with `TotalRefs=1`, and `discoverylife.com` with `TotalRefs=2`). Top TLDs: `{'com': 8, 'org': 4, 'in': 3, 'ru': 2, 'info': 2}`.
- **PhiUSIIL Test False Negatives (`FN = 36`, `FNR = 0.0018`):** **100%** (`pct_IsHTTPS = 1.0`) use HTTPS, median `TotalRefs = 17.5`, `HasSocialNet = 16.7%`. Many are **compromised legitimate sites hosting phishing kits in subdirectories** (e.g., `invision.gr/css/dhl/card.php` with `35` refs, `39` resources, `HasSocialNet=1`, and `airwickairconditioning.com.au/wp-includes/content/content.php` with `69` refs, `39` resources, `HasSocialNet=1`). Top TLDs: `{'com': 16, 'net': 3, 'de': 2, 'es': 2, 'coop': 1}`.
- **Hannousse 2021 Partial-Schema Stress-Test FPs (`FP = 2,696`, `FPR = 0.6260`) & FNs (`FN = 155`, `FNR = 0.0390`):**
  - *Why FPR spiked when bypassing the gate:* Two compounding factors — **(1)** 18 missing critical HTML features (`HasSocialNet`, `ResourceCount`, `HasDescription`, `HasFavicon`, `IsResponsive`, `HasPasswordField`, `HasExternalFormSubmit`, `Robots`, etc.) left as `NaN` routed legitimate rows toward Phishing; **(2)** PhiUSIIL had **100% HTTPS** legitimate sites, so Model V2.1 assigns **`+3.05` to `+3.36` logits** to `http://` sites (`IsHTTPS = 0`), heavily penalizing legitimate 2020 HTTP websites in Hannousse 2021!
  - *Why FNs occurred (`155` of `3,974`):* **100%** (`pct_IsHTTPS = 1.0`) were HTTPS phishing sites with rich hyperlink counts (median `TotalRefs = 56.0`), e.g. `couchpop.com/film/descendants/` (`412` refs) and `mx-staging.bfni.ca/` (`292` refs).
  - *Why the production gate matters:* With `evaluate_scan_readiness()` enabled, **8,281 / 8,281 (100.0%)** of Hannousse's partial-schema records were cleanly routed to **`Unable to Assess`**, preventing those 2,696 false positives.

## 5. Recommendations (Do NOT Retrain Until Approved)

1. **Keep the `Unable to Assess` completeness gate strictly enabled** (proven to prevent `62.6%` FPR under missing HTML features).
2. **Collect a genuinely independent, full-51-feature snapshot dataset** (live HTML captured safely from modern Tranco legitimate sites + offline/archived phishing corpora like PhishTank/OpenPhish HTML dumps) to evaluate all 51 features without `18 NaN`s.
3. **Reduce `IsHTTPS=0` dominance & add compromised-subdirectory detection** in a future Model V3 (only after your approval): add benign `http://` sites during training, integrate URL path-brand/file heuristics (`card.php`, `wp-includes`, brand mismatch in path), and add live external signals (domain age / WHOIS, TLS issuer/age).

## 6. Generated Figures

- `reports/figures/cm_phiusiil_test.png`
- `reports/figures/cm_hannousse_partial.png`
- `reports/figures/roc_curves_v2_1.png`
- `reports/figures/pr_curves_v2_1.png`
