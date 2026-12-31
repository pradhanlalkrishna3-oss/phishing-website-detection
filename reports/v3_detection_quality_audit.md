# PhishShield-X — Model V3 Detection Quality Audit Report

> **Audit Mode:** Strictly read-only — **zero** models modified, retrained, or overwritten; **zero** database records changed or deleted; **zero** production threshold or code changes; **zero** live malicious URLs visited.

- **Generated:** `2026-12-27` (from `evaluation/audit_v3_quality.py` & `reports/v3_detection_quality_audit.json`)
- **Evaluated Model:** `V3_full61_ensemble` (`SoftVoteBinaryEnsemble`: `0.45 LGBM + 0.35 XGB + 0.20 HGB`, `61` features, `thr = 0.539709`, isotonic calibration)
- **Model Integrity (SHA-256 Verified Unchanged):**
  - `v1`: `803384B57A2DC3E4E0CABA1AAB1874EC483DDC91C75F70A70FD2506B1C9EB26C`
  - `v2`: `77917A0E3EA562F0BDF4B9BFBFF40854846C5BC1026361C13812C770BF3A0D69`
  - `v2.1`: `D06008912802CA859876D770DCC84756F256E178D16515F8FAF15C11A7538C36`
  - `v3`: `2695438063C8B65FC4C1ECA0DE88083AC32AAA8666708A9020A1ACA477ECA8C5`

---

## 1. Investigation of All 8 `Unable to Assess` Scans (19 Total V3 Scans)

Counts in `data/scan_history.db` (opened read-only): **`11` Legitimate**, **`0` Phishing**, **`8` Unable to Assess**.  
**Safety check across all DB records:** `0` Model V3 (and `0` Model V2.1) non-`ok` or incomplete scans received a binary verdict. The only historical exception in the entire database is legacy Model V2 **ID `#16`** (`http://192.0.2.10/login/verify?account=1`, `timeout`, `24/56`, `Phishing 100.0`), recorded before the 3-outcome gate existed.

| ID | URL | `fetch_status` | Complete | Latency | Exact Failure Reason | Root Cause Owner | Key URL Signal Already Extracted |
| ---: | --- | --- | --- | ---: | --- | --- | --- |
| `#38`, `#40` | `http://192.0.2.10/login/verify?account=1` | `reserved_ip` | `25/61 (41.0%)` | `0 ms` | RFC 5737 non-global documentation IP skipped for SSRF safety | **Application safety gate (by design)** | `IsDomainIP=1`, `IsHTTPS=0`, `HasSensitiveWord=1` |
| `#44` | `https://www.instagram1.com` | `timeout` | `26/61 (42.6%)` | `5,456 ms` | Connect/read timeout (`5s/10s`) | **Target host / network** | **`DomainBrandTyposquatScore=90.0`** (`1→l` homoglyph!) |
| `#45`, `#46` | `https://www.instagram.help` | `ssl_error` | `26/61 (42.6%)` | `446–1,382 ms` | `SSLCertVerificationError`: hostname mismatch for `www.instagram.help` | **Target TLS cert misconfig** | `IsHTTPS=1`, `TLD=.help` |
| `#47`–`#49` | `https://www.instagram.org` | `ssl_error` | `26/61 (42.6%)` | `259–388 ms` | `SSLCertVerificationError`: hostname mismatch for `www.instagram.org` | **Target TLS cert misconfig** | `IsHTTPS=1`, `TLD=.org` |

**Key takeaway:** **0 / 8** inconclusive scans were caused by extraction bugs or app crashes. However, scan `#44` (`www.instagram1.com`) exposes a real **UX visibility gap**: V3's URL extractor already flagged `DomainBrandTyposquatScore = 90.0`, yet the inconclusive banner did not elevate that URL-level risk advisory alongside the `Unable to Assess` warning.

---

## 2. Independent Offline Evaluation (`PhreshPhish 2025-09 → 2025-12`)

- **Dataset:** `phreshphish/phreshphish` v1.0.1 (`CC-BY-4.0`), cached future shards `test-000.parquet` + `test-002.parquet` (`2025-09-08 → 2025-12-16`). *Audit note: outbound network was unavailable in the sandbox, so an extra shard (`test-001.parquet`) could not be downloaded; these future shards were strictly excluded from all training/cal/val splits with **0 domain, 0 normalized-URL, and 0 HTML SHA-256 overlap** against all 6 train shards and PhiUSIIL.*

| Metric | Doubly-Disjoint Future Test (`n = 3,447`) | Full Temporal Test (`n = 5,986`) |
| --- | ---: | ---: |
| **Accuracy** | `0.9144` | `0.9380` |
| **Precision** | `0.9315` | `0.9480` |
| **Recall (TPR)** | `0.8546` | `0.8924` |
| **F1-Score** | `0.8914` | `0.9194` |
| **ROC-AUC** | `0.97197` | `0.98230` |
| **PR-AUC** | `0.95760` | — |
| **False Positive Rate (FPR)** | `0.0438` (`FP = 89`) | `0.0321` |
| **False Negative Rate (FNR)** | `0.1454` (`FN = 206`) | `0.1076` |
| **Brier Score / ECE** | `0.06690 / 0.04245` | — |
| **Confusion Matrix** | `TN=1,941, FP=89, FN=206, TP=1,211` | — |

### Error Analysis Highlights
- **True Positives (`TP = 1,211`):** Caught e.g. `http://coolfocus.info/google.php` (`p=1.000`), `https://www1.cmetricsfluence.robinhood-crypto.online/` (`p=1.000`), `http://trezr-bridg-begin.tem3.io` (`p=1.000`), `https://1369836729834762938468293496234.blogspot.tw/?m=1` (`p=1.000`).
- **False Positives (`FP = 89`, `54/89 = 60.7%` had `TotalRefs <= 5`, median `3.0`):**
  - Sparse JS apps / widgets / booking pages: `https://app.wonderchat.io/widget/...` (`p=0.972`, `TLD +3.50`, `refs=2`), `https://medications.neomed.app/` (`p=0.972`, `TLD +4.47`, `refs=0`), `https://pianobypicturesscheduling.as.me/...` (`p=0.972`, `refs=0`).
  - Brand-mentioning legitimate support article: `https://support.milkstork.com/hc/en-us/articles/360024766791-How-do-I-schedule-a-FedEx-pick-Up` (`p=0.972`, `TitleHostBrandMismatch +3.42`, `BrandInPathMismatch +0.75`).
- **False Negatives (`FN = 206`, `148/206 = 71.8%` had `TotalRefs >= 20`, median `55.0`; `174/206 = 84.5%` had `HasPasswordField = 0`):**
  - Abused legitimate platforms (no password field, rich host links): `github.com/Tanvir23435/canva-premium-access-unlocked`, `github.com/darklegiongwin/canvaproaccess`, `scribd.com/document/816468263/...`.
  - Regional/missing-brand campaign: **`kleinanzeigen` = `45/206 (21.8%)`** of all FNs (brand absent from `V3_BRAND_TOKENS`).
  - Brand-combo e-commerce clone: `https://www.wayfairoutletattleboro.com/...` (`refs=489`, `pw=1`, `p=0.0000`).
  - Likely noisy/compromised dataset labels: `https://www.viking.de/de/` (`826` refs), `https://vouchercodes.ae/sky-view-dubai-coupons` (`85` refs).

### Figures
- `reports/figures/audit_v3_pr_curve.png`
- `reports/figures/audit_v3_roc_cm.png`
- `reports/figures/audit_v3_threshold_tradeoff.png`

---

## 3. Safe Offline Brand Impersonation Suite (`32` Cases: Instagram, Google, PayPal, Microsoft)

- **Phishing vectors caught:** **`24 / 24 (100.0%)`**
  - `homoglyph_tld`: `4/4` (mean `p=0.9930`)
  - `typosquat_edit`: `4/4` (mean `p=0.9064`, lowest `0.8485` on `instagrm.net` & `microsft-portal.org`)
  - `brand_subdomain_spoof`: `4/4` (mean `p=0.9621`)
  - `compromised_cms_path`: `4/4` (mean `p=0.9791`)
  - `rich_https_com_clone`: `4/4` (mean `p=1.0000`)
  - `paas_empty_spa_kit`: `4/4` (mean `p=1.0000`)
- **Benign controls:** **`7 / 8`**
  - `control_official_home`: `4/4` Legitimate (`p=0.0508`, Risk `4.6/100`)
  - `control_news_article`: **`3/4`** — **`https://techdaily-news.org/articles/paypal-privacy-update` falsely flagged Phishing (`p=0.6667`, Risk `63.8`)**, while Instagram (`0.3790`), Microsoft (`0.3790`), and Google (`0.3641`) were elevated solely from `TitleHostBrandMismatch (+1.92)` + `BrandInPathMismatch`.

---

## 4. Threshold Analysis (`pp_thr_df`, `n = 1,856`) & Real-World Base Rate

- **`0.5397` IS the exact validation F1-maximum (`val F1 = 0.9132`, `FPR = 3.10%`, `Recall = 89.95%`).**
- Smooth trade-off across `0.35–0.65`; raising to `0.70` cuts validation FPR (`3.1% → 2.2%`, illustrative test FPR `4.38% → 2.46%`) while costing `~5 pp` recall. Raising to `0.90` destroys test recall (`85.5% → 57.7%`).
- **Bayesian real-world base-rate precision @ `thr = 0.5397` (`FPR = 4.38%`, `Recall = 85.46%`):**
  - `41%` prevalence (PhreshPhish): **`93.1%`** precision (`6.9%` false alarms)
  - `10%` prevalence: **`68.4%`** precision (`31.6%` false alarms)
  - `5%` prevalence: **`50.6%`** precision (`49.4%` false alarms)
  - `1%` prevalence: **`16.5%`** precision (`83.5%` false alarms)
  - `0.1%` prevalence: **`1.9%`** precision (`98.1%` false alarms)

---

## 5. Detection Explanation & Consistency Audit

- **Verdict vs. threshold mismatches:** **`0 / 11`**
- **Risk score formula mismatches:** **`0 / 11`**
- **`Unable to Assess` non-NULL leaks:** **`0 / 8`**
- **LightGBM vs. Ensemble disagreement:** **`0 / 11`** on live DB scans; **`92 / 3,447 (2.67%)`** on doubly-disjoint future test (expected since TreeSHAP explains the LightGBM member while verdict uses the 3-model isotonic ensemble).
- **Isotonic plateau note:** Official homepages (`google.com`, `instagram.com`, `paypal.com`, `microsoft.com`) share `p = 0.0508` (`Risk = 4.6/100`) due to isotonic step binning at low probabilities.

---

## 6. Prioritized Recommendations & Effort Estimates

1. **[P0 · ~1–2 hrs] Surface URL-level risk advisories inside `Unable to Assess` cards** (without forcing a binary verdict!) — e.g., prominently show `DomainBrandTyposquatScore = 90.0` on `www.instagram1.com` and TLS hostname-mismatch advisory on `www.instagram.help` / `www.instagram.org`.
2. **[P1 · ~2–3 hrs] Add ensemble-vs-TreeSHAP divergence warning** when the LightGBM sub-model disagrees with the final Ensemble verdict (`2.67%` of unseen cases), or replace TreeSHAP display with per-model agreement bars (`LGBM / XGB / HGB`).
3. **[P1 · ~4–6 hrs] De-bias `TitleHostBrandMismatch` & `BrandInPathMismatch` (Model V3.1):** Interact brand mismatch with credential/lure/form signals (`HasPasswordField`, `HasExternalFormSubmit`, `Pay`, `Bank`, `PathCredentialKeyword`, `ExternalAssetRatio > 0.5`) so legitimate brand-mentioning news/help articles (`milkstork.com`, `techdaily-news.org/articles/paypal-privacy-update`) stop triggering `+1.9–3.4` logits.
4. **[P2 · ~1–2 days] Expand dataset & brand coverage (Model V3.1):** Download additional untouched PhreshPhish train/test shards (`test-001.parquet` etc.), expand regional brand list (`kleinanzeigen` etc.), audit noisy labels (`viking.de`), and add legitimate SaaS/widget `.io`/`.app`/`.me` examples to reduce `TotalRefs <= 5` FPs.
5. **[P2 · ~2–4 hrs] Dual-threshold analyst triage band (optional UX):** Keep binary threshold at `0.5397`, or introduce a clearly documented low-FPR high-confidence band (`p >= 0.70`) vs. review band (`0.35–0.70`).
6. **[P3 · ~1–2 days] Optional headless browser rendering (sandboxed/isolated only)** to inspect client-side JS-rendered pages and reduce empty-SPA false positives/negatives.
