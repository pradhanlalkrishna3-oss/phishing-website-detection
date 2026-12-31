# PhishShield-X — Final Model V3 Evaluation Summary

> **Report Type:** Read-only evaluation consolidation from existing saved artifacts in `PhishShield-X_Final`.  
> **Integrity Guarantee:** No model retraining, no threshold changes, no database edits, no source-code changes, and no fabricated metrics. Every value not preserved in the existing artifacts is explicitly marked **Unavailable**.  
> **Production Model:** `V3_full61_ensemble` (`SoftVoteBinaryEnsemble`: `0.45 LightGBM + 0.35 XGBoost + 0.20 HistGBM`, `61` features, `isotonic` calibrator, threshold `0.539709`)  
> **Model File:** `models/phishing_model_v3.joblib`  
> **Model SHA-256:** `2695438063C8B65FC4C1ECA0DE88083AC32AAA8666708A9020A1ACA477ECA8C5`  
> **Training Timestamp (metadata):** `2026-12-27T06:06:48+00:00` (`scikit-learn 1.10.0`)  
> **Report Generated:** `2026-12-28`

### Authoritative Source Artifacts Consolidated
- `models/phishing_model_v3.joblib` (bundle metadata: `threshold`, `threshold_selection`, `test_metrics`, `independent_test_metrics`, `dataset_summary`, `external_eval_summary`)
- `models/v3_evaluation_report.json` (8-experiment ablation & training run metrics)
- `reports/v3_vs_v2_1_evaluation.json` & `reports/v3_evaluation_report.md` (side-by-side V3 vs. V2.1 evaluation)
- `reports/v3_detection_quality_audit.json` & `reports/v3_detection_quality_audit.md` (independent audit, error taxonomy, threshold sweep, brand suite)
- `training/extract_phreshphish_v3.py`, `training/train_v3_debiased.py`, `training/train_v3.py`, `training/train_v3_final.py`, `evaluation/evaluate_v3_vs_v2_1.py`, `evaluation/audit_v3_quality.py` (methodology verification)
- Pre-rendered evaluation figures under `reports/figures/`

---

## 1. Exact Training, Validation, and Testing Dataset Sizes

Per `data/DATASETS_NOTE.md`, the large public benchmark datasets (~1.94 GB) and processed Parquet shards are intentionally omitted from this portable copy; all sizes below come directly from saved evaluation metadata and training/evaluation scripts.

### 1.1 Primary Development & Split Sizes (`phreshphish/phreshphish` v1.0.1, CC-BY-4.0)

| Split / Pool | Exact Row Count | Notes |
| --- | ---: | --- |
| **Raw source shards (train pool)** | `6` shards (`train-055`, `train-000`, `train-001`, `train-002`, `train-004`, `train-006`) | Row count before capping/filtering: **Unavailable** in saved JSONs. |
| **Base Training Split (`pp_train_rows`)** | **`14,839`** | Capped at `<= 20` rows per `(domain_group, y_phish)`. |
| **Train-only HTTP Augmentation (`http_aug_rows`)** | **`+1,307`** | Non-credential `IsHTTPS=1` benign rows flipped to `IsHTTPS=0` inside training only. |
| **Effective Fitted Training Rows** | **`16,146`** | `14,839` base + `1,307` synthetic benign HTTP rows. |
| **Calibration Fit Split (`pp_cal_rows`)** | **`1,854`** | Capped at `<= 20` rows per `(domain_group, y_phish)`; used to fit calibrators. |
| **Validation / Selection Split (`pp_val_thr_rows` / `pp_thr_df`)** | **`1,856`** | Capped at `<= 20` rows per `(domain_group, y_phish)`; used to select calibrator & threshold `0.539709`. |
| **Total Capped PhreshPhish Dev Pool** | **`18,549`** | `14,839 + 1,854 + 1,856` (nested ~80% / 10% / 10% `StratifiedGroupKFold`). |

### 1.2 Independent Testing & Cross-Corpus Benchmark Sizes

| Test / Benchmark Set | Exact Row Count | Description |
| --- | ---: | --- |
| **PhreshPhish Doubly-Disjoint Future Test — Strict Audit (`test-000` + `test-002`, `2025-09-08 → 2025-12-16`)** | **`3,447`** | Primary independent benchmark in `v3_vs_v2_1_evaluation.json` & `v3_detection_quality_audit.json` (uncapped). Excludes **all** non-benchmark-excluded `pp_tr_all` domains + PhiUSIIL train/cal/val domains. |
| **PhreshPhish Doubly-Disjoint Future Test — Training-Script Variant** | **`3,596`** | Variant saved inside `models/phishing_model_v3.joblib` (`independent_test_metrics`) & `models/v3_evaluation_report.json` (uncapped). Excludes `pp_tr_noleak` + PhiUSIIL train/cal/val domains, leaving **`149`** rows whose domains appeared in PhiUSIIL's **test** set and had been filtered from `pp_tr_noleak`. |
| **PhreshPhish Full Temporal Test (uncapped)** | **`5,986`** | All rows in future shards `test-000` + `test-002`, including multi-tenant/major domains also seen during the train date window. |
| **PhiUSIIL Held-Out Test (`phiusiil_test_rows`)** | **`46,911`** | UCI ML Repository #967 held-out test split (in-distribution for V2.1, cross-corpus for V3). |
| **Hannousse 2021 Partial-Schema Stress Test** | **`8,281`** | Mendeley Data (domain-disjoint from PhiUSIIL); missing full live V3 schema (`8,281/8,281` correctly routed to `Unable to Assess` by the production completeness gate). |
| **Live Unseen Legitimate Benchmark** | **`26`** | `25` HTTPS legitimate sites + `http://info.cern.ch` (legacy HTTP site). |
| **Offline Phishing Fixtures** | **`12`** | Synthetic/held-out offline HTML phishing fixtures (`HELD_OUT_PHISHING_FIXTURES` + `EXTRA_PHISHING_FIXTURES`). |
| **Brand Impersonation Synthetic Suite** | **`32`** | `24` phishing vectors + `8` benign controls across Instagram, Google, PayPal, Microsoft. |

> **Why `test-001.parquet` is absent:** The offline audit notes that only cached future shards `test-000.parquet` and `test-002.parquet` were available locally without outbound network access. Metrics on `test-001.parquet` are **Unavailable**.

---

## 2. Legitimate and Phishing Class Distributions

| Split / Benchmark | Total `N` | Legitimate (`y = 0`) | Phishing (`y = 1`) | Source / Verification |
| --- | ---: | ---: | ---: | --- |
| Base Training (`pp_train_rows`) | `14,839` | **Unavailable** | **Unavailable** | Not persisted in saved JSON/bundle metadata; Parquet omitted. |
| Benign HTTP Aug (`http_aug_rows`) | `1,307` | `1,307` (`100.00%`) | `0` (`0.00%`) | Verified from `add_benign_http_augmentation()` (`y_tr == 0` filter). |
| Calibration Fit (`pp_cal_rows`) | `1,854` | **Unavailable** | **Unavailable** | Not persisted in saved JSON/bundle metadata; Parquet omitted. |
| Validation / Thr Selection (`pp_thr_df`) | `1,856` | `1,289` (`69.45%`) | `567` (`30.55%`) | Algebraically exact across thresholds in `validation_sweep` (`fp/fpr`, `fn/fnr` at `0.1`, `0.5397`, `0.9` all yield `1,289` / `567`). |
| **PhreshPhish Doubly-Disjoint Strict Audit** | **`3,447`** | **`2,030` (`58.89%`)** | **`1,417` (`41.11%`)** | Exact from confusion matrix (`TN+FP`, `FN+TP`). |
| PhreshPhish Doubly-Disjoint Training Variant | `3,596` | `2,096` (`58.29%`) | `1,500` (`41.71%`) | Exact from confusion matrix (`TN+FP`, `FN+TP`). |
| PhreshPhish Full Temporal Test | `5,986` | `3,616` (`60.41%`) | `2,370` (`39.59%`) | Exact from confusion matrix (`TN+FP`, `FN+TP`). |
| PhiUSIIL Held-Out Test | `46,911` | `26,964` (`57.48%`) | `19,947` (`42.52%`) | Exact from confusion matrix (`TN+FP`, `FN+TP`). |
| Hannousse 2021 Partial-Schema Stress | `8,281` | `4,307` (`52.01%`) | `3,974` (`47.99%`) | Exact from confusion matrix (`TN+FP`, `FN+TP`). |
| Live Unseen Legitimate Benchmark | `26` | `26` (`100.00%`) | `0` (`0.00%`) | Exact from `live_legit_summary`. |
| Offline Phishing Fixtures | `12` | `0` (`0.00%`) | `12` (`100.00%`) | Exact from `phish_fixtures_summary`. |
| Brand Impersonation Synthetic Suite | `32` | `8` (`25.00%`) | `24` (`75.00%`) | Exact from `section3_brand_impersonation`. |

---

## 3. Core Classification Metrics (`thr = 0.539709`)

### 3.1 Model V3 Across All Evaluated Datasets

| Evaluation Set | `N` | Accuracy | Precision | Recall (TPR) | F1-Score | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PhreshPhish Doubly-Disjoint — Strict Audit (Primary)** | **`3,447`** | **`0.9144`** | **`0.9315`** | **`0.8546`** | **`0.8914`** | **`0.9720`** | **`0.9576`** |
| PhreshPhish Doubly-Disjoint — Training-Script Variant | `3,596` | `0.9146` | `0.9345` | `0.8553` | `0.8931` | `0.9732` | `0.9601` |
| PhreshPhish Full Temporal Test | `5,986` | `0.9380` | `0.9480` | `0.8924` | `0.9194` | `0.9823` | `0.9734` |
| PhiUSIIL Held-Out Test *(cross-corpus for V3)* | `46,911` | `0.8969` | `0.8065` | `0.9967` | `0.8916` | `0.9678` | `0.9379` |
| Hannousse 2021 Partial-Schema Stress *(raw offline scoring)* | `8,281` | `0.6735` | `0.6004` | `0.9555` | `0.7374` | `0.8413` | `0.8036` |
| Validation Split (`pp_thr_df` @ `0.539709`) | `1,856` | `0.9477`* | `0.9273` | `0.8995` | `0.9132` | **Unavailable** | **Unavailable** |

*\*Validation accuracy derived directly from exact counts `(1,289 - 40 + 567 - 57) / 1,856 = 1,759 / 1,856 = 0.947737`.*

### 3.2 Side-by-Side Comparison vs. Model V2.1 (`thr = 0.90`) on Identical Test Sets

| Benchmark (`N`) | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | FNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PhreshPhish Doubly-Disjoint (`3,447`)** | V2.1 | `0.7934` | `0.7594` | `0.7283` | `0.7435` | `0.8603` | `0.8092` | `0.1611` | `0.2717` |
| **PhreshPhish Doubly-Disjoint (`3,447`)** | **V3** | **`0.9144`** | **`0.9315`** | **`0.8546`** | **`0.8914`** | **`0.9720`** | **`0.9576`** | **`0.0438`** | **`0.1454`** |
| PhiUSIIL Held-Out Test (`46,911`) | V2.1 | `0.9986` | `0.9985` | `0.9982` | `0.9983` | `0.99997` | `0.99997` | `0.0011` | `0.0018` |
| PhiUSIIL Held-Out Test (`46,911`) | V3 | `0.8969` | `0.8065` | `0.9967` | `0.8916` | `0.9678` | `0.9379` | `0.1769` | `0.0033` |
| Hannousse 2021 Partial-Schema (`8,281`) | V2.1 | `0.6557` | `0.5862` | `0.9610` | `0.7282` | `0.8456` | `0.8280` | `0.6260` | `0.0390` |
| Hannousse 2021 Partial-Schema (`8,281`) | V3 | `0.6735` | `0.6004` | `0.9555` | `0.7374` | `0.8413` | `0.8036` | `0.5867` | `0.0445` |

### 3.3 Additional Ablation Summary (`models/v3_evaluation_report.json`, `n = 3,596`)

| Experiment | Features | Calibrator | Threshold | Precision | Recall | F1 | ROC-AUC | FPR | Brier | ECE |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V3_full61_lgbm` | `61` | `isotonic` | `0.5563` | `0.9438` | `0.8393` | `0.8885` | `0.97312` | `0.0358` | `0.06546` | `0.04145` |
| `V3_full61_xgb` | `61` | `isotonic` | `0.7000` | `0.9560` | `0.8107` | `0.8773` | `0.97263` | `0.0267` | `0.06690` | `0.04214` |
| `V3_full61_hgb` | `61` | `platt` | `0.5000` | `0.9373` | `0.8373` | `0.8845` | `0.97174` | `0.0401` | `0.06845` | `0.04698` |
| **`V3_full61_ensemble` *(selected)*** | **`61`** | **`isotonic`** | **`0.5397`** | **`0.9345`** | **`0.8553`** | **`0.8931`** | **`0.97323`** | **`0.0429`** | **`0.06649`** | **`0.04378`** |
| `V3_no_tld59_lgbm` | `59` | `isotonic` | `0.3940` | `0.9368` | `0.7313` | `0.8214` | `0.94276` | `0.0353` | `0.10548` | `0.08868` |
| `V3_no_tld59_xgb` | `59` | `isotonic` | `0.4000` | `0.9236` | `0.7580` | `0.8327` | `0.94534` | `0.0448` | `0.10166` | `0.08190` |
| `V3_no_tld59_hgb` | `59` | `isotonic` | `0.4286` | `0.9351` | `0.7393` | `0.8258` | `0.94316` | `0.0367` | `0.10522` | `0.08733` |
| `V3_no_tld59_ensemble` | `59` | `isotonic` | `0.2967` | `0.9227` | `0.7640` | `0.8359` | `0.94558` | `0.0458` | `0.10315` | `0.08613` |

---

## 4. Confusion Matrices (`TP`, `TN`, `FP`, `FN`)

### 4.1 Primary Independent Test — PhreshPhish Doubly-Disjoint Strict Audit (`n = 3,447`, `thr = 0.539709`)

| | Predicted Legitimate (`0`) | Predicted Phishing (`1`) | Row Total |
| --- | ---: | ---: | ---: |
| **Actual Legitimate (`0`)** | **TN = `1,941`** (`56.31%`) | **FP = `89`** (`2.58%`) | `2,030` |
| **Actual Phishing (`1`)** | **FN = `206`** (`5.98%`) | **TP = `1,211`** (`35.13%`) | `1,417` |
| **Column Total** | `2,147` | `1,300` | **`3,447`** |

### 4.2 All Other Evaluated Sets (`thr = 0.539709`)

| Evaluation Set | `N` | `TN` | `FP` | `FN` | `TP` |
| --- | ---: | ---: | ---: | ---: | ---: |
| PhreshPhish Doubly-Disjoint — Training-Script Variant | `3,596` | `2,006` | `90` | `217` | `1,283` |
| PhreshPhish Full Temporal Test | `5,986` | `3,500` | `116` | `255` | `2,115` |
| PhiUSIIL Held-Out Test | `46,911` | `22,195` | `4,769` | `66` | `19,881` |
| Hannousse 2021 Partial-Schema Stress *(raw offline)* | `8,281` | `1,780` | `2,527` | `177` | `3,797` |

*(For reference, Model V2.1 on `n = 3,447` had `TN = 1,703`, `FP = 327`, `FN = 385`, `TP = 1,032`. On PhiUSIIL `n = 46,911`, V2.1 had `TN = 26,934`, `FP = 30`, `FN = 36`, `TP = 19,911` — of those 36 missed phishing FNs, V3 recovered **`30 / 36`**.)*

---

## 5. False Positive Rate (FPR) and False Negative Rate (FNR)

| Evaluation Set | `N` | FPR = `FP / (FP + TN)` | FNR = `FN / (FN + TP)` |
| --- | ---: | ---: | ---: |
| **PhreshPhish Doubly-Disjoint — Strict Audit (Primary)** | **`3,447`** | **`0.043842` (`4.38%`)** — `89 / 2,030` | **`0.145378` (`14.54%`)** — `206 / 1,417` |
| PhreshPhish Doubly-Disjoint — Training-Script Variant | `3,596` | `0.042939` (`4.29%`) — `90 / 2,096` | `0.144667` (`14.47%`) — `217 / 1,500` |
| PhreshPhish Full Temporal Test | `5,986` | `0.032080` (`3.21%`) — `116 / 3,616` | `0.107595` (`10.76%`) — `255 / 2,370` |
| PhiUSIIL Held-Out Test | `46,911` | `0.176865` (`17.69%`) — `4,769 / 26,964` | `0.003309` (`0.33%`) — `66 / 19,947` |
| Hannousse 2021 Partial-Schema Stress *(raw offline)* | `8,281` | `0.586719` (`58.67%`) — `2,527 / 4,307` | `0.044540` (`4.45%`) — `177 / 3,974` |
| Validation Split (`pp_thr_df` @ `0.539709`) | `1,856` | `0.031032` (`3.10%`) — `40 / 1,289` | `0.100529` (`10.05%`) — `57 / 567` |

### 5.1 HTTP Sensitivity & Benign HTTP FPR Tests
- **Hannousse 2021 benign `http://` FPs (`n = 2,308`):** V2.1 `2,305 / 2,308` → V3 `1,552 / 2,308` (**32.7%** reduction; missed the ≥50% acceptance gate target).
- **Controlled `https → http` flip test on benign informational pages (`n = 200`):** V3 FPR `0.055 → 0.080` (mean probability delta `+0.0212`).
- **Controlled `https → http` flip test on credential/payment phishing (`n = 200`):** V3 Recall `0.865 → 0.975` (mean probability delta `+0.1173`).

---

## 6. Precision-Recall Curve and ROC Curve

Raw `(FPR, TPR)` and `(Precision, Recall)` coordinate arrays are **not persisted** in the JSON artifacts (**Unavailable** for re-plotting without the omitted Parquet shards). The pre-rendered curves generated from the saved evaluation runs on `n = 3,447` are linked directly below:

- **Model V3 ROC Curve & Confusion Matrix (`n = 3,447`, `AUC = 0.9720`, operating point `thr = 0.5397`, `FPR = 0.044`, `TPR = 0.855`):**
  ![Model V3 ROC Curve and Confusion Matrix](figures/audit_v3_roc_cm.png)
- **Model V3 Precision-Recall Curve (`n = 3,447`, `PR-AUC = 0.9576`, no-skill baseline `0.41`):**
  ![Model V3 Precision-Recall Curve](figures/audit_v3_pr_curve.png)
- **Side-by-Side Comparison — Model V3 vs. V2.1 ROC Curves:** `figures/v3_vs_v2_1_roc.png` (`V2.1 PhreshPhish AUC = 0.8603`, `V3 PhreshPhish AUC = 0.9720`, `V3 PhiUSIIL AUC = 0.9678`)
- **Side-by-Side Comparison — Model V3 vs. V2.1 PR Curves:** `figures/v3_vs_v2_1_pr.png` (`V2.1 PhreshPhish PR-AUC = 0.8092`, `V3 PhreshPhish PR-AUC = 0.9576`, `V3 PhiUSIIL PR-AUC = 0.9379`)
- **Validation Threshold Trade-off (`pp_thr_df`, `n = 1,856`):** `figures/audit_v3_threshold_tradeoff.png`
- **HTTP Flip Sensitivity Comparison:** `figures/v3_http_flip_comparison.png`

---

## 7. Evaluation Methodology and Data Leakage Prevention

Verified directly from `training/extract_phreshphish_v3.py`, `training/train_v3_debiased.py`, `training/train_v3.py`, `training/train_v3_final.py`, `evaluation/evaluate_v3_vs_v2_1.py`, and `evaluation/audit_v3_quality.py`:

1. **Ensemble Architecture & Feature Encoding:**
   - `SoftVoteBinaryEnsemble` combining `LightGBM` (`n_estimators=550, lr=0.03, num_leaves=47, max_depth=8, min_child_samples=35`, `weight=0.45`), `XGBoost` (`n_estimators=550, lr=0.03, max_depth=7, min_child_weight=8, tree_method="hist"`, `weight=0.35`), and `HistGradientBoostingClassifier` (`max_iter=450, lr=0.04, max_depth=8, min_samples_leaf=35`, `weight=0.20`).
   - `61` features (`56` base/engineered URL & HTML features + compromise/typosquat/asset features + `TLD` encoded via out-of-fold `TargetEncoder(smooth=50.0, cv=5)`).
   - Monotone constraints applied across all three gradient-boosted learners (`max_delta_step=2.0` on LightGBM).
2. **Per-Domain Capping (Anti-PaaS Hijacking):**
   - Prior dataset audit discovered heavy multi-tenant PaaS dominance (`gitbook.io=1,213`, `webflow.io=1,132`, `weeblysite.com=525`, `r2.dev=303`, `vercel.app=300`, `pages.dev=297`).
   - `train_v3_debiased.py` caps each `(domain_group, y_phish)` pair at **`<= 20` rows** inside Train, Calibration, and Validation **only**. Future test shards (`test-000`, `test-002`) remain **uncapped**.
3. **Temporal Separation:**
   - Training/calibration/validation come from 6 earlier shards (`train-055`, `train-000`, `train-001`, `train-002`, `train-004`, `train-006`).
   - Independent testing uses future shards `test-000` + `test-002` (`2025-09-08 → 2025-12-16`).
4. **Domain-Grouped Splitting & Zero-Leakage Assertions:**
   - Nested `StratifiedGroupKFold(n_splits=5)` then `StratifiedGroupKFold(n_splits=2)` grouped strictly by `domain_group`.
   - Explicit runtime assertions enforce disjointness of:
     - `domain_group` across `pp_tr_df`, `pp_cal_df`, `pp_thr_df`, and `pp_te_dbl`
     - `html_sha256` (computed on capped `1.5 MB` HTML) between `pp_tr_all`/`pp_tr_noleak` and future test
     - `norm_url_key` (scheme/`www.`/trailing-slash normalized) between `pp_tr_all`/`pp_tr_noleak` and future test
   - `23` well-known benign domains (`BENCHMARK_EXCLUDE_DOMAINS | EXTRA_EXCL_DOMAINS`, e.g., `google.com`, `github.com`, `wikipedia.org`, `microsoft.com`, `python.org`, etc.) were excluded from `pp_tr_all` before splitting so live benchmark sites were unseen in PhreshPhish training.
5. **Reconciliation of `n = 3,596` vs. `n = 3,447`:**
   - `train_v3_debiased.py` built `pp_te_dbl` excluding `set(pp_tr_noleak["domain_group"]) | phi_tr_doms` (`3,596` rows).
   - `evaluate_v3_vs_v2_1.py` and `audit_v3_quality.py` applied the **stricter** filter excluding `set(pp_tr_all["domain_group"]) | phi_tr_doms` (`3,447` rows — removing `149` test rows whose domains overlapped PhiUSIIL's test set and had been dropped from `pp_tr_noleak`).
6. **Threshold Selection & Test Isolation:**
   - Decision threshold **`0.539709`** was selected solely on `pp_thr_df` (`n = 1,856`) using `max F1 subject to FPR <= 0.05` (which also equals the global validation F1 maximum: `val F1 = 0.9132`, `val FPR = 3.10%`, `val TPR = 89.95%`).
   - Test sets were never used to fit weights, select the calibrator, or pick the threshold.
7. **Three/Four-Outcome Completeness Gate Verification:**
   - All `8,281 / 8,281` Hannousse partial-schema rows and `7 / 7` simulated failure modes were routed to `Unable to Assess` (`three_outcome_gate_strict: PASS`), confirming incomplete inputs are never silently scored as binary verdicts.

---

## 8. Probability Calibration Evaluation

### 8.1 Calibration Method Selection on Validation (`pp_cal_rows = 1,854` fit → `pp_thr_df = 1,856` eval)

| Candidate Method | `val_brier` | `val_ece` | Notes |
| --- | ---: | ---: | --- |
| `raw` (uncalibrated ensemble) | `0.043776` | `0.022123` | Baseline |
| `temperature` (1-parameter scaling) | `0.043561` | `0.020707` | Slight improvement over raw |
| `platt` (L2 logistic, `C=1.0`) | `0.042736` | **`0.011850`** | Lowest `val_ece`; subject to guard `abs(intercept) > 0.5` in `train_v3.py:193` (exact fitted intercept: **Unavailable** in JSON). |
| **`isotonic` *(selected)*** | **`0.042651`** | `0.014926` | Selected production calibrator (`out_of_bounds="clip"`). |

### 8.2 Out-of-Sample Calibration Metrics (10-bin ECE & Brier Score)

| Evaluation Set | `N` | Post-Calibration Brier | Post-Calibration ECE | Raw (Uncalibrated) Test Brier / ECE |
| --- | ---: | ---: | ---: | --- |
| **PhreshPhish Doubly-Disjoint — Strict Audit** | **`3,447`** | **`0.06690`** | **`0.04245`** | **Unavailable** |
| PhreshPhish Doubly-Disjoint — Training Variant | `3,596` | `0.06649` | `0.04378` | **Unavailable** |
| PhreshPhish Full Temporal Test | `5,986` | `0.04866` | `0.02754` | **Unavailable** |
| PhiUSIIL Held-Out Test | `46,911` | `0.07780` | `0.08869` | **Unavailable** |
| Hannousse 2021 Partial-Schema Stress | `8,281` | `0.20928` | `0.19045` | **Unavailable** |

*(Comparison: V2.1 on `n = 3,447` had `Brier = 0.20350`, `ECE = 0.19691` — V3 substantially improved calibration on independent PhreshPhish data, while worsening vs. V2.1's in-distribution PhiUSIIL `Brier = 0.00144`, `ECE = 0.00169`.)*

### 8.3 Reliability Diagram Observations
![Model V3 vs V2.1 Calibration Reliability Diagram](figures/v3_calibration_reliability.png)

- **PhreshPhish Temporal (cyan curve):** Slightly **above** the ideal diagonal between mean predicted probabilities `~0.20–0.80` (mild **under-confidence / under-prediction** of true phishing rate in the mid-range, e.g., bin near `0.55` predicted vs. `~0.88` observed).
- **PhiUSIIL Held-Out Test (green curve):** Well **below** the diagonal across `0.20–0.80` (substantial **over-prediction** of phishing probability caused by cross-corpus distribution shift).
- **Isotonic Step Plateauing:** Official homepages (e.g., `google.com`, `instagram.com`, `paypal.com`, `microsoft.com`) map to the same discrete isotonic step `p = 0.0508` (`Risk = 4.6/100`), reducing granular separation among very-low-risk websites.

---

## 9. Limitations, Acceptance Gates, and Examples of Incorrect Predictions

### 9.1 Acceptance Gates Outcome (`3 / 8 PASS`, `5 / 8 FAIL` — `reports/v3_vs_v2_1_evaluation.json`)

| Gate | Result | Measured Summary |
| --- | :---: | --- |
| `in_dist_phiusiil` | **FAIL** | `F1=0.8916` (req `>=0.9980`), `FPR=0.1769` (req `<=0.0015`), `AUC=0.96781` (req `>=0.9999`) |
| `independent_phreshphish_beats_v2_1` | **FAIL** | `F1 0.7435→0.8914`, `FPR 0.1611→0.0438`, `Recall 0.8546` (beat V2.1, missed stricter script threshold) |
| `http_fp_reduction_ge_50pct` | **FAIL** | Hannousse benign HTTP FPs `2,305→1,552` (`-32.7%`, below `>=50%` target); flipped phishing recall `1.000→0.975` |
| `compromised_fn_recall_improved` | **PASS** | Recovered `30 / 36` PhiUSIIL phishing FNs missed by V2.1 |
| `live_legit_zero_fp` | **FAIL** | `1 / 26` FP (`http://info.cern.ch`, `p=0.7500`) |
| `calibration_improved_vs_v2_1` | **FAIL** | PhiUSIIL Brier `0.00144→0.07780`, ECE `0.00169→0.08869` (improved on PhreshPhish, regressed on PhiUSIIL) |
| `three_outcome_gate_strict` | **PASS** | Hannousse `UTA = 8,281 / 8,281`, failure modes `UTA = 7 / 7` |
| `legacy_hashes_unchanged` | **PASS** | V1, V2, and V2.1 SHA-256 verified unchanged |

### 9.2 Examples of Incorrect Predictions — Independent Audit (`n = 3,447`)

#### A. False Positives (`FP = 89` total; `54 / 89 = 60.7%` had `TotalRefs <= 5`, median `TotalRefs = 3.0`)

| URL | TLD | Prob | `TotalRefs` | `HasPasswordField` | Top LightGBM TreeSHAP Drivers |
| --- | --- | ---: | ---: | ---: | --- |
| `https://3isk.biz/ktm/` | `biz` | `1.0000` | `94` | `1` | `TLD (+2.34)`, `URLTitleMatchScore (+1.92)`, `ExternalRefRatio (+0.95)` |
| `https://medications.neomed.app/` | `app` | `0.9722` | `0` | `0` | `TLD (+4.47)`, `NoOfSelfRef (+1.26)`, `TotalRefs (+0.39)` |
| `https://app.wonderchat.io/widget/cm8rzqj760lc6pyjrlu3z6309` | `io` | `0.9722` | `2` | `0` | `TLD (+3.50)`, `NoOfSelfRef (+1.09)`, `TotalRefs (+0.43)` |
| `https://pianobypicturesscheduling.as.me/schedule/...` | `me` | `0.9722` | `0` | `0` | `TLD (+3.41)`, `NoOfSelfRef (+1.28)`, `DomainEntropy (+0.65)` |
| `https://support.milkstork.com/hc/en-us/articles/360024766791-How-do-I-schedule-a-FedEx-pick-Up` | `com` | `0.9722` | `24` | `0` | `TitleHostBrandMismatch (+3.42)`, `NoOfSelfRef (+1.01)`, `BrandInPathMismatch (+0.75)` |
| `https://www.mymfg.app/agent/aca-v3/review-and-sign/sign-and-submit` | `app` | `0.9286` | `4` | `1` | `TLD (+4.19)`, `NoOfSelfRef (+0.78)`, `NoOfJS (+0.27)` |

*Pattern:* Sparse JS-rendered apps/widgets/portals (`TotalRefs <= 5`) on `.io`, `.app`, `.me`, `.cloud`, `.biz` TLDs, plus legitimate help/news articles mentioning third-party brands (`TitleHostBrandMismatch` / `BrandInPathMismatch`).

#### B. False Negatives (`FN = 206` total; `148 / 206 = 71.8%` had `TotalRefs >= 20`, median `TotalRefs = 55.0`; `174 / 206 = 84.5%` had `HasPasswordField = 0`)

| URL | Target | Prob | `TotalRefs` | `HasPasswordField` | Top LightGBM TreeSHAP Drivers |
| --- | --- | ---: | ---: | ---: | --- |
| `https://www.wayfairoutletattleboro.com/furniture/living-room-furniture/accent-chairs/` | `wayfair` | `0.0000` | `489` | `1` | `NoOfSelfRef (-0.77)`, `URLTitleMatchScore (-0.75)`, `TLD (-0.44)` |
| `https://github.com/Tanvir23435/canva-premium-access-unlocked` | `canva` | `0.0000` | `128` | `0` | `NoOfSelfRef (-0.81)`, `URLTitleMatchScore (-0.61)`, `TLD (-0.37)` |
| `https://www.scribd.com/document/816468263/new-WARRIOR-PRO-TRADING-new-links` | `warrior trading` | `0.0000` | `105` | `0` | `NoOfSelfRef (-0.91)`, `URLTitleMatchScore (-0.83)`, `TLD (-0.43)` |
| `https://github.com/darklegiongwin/canvaproaccess` | `canva` | `0.0095` | `123` | `0` | `NoOfSelfRef (-0.78)`, `URLTitleMatchScore (-0.61)`, `TLD (-0.37)` |
| `https://vouchercodes.ae/sky-view-dubai-coupons` | `emaar` | `0.0095` | `85` | `0` | `URLTitleMatchScore (-0.99)`, `NoOfSelfRef (-0.75)`, `NoOfPopup (-0.53)` |
| `https://www.viking.de/de/` | `skullcandy` | `0.0095` | `826` | `0` | `NoOfSelfRef (-0.99)`, `URLTitleMatchScore (-0.97)`, `TotalRefs (-0.43)` |

*Pattern:* Abused legitimate platforms (`github.com`, `scribd.com`) without password fields, brand-combo e-commerce clones with high self-ref counts, regional brands absent from `V3_BRAND_TOKENS` (**`kleinanzeigen` accounted for `45 / 206 = 21.8%` of all FNs**), and suspected noisy/compromised dataset labels (e.g., `viking.de/de/`).

#### C. Other Recorded False Positives (Separate from the `n = 3,447` Offline Set)
- **Live unseen legitimate benchmark (`1 / 26` FP):** `http://info.cern.ch` → `Phishing` (`p = 0.7500`).
- **Synthetic brand-impersonation controls (`1 / 8` FP; `24 / 24` phishing caught):** `https://techdaily-news.org/articles/paypal-privacy-update` → `Phishing` (`p = 0.6667`, driven by `TitleHostBrandMismatch (+1.90)`).
- **Recent live scan history observations (`data/scan_history.db`, read-only — NOT part of offline test metrics):** `#62 http://play.google.com` (`Phishing`, `Risk 60.5`) and `#63 https://play.google.com/store/games?hl=en_IN` (`Phishing`, `Risk 72.8`).

### 9.3 Key Structural Limitations
1. **Static HTML Only (No JS Execution):** Client-side SPAs/widgets appear sparse (`TotalRefs <= 5`), driving both FPs and empty-SPA edge cases.
2. **Real-World Base-Rate Sensitivity:** PhreshPhish has `~41.1%` phishing prevalence; assuming constant `FPR = 4.38%` and `TPR = 85.46%`, Bayesian precision falls from **`93.1%`** (`41%` prevalence) → **`68.4%`** (`10%`) → **`50.6%`** (`5%`) → **`16.5%`** (`1%`) → **`1.9%`** (`0.1%`).
3. **TreeSHAP vs. Ensemble Divergence:** Dashboard TreeSHAP explains the LightGBM sub-model only, whereas the final verdict comes from the isotonic-calibrated 3-model ensemble. Disagreement occurred on **`92 / 3,447` (`2.67%`)** independent test samples (addressed in UI via the P1 divergence advisory).
4. **Cross-Corpus Shift:** High FPR on PhiUSIIL (`17.69%`) and partial-schema Hannousse (`58.67%` raw offline) confirms sensitivity to dataset/HTML-collection distribution and missing features (hence the strict runtime completeness gate).
5. **Residual Non-HTTPS / Query-String Bias:** Legacy informational HTTP sites (`info.cern.ch`, `http://play.google.com`) and URLs with query parameters (`?hl=en_IN`) can still receive elevated scores without whitelisting.
6. **Unavailable Items Explicitly Flagged:**
   - Exact `Legitimate / Phishing` class counts inside `pp_train_rows` (`14,839`) and `pp_cal_rows` (`1,854`)
   - Raw (uncalibrated) test-set Brier / ECE scores and exact fitted Platt intercept value
   - `ROC-AUC`, `PR-AUC`, and raw coordinate arrays for `pp_thr_df` (`n = 1,856`) and re-plottable test curve arrays
   - Evaluation on uncached PhreshPhish shard `test-001.parquet`
