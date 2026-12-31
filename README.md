# PhishShield-X

**An Intelligent Multi-Feature Phishing Website Detection and Risk Assessment System**  
B.Tech CSE Major Project (SUIIT, Burla) — Streamlit Web Dashboard featuring **four-outcome risk assessment** (`Legitimate`, `Phishing`, `Unable to Assess`, `Website Not Found`), isolated versioned models (**V3** default, **V2.1**, **V2**, **V1**), pre-failure URL/TLS advisories, ensemble divergence diagnostics, and reproducible domain-grouped training pipelines.

## Model Versions (All Preserved & Isolated)

| Version | Artifact | Features | Threshold | Test F1 | Test FPR | Brier / ECE | Live Legit FP (`25`) | Phish Recall (`12`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V1** (Legacy Baseline) | `phishing_model.joblib` | 60 | `2.15e-05` | `0.9990` *(12-site eval)* | `0.0015` | — | `5/12` *(41.7%)* | `10/10` |
| **V2** (`v2_core_aug`) | `models/phishing_model_v2.joblib` | 56 | `0.3000` | `0.9994` | `0.0005` | `0.00039 / 0.00023` | `1/25` *(deep link `0.617`)* | `12/12` *(`minP=0.402`)* |
| **V2.1** (`v2_1_deeplink_safe_no_urllen_platt`) | `models/phishing_model_v2_1.joblib` | 51 | `0.9000` | `0.9983` | `0.0011` | `0.00144 / 0.00169` | **`0/25` (`maxP=0.0109`)** | **`12/12` (`minP=0.9468`)** |
| **V3** (`V3_full61_ensemble`, **Default**) | `models/phishing_model_v3.joblib` | 61 | `0.5397` | `0.8914` *(PhreshPhish future test)* | `0.0438` *(vs V2.1 `0.1611`)* | `0.0665 / 0.0438` *(isotonic)* | `0/25` HTTPS (`1/26` w/ `info.cern.ch`) | **`12/12` (`minP=0.6364`)** |

**Default model notes (V3 promoted as default; V2.1, V2, and V1 preserved selectable):**
- **PhreshPhish (`2025-09` → `2025-12`, doubly-disjoint `n=3,447`, `61/61` features):** V3 dramatically beats V2.1 (`F1 0.7435 → 0.8914`, `FPR 16.11% → 4.38%`, `ROC-AUC 0.8603 → 0.9720`, `PR-AUC 0.8092 → 0.9576`), catches **`30/36`** V2.1-missed compromised/typosquat FNs, and slashes the `https → http` benign flip FPR from **`99.0%` → `8.0%`** while keeping HTTP cred/pay phishing recall at `97.5%`.
- **PhiUSIIL Legacy Test (`n=46,911`):** V3 scores `F1=0.8916` (vs V2.1 `0.9983`) because PhiUSIIL lacks 5 raw-HTML V3 features (`NaN`) and carries synthetic-crawl skew (`100% www.`, `0%` paths, inverted `HasExternalFormSubmit`).
- See full side-by-side analysis and plots in `reports/v3_evaluation_report.md` and `reports/figures/`.

*(Also documented in `models/v2_1_evaluation_report.json`: `v2_1_deeplink_safe_raw` achieves `F1=0.9992`, `FPR=0.0004`, `Brier=0.00060`, `ECE=0.00039`, `0/25` FP, `12/12` TP with `maxP=0.1226`, `minP=0.6083`. `v2_1_deeplink_safe_no_urllen_platt` was selected for the widest generalization margin: `+0.9359` separation gap between hardest live deep link and hardest cloned phishing fixture.)*

## Four-Outcome Architecture

Every scan passes through SSRF filtering, explicit DNS `NXDOMAIN` (`RCODE 3`) preflight (`dnspython>=2.6.0`), and `evaluate_scan_readiness()` **before** ML inference:
1. **`Legitimate`** — Complete live extraction (`fetch_status == "ok"`, zero missing critical features, completeness `>= 95%`), calibrated probability `< threshold` (with TreeSHAP and `SoftVoteEnsemble` sub-model alignment/divergence diagnostics).
2. **`Phishing`** — Complete live extraction, calibrated probability `>= threshold` (with risk gauge, key indicators, TreeSHAP, and ensemble diagnostics).
3. **`Unable to Assess`** — Reserved/non-global IP (`192.0.2.x`, `127.0.0.1`, RFC 1918, `169.254.x.x`, `localhost`), DNS timeout/`SERVFAIL`/`NoAnswer`, TCP connection failure, TLS/SSL error, HTTP `>= 400` (`403`/`404`/`429`/`500`/`503`), non-HTML content, disabled live fetch, or missing critical features. **Binary ML prediction is skipped**, `risk_score`/`probability`/`confidence` remain `NULL` (`N/A`), and non-verdict pre-failure advisories highlight typosquatting (`DomainBrandTyposquatScore`) and TLS hostname mismatches without forcing a binary verdict.
4. **`Website Not Found`** — Explicit authoritative DNS `NXDOMAIN` (`RCODE 3`) on `A`/`AAAA` lookup via `dnspython`. Binary ML prediction is skipped, `risk_score`/`probability`/`confidence` remain `NULL` (`N/A`), and both `Unable to Assess` and `Website Not Found` are strictly excluded from binary KPI averages.

## Commands

```powershell
# Reproduce Model V2, V2.1, and V3 pipelines
python -m training.train_v2
python -m training.train_v2_1
python -m training.extract_phreshphish_v3
python -m training.train_v3_debiased
python -m evaluation.evaluate_v3_vs_v2_1

# Run full test suite (98 tests)
pytest -v

# Optional: unlock Admin Archive & All-Users audit views
$env:PHISHSHIELD_ADMIN_PASSCODE = "ChooseYourPasscode"

# Launch dashboard (Model V3 default at http://localhost:8502)
python -m streamlit run app.py --server.port 8502 --server.address localhost
```

## Key Limitations

- **Minimal zero-link pages:** Static placeholder domains like `https://example.com` (`TotalRefs = 0`, no favicon/social/description/copyright) still look structurally identical to stripped-down phishing stubs and are not whitelisted.
- **Static HTML only:** Client-side JS SPAs shipping empty SSR shells can look sparse without browser rendering.
- **Synthetic augmentation disclosure:** Train-only synthetic robustness rows address documented PhiUSIIL blind spots (full-site cloned login pages and modern minimal portals) and remain strictly disjoint from validation, calibration, test, and live evaluation sets.
- **Fresh real-world threat feeds:** Ongoing evaluation against newly captured phishing feeds (e.g., PhishTank/OpenPhish in an isolated sandbox) is recommended beyond the UCI PhiUSIIL benchmark.

## Fresh Scan Reset, User Isolation & HTTP 404 Presentation

- **Fresh Scan Reset:** Entering a new URL (Enter/blur or clicking a quick-test target) or starting a scan immediately clears all previous verdicts, risk scores, probabilities, TreeSHAP plots, filters, and messages, showing explicit `0%` / `—` / `0/61 (0.0%)` indicators until the new scan completes. Duplicate same-URL submissions are blocked (`disabled` while busy + `1.5s` debounce), and superseded rapid scans abort before committing stale results or DB rows.
- **Per-User Scan Statistics & History (`src/auth_session.py`):** Every new anonymous visitor receives a unique CSPRNG `anon_<24hex>` identity and starts at **`0` personal scans** — never seeing other users' scans or the pre-isolation archive. Optional personal accounts use PBKDF2-HMAC-SHA256 (`200,000` iterations + random 16-byte salt) and SHA-256-hashed session tokens so personal scans persist across reloads. Pre-existing records remain preserved read-only under `owner_id = 'legacy_archive'`, accessible only when **`PHISHSHIELD_ADMIN_PASSCODE`** is set and verified via `hmac.compare_digest`.
- **HTTP 404 Page Availability:** Distinguishes domain reachability from requested-page availability — HTTP `404` stays `Unable to Assess` with a sky-blue `Page Availability` notice (never labeled `Phishing` or `Website Not Found`), and DNS `NXDOMAIN` explicitly warns it is not permanently safe.

## Portable Installation & Execution

This folder (`PhishShield-X_Final`) is fully self-contained and uses project-relative paths only (`BASE_DIR` resolved automatically from `src/config.py`). No external scratch directories are required.

```powershell
# 1. Open terminal in this folder
cd PhishShield-X_Final

# 2. (Recommended) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies (Python 3.11+ recommended; tested on Python 3.13.3)
pip install -r requirements.txt

# 4. Run the full automated test suite (98 tests)
pytest -v

# 5. (Optional) Enable Admin Archive access for legacy/all-user audit views
$env:PHISHSHIELD_ADMIN_PASSCODE = "ChooseYourPasscode"

# 6. Launch the dashboard (Model V3 default at http://localhost:8502)
python -m streamlit run app.py --server.port 8502 --server.address localhost
```

### Directory Structure

- `app.py` — Streamlit web dashboard entry point (Fresh Scan Reset, isolated personal/admin scopes)
- `src/` — Feature extraction, DNS NXDOMAIN preflight, auth/session isolation, model loader, risk assessment, SQLite store, UI
- `phishing_model.joblib` & `models/` — Preserved V1, V2, V2.1, and V3 `.joblib` bundles + evaluation JSONs
- `data/scan_history.db` — Preserved SQLite scan history (`legacy_archive` + isolated user sessions + `users` / `user_sessions`; see `data/DATASETS_NOTE.md` for optional datasets)
- `tests/` — 13 automated pytest modules (**98 tests**)
- `training/` & `evaluation/` — Reproducible training and offline audit scripts
- `reports/` — Evaluation reports (`model_v3_final_evaluation_summary.md`, `v3_detection_quality_audit.md`, `v3_evaluation_report.md`), JSON summaries, and figures
- `docs/` — Major Project Report (`.docx`/`.pdf`), 14-slide SUIIT presentation (`.pptx`/`.pdf`), `DEMO_GUIDE.md`, `SUBMISSION_CHECKLIST.md`, diagrams, screenshots, and `INTEGRITY_MANIFEST.json`

### Model SHA-256 Checksums

| Version | File | SHA-256 |
| --- | --- | --- |
| `V1` | `phishing_model.joblib` | `803384B57A2DC3E4E0CABA1AAB1874EC483DDC91C75F70A70FD2506B1C9EB26C` |
| `V2` | `models/phishing_model_v2.joblib` | `77917A0E3EA562F0BDF4B9BFBFF40854846C5BC1026361C13812C770BF3A0D69` |
| `V2.1` | `models/phishing_model_v2_1.joblib` | `D06008912802CA859876D770DCC84756F256E178D16515F8FAF15C11A7538C36` |
| `V3` | `models/phishing_model_v3.joblib` | `2695438063C8B65FC4C1ECA0DE88083AC32AAA8666708A9020A1ACA477ECA8C5` |
| `DB` | `data/scan_history.db` | `DE9BEB04BA622F286BC0AEFB587698210C64344DE0A00A6F6805FAA31DD7A546` |
