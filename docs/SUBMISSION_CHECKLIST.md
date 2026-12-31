# PhishShield-X — Final Submission Checklist (30 December 2026)

**Project:** PhishShield-X — An Intelligent Multi-Feature Phishing Website Detection and Risk Assessment System  
**Production Directory:** `C:\Users\lalkr\Documents\PhishShield-X_Final`  
**Student:** Lalkrishna Pradhan (`23BTCSE41`) · **Institution:** SUIIT, Burla (Sambalpur University)  
**Guide:** Dr. Sudipta Priyadarshinee · **HOD:** Dr. Kalyan Das  
**Note on Dates:** Report cover uses submitted date **`05 January 2027`**; confirm against your department's final submission notice before printing/uploading.

---

## A. Application & Core Engineering
- [x] **Model V3 default** (`models/phishing_model_v3.joblib`, `61` feat, `thr=0.539709`, isotonic) with V2.1, V2, and V1 selectable.
- [x] **All 4 model artifacts preserved unmodified** (SHA-256 verified identical across checkpoints).
- [x] **Four distinct scan outcomes:** `Legitimate`, `Phishing`, `Unable to Assess`, `Website Not Found` (DNS `NXDOMAIN` RCODE 3 only).
- [x] **HTTP 404 Page Availability distinction** (domain reachable vs. requested page not found; never auto-classified as Phishing or NXDOMAIN).
- [x] **P0 & P1 diagnostics:** Non-verdict typosquat/TLS advisories on `Unable to Assess` + `SoftVoteEnsemble` breakdown & TreeSHAP divergence notice.
- [x] **Fresh Scan Reset:** Immediate reset on URL entry / quick-test click, explicit `0` / blank indicators, completion-only display guard, duplicate submission debounce, and stale rapid-scan abort.
- [x] **Per-User Scan Isolation & Accounts:** CSPRNG anonymous guest IDs start at `0` scans, PBKDF2-HMAC-SHA256 optional persistent accounts (`users` + hashed `user_sessions`), `PHISHSHIELD_ADMIN_PASSCODE`-gated read-only Legacy Archive & All-Users audit views.
- [x] **Security controls intact:** Static HTML only (JS never executed), `verify=True` TLS validation, SSRF filtering of private/loopback/RFC 5737 IPs, HTML escaping on custom cards.
- [x] **Dashboard presentation polish:** Informational caption and `Fetch live HTML & robots.txt` checkbox hidden (while keeping live HTML/robots.txt fetching and security checks active).
- [x] **Historical database preserved:** Pre-isolation backup saved; all legacy records preserved under `owner_id = 'legacy_archive'` (zero deletions).

## B. Verification & Testing
- [x] **Automated pytest suite:** `98 passed` (`tests/test_user_isolation.py` + `tests/test_fresh_scan_reset.py` + `tests/test_url_reachability_presentation.py` + all prior regression modules).
- [x] **Live browser verification (`http://localhost:8502`):** Fresh anonymous `0`-scan landing, Account/Admin popover, consecutive Fresh Scan Reset (`google.com` → `192.0.2.10` / `wikipedia.org`), invalid URL reset, reload isolation (new guest ID starts at `0`), HTTP 404 Page Availability banner, and Model & Pipeline benchmark display.
- [x] **Original scratch copy (`C:\Users\lalkr\.gemini\antigravity\scratch\PhishShield-X`):** Left untouched.

## C. Documentation & Submission Deliverables
- [x] `README.md` — Updated installation, commands, architecture, user isolation, Fresh Scan Reset, HTTP 404, 98 tests, and verified checksums.
- [x] `docs/PhishShield-X_Major_Project_Report.docx` & `.pdf` — Complete 43-page SUIIT-branded B.Tech CSE Major Project Report *(note: reflects core V3 milestone; final-day additions—HTTP 404 presentation, Fresh Scan Reset, per-user isolation, and `98` tests—are documented in `README.md`, `docs/DEMO_GUIDE.md`, and `docs/PhishShield-X_Presentation.pptx` as an addendum)*.
- [x] `reports/model_v3_final_evaluation_summary.md` — Consolidated read-only Model V3 evaluation report with exact metrics, confusion matrices, calibration, limitations, error examples, and explicit **Unavailable** markers.
- [x] `reports/v3_detection_quality_audit.md` & `reports/v3_evaluation_report.md` + `reports/figures/*.png` — Full offline evaluation artifacts and plots.
- [x] `docs/PhishShield-X_Presentation.pptx` & `.pdf` — 14-slide SUIIT-branded viva presentation deck *(confirm after generation step below)*.
- [x] `docs/DEMO_GUIDE.md` — 5-minute live demonstration script & viva Q&A.
- [x] `docs/INTEGRITY_MANIFEST.json` — Refreshed SHA-256 checksums for models, database, reports, and presentation.
- [x] Final submission backup ZIP saved outside project folder (`C:\Users\lalkr\Documents\PhishShield-X_Final_Submission_Backup_2026-12-30.zip`).

## D. Optional Student Pre-Viva Actions
- [ ] Print/bind `docs/PhishShield-X_Major_Project_Report.pdf` (double-check cover submission date `05 January 2027` and student/guide/HOD signatures).
- [ ] Set `$env:PHISHSHIELD_ADMIN_PASSCODE` before launching Streamlit if you plan to demonstrate the Legacy Pre-Isolation Archive during viva.
- [ ] Rehearse the 5-minute flow in `docs/DEMO_GUIDE.md` once on your presentation laptop (check projector resolution & internet availability for live `google.com` / HTTP 404 demos).
- [ ] Confirm university AI-assistance disclosure section matches department policy.

## E. Model Artifact SHA-256 Reference
| Version | File | SHA-256 |
| --- | --- | --- |
| `V1` | `phishing_model.joblib` | `803384B57A2DC3E4E0CABA1AAB1874EC483DDC91C75F70A70FD2506B1C9EB26C` |
| `V2` | `models/phishing_model_v2.joblib` | `77917A0E3EA562F0BDF4B9BFBFF40854846C5BC1026361C13812C770BF3A0D69` |
| `V2.1` | `models/phishing_model_v2_1.joblib` | `D06008912802CA859876D770DCC84756F256E178D16515F8FAF15C11A7538C36` |
| `V3` | `models/phishing_model_v3.joblib` | `2695438063C8B65FC4C1ECA0DE88083AC32AAA8666708A9020A1ACA477ECA8C5` |
