# PhishShield-X — Live Demonstration & Viva Guide

**Production Directory:** `C:\Users\lalkr\Documents\PhishShield-X_Final`  
**Dashboard URL:** `http://localhost:8502` (or `http://localhost:8501` via default `streamlit run app.py`)  
**Default Model:** Model V3 (`V3_full61_ensemble`, `61` features, `thr = 0.539709`, isotonic calibration)  
**Test Suite:** `98 passed` (`pytest -q`)

---

## 1. Pre-Demo Startup Checklist (2 Minutes Before Viva)

```powershell
cd C:\Users\lalkr\Documents\PhishShield-X_Final

# Optional: set an admin passcode to unlock Legacy Archive & All-Users audit views during the demo
$env:PHISHSHIELD_ADMIN_PASSCODE = "ChooseYourVivaPasscodeHere"

# Launch dashboard (keep terminal open)
python -m streamlit run app.py --server.port 8502 --server.address localhost
```

Verify:
1. Open `http://localhost:8502/` — confirms **`Guest (<id>) (0)`**, **`Model V3 · Modern Web (Default)`**, and all KPI cards at **`0` / `N/A`** (fresh isolated user!).
2. Keep internet enabled for live demos (`google.com`, `wikipedia.org`, `play.google.com/this-page-does-not-exist-404`). Offline demos (`192.0.2.10`, invalid URL, `Model & Pipeline` tab, `Scan History` archive) work without internet.

---

## 2. Five-Minute Demonstration Script

### Step 1 — Clean Anonymous Start & Per-User Isolation (30 sec)
- Show top bar: **`Guest (...) (0)`** and **Personal Session** KPI strip (`0` Total Scans, `0` Legitimate, `0` Phishing, `0` Unable to Assess, `0` Website Not Found, `N/A` Avg Risk).
- Open **`Scan History`** tab: confirms zero pre-existing scans or other users' records are visible.
- Open the **`Guest (...)`** popover → show **`Sign In`**, **`Register`**, and **`Admin Archive`** (locked unless `PHISHSHIELD_ADMIN_PASSCODE` is set).

### Step 2 — Legitimate Live Scan (`https://www.google.com`) (45 sec)
- Click the **`google.com`** quick-test button → click **`Scan Website`**.
- Highlight:
  - **`LEGITIMATE WEBSITE`** · Low Risk **`4.6/100`** (`61/61` features extracted, `OK`, `verify=True` TLS).
  - Risk gauge, calibrated vs. raw ensemble probability bar, TreeSHAP log-odds explanation, and `SoftVoteEnsemble` sub-model alignment card (`LGBM / XGB / HGB`).
  - Open **`Extracted Features (61)`** → filter/search (e.g., `TLD`) and note JSON/CSV export.

### Step 3 — Fresh Scan Reset + Invalid Input Safety (30 sec)
- Type **`not-a-valid-url://??`** in **`Target Website URL`** and press **Enter** — show that Google's results **clear immediately** (`Scan progress: 0%`, `—`, `0/61 (0.0%)`, `No Scan Loaded`) **before** scanning even begins!
- Click **`Scan Website`** — show **`Invalid URL`** error and **`None (Scan Failed)`** panel (`0/61`, not written to DB, no stale Google data).

### Step 4 — All Four Outcomes & HTTP 404 Page Availability (90 sec)
- **Outcome 3 (`Unable to Assess` — SSRF Guard):** Click **`Reserved IP demo`** (`http://192.0.2.10/login/verify?account=1`) → **`Scan Website`**. Shows **`UNABLE TO ASSESS`**, `RESERVED_IP`, `Risk N/A`, `25/61 (41.0%)`, explicit `"does NOT mean safe"` warning, and **`Retry Scan`**.
- **Outcome 3 (`Unable to Assess` — HTTP 404 vs. Domain Legitimacy):** Scan `https://play.google.com/this-page-does-not-exist-404`. Shows **`UNABLE TO ASSESS`**, sky-blue **`Page Availability: Domain reachable · Requested page not found (HTTP 404) · Not scored as Phishing or Legitimate`** (never falsely labeled phishing or NXDOMAIN!).
- **Outcome 4 (`Website Not Found` — Authoritative DNS NXDOMAIN):** Scan `https://play.google1.com` (or any confirmed NXDOMAIN hostname). Shows **`WEBSITE NOT FOUND`** (`NXDOMAIN RCODE 3`), `Risk N/A`, and warning that unregistered does not mean permanently safe.
- **Outcome 2 (`Phishing` — Safe Demonstration Note):** Never open live malicious URLs during viva; show the verified offline phishing fixtures and real held-out `PhreshPhish` test metrics inside **`Model & Pipeline`** (or Admin Archive `#55`/`#59` if unlocked).

### Step 5 — Persistent Personal Account & Admin Archive (60 sec)
- Open **`Guest`** popover → **`Register`** (e.g., `demo_student`), keep `"Keep my current guest scans"` checked → scans migrate cleanly into `@demo_student` and persist across browser reloads!
- If `PHISHSHIELD_ADMIN_PASSCODE` was set: open **`Admin Archive`** → enter passcode → switch scope to **`Legacy Archive (Pre-Isolation)`** to display preserved historical scans (`79+` rows, read-only, delete/clear disabled!).
- Switch to **`Model & Pipeline`** tab → show side-by-side V1 / V2 / V2.1 / V3 benchmark table, confusion matrices, LightGBM gain chart, and TLD TargetEncoder lookup.

---

## 3. Concise Viva Q&A (Actual Verified Facts Only)

- **Why Model V3 instead of V2.1?**  
  On PhiUSIIL (`n=46,911`), V2.1 scored `F1=0.9983` because it was in-distribution. On the doubly-disjoint future **PhreshPhish** benchmark (`2025-09 → 2025-12`, `n=3,447`, `0` domain/URL/HTML overlap), V2.1 dropped to `F1=0.7435` (`FPR=16.11%`), whereas **V3 improved to `F1=0.8914`, `Precision=0.9315`, `Recall=0.8546`, `ROC-AUC=0.9720`, `PR-AUC=0.9576`, `FPR=4.38%` (`TN=1,941, FP=89, FN=206, TP=1,211`)** and recovered `30/36` V2.1-missed phishing FNs.
- **Why not train on or whitelist Google/GitHub?**  
  Whitelisting defeats academic integrity and fails on compromised/abused legitimate platforms (`github.com`/`scribd.com` appeared among FNs). Instead, `23` major benign domains were excluded from PhreshPhish training so live tests remain genuinely unseen.
- **What are V3's honest limitations?**  
  1. Static HTML only (client-side SPAs with `TotalRefs <= 5` caused `54/89` FPs).  
  2. Regional brand blind spots (`kleinanzeigen` = `45/206` FNs) and abused rich-link platforms (`148/206` FNs had `TotalRefs >= 20`).  
  3. Real-world base-rate sensitivity (at `1%` phishing prevalence, Bayesian precision drops to `16.5%` if FPR stays `4.38%`).  
  4. Residual legacy HTTP/query-string FPs (`http://info.cern.ch`, `http://play.google.com`, `?hl=en_IN`).  
  5. Only `3/8` strict acceptance gates passed (`5/8` failed) — transparently documented in `reports/v3_evaluation_report.md` and `reports/model_v3_final_evaluation_summary.md`.
- **How are anonymous users isolated from each other and historical records?**  
  Each anonymous visitor receives a CSPRNG opaque `anon_<24hex>` ID stored in `st.session_state`; all SQL queries filter strictly by `owner_id`. Legacy records remain preserved under `owner_id = 'legacy_archive'`. Optional accounts use PBKDF2-HMAC-SHA256 (`200,000` iterations + random 16-byte salt) and SHA-256-hashed session tokens. Admin archive views require `PHISHSHIELD_ADMIN_PASSCODE` verified via `hmac.compare_digest`.
- **Why is HTTP 404 NOT classified as Phishing or Website Not Found?**  
  Domain legitimacy is separate from page availability: an HTTP 404 proves the domain resolved and responded while the requested path was missing. Scoring a 404 error page would distort HTML features, so it stays `Unable to Assess` with a sky-blue `Page Availability` notice.
- **Does `Website Not Found` mean a URL is safe?**  
  No — DNS `NXDOMAIN` (`RCODE 3`) only indicates the domain did not resolve *at scan time*; attackers can register lookalike domains later.
