# PhishShield-X — Model V3 vs V2.1 Side-by-Side Evaluation Report

- **Generated:** `2026-12-27T06:14:21+00:00`
- **Model V3 Candidate:** `V3_full61_ensemble` (`61` features, `thr = 0.5397`, calibrator = `isotonic`)
- **Model V3 SHA-256:** `2695438063C8B65FC4C1ECA0DE88083AC32AAA8666708A9020A1ACA477ECA8C5`
- **Legacy Models Verified Unchanged:** V1, V2, V2.1 SHA-256 identical.
- **All Acceptance Gates Pass:** **`False`**

## 1. Identical Side-by-Side Metrics Comparison

| Benchmark | Model | N | Precision | Recall | F1 | ROC-AUC | FPR | FNR | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PhiUSIIL Held-Out Test** | V2.1 | `46,911` | `0.9985` | `0.9982` | `0.9983` | `0.99997` | `0.0011` | `0.0018` | `0.00144` | `0.00169` |
| **PhiUSIIL Held-Out Test** | **V3** | `46,911` | **`0.8065`** | **`0.9967`** | **`0.8916`** | **`0.96781`** | **`0.1769`** | **`0.0033`** | **`0.07780`** | **`0.08869`** |
| **PhreshPhish Temporal (Doubly Disjoint)** | V2.1 | `3,447` | `0.7594` | `0.7283` | `0.7435` | `0.86033` | `0.1611` | `0.2717` | `0.20350` | `0.19691` |
| **PhreshPhish Temporal (Doubly Disjoint)** | **V3** | `3,447` | **`0.9315`** | **`0.8546`** | **`0.8914`** | **`0.97197`** | **`0.0438`** | **`0.1454`** | **`0.06690`** | **`0.04245`** |
| **Hannousse 2021 Partial-Schema Stress** | V2.1 | `8,281` | `0.5862` | `0.9610` | `0.7282` | `0.84558` | `0.6260` | `0.0390` | `0.34440` | `0.34047` |
| **Hannousse 2021 Partial-Schema Stress** | **V3** | `8,281` | **`0.6004`** | **`0.9555`** | **`0.7374`** | **`0.84132`** | **`0.5867`** | **`0.0445`** | **`0.20927`** | **`0.19045`** |

## 2. HTTP Sensitivity Flip Test & Benign HTTP FPR

- **Hannousse 2021 Benign `http://` FPs:** V2.1 `2305/2308` → V3 `1552/2308` (**+32.7%** reduction).
- **Flipped `https → http` on Benign Info Pages (`n=200`):** V2.1 FPR `0.155 → 0.990` | V3 FPR `0.055 → 0.080`.
- **Flipped `https → http` on Cred/Pay Phishing (`n=200`):** V2.1 Recall `0.455 → 1.000` | V3 Recall `0.865 → 0.975`.

## 3. Compromised Domains & Live Benchmark

- **PhiUSIIL V2.1-missed FNs recovered:** `30 / 36`
- **Live unseen legitimate benchmark:** `1 / 26` FPs (max prob `0.7500`)
- **12 offline phishing fixtures:** `12 / 12` caught (min prob `0.6364`)

## 4. Acceptance Gates Checklist

| Gate | Result | Details |
| --- | :---: | --- |
| `in_dist_phiusiil` | FAIL | F1=0.8916 (>=0.9980), FPR=0.1769 (<=0.0015), AUC=0.96781 (>=0.9999) |
| `independent_phreshphish_beats_v2_1` | FAIL | F1 0.7435->0.8914, FPR 0.1611->0.0438, Rec 0.8546 |
| `http_fp_reduction_ge_50pct` | FAIL | Hannousse HTTP legit FP 2305->1552 (+32.7%), FlipPhishRec 1.000->0.975 |
| `compromised_fn_recall_improved` | PASS | Caught 30/36 previously missed V2.1 PhiUSIIL FNs |
| `live_legit_zero_fp` | FAIL | Live FP = 1/26 (maxP=0.7500) |
| `calibration_improved_vs_v2_1` | FAIL | PhiUSIIL Brier 0.00144->0.07780, ECE 0.00169->0.08869 |
| `three_outcome_gate_strict` | PASS | Hannousse UTA=8281/8281, failure-modes UTA=7/7 |
| `legacy_hashes_unchanged` | PASS | V1, V2, and V2.1 SHA-256 verified identical |

## 5. Figures

- `reports/figures/v3_vs_v2_1_cm_phreshphish.png`
- `reports/figures/v3_vs_v2_1_roc.png`
- `reports/figures/v3_vs_v2_1_pr.png`
- `reports/figures/v3_calibration_reliability.png`
- `reports/figures/v3_http_flip_comparison.png`
