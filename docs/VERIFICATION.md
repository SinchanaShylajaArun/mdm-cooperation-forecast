# Verification

Run date: 2026-12-06. To re-run everything, use `uv run python scripts/verify.py`, which takes a few minutes and needs internet access to re-download GDELT files. Per-check details are written to `outputs/verification/`.

Each check recomputes a result a second way and compares it with the pipeline's output. Where it could, the check avoids reusing the pipeline's own code. **All 23 checks pass.** No test-year (2024) metric was computed. The test labels were only shuffled, to show they can't change any score.

## 1. Data

| Check | Result |
|---|---|
| Re-downloaded 40 random GDELT export files from 2020–2024. Re-parsed them with a plain CSV reader and compared their CAMEO 061 event IDs with our raw data. | 267 events, **0 mismatches** |
| Every one of the 91 files recorded as missing returns HTTP 404 from GDELT. | 91 / 91 are 404 |
| The daily pair panel's total for each year equals the clean events between cohort countries. | Equal in every year: 80,146, 62,299, 79,716, 89,668 and 75,788 for 2020–2024 |
| No self-pairs. Every pair is stored once, in alphabetical order (A < B). Event IDs are unique. | Pass |
| Plausibility check: CHN–USA, the busiest pair, peaks in Jan 2020 and May 2024. | These match the US–China Phase One trade deal (Jan 2020) and the US tariffs on Chinese EVs (May 2024) |

## 2. Leakage (future information)

| Check | Result |
|---|---|
| Recomputed the labels for 3,000 random examples straight from clean events on days T+1..T+30. | All 3,000 match |
| **Cut-off test** at 3 origins (2022-06-29, 2023-05-30, 2024-03-30). Deleted all data after T, then rebuilt the graph features, the recent count, and the inputs for all three Timestral variants. | All identical to the stored values |
| Re-fitted ARIMA on the truncated 90-day history for 25 pairs. | Reproduces the stored forecasts (max difference 6e-8) |
| **Shuffled labels.** Every learned model falls to about chance on validation. | AP 0.42–0.43, against a positive rate of 0.41. A random scorer gets 0.418 |
| Shuffled the 2024 test labels, then re-ran the logistic-topology and ARIMA pipelines. | Test-year scores are bit-identical, so test labels never enter fitting |
| No test-year results exist on disk. | Pass |

## 3. Metrics

| Check | Result |
|---|---|
| AP, ROC-AUC and MRR recomputed from scratch (AP with ties grouped, AUC by pairwise comparison, MRR by brute force) for 4 models × 12 origins. | Match to 1e-16 |
| Precision@K compared with the average over 4,000 random tie orders (K = 10, 250). | Within 0.001 |
| Random scores give AP ≈ the positive rate and AUC ≈ 0.5. Perfect scores give 1. | AP 0.418 (positive rate 0.411), AUC 0.506; perfect scores give 1.0 |

## 4. Results (2023 validation only)

- **ARIMA beats every other model at all 12 of 12 validation origins (AP).** So its lead is not driven by one or two months.
- **AP gap between ARIMA and each model**, mean with a 95% paired bootstrap interval over origins:
  - Prophet: 0.020 [0.018, 0.021]
  - Timestral 119-day: 0.030 [0.022, 0.037]
  - Timestral count-only: 0.042 [0.036, 0.048]
  - Timestral graph: 0.045 [0.039, 0.052]
  - logistic topology: 0.041 [0.031, 0.051]
- **Graph covariates in Timestral:** mean AP change of −0.003, better at only 3 of 12 origins. So there is no benefit.
- **Fairness:** all 11 models score every validation row. All 5 forecasters predict the same 30 days from the same 90-day history (the 119-day run is a labelled ablation). All forecasters use the same mapping protocol.
- Figures: `docs/figures/forecast_vs_actual.png` plots forecasts against actual counts for 4 pairs. `docs/figures/monthly_events.png` plots monthly event volume.

## 5. Proposal vs what was built

| Proposal item | Status |
|---|---|
| GDELT 2.0, CAMEO 061, country level, 2020–2024, daily counts | Done |
| 90-day context window | Done (plus a 119-day ablation) |
| Jaccard and preferential attachment as features, X = [y, S_J, S_PA] | Done (Timestral past covariates) |
| Zero-shot Timestral | Done (Timestral-209M, pinned) |
| σ(wᵀŷ + b) fitted "on validation data" | **Changed:** fitted on 2022, C chosen on 2023, refitted on 2022+2023 for test. Fitting on 2023 alone and also scoring 2023 would be optimistic (SPEC D11, D12). |
| Walk-forward, non-overlapping 30-day windows | Done (12 origins per year) |
| Baselines: Jaccard, CN, ARIMA, Prophet, static logistic regression | Done (plus PA, persistence and recent count, labelled as added) |
| Metrics: ROC-AUC, Precision@K, MRR | Done (plus AP) |

**Still open:**
- These are the final 2024 test run and the bootstrap intervals (step 13). The other three are optional ablations listed in the SPEC:
  - the full 30-day-vector mapping (D10)
  - the expanding-window refit (D12)
  - the NumMentions sensitivity check (D5)
- Timestral reproducibility was checked through its inputs, which are bit-identical after the cut-off. The model was not re-run.
