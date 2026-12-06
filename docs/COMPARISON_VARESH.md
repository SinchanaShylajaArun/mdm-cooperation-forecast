# Comparison with Varesh's pipeline (Haadesx/MDM-Project)

Reviewed on 2026-12-06 at commit `fd542a8` (the repo has a single commit). I read the code and output files but didn't run his code. Where a number below comes from re-checking his data against ours, the method is described.

## 1. What the proposal promises

| Proposal item | Ours | Varesh's |
|---|---|---|
| GDELT 2.0, CAMEO 061, country level, 2020–2024 | Yes (English-language stream only; see §2.1) | Yes (English and translated streams, via BigQuery) |
| Daily interaction counts per pair | Yes | Yes |
| 90-day context window | Yes (plus a 119-day ablation) | Yes |
| Jaccard and preferential attachment from the daily graph | Yes, 30-day window, neighbours from all countries | Yes, 30-day window, neighbours from the 30-country cohort only |
| X = [y, S_J, S_PA] into zero-shot Timestral | Yes (log1p PA) | Yes (raw PA) |
| σ(wᵀŷ + b) fitted "on validation data" | Changed: fitted on 2022, C chosen on 2023, refitted on 2022+23 | Literal: fitted on 2023, C fixed at 1, no refit |
| Walk-forward, non-overlapping 30-day windows | Yes, 12 per year | Yes, 12 per year |
| Baselines: Jaccard, CN, ARIMA, Prophet, static logistic | All, plus PA, persistence, recent count | All, plus PA, persistence, recent count |
| Metrics: ROC-AUC, Precision@K, MRR | All, plus AP | All, plus AP and Brier |
| TA feedback: define link, candidates, negatives, add persistence | Covered in SPEC D6, D7, D14 | Covered in `docs/11_TA_FEEDBACK_RESPONSE.md` |

Both cover everything the proposal promises. Neither is missing a promised piece.

## 2. Where the two pipelines differ

### 2.1 Data: his has 39% more events (the most important difference)

His BigQuery extract has **1,846,939** CAMEO 061 rows; ours has **1,332,404**. Comparing event IDs:
- **1,332,089 are in both.** Our data is almost exactly a subset of his.
- **514,850 are only in his.** I re-downloaded GDELT's `*.translation.export.CSV.zip` files for three 15-minute slots. Every one of his extra events in those slots is in the translation file, and none of ours are. So his extra rows are **GDELT Translingual**: events from non-English news that GDELT machine-translates. BigQuery's `gdeltv2.events` table includes them, but our raw-file download only read the English master file list.
- **315 are only in ours.** That is negligible.

After cleaning, he keeps 644,342 country-pair events and we keep 534,008. The proposal says "GDELT 2.0" without saying which stream. Translingual is part of GDELT 2.0, so **his data is the more complete reading.** Ours systematically misses non-English coverage, which likely underrepresents pairs that are mostly reported in local-language press.

### 2.2 Design choices

| Choice | Ours | Varesh's | Effect |
|---|---|---|---|
| Cohort | Top 50 → 1,225 pairs | Top 30 → 435 pairs | His positive rate is 64% against our 39%. Absolute AP is **not comparable** between the two. |
| Graph neighbourhood | All ~200 countries | The 30 cohort countries only | Ours counts shared partners outside the cohort. |
| PA covariate | log1p(PA) | raw PA | Raw PA spans orders of magnitude, which is a harder covariate for Timestral. |
| Forecast → probability | log1p of 30-day summaries (mean, median, max, last-7, q10, q90) | Raw 30 daily medians | **Matters for Timestral.** Our ablation shows that mapping from the median vector cuts Timestral's AP by 0.04–0.07, because daily medians of bursty counts are mostly 0. His Timestral is likely handicapped by this. |
| Mapping fit | 2022 fit, C tuned on 2023, refit on 2022+23 | 2023 fit, C = 1 fixed, no refit | His is the literal proposal. Ours tunes C on a separate year. |
| Topology logistic | 3 features; 2022 fit, 2023 select | 5 features (plus min/max degree); 2021 fit, 2022 select, refit 2021–22 | Different protocols for learned models. Ours uses one shared protocol for every learned model. |
| ARIMA | (1,0,1) | (1,0,0), with convergence checks | Similar. |
| Prophet | Weekly seasonality, 80% interval | No seasonality, no uncertainty | Similar. |
| Timestral output used | Median, q10, q90 and the mean of the quantiles | Median only | See the mapping row above. |

### 2.3 Analyses

| Analysis | Ours | Varesh's |
|---|---|---|
| Bootstrap 95% intervals over windows | Yes | No (described as optional, disabled) |
| 90 vs 119-day history confound | Tested: 119 days helps Timestral | Listed as a limitation, not tested |
| Mapping ablations (full vector, expanding refit) | Yes | No |
| Timestral-28M, mention-weighted counts | Running (post-hoc) | No |
| Brier score and reliability (calibration) | **No** | Yes |
| Active vs inactive pairs (last 30 days) | **No** | Yes |
| Independent verification (re-download, leakage cut-off, metrics from scratch) | 23 checks | Provenance hashes and contract checks inside the pipeline |

### 2.4 Engineering

| | Ours | Varesh's |
|---|---|---|
| Size | About 1,600 lines of package code plus scripts | About 4,800 lines of package code plus reporting scripts |
| Tests | 49 | 22 (plus synthetic fixtures and demos) |
| History | Step-by-step commits, tagged by stage | One commit |
| Robustness | Resumable per-origin forecasts | Strong: coverage certification, SHA-256 provenance, checkpoint and resume, run manifests, JSON schemas |
| How it was built | Built step by step following `docs/SPEC.md` | Built by a coding agent from a spec kit (`AGENTS.md`, `CODEX_PROMPT.md`) |

## 3. Results side by side (2024 test)

| Model | Ours: AP | Ours: ROC-AUC | His: AP | His: ROC-AUC |
|---|---|---|---|---|
| ARIMA | **0.791** | **0.831** | **0.911** | **0.841** |
| Prophet | 0.769 | 0.821 | 0.876 | 0.781 |
| Logistic topology | 0.749 | 0.806 | 0.851 | 0.747 |
| Timestral (counts) | 0.743 | 0.815 | 0.849 | 0.749 |
| Timestral + graph | 0.734 | 0.808 | 0.828 | 0.691 |
| Recent count | 0.712 | 0.770 | 0.870 | 0.790 |
| Persistence | 0.585 | 0.736 | 0.761 | 0.710 |

The absolute levels differ because his positive rate is 64% against our 39%. **The conclusions agree:**
- ARIMA is best on every metric.
- Adding graph features makes Timestral worse at all 12 windows.
- Both Timestral variants trail the classical forecasters.

Two independently built pipelines, with different data volume, cohort size and mapping, reach the same ranking. That is strong evidence the finding is real.

Two differences in detail:
- Our Timestral is much closer to the classical models on ROC-AUC (0.81–0.82 against his 0.69–0.75). This fits our ablation showing his median-vector mapping hurts Timestral.
- In his run, recent count beats both Timestral variants. In ours, it beats neither.

## 4. Verdict

- **Scientific method: ours is stronger.**
  - It uses one fitting protocol for every learned model, with tuned regularisation.
  - It removes the history-length confound.
  - It reports bootstrap intervals and runs ablations.
  - It is independently verified.
  - Its mapping doesn't handicap Timestral.
- **Data: his is more complete.** He includes the translated-news stream, about 28% of all 061 events, which ours misses.
- **Engineering robustness: his is more thorough** (provenance, coverage certification, resume). Ours is simpler to read, better tested, and has a reviewable history.
- **Analyses only he has:** calibration (Brier and reliability) and the active vs inactive slices.

**Recommendation:** keep this repository as the project codebase, and close the two gaps:
1. Add the GDELT translation files to our download and re-run the pipeline with every choice in `docs/FROZEN.md` unchanged. Then report both datasets, or treat English-only as a stated limitation.
2. Add Brier score, a reliability table, and active/inactive slices to the evaluation.

Credit Varesh's pipeline in the report as an independent replication.
