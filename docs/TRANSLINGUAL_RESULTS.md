# Re-run on English + translated GDELT (Translingual)

Added after the main test run (post hoc). It changes **data only**. Every modelling choice in
`docs/FROZEN.md` stays as it was: cleaning, cohort rule, label, splits, features, models, mapping, the C grid and
the seeds. The main tables (`docs/results/`) are untouched.

- Config: `configs/translingual.yaml` (extends `default.yaml`; `data.streams: [english, translation]`, separate
  paths under `data/translingual/` and `outputs/translingual/`).
- Pipeline: `scripts/run_translingual.sh` (combine → clean → panel → tasks → Timestral ×3 → ARIMA, Prophet →
  validation), then one test scoring:
  `uv run python -m cooplink.evaluate --config configs/translingual.yaml --split test --final`.
- Results: `docs/results/translingual/` (test) and `docs/results/translingual/validation/`; figures in
  `docs/figures/translingual/`; the test log is `docs/results/translingual/final_test_run.log`.
- Report table: `uv run python scripts/make_tables.py --compare configs/translingual.yaml` →
  `report/tables/translingual_compare.tex` (Table "translingual" in the report).

## Data

| | English only (main) | English + translated |
|---|---:|---:|
| Clean undirected country-pair events, 2020–2024 | 534,008 | 645,396 (+21%) |
| Cohort (top 50 by 2020 events) | — | 49 of 50 the same (QAT out, POL in) |
| Positive rate train / val / test | 0.380 / 0.411 / 0.389 | 0.407 / 0.440 / 0.422 |

## 2024 test

| Model | AP English (rank) | AP +transl. (rank) | Brier skill English | Brier skill +transl. |
|---|---:|---:|---:|---:|
| ARIMA(1,0,1) | 0.791 (1) | 0.821 (1) | 0.352 | 0.375 |
| Prophet | 0.769 (2) | 0.801 (2) | 0.323 | 0.348 |
| Timestral, counts, 119 d | 0.760 (3) | 0.793 (3) | 0.320 | 0.339 |
| Timestral, counts | 0.743 (5) | 0.780 (4) | 0.308 | 0.327 |
| Logistic topology | 0.749 (4) | 0.775 (5) | 0.269 | 0.276 |
| Timestral + graph (proposed) | 0.734 (6) | 0.771 (6) | 0.289 | 0.307 |
| Common neighbours | 0.731 (7) | 0.757 (7) | – | – |
| Pref. attachment | 0.729 (8) | 0.756 (8) | – | – |
| Recent count | 0.712 (9) | 0.747 (9) | – | – |
| Jaccard | 0.617 (10) | 0.657 (10) | – | – |
| Persistence | 0.585 (11) | 0.622 (11) | – | – |

Paired against the proposed model (AP, 95% bootstrap CI over windows, windows better):

- ARIMA +0.050 [+0.041, +0.058], 12/12 (English: +0.057, 12/12)
- Timestral counts +0.008 [+0.006, +0.011], 12/12: graph covariates still hurt (English: +0.009, 12/12)
- Logistic topology +0.003 [−0.005, +0.012], 8/12 (English: +0.015, 9/12)

Active/inactive slices (AP): active pairs (514 per window, 71% positive): ARIMA 0.921 is best. Inactive pairs
(711 per window, 22% positive): logistic topology 0.433 is best, ARIMA and common neighbours tie at 0.415,
and Timestral + graph scores 0.396.

## Reading

- Every model gains 0.025–0.041 AP. Brier skill, measured against each window's own base rate, rises too, so the
  translated events add signal rather than only a higher base rate.
- No conclusion changes. ARIMA is first, the classical forecasters beat the proposed model in every window,
  graph covariates make Timestral worse in every window, and topology is best on inactive pairs.
- One rank change on test: logistic topology and Timestral counts swap places 4 and 5. Topology gains least (+0.025),
  plausibly because translated events add mostly to pairs that are already active.
- Validation (2023): ranks 1–3 and 7–11 are unchanged. Topology drops from 4th to 6th, behind both Timestral
  count and graph variants (0.792 against 0.796 and 0.793). The active-pair share also rises (474 → 514 pairs per
  test window), which fits the point above.
