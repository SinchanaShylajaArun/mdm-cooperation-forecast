# Frozen before the final 2024 test run

Everything below was decided on 2022–2023 data only. Nothing may change after
`uv run python -m cooplink.evaluate --split test --final` has been run.

| What | Frozen value |
|---|---|
| Data | GDELT 2.0 raw export files, CAMEO 061, `DATEADDED` date, 534,008 clean events |
| Pairs | Top-50 countries by 2020 activity → 1,225 undirected pairs |
| Task | 12 origins per year, 30 days apart; label = ≥ 1 event on days T+1..T+30 |
| Features | 30-day rolling graph: Jaccard, common neighbours, preferential attachment |
| Forecasters | Timestral-209M (pinned commit) zero-shot: counts only and counts + Jaccard/log1p(PA) covariates, 90-day context; ARIMA(1,0,1); Prophet (weekly) |
| Mapping | Logistic regression on log1p 30-day forecast summaries (mean/median sums, median max, last-7 median sum, q10/q90 sums) |
| Fitting | Fit on 2022, choose C ∈ {0.001, 0.01, 0.1, 1, 10} by mean per-origin AP on 2023, refit on 2022+2023 |
| Metrics | AP, ROC-AUC, Precision@{10, 50, 100, 250, 500}, filtered MRR; macro over origins |
| Uncertainty | 95% paired bootstrap over the 12 test origins, 2,000 resamples, seed 0 |
| Reference model | `timestral_graph`, the proposal's model; every other model is compared against it |
| Ablations (reported separately) | Timestral with 119-day context; full 30-day median vector mapping; expanding-window refit |

All 11 main models and all ablations are scored on the test year in one run; no model is dropped
or added afterwards.
