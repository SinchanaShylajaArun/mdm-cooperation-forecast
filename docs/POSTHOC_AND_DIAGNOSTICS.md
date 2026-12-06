# Post-hoc ablations and diagnostics

Everything here was added **after** the final 2024 test run (`docs/TEST_RESULTS.md`). It changes none of the
frozen choices or the main tables (`docs/results/summary.csv` is byte-identical). Scored with
`uv run python -m cooplink.evaluate --post-hoc` and `--diagnostics` (each with `--split test --final` for 2024).
Tables are in `docs/results/` (test) and `docs/results/validation/`.

## 1. Calibration (2024 test)

Brier score is the mean squared error of the predicted probability. "No skill" means always predicting that
origin's base rate.

| Model | Brier | No-skill Brier | Brier skill |
|---|---|---|---|
| ARIMA | **0.154** | 0.237 | **0.35** |
| Prophet | 0.161 | 0.237 | 0.32 |
| Timestral, 119-day | 0.161 | 0.237 | 0.32 |
| Timestral, counts | 0.164 | 0.237 | 0.31 |
| Timestral + graph | 0.169 | 0.237 | 0.29 |
| Logistic topology | 0.173 | 0.237 | 0.27 |

The ranking matches AP. The 10-bin reliability tables are in `docs/results/reliability.csv`.

## 2. Pairs active vs inactive in the last 30 days (2024 test)

| Slice | Pairs per window | Positive rate | Best model (AP) | ARIMA | Timestral + graph | Logistic topology |
|---|---|---|---|---|---|---|
| Active | 474 | 0.68 | ARIMA **0.910** | 0.910 | 0.823 | 0.868 |
| Inactive | 751 | 0.21 | Logistic topology **0.415** | 0.383 | 0.364 | 0.415 |

Among pairs that were quiet in the last month, the **graph-based models rank best**: logistic topology at 0.415,
common neighbours at 0.399 and preferential attachment at 0.395, ahead of every forecaster. Graph structure
carries the signal for *new* cooperation, and count history carries it for continuing cooperation. 2023
validation shows the same pattern (inactive: topology 0.406, ARIMA 0.390).

## 3. Post-hoc ablations (2024 test, paired against the main model they vary)

| Variant | AP | Δ AP vs its main model [95% CI] | Better at |
|---|---|---|---|
| Timestral-**28M**, counts | 0.753 | +0.009 [+0.007, +0.012] vs 209M | 12/12 |
| Timestral-**28M** + graph | 0.740 | +0.006 [+0.000, +0.011] vs 209M | 9/12 |
| Timestral, counts, **mention-weighted** | 0.754 | +0.010 [+0.007, +0.014] | 12/12 |
| ARIMA, **mention-weighted** | 0.791 | −0.000 [−0.003, +0.002] | 6/12 |

- **The smaller checkpoint is slightly better.** On this sparse, bursty count data, Timestral-28M beats 209M on
  both variants, in both years (validation: +0.011 and +0.008). More parameters don't help.
- **Mention weighting helps Timestral, not ARIMA.** Weighting each event by its `NumMentions` gives Timestral a
  smoother, larger-scale input and +0.010 AP. ARIMA doesn't change.
- **None of these change the conclusion.** Every Timestral variant still trails ARIMA (0.791) and Prophet
  (0.769), and graph covariates still don't help, with either model size.
