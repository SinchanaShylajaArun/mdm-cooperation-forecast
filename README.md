# Cooperation link forecasting (MDM, Group 15)

Forecasting international economic cooperation links in temporal event networks using GDELT and Timestral.
Course project for **Massive Data Mining**, Rutgers CS: Urvi Desai, Sinchana Arun, Varesh Patel.

**Question:** given GDELT's record of "cooperate economically" events (CAMEO 061) between countries up to day T,
will a pair of countries have at least one such event in the next 30 days?

**Approach:** build daily pair-level count series and graph features (Jaccard, preferential attachment), forecast them
zero-shot with Timestral-209M, map forecasts to link probabilities with logistic regression, and compare against
topological, persistence, ARIMA and Prophet baselines in a walk-forward backtest on 2024.

The full design and every default decision are in [docs/SPEC.md](docs/SPEC.md).

## Setup

```bash
uv sync
uv run pytest
```

## Getting the data

```bash
uv run python -m cooplink.data.download --months 2020-01 --limit 200   # quick test, seconds
uv run python -m cooplink.data.download             # all of 2020-2024 (~75 min); resumable, rerun to retry
uv run python -m cooplink.data.download --combine   # merge into data/raw/gdelt_061_2020_2024.parquet
uv run python -m cooplink.data.clean                # clean country-pair events + audit
uv run python -m cooplink.data.panel                # 50-country cohort + daily pair-count panel
```

Results and data caveats: [docs/DATA_NOTES.md](docs/DATA_NOTES.md).

## Counts and graph features experiment

Use the processed events and daily panel from the steps above to run the counts experiment.

```bash
uv run python -m cooplink.improve prepare
uv run python -m cooplink.improve evaluate
```

The experiment compares the long-history counts baseline with added short-window counts and graph features.
It runs without saved forecasts and reports average precision for all pairs and for pairs with no events in the
previous 30 days. See the [replication results](docs/MULTISCALE_RESULTS.md).

To add the combined Timestral and ARIMA model, generate both weekly forecasts before evaluating again.

```bash
uv run python -m cooplink.improve forecast --model timestral --days 730 --weekly --graph
uv run python -m cooplink.improve forecast --model arima --days 730 --weekly
uv run python -m cooplink.improve evaluate
```

## Status

| Step | Status |
|---|---|
| 0. Skeleton, config, tests | done |
| 1. GDELT download (raw files) | done: 172,025 files, 1,332,404 CAMEO 061 rows |
| 2. Cleaning | done: 534,008 country-pair events |
| 3–4. Cohort and daily panel | done: 50 countries, 1,225 pairs × 1,827 days |
| 5. Graph features (Jaccard, CN, PA) | done |
| 6. Origins, labels, year splits | done: 14,700 examples per year, 38–41% positive |
| 7–9. Rule baselines, metrics, logistic topology | done, scored on 2023 validation only |
| 10–12. Timestral, ARIMA, Prophet, forecast-to-probability mapping | done, scored on 2023 validation only |
| Verification (`scripts/verify.py`, docs/VERIFICATION.md) | done: 23 / 23 checks pass |
| 13. Bootstrap intervals, ablations, figures | done on validation; choices frozen in docs/FROZEN.md |
| 13. Final 2024 test run | done once, 2026-12-06: docs/TEST_RESULTS.md |
| 14. Report (NeurIPS template) | next |

```bash
uv run python -m cooplink.tasks       # build the (origin x pair) examples table
uv run python -m cooplink.evaluate    # score all models on 2023 validation (test year needs --final)
```
| 2–14 | see [docs/SPEC.md](docs/SPEC.md#3-build-order-one-commit-or-pr-per-step) |
