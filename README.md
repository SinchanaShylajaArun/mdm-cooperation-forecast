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
uv run python -m cooplink.data.download --months 2020-01   # one month, a few minutes
uv run python -m cooplink.data.download                    # all of 2020-2024; resumable, rerun to retry failures
uv run python -m cooplink.data.download --combine          # merge into data/raw/gdelt_061_2020_2024.parquet
```

## Status

| Step | Status |
|---|---|
| 0. Skeleton, config, tests | done |
| 1. GDELT download (raw files) | code done, full download pending |
| 2–14 | see [docs/SPEC.md](docs/SPEC.md#3-build-order-one-commit-or-pr-per-step) |
