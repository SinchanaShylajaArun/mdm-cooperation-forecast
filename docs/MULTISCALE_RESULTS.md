# Counts and graph features for 30-day cooperation forecasts

The contribution combines event counts over several time windows with Jaccard similarity, common neighbors,
and preferential attachment at the forecast date. The existing logistic scoring step uses these features to
estimate whether a country pair will have a reported economic cooperation event in the next 30 days.

## 2023 replication results

The baseline uses log-transformed counts over 30, 90, 365, and 730 days. The extra count windows are 7, 14,
and 60 days. Each variant is fitted on 2022 and uses the same regularization grid, with the setting selected
on 2023. The table shows mean average precision (AP) across 12 validation dates. The quiet-pair score restricts
each date to pairs with no reported cooperation in the prior 30 days (8,203 pair-date examples in total).

| Logistic model | AP, all pairs | AP, quiet pairs |
|---|---:|---:|
| Long counts | 0.8723 | 0.5189 |
| Long counts + short windows | 0.8725 | 0.5192 |
| Long counts + graph features | 0.8747 | 0.5262 |
| Long counts + short windows + graph features | **0.8749** | **0.5269** |

The combined model gained 0.0027 AP overall and 0.0080 on quiet pairs, improving on 11 of 12 dates in each
comparison. The overall paired bootstrap interval was [0.0017, 0.0036]. With the logistic setting fixed at
`C=1` for both models, AP was 0.8723 vs. 0.8749 overall and 0.5189 vs. 0.5268 on quiet pairs.

This run used the workspace's independent CooperaLink GDELT export (`research_top30_final/events.parquet`),
with `observed_day` as the event date and records from 2020 through 2023. Sinchana's panel builder chose the
50 countries by 2020 activity and produced all 1,225 pairs. The export differs from the team's original download.
These are development results. A new holdout is needed to measure how much of the lift carries forward.

## Combining the weekly forecasts

The combined model passes summaries of two forecasts into the same logistic scoring step. Timestral uses
Sinchana's historical graph covariates and Urvi's 730-day history aggregated into weeks. ARIMA uses Urvi's
weekly count series over the same history. The logistic model also receives the short and long count windows
and the graph features measured at the forecast date. The target remains cooperation within 30 days.

### 2024 replication comparison

All models used the same 1,225 country pairs and 12 forecast dates. We chose regularization on 2023 and
refitted the logistic models on 2022–2023 before scoring 2024. The data came from the same independent GDELT
export as the 2023 replication, extended through December 2024.

| Model | AP, all pairs | AP, quiet pairs |
|---|---:|---:|
| Sinchana's 90-day daily Timestral with graph covariates | 0.7711 | 0.3965 |
| Urvi's long counts | 0.8640 | 0.5480 |
| Our earlier counts and graph features | 0.8661 | 0.5522 |
| Urvi's weekly Timestral with graph covariates | 0.8608 | 0.5399 |
| Urvi's weekly Timestral with graph covariates and long counts | 0.8689 | 0.5563 |
| Urvi's weekly ARIMA with long counts | 0.8699 | 0.5583 |
| Weekly Timestral with our counts and graph features | 0.8700 | 0.5576 |
| **Both weekly forecasts with our counts and graph features** | **0.8720** | **0.5608** |

Combining the forecasts gained 0.0059 AP over our earlier counts-and-graph model and improved on all 12 dates.
It gained 0.0031 AP over Urvi's Timestral and counts recipe, improving on 11 dates. Against weekly ARIMA and
counts, the gain was 0.0022 AP on 10 dates, with a paired 95% bootstrap interval of [0.0012, 0.0032].
Quiet-pair AP rose by 0.0025 versus ARIMA, with a paired interval of [-0.0024, 0.0069].
[Per-date results](results/multiscale_replication.csv) include both the 2023 and 2024 comparisons.

We tried combining the forecasts after seeing the first 2024 comparison. This is a follow-up result on the
replication export. The team's 2025 holdout remains a separate check.
