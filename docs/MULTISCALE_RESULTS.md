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
