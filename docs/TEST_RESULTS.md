# Final test results (2024)

Ran once on 2026-12-06 with `uv run python -m cooplink.evaluate --split test --final`, with every choice frozen
beforehand in `docs/FROZEN.md`. The console log and the CSV tables are in `docs/results/`; figures are in
`docs/figures/test/`. Values are macro averages over the 12 test origins. Brackets show 95% paired bootstrap
intervals over origins.

## Main results

| Model | AP [95% CI] | ROC-AUC | P@10 | P@100 | P@250 | P@500 | MRR |
|---|---|---|---|---|---|---|---|
| ARIMA | **0.791** [0.785, 0.798] | **0.831** | 1.000 | **0.984** | **0.876** | **0.687** | **0.513** |
| Prophet | 0.769 [0.759, 0.778] | 0.821 | 1.000 | 0.961 | 0.834 | 0.678 | 0.473 |
| Timestral, counts, 119-day context (ablation) | 0.760 [0.751, 0.770] | 0.821 | 0.900 | 0.924 | 0.851 | 0.662 | 0.466 |
| Logistic topology | 0.749 [0.737, 0.763] | 0.806 | 1.000 | 0.937 | 0.793 | 0.650 | 0.418 |
| Timestral, counts | 0.743 [0.733, 0.754] | 0.815 | 0.817 | 0.897 | 0.844 | 0.663 | 0.448 |
| **Timestral + graph covariates (proposal)** | 0.734 [0.725, 0.744] | 0.808 | 0.833 | 0.843 | 0.816 | 0.665 | 0.422 |
| Common neighbours | 0.731 [0.719, 0.745] | 0.803 | 1.000 | 0.926 | 0.791 | 0.653 | 0.420 |
| Preferential attachment | 0.729 [0.717, 0.743] | 0.783 | 1.000 | 0.938 | 0.777 | 0.629 | 0.392 |
| Recent count | 0.712 [0.702, 0.723] | 0.770 | 1.000 | 0.964 | 0.832 | 0.653 | 0.458 |
| Jaccard | 0.617 [0.603, 0.633] | 0.715 | 0.833 | 0.752 | 0.677 | 0.571 | 0.335 |
| Persistence | 0.585 [0.570, 0.600] | 0.736 | 0.679 | 0.679 | 0.679 | 0.652 | 0.223 |

Positive rate (a random ranking's AP): 0.39.

## Against the proposal's model (Timestral + graph covariates)

The AP difference is (model − Timestral + graph), with its paired 95% interval and the number of origins where the
model was better.

| Model | AP diff | 95% CI | Better at |
|---|---|---|---|
| ARIMA | +0.057 | [+0.049, +0.066] | 12 / 12 |
| Prophet | +0.034 | [+0.027, +0.042] | 12 / 12 |
| Timestral, counts, 119-day | +0.026 | [+0.022, +0.029] | 12 / 12 |
| Logistic topology | +0.015 | [+0.006, +0.025] | 9 / 12 |
| Timestral, counts | +0.009 | [+0.007, +0.012] | 12 / 12 |
| Common neighbours | −0.004 | [−0.014, +0.007] | 4 / 12 |
| Preferential attachment | −0.006 | [−0.014, +0.005] | 4 / 12 |
| Recent count | −0.022 | [−0.033, −0.012] | 2 / 12 |

## Ablations (test)

| Variant | AP | Change from the main version |
|---|---|---|
| ARIMA, full 30-day vector mapping | 0.793 | +0.002 |
| ARIMA, expanding-window refit | 0.791 | 0.000 |
| Logistic topology, expanding-window refit | 0.749 | 0.000 |
| Timestral counts, expanding-window refit | 0.744 | 0.000 |
| Timestral + graph, expanding-window refit | 0.734 | 0.000 |
| Timestral counts, full 30-day vector mapping | 0.700 | −0.044 |
| Timestral + graph, full 30-day vector mapping | 0.660 | −0.074 |

## Findings

1. **The validation ranking holds on 2024.** ARIMA > Prophet > Timestral (119-day) > logistic topology ≈ Timestral, with the same order as on 2023. Every model is about 0.01–0.03 AP lower in 2024 than in 2023, and the positive rate is lower too (0.39 against 0.41).
2. **ARIMA, the simplest forecaster, is best on every metric**, at all 12 origins. Its lead over the proposal's model is +0.057 AP, +0.023 ROC-AUC and +0.091 MRR, and every interval excludes zero.
3. **The proposal's hypothesis is not supported.** Adding Jaccard and preferential attachment as Timestral covariates made it *worse* at all 12 origins (−0.009 AP, interval excluding zero). On validation the effect was −0.003 and not significant.
4. **Zero-shot Timestral benefits from more history.** The 119-day context beats the 90-day one at all 12 origins (+0.017 AP). It still trails both classical forecasters.
5. **Topology alone is competitive at the very top of the list.** All graph heuristics reach P@10 = 1.0, while Timestral does not (0.82–0.90). Beyond the top ~100 pairs, the forecasters rank better.
6. **The protocol choices don't matter.** An expanding-window refit changes nothing. Mapping the full 30-day vector instead of summaries helps ARIMA slightly and hurts Timestral, whose daily medians are mostly zero for bursty counts.
