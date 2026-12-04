# Validation results (2023, before the final test run)

Macro averages over the 12 validation origins. Learned maps were fitted on 2022 with C chosen by
2023 AP (see `cooplink.fitting`). The 2024 test year has not been scored.

| Model | AP | ROC-AUC | P@10 | P@50 | P@100 | P@250 | P@500 | MRR |
|---|---|---|---|---|---|---|---|---|
| arima | 0.8089 | 0.8390 | 0.9833 | 0.9900 | 0.9792 | 0.8930 | 0.7257 | 0.5316 |
| prophet | 0.7892 | 0.8286 | 0.9917 | 0.9800 | 0.9625 | 0.8673 | 0.7100 | 0.4912 |
| timestral_count_only_119 | 0.7794 | 0.8277 | 0.9500 | 0.9550 | 0.9125 | 0.8680 | 0.7035 | 0.4780 |
| logistic_topology | 0.7680 | 0.8080 | 1.0000 | 0.9817 | 0.9575 | 0.8188 | 0.6784 | 0.4363 |
| timestral_count_only | 0.7669 | 0.8222 | 0.8917 | 0.9333 | 0.9108 | 0.8587 | 0.7043 | 0.4685 |
| timestral_graph | 0.7636 | 0.8160 | 0.9250 | 0.9267 | 0.8775 | 0.8340 | 0.7033 | 0.4448 |
| preferential_attachment | 0.7530 | 0.7906 | 1.0000 | 0.9833 | 0.9579 | 0.8130 | 0.6605 | 0.4157 |
| common_neighbors | 0.7497 | 0.8040 | 1.0000 | 0.9810 | 0.9437 | 0.8181 | 0.6755 | 0.4438 |
| recent_count | 0.7376 | 0.7841 | 0.9917 | 0.9920 | 0.9659 | 0.8597 | 0.6989 | 0.4734 |
| jaccard | 0.6279 | 0.7023 | 0.9083 | 0.8025 | 0.7802 | 0.6837 | 0.5839 | 0.3522 |
| persistence | 0.6183 | 0.7494 | 0.7060 | 0.7060 | 0.7060 | 0.7060 | 0.6930 | 0.2495 |

Observations (validation only; to be confirmed on test with bootstrap intervals):
- Per-pair ARIMA(1,0,1) is the strongest model on every metric except P@10/P@50.
- Zero-shot Timestral does not beat the classical forecasters. A longer context (119 days) helps it
  (AP 0.767 -> 0.779); graph covariates do not (0.767 -> 0.764).
- All forecasters beat the topology models beyond the top ~100 pairs (P@250, P@500, MRR).
- 41% of pair-origins have a constant 90-day history (almost always all zero).
- Run time on an 8-core CPU: Timestral count-only ~10 s per origin, graph-covariate variant
  2 min to 2 h per origin (varied with machine load); ARIMA ~18 s, Prophet ~80 s per origin with 4 workers.
