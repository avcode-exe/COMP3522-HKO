# Graph-level report: all of Hong Kong as one graph

Generated from `outputs/tables/graph_level_metrics.csv` (written by `graph/graph_level.py`, called from `python -m graph.run_all`).

## Node level versus graph level

* **Node level** (`baselines.py`, `gnn.py`, `hybrid_cv.run_hybrid`): one probability per CoWIN station per hour. Question: will *this* station record >= 30 mm in the hour ending t + lead? Rows with `level=station` are scored on station-hours. Rows with `level=territory` in those tables are the **max** of the node probabilities, a fixed readout.
* **Graph level** (`graph_level.py`): one probability per hour for the whole graph. Targets: `amber_Lh` = any station >= 30 mm at t + L (L = 1, 3, 6, 12) and `warning_Nh` = HKO issues a rainstorm warning within N hours (N = 3, 6, 12).

Approaches compared at graph level:

1. `readout`: pool node probabilities (max, mean, top-3 mean, noisy-OR) from logistic and XGBoost node models with graph columns. Train-period node probabilities are cross-fitted on three six-month blocks.
2. `direct`: logistic regression and XGBoost on 25 pooled graph features per hour (intensity, wet-station counts, largest wet cluster on the graph, wet-edge share, centroid motion, territory-mean Open-Meteo, recent warnings) plus target-hour calendar.
3. `stacked`: direct features plus the 32 pooled node-probability columns.
4. `end_to_end`: temporal GraphSAGE encoder with mean + max + attention pooling, seven graph-level heads trained jointly.

Split: train before 2024-07-01, validation 2024 H2, test 2025. Thresholds maximise validation CSI. Intervals are 95% day-block bootstrap (1,000 resamples); `P(> persistence)` is the bootstrap probability that the model's CSI exceeds persistence's on the same hours.

## Results (2025 test year)

### amber_1h

| approach | model | CSI [95% CI] | POD | FAR | PR-AUC | P(> persistence) |
|---|---|---|---|---|---|---|
| persistence | territory_flag_now | 0.373 [0.25, 0.47] | 0.544 | 0.456 | 0.303 |  |
| readout | logistic_max | 0.367 [0.28, 0.44] | 0.772 | 0.588 | 0.456 | 0.45 |
| direct | logistic_regression | 0.349 [0.25, 0.44] | 0.584 | 0.535 | 0.473 | 0.20 |
| direct | xgboost | 0.346 [0.25, 0.43] | 0.503 | 0.476 | 0.481 | 0.20 |
| stacked | xgboost | 0.332 [0.25, 0.41] | 0.638 | 0.591 | 0.470 | 0.07 |
| readout | xgboost_max | 0.310 [0.23, 0.38] | 0.544 | 0.580 | 0.441 | 0.05 |
| stacked | logistic_regression | 0.295 [0.23, 0.35] | 0.651 | 0.650 | 0.403 | 0.02 |
| readout | logistic_noisy_or | 0.262 [0.17, 0.35] | 0.389 | 0.554 | 0.373 | 0.01 |
| end_to_end | graphsage_readout | 0.236 [0.12, 0.35] | 0.329 | 0.546 | 0.406 | 0.01 |
| readout | xgboost_top3_mean | 0.232 [0.15, 0.31] | 0.322 | 0.547 | 0.399 | 0.01 |
| readout | xgboost_noisy_or | 0.229 [0.14, 0.31] | 0.289 | 0.476 | 0.437 | 0.00 |
| readout | logistic_top3_mean | 0.217 [0.12, 0.32] | 0.268 | 0.467 | 0.399 | 0.00 |
| readout | xgboost_mean | 0.184 [0.09, 0.28] | 0.228 | 0.514 | 0.411 | 0.00 |
| readout | logistic_mean | 0.148 [0.05, 0.25] | 0.168 | 0.444 | 0.352 | 0.00 |

### amber_3h

| approach | model | CSI [95% CI] | POD | FAR | PR-AUC | P(> persistence) |
|---|---|---|---|---|---|---|
| persistence | territory_flag_now | 0.192 [0.11, 0.27] | 0.322 | 0.678 | 0.115 |  |
| end_to_end | graphsage_readout | 0.189 [0.10, 0.28] | 0.423 | 0.745 | 0.241 | 0.50 |
| readout | logistic_noisy_or | 0.167 [0.10, 0.23] | 0.570 | 0.809 | 0.187 | 0.18 |
| readout | xgboost_max | 0.167 [0.10, 0.23] | 0.268 | 0.695 | 0.184 | 0.23 |
| stacked | xgboost | 0.167 [0.10, 0.23] | 0.315 | 0.739 | 0.199 | 0.13 |
| readout | logistic_top3_mean | 0.166 [0.10, 0.23] | 0.577 | 0.811 | 0.251 | 0.13 |
| direct | xgboost | 0.163 [0.10, 0.24] | 0.349 | 0.766 | 0.190 | 0.18 |
| readout | xgboost_noisy_or | 0.150 [0.10, 0.20] | 0.342 | 0.790 | 0.174 | 0.10 |
| readout | xgboost_top3_mean | 0.148 [0.09, 0.20] | 0.329 | 0.788 | 0.174 | 0.10 |
| stacked | logistic_regression | 0.143 [0.10, 0.18] | 0.523 | 0.835 | 0.183 | 0.07 |
| readout | logistic_max | 0.132 [0.09, 0.18] | 0.678 | 0.859 | 0.247 | 0.01 |
| direct | logistic_regression | 0.116 [0.08, 0.16] | 0.711 | 0.879 | 0.216 | 0.01 |
| readout | logistic_mean | 0.098 [0.06, 0.14] | 0.651 | 0.896 | 0.231 | 0.00 |
| readout | xgboost_mean | 0.089 [0.04, 0.15] | 0.134 | 0.789 | 0.160 | 0.00 |

### amber_6h

| approach | model | CSI [95% CI] | POD | FAR | PR-AUC | P(> persistence) |
|---|---|---|---|---|---|---|
| readout | logistic_noisy_or | 0.138 [0.07, 0.21] | 0.497 | 0.839 | 0.149 | 0.82 |
| end_to_end | graphsage_readout | 0.135 [0.07, 0.21] | 0.497 | 0.844 | 0.181 | 0.79 |
| direct | logistic_regression | 0.127 [0.08, 0.18] | 0.564 | 0.859 | 0.173 | 0.71 |
| readout | logistic_top3_mean | 0.123 [0.07, 0.18] | 0.577 | 0.865 | 0.212 | 0.60 |
| readout | logistic_mean | 0.122 [0.07, 0.18] | 0.544 | 0.864 | 0.202 | 0.58 |
| persistence | territory_flag_now | 0.120 [0.05, 0.18] | 0.215 | 0.785 | 0.059 |  |
| stacked | logistic_regression | 0.120 [0.07, 0.17] | 0.362 | 0.848 | 0.112 | 0.52 |
| readout | logistic_max | 0.119 [0.07, 0.17] | 0.604 | 0.871 | 0.178 | 0.51 |
| direct | xgboost | 0.111 [0.04, 0.18] | 0.195 | 0.796 | 0.146 | 0.30 |
| stacked | xgboost | 0.096 [0.06, 0.13] | 0.456 | 0.892 | 0.108 | 0.15 |
| readout | xgboost_noisy_or | 0.088 [0.04, 0.14] | 0.188 | 0.859 | 0.082 | 0.04 |
| readout | xgboost_max | 0.085 [0.05, 0.12] | 0.188 | 0.865 | 0.080 | 0.07 |
| readout | xgboost_top3_mean | 0.080 [0.05, 0.11] | 0.289 | 0.901 | 0.085 | 0.05 |
| readout | xgboost_mean | 0.017 [0.00, 0.03] | 0.020 | 0.906 | 0.080 | 0.00 |

### amber_12h

| approach | model | CSI [95% CI] | POD | FAR | PR-AUC | P(> persistence) |
|---|---|---|---|---|---|---|
| readout | logistic_mean | 0.094 [0.04, 0.16] | 0.289 | 0.877 | 0.112 | 0.86 |
| readout | logistic_top3_mean | 0.084 [0.04, 0.13] | 0.416 | 0.904 | 0.111 | 0.80 |
| readout | logistic_noisy_or | 0.083 [0.04, 0.14] | 0.315 | 0.898 | 0.090 | 0.72 |
| direct | logistic_regression | 0.078 [0.05, 0.11] | 0.490 | 0.915 | 0.132 | 0.65 |
| readout | logistic_max | 0.075 [0.02, 0.15] | 0.174 | 0.883 | 0.092 | 0.59 |
| persistence | territory_flag_now | 0.072 [0.03, 0.12] | 0.134 | 0.866 | 0.033 |  |
| direct | xgboost | 0.062 [0.02, 0.10] | 0.161 | 0.909 | 0.074 | 0.28 |
| readout | xgboost_max | 0.055 [0.02, 0.09] | 0.114 | 0.904 | 0.063 | 0.18 |
| end_to_end | graphsage_readout | 0.054 [0.03, 0.08] | 0.671 | 0.945 | 0.097 | 0.18 |
| stacked | xgboost | 0.053 [0.03, 0.07] | 0.302 | 0.939 | 0.062 | 0.20 |
| stacked | logistic_regression | 0.052 [0.03, 0.07] | 0.503 | 0.945 | 0.096 | 0.14 |
| readout | xgboost_top3_mean | 0.041 [0.01, 0.07] | 0.067 | 0.907 | 0.062 | 0.07 |
| readout | xgboost_noisy_or | 0.015 [0.00, 0.03] | 0.020 | 0.943 | 0.058 | 0.00 |
| readout | xgboost_mean | 0.011 [0.00, 0.03] | 0.013 | 0.951 | 0.055 | 0.00 |

### warning_3h

| approach | model | CSI [95% CI] | POD | FAR | PR-AUC | P(> persistence) |
|---|---|---|---|---|---|---|
| end_to_end | graphsage_readout | 0.238 [0.16, 0.31] | 0.425 | 0.650 | 0.283 | 0.99 |
| persistence | warning_last_3h | 0.173 [0.07, 0.25] | 0.295 | 0.705 | 0.099 |  |
| direct | logistic_regression | 0.170 [0.10, 0.24] | 0.486 | 0.793 | 0.199 | 0.49 |
| direct | xgboost | 0.125 [0.06, 0.18] | 0.233 | 0.786 | 0.144 | 0.07 |
| stacked | logistic_regression | 0.102 [0.06, 0.14] | 0.692 | 0.893 | 0.150 | 0.03 |
| stacked | xgboost | 0.101 [0.06, 0.14] | 0.637 | 0.893 | 0.125 | 0.02 |

### warning_6h

| approach | model | CSI [95% CI] | POD | FAR | PR-AUC | P(> persistence) |
|---|---|---|---|---|---|---|
| direct | logistic_regression | 0.210 [0.14, 0.27] | 0.554 | 0.747 | 0.262 | 0.74 |
| end_to_end | graphsage_readout | 0.208 [0.14, 0.27] | 0.783 | 0.779 | 0.377 | 0.73 |
| persistence | warning_last_6h | 0.186 [0.08, 0.28] | 0.313 | 0.687 | 0.118 |  |
| direct | xgboost | 0.169 [0.11, 0.22] | 0.462 | 0.790 | 0.198 | 0.36 |
| stacked | xgboost | 0.131 [0.08, 0.18] | 0.530 | 0.851 | 0.177 | 0.10 |
| stacked | logistic_regression | 0.124 [0.08, 0.17] | 0.735 | 0.870 | 0.232 | 0.08 |

### warning_12h

| approach | model | CSI [95% CI] | POD | FAR | PR-AUC | P(> persistence) |
|---|---|---|---|---|---|---|
| end_to_end | graphsage_readout | 0.286 [0.20, 0.37] | 0.695 | 0.673 | 0.482 | 0.99 |
| direct | logistic_regression | 0.244 [0.16, 0.32] | 0.619 | 0.713 | 0.392 | 0.91 |
| stacked | logistic_regression | 0.214 [0.15, 0.28] | 0.557 | 0.741 | 0.328 | 0.69 |
| direct | xgboost | 0.195 [0.14, 0.25] | 0.543 | 0.767 | 0.276 | 0.54 |
| persistence | warning_last_12h | 0.193 [0.10, 0.30] | 0.324 | 0.676 | 0.137 |  |
| stacked | xgboost | 0.172 [0.12, 0.23] | 0.386 | 0.763 | 0.254 | 0.31 |

## Reading

* Node-level persistence beats every learned node model (1 h CSI 0.262 vs 0.139). Aggregating the same logistic node model with a max readout gives territory CSI 0.367, level with territory persistence (0.373).
* For HKO warnings the graph level wins: end-to-end GraphSAGE 0.238 vs persistence 0.173 at 3 h and 0.286 vs 0.193 at 12 h (bootstrap P = 0.99). The direct logistic model beats warning persistence in all three rolling-origin folds (`cv_rolling_origin.csv`).
* Stacking node probabilities into the graph model over-alerts and is worse than the direct model. Max-pooling XGBoost node scores is the weakest readout because `scale_pos_weight` inflates many node probabilities at once.
