# Frozen-threshold synthetic holdout

| Metric | Dev | Holdout |
|---|---:|---:|
| customers | 500 | 500 |
| transactions | 38916 | 39278 |
| flags | 82 | 72 |
| alert rate | 0.14 | 0.128 |
| base rate | 0.13 | 0.102 |
| flagged customers | 70 | 64 |
| alerts per 1,000 | 164.0 | 144.0 |
| PR-AUC | 0.7920291764160867 | 0.6930336114743609 |
| P@25 | 0.84 | 0.88 |
| P@50 | 0.76 | 0.64 |
| P@100 | 0.6 | 0.44 |

Alerts count rule hits. Ranking labels indicate any injected typology. PR-AUC uses trapezoidal integration. Ties break by customer ID.

## Per-typology results

| Rule | Dev precision | Holdout precision | Dev recall | Holdout recall | Dev FPR | Holdout FPR |
|---|---:|---:|---:|---:|---:|---:|
| STRUCTURING | 1.0 | 0.75 | 1.0 | 0.6 | 0.0 | 0.004081632653061225 |
| ROUND_TRIPPING | 1.0 | 1.0 | 0.42105263157894735 | 0.375 | 0.0 | 0.0 |
| HIGH_RISK_GEOGRAPHY | 1.0 | 0.8888888888888888 | 1.0 | 1.0 | 0.0 | 0.0020325203252032522 |
| VELOCITY_BURST | 1.0 | 0.6666666666666666 | 1.0 | 1.0 | 0.0 | 0.008130081300813009 |
| ROUND_NUMBER_CLUSTERING | 1.0 | 1.0 | 0.75 | 0.3333333333333333 | 0.0 | 0.0 |
| COUNTERPARTY_CONCENTRATION | 0.5384615384615384 | 0.3 | 0.875 | 0.5 | 0.012195121951219513 | 0.01417004048582996 |

## Label noise

Random flips affect only the binary ranking target. Compare with clean values above.

| Metric | Dev after flips | Holdout after flips |
|---|---:|---:|
| flips | 10 | 10 |
| PR-AUC | 0.7451046900218505 | 0.5976255071893923 |
| P@25 | 0.84 | 0.84 |
| P@50 | 0.76 | 0.58 |
| P@100 | 0.57 | 0.41 |

## Development structuring sweep

| Minimum count | Alerts | Recall | Precision |
|---|---:|---:|---:|
| 2 | 40 | 1.0 | 0.3 |
| 3 | 20 | 1.0 | 0.6 |
| 4 | 12 | 1.0 | 1.0 |
| 5 | 9 | 0.75 | 1.0 |
| 6 | 4 | 0.3333333333333333 | 1.0 |

At the preselected count of 4, holdout structuring precision is 0.75 and recall is 0.6.
