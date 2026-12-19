# Frozen-threshold synthetic holdout

| Metric | Dev | Holdout |
|---|---:|---:|
| customers | 500 | 500 |
| transactions | 32800 | 30743 |
| flags | 708 | 675 |
| flagged customers | 432 | 426 |
| alerts per 1,000 | 1416.0 | 1350.0 |
| PR-AUC | 0.3787914722868749 | 0.32161357303710775 |
| P@25 | 0.32 | 0.36 |
| P@50 | 0.36 | 0.38 |
| P@100 | 0.41 | 0.33 |

Alerts count rule hits. Ranking labels indicate any injected typology. PR-AUC uses trapezoidal integration. Ties break by customer ID.

## Per-typology results

| Rule | Dev precision | Holdout precision | Dev recall | Holdout recall | Dev FPR | Holdout FPR |
|---|---:|---:|---:|---:|---:|---:|
| STRUCTURING | 0.2926829268292683 | 0.14705882352941177 | 1.0 | 0.5 | 0.05942622950819672 | 0.05918367346938776 |
| ROUND_TRIPPING | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| HIGH_RISK_GEOGRAPHY | 0.024154589371980676 | 0.019704433497536946 | 1.0 | 1.0 | 0.8244897959183674 | 0.8089430894308943 |
| VELOCITY_BURST | 0.6 | 0.375 | 0.9 | 0.75 | 0.012244897959183673 | 0.02032520325203252 |
| ROUND_NUMBER_CLUSTERING | 0.08695652173913043 | 0.0 | 0.25 | 0.0 | 0.042682926829268296 | 0.02834008097165992 |
| COUNTERPARTY_CONCENTRATION | 0.2692307692307692 | 0.19230769230769232 | 0.875 | 0.8333333333333334 | 0.03861788617886179 | 0.04251012145748988 |

## Label noise

Random flips affect only the binary ranking target. Compare with clean values above.

| Metric | Dev after flips | Holdout after flips |
|---|---:|---:|
| flips | 10 | 10 |
| PR-AUC | 0.3694220093989371 | 0.31116393165522743 |
| P@25 | 0.32 | 0.4 |
| P@50 | 0.36 | 0.38 |
| P@100 | 0.4 | 0.34 |

## Development structuring sweep

| Minimum count | Alerts | Recall | Precision |
|---|---:|---:|---:|
| 2 | 92 | 1.0 | 0.13043478260869565 |
| 3 | 62 | 1.0 | 0.1935483870967742 |
| 4 | 41 | 1.0 | 0.2926829268292683 |
| 5 | 16 | 0.8333333333333334 | 0.625 |
| 6 | 11 | 0.5833333333333334 | 0.6363636363636364 |

At the preselected count of 4, holdout structuring precision is 0.14705882352941177 and recall is 0.5.
