# Pre-change audit

Replayed the previous generators and joined the stored alert and ranking results. The holdout is retired. Shares use all customers except geography on uninjected customers. Positive counts use distinct IDs and can overlap across rules.

| Measure | Dev | Retired holdout |
|---|---:|---:|
| seed | 42 | 1042 |
| customers | 500 | 500 |
| hard | 52 | 54 |
| share | 0.104 | 0.108 |
| positive | 63 | 49 |
| base | 0.126 | 0.098 |
| pr | 0.3787914722868749 | 0.32161357303710775 |
| alert | 0.864 | 0.852 |
| geo_normal | 0.8192219679633868 | 0.8004434589800443 |
| geo_fpr | 0.8244897959183674 | 0.8089430894308943 |
| rent | 15 | 7 |
| payroll | 15 | 7 |
| merchant | 8 | 13 |
| remittance | 7 | 14 |
| business | 7 | 13 |
| STRUCTURING | 12 | 10 |
| ROUND_TRIPPING | 19 | 14 |
| HIGH_RISK_GEOGRAPHY | 10 | 8 |
| VELOCITY_BURST | 10 | 8 |
| ROUND_NUMBER_CLUSTERING | 8 | 6 |
| COUNTERPARTY_CONCENTRATION | 8 | 6 |

All requested families exist. Payroll uses repeated batches, rent uses monthly round payments, merchants repeatedly pay one counterparty, remittances use recurring transfers and business accounts have a same-day burst. There is no separate utility simulation. The configured fraction applies only to uninjected customers. The old geography FPR uses everyone without a geography injection, including customers with other injections.

## Tests

Both parameterizations of test_detectors exercise structuring, splitting, geography, round amounts, velocity, concentration, name matching, PEP and wire cycles. test_seed compares profiles, transactions and labels. test_offline mocks a failed request but does not verify it was called. test_cohorts checks separation and mix. test_noise checks ranking perturbation. No required category is absent. The structuring fixture manually marks amounts outside the band and the name and PEP cases are coupled.

Source data and per-customer round counts are in reports/audit_round2.json.
