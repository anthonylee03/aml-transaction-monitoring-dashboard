# Audit of the original notebook

## Execution map and state

- Cells 2–5 upgrade unpinned packages, suppress warnings, seed NumPy globally and build reference frames. The install assumes pip, internet and an existing pandas/matplotlib environment.
- Cells 7–9 build profiles, copy screen names, simulate ordinary activity and append six injections. Fixed pandas samples select actors independently of the global seed. Actors can overlap. Re-running any generator advances the stream and changes later ledgers. IDs depend on a mutable counter.
- Cells 11–14 mutate the ledger, aggregate customer features and concatenate detector results. Repeating the enrichment merge can break risk_weight lookup. Features depend on N_DAYS and external country lists. Screening closes over sanction_like_names and forces seeded positives into its comparison sample.
- Cells 16–22 derive labels from actor lists, generate the second ledger, evaluate it and inspect alternative structuring counts. The identity rule map and global customer table must already exist.
- Cells 24–26 fit scalers and Isolation Forest on development customers, merge weighted points into the feature frame and rank a truncated queue. Re-running the merge can suffix duplicate score columns.
- Cells 29–38 reuse graph, flags, cases, scaled matrix and fitted estimator for plots, sensitivity and a narrative. The recommendation treats multiple hits as grounds to file without investigation.

## Claims that overreach

- “independent out-of-sample holdout wave” and “a disjoint customer set” are false. Every holdout ID and KYC profile comes from the development frame. The offset seeds sampling only. Transaction draws continue the development stream.
- “deliberately shifted parameter ranges” obscures overlap. The structuring count distribution is identical and the new band contains the old one. Ring sizes still include the original size. Every injected round denomination still satisfies the same divisibility test. Only injection creates customer-to-customer wire edges. The geography rule measures broad exposure even though the label denotes a burst.
- “The holdout validation removes circularity” is false. There is no explicit fit to holdout labels, but the sensitivity plot exposes holdout performance for alternative thresholds. Labels are fresh actor selections from a shared design. Missing injections count as negatives even for chance matches. Splitting, PEP and sanctions lack separate validation labels.
- “live public reference data” applies only to the Treasury request. FATF-style countries are literals without a snapshot date. The request times out after ten seconds and catches every exception, including parsing failures. A malformed successful response can pass without schema validation. Offline names are illustrative.
- “no real PII anywhere” cannot be guaranteed when live list names become display names and appear in case reasons. The proxy override failed to isolate HTTPS. The original run sampled live names in memory. No names were retained in the audit export.
- “explained via permutation importance” measures global anomaly sensitivity only. It explains neither individual predictions nor the full weighted score.
- “investigation funnel” compares non-nested groups. Multiple hits need not imply a high tier. The chart can widen.
- “The first cell installs everything needed” assumes Colab preinstalls and the badge points to placeholders.

## Proposed split

Use data_gen for ledgers and labels, enrichment for reference fixtures and features, rules for tabular detectors, network for directed cycles, scoring for fitted transforms and anomaly sensitivity, validation for metrics and sweeps, casefile for ranked evidence, plotting for figures and run for orchestration and exports.

## Seed 42 execution of 971a39a

“~45,000 transactions” overstates the observed total of 31824 . The original printed percentages round results. Below are the underlying values from reports/metrics.json (preserved as original after the upgrade). Dev pairs give injected and detected counts. Funnel order is population, alerted, high or critical, multiple rules.

```json
{
  "flags": {
    "HIGH_RISK_GEOGRAPHY": 411,
    "THRESHOLD_SPLITTING": 136,
    "STRUCTURING": 26,
    "ROUND_TRIPPING": 19,
    "PEP_STATUS": 11,
    "COUNTERPARTY_CONCENTRATION": 10,
    "VELOCITY_BURST": 9,
    "SANCTIONS_NAME_MATCH": 6,
    "ROUND_NUMBER_CLUSTERING": 2
  },
  "dev": {
    "STRUCTURING": [
      12,
      12
    ],
    "ROUND_TRIPPING": [
      19,
      19
    ],
    "HIGH_RISK_GEOGRAPHY": [
      10,
      10
    ],
    "VELOCITY_BURST": [
      10,
      9
    ],
    "ROUND_NUMBER_CLUSTERING": [
      8,
      2
    ],
    "COUNTERPARTY_CONCENTRATION": [
      8,
      7
    ]
  },
  "holdout": [
    {
      "Typology": "STRUCTURING",
      "Injected": 10,
      "TP": 6,
      "FP": 4,
      "Recall": 0.6,
      "Precision": 0.6,
      "FalsePositiveRate": 0.03636363636363636
    },
    {
      "Typology": "ROUND_TRIPPING",
      "Injected": 15,
      "TP": 15,
      "FP": 0,
      "Recall": 1.0,
      "Precision": 1.0,
      "FalsePositiveRate": 0.0
    },
    {
      "Typology": "HIGH_RISK_GEOGRAPHY",
      "Injected": 8,
      "TP": 8,
      "FP": 90,
      "Recall": 1.0,
      "Precision": 0.08163265306122448,
      "FalsePositiveRate": 0.8035714285714286
    },
    {
      "Typology": "VELOCITY_BURST",
      "Injected": 8,
      "TP": 7,
      "FP": 0,
      "Recall": 0.875,
      "Precision": 1.0,
      "FalsePositiveRate": 0.0
    },
    {
      "Typology": "ROUND_NUMBER_CLUSTERING",
      "Injected": 6,
      "TP": 1,
      "FP": 0,
      "Recall": 0.16666666666666666,
      "Precision": 1.0,
      "FalsePositiveRate": 0.0
    },
    {
      "Typology": "COUNTERPARTY_CONCENTRATION",
      "Injected": 6,
      "TP": 2,
      "FP": 6,
      "Recall": 0.3333333333333333,
      "Precision": 0.25,
      "FalsePositiveRate": 0.05263157894736842
    }
  ],
  "sweep": [
    {
      "min_count_threshold": 2,
      "alerts_raised": 26,
      "recall": 0.9,
      "precision": 0.34615384615384615
    },
    {
      "min_count_threshold": 3,
      "alerts_raised": 16,
      "recall": 0.8,
      "precision": 0.5
    },
    {
      "min_count_threshold": 4,
      "alerts_raised": 10,
      "recall": 0.6,
      "precision": 0.6
    },
    {
      "min_count_threshold": 5,
      "alerts_raised": 4,
      "recall": 0.3,
      "precision": 0.75
    },
    {
      "min_count_threshold": 6,
      "alerts_raised": 1,
      "recall": 0.1,
      "precision": 1.0
    }
  ],
  "importance": {
    "counterparty_hhi": 0.018663297645906605,
    "total_volume": 0.015393712929044623,
    "max_amount": 0.014550089742279409,
    "avg_amount": 0.014006533233488999,
    "tx_count": 0.013476693383394767,
    "max_daily_tx": 0.013242728556658501,
    "high_risk_geo_exposure": 0.012877818867632815,
    "std_amount": 0.012478747080804072,
    "volume_vs_expected": 0.011559822648390082,
    "near_ctr_ratio": 0.007580208542015725,
    "round_number_ratio": 0.003377700731992587
  },
  "transactions": 31824,
  "baseline": 31298,
  "holdout_transactions": 6718,
  "funnel": [
    500,
    419,
    18,
    160
  ],
  "total": 630,
  "top": [
    69.6,
    67.5,
    64.7,
    60.7,
    60.6,
    60.5,
    59.2,
    55.8,
    54.2,
    54.2,
    53.2,
    53.2,
    52.3,
    51.4,
    50.8,
    50.7,
    50.5,
    50.5,
    49.6,
    49.5,
    49.0,
    49.0,
    48.9,
    48.0,
    47.6
  ]
}
```
