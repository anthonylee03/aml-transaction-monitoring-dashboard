# AML transaction monitoring dashboard

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anthonylee03/aml-transaction-monitoring-dashboard/blob/main/AML_Transaction_Monitoring_Risk_Dashboard.ipynb)

This Python project simulates bank transfers and ranks customers for review. It combines transaction rules, wire cycles, fictional name screening, KYC attributes and an Isolation Forest anomaly score. The case file records which rules fired and why.

## Quickstart

From the repository root with a compatible Python environment, run

```bash
python -m pip install -e .
python -m aml.run --seed 42 --out reports/
python -m aml.run --multi --out reports/
python -m pytest
```

The notebook installs the local checkout when available and uses GitHub main in Colab. Once dependencies are installed, the pipeline runs offline. Use `--hard-share` to change the fraction of customers without injections who receive legitimate lookalike activity. Use `--noise` to change the fraction of binary ranking labels flipped for sensitivity analysis.

The default CLI run produces the notebook demo. The multi-seed command checks the [frozen evaluation plan](src/aml/evaluation.json) and writes a separate report. For experiments use a different output directory. The demo accepts `--geo-customers` and `--geo-value` to cap the shares of benign customers and payment value exposed to listed jurisdictions.

**Verification status** — The notebook ran locally. Hosted Colab execution and remote CI are unverified. The badge opens GitHub main and does not include unpublished branch changes.

## Results

The [multi-seed results](reports/metrics_multiseed.json) cover 20 paired development and frozen-threshold synthetic holdout runs. Values show the unweighted mean ± sample standard deviation across seeds. The model and scalers fit only the development cohort of each pair. The holdout has fresh customer profiles, disjoint IDs, shifted injection ranges and a different mix of legitimate lookalikes.

| Metric | Dev | Holdout |
|---|---:|---:|
| alert rate | 0.1476 ± 0.01065437888727842 | 0.1242 ± 0.008988882021697696 |
| base rate | 0.1283 ± 0.0033888361610316616 | 0.1033 ± 0.0035703457004963293 |
| PR-AUC | 0.7545609892755086 ± 0.04904270949412187 | 0.6030281734544355 ± 0.06249061167772707 |
| P@25 | 0.844 ± 0.057892822934871836 | 0.73 ± 0.09700786728811985 |
| P@50 | 0.75 ± 0.046111991818546326 | 0.577 ± 0.05992100062406731 |
| P@100 | 0.563 ± 0.03326132573235292 | 0.42 ± 0.030607876523260445 |
| benign exposed customers | 0.0499 ± 0.00044721359549995833 | 0.05 ± 0.0 |
| benign exposed value | 0.006387744927187496 ± 0.003436058518055904 | 0.008639057720156633 ± 0.0031753300854163178 |

Alert rate counts customers with any flag, including PEP and fictional name matches. Base rate counts customers with any injected typology. PR-AUC uses trapezoidal integration. P@k measures the positive fraction among the highest ranked k customers, breaking ties by customer ID. Benign exposure uses only ordinary payments and legitimate lookalikes.

See [positive counts, precision, recall and false-positive rates by typology](reports/validation_summary.md). The first pair generated 38916 development transactions and 39278 holdout transactions. The [demo metrics](reports/metrics.json), [label noise and development sweep](reports/demo_summary.md) and [case file](reports/case_file.csv) use the first pair in the plan.

![Variation across seeds](reports/figures/seeds.png)

## Findings and limitations

- **Prior evaluation.** The original notebook sampled holdout customers from development. A replacement generated separate profiles. Its previously inspected seed 1042 was retired before this evaluation. All 20 holdout seeds (800042–800061) are retired for future validation. They remain available to reproduce this report. Future rule or generator changes need fresh evaluation seeds.
- **Workload.** The prior single-run alert rates were 0.864 on development and 0.852 on the retired holdout. The new mean development rate of 0.1476 remains at the high end of the intended range. The populations and rules changed together, so these comparisons cannot isolate each change's effect.
- **Geography.** The original count-and-share detector flagged 0.8004434589800443 of customers without any injection in the retired cohort. Ordinary counterparties were drawn uniformly across a list dominated by monitored countries. The generator now caps benign exposure by customer count and transaction value. The rule requires a burst of listed wires with material value and share in the same window.
- **Round amounts.** In the earlier demo, all injected customers met the minimum count. Dividing round payments by all activity diluted the signal. The detector now measures round wires among wires and requires multiple recipients. The count and ratio thresholds stayed fixed. Heavy wire activity can still dilute the signal.
- **Circular wires.** Some paths end before closing. Others lose value to fees or take longer to settle. Related businesses can form legitimate cycles. The rule checks sequence, elapsed time and amount retention. Incomplete paths remain positive labels, but the rule requires closure. Mean holdout recall was 0.2112899069884364.
- **Other alerts.** Baseline payments share a turnover budget. Cash splitting requires a material share of cash volume. Velocity counts active time intervals by channel so batches are less likely to look like multiple sessions. Concentration requires repeated payments to the largest beneficiary. Legitimate merchants can still trigger it. Mean holdout precision was 0.24438599390805274.
- **Historical count.** The original README estimated 45000 transactions. The original notebook generated 31824, as recorded in the [audit data](reports/audit_round2.json).
- **Screening.** Screening uses fictional names only. The pipeline no longer downloads the OFAC list. The optional connectivity probe discards the response body. The static jurisdiction list is illustrative. Name similarity uses difflib without phonetic matching, transliteration or identity resolution.
- **Interpretation.** All customers and payments are simulated. Hard negatives are hand-designed and do not come from real customers. The rules and simulator share assumptions. The thresholds and score weights lack operational calibration. Splitting and screening have no separate injected labels. Small positive counts make several estimates unstable.

## Single-seed demo figures

### Wire cycles

Nodes show the numeric portion of the customer ID. Arrows follow the direction of payment.

![Development wire cycles](reports/figures/network.png)

### Investigation funnel

Each stage filters the previous group. The last bar counts high or critical customers with multiple flags.

![Development investigation funnel](reports/figures/funnel.png)

### Precision and recall

![Composite ranking precision and recall](reports/figures/precision-recall.png)

## Repository structure

- [Notebook](AML_Transaction_Monitoring_Risk_Dashboard.ipynb) runs the package and displays reports.
- [src/aml](src/aml/) contains simulation, enrichment, tabular and network rules, scoring, validation, case files, plots and the CLI.
- [thresholds.json](src/aml/thresholds.json) stores the shared operating thresholds.
- [tests](tests/) covers detectors, reproducibility, offline screening, cohort separation and noise.
- [reports](reports/) contains generated outputs.
- [AUDIT.md](AUDIT.md) records the original notebook dependencies, unsupported claims and baseline.
- [Second audit](AUDIT_ROUND2.md) records prior prevalence, hard negatives, test coverage and the development changes.

## Author

Seungmin Lee (이승민) — HUFS, Public Administration & Economics · ACAMS (CAMS)
