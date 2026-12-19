# AML transaction monitoring dashboard

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anthonylee03/aml-transaction-monitoring-dashboard/blob/main/AML_Transaction_Monitoring_Risk_Dashboard.ipynb)

This Python project simulates bank transfers and ranks customers for review. It combines transaction rules, wire cycles, fictional name screening, KYC attributes and an Isolation Forest anomaly score. The case file records which rules fired and why.

## Quickstart

From the repository root with Python 3.11 or later, run

```bash
python -m pip install -e .
python -m aml.run --seed 42 --out reports/
python -m pytest
```

The notebook installs the local checkout when available and uses GitHub main in Colab. Once dependencies are installed, the pipeline runs offline. Use `--hard-share` to change the fraction of customers without injections who receive legitimate lookalike activity. Use `--noise` to change the fraction of binary ranking labels flipped for sensitivity analysis.

## Results

The frozen-threshold synthetic holdout uses fresh profiles, distinct IDs, a different seed, shifted injection ranges and a different mix of legitimate lookalikes. The scalers and Isolation Forest fit development data only. The development sweep leaves the preselected structuring count unchanged.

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

Each rule hit counts as an alert, so one customer can contribute several. Ranking treats any injected typology as positive. PR-AUC integrates the precision-recall curve with the trapezoidal rule. P@k is the fraction of the highest-ranked k customers with an injection. Customer ID breaks score ties.

The geography rule flags broad exposure, while its label describes a burst. Ordinary transfers frequently use countries on the static list, so the rule generates many false positives. Round-number clustering missed every injected holdout case. Only injected wires can close a customer cycle, which makes round-tripping unusually easy to detect.

See [metrics](reports/metrics.json), [per-rule results, label noise and the sweep](reports/validation_summary.md) and [development cases](reports/case_file.csv). The original notebook run is preserved under `original` in the metrics file.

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

## Known limitations

- Customers, screening names and transactions are synthetic. The jurisdiction fixture is static and can become stale.
- Hard negatives are hand-designed. They are not derived from real customers.
- The generator and detectors share assumptions. Labels reflect injections and cannot establish investigative outcomes. Threshold splitting and screening have no separate injected labels.
- Thresholds and composite weights are illustrative. No operational costs or observed base rates were used to calibrate them.
- Name similarity uses difflib without transliteration, phonetic matching or identity resolution.
- Wire cycle detection ignores timing and amount continuity. A flag alone cannot establish suspicious intent.

## Author

Seungmin Lee (이승민) — HUFS, Public Administration & Economics · ACAMS (CAMS)
