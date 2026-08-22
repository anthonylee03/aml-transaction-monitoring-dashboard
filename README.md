# AML Transaction Monitoring & Financial Crime Risk Dashboard 

End-to-end AML analytics pipeline in Python: synthetic transaction data with embedded typologies,
public sanctions/high-risk-jurisdiction enrichment, seven typology-specific detection rules,
graph-based network analysis, and an explainable composite risk score — validated on an
**independent out-of-sample holdout wave**, not just checked against the data used to build the rules.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO/blob/main/AML_Transaction_Monitoring_Risk_Dashboard.ipynb)

## What this does

1. Generates a synthetic bank environment: 500 customers, ~45,000 transactions over 180 days, with
   six labeled typologies deliberately injected (structuring, round-tripping, high-risk-geography
   bursts, velocity bursts, round-number clustering, counterparty concentration).
2. Enriches transactions with **live public reference data** — OFAC SDN sanctions list and FATF-style
   high-risk jurisdiction ratings — with an offline fallback if the runtime has no internet access.
3. Runs seven rule-based detectors plus a fuzzy-match sanctions/PEP screen.
4. Validates the rules on an **independent holdout wave** — a disjoint customer set with deliberately
   shifted parameter ranges — and reports recall / precision / false-positive rate per typology,
   instead of only checking recall against the data the rules were tuned on.
5. Runs a threshold-sensitivity sweep showing the precision/recall trade-off behind the structuring rule.
6. Builds a composite customer risk score (rule hits + Isolation Forest anomaly score + static KYC
   risk), explained via permutation importance.
7. Outputs a ranked, investigator-style case file with an analyst narrative generator and a visual
   dashboard (distributions, network graphs, geographic heatmap, investigation funnel).

## Known limitations

Stated directly:
- All transaction/customer data is synthetic — no real PII anywhere.
- Rule thresholds are illustrative reference points, not backtested against a production base rate.
- Sanctions screening is a simplified fuzzy-match demo (`difflib`), not a production-grade
  transliteration/phonetic matching engine.
- The composite score's weighting is a transparent design choice, not an optimized/backtested result.
- The holdout validation removes circularity (rules never tuned on it) but is still synthetic data,
  not real investigative outcomes.

See the notebook's closing section for the full discussion.

## Run it

**Option A — Google Colab (recommended, zero setup):**
Click the badge above, or open `AML_Transaction_Monitoring_Risk_Dashboard.ipynb` directly in Colab.
The first cell installs everything needed.

**Option B — Local:**
```bash
git clone https://github.com/anthonylee03/aml-transaction-monitoring-dashboard.git
cd aml-transaction-monitoring-dashboard
pip install -r requirements.txt
jupyter notebook AML_Transaction_Monitoring_Risk_Dashboard.ipynb
```

## Stack

Python · pandas · numpy · scikit-learn (IsolationForest) · networkx (cycle detection) · plotly/matplotlib/seaborn

## Author

Seungmin Lee (이승민) — HUFS, Public Administration & Economics · ACAMS (CAMS)
