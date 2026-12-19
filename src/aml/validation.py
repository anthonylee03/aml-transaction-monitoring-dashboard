import pandas as pd
from .rules import detect_structuring


def evaluate(flags: pd.DataFrame, truth: dict, pool: set) -> list:
    """Compare customer sets separately for each labeled rule."""
    rows = []
    for typ, actual in truth.items():
        predicted = set(flags.loc[flags.rule == typ, "customer_id"])
        tp = len(actual & predicted)
        fp = len(predicted - actual)
        rows.append(
            dict(
                Typology=typ,
                Injected=len(actual),
                TP=tp,
                FP=fp,
                Recall=tp / max(len(actual), 1),
                Precision=tp / max(len(predicted), 1),
                FalsePositiveRate=fp / max(len(pool - actual), 1),
            )
        )
    return rows


def sweep(tx: pd.DataFrame, truth: dict) -> list:
    """Measure sensitivity to the minimum count."""
    rows = []
    for n in range(2, 7):
        flags = detect_structuring(tx, n)
        result = evaluate(
            flags, {"STRUCTURING": truth["STRUCTURING"]}, set(tx.customer_id)
        )[0]
        rows.append(
            dict(
                min_count_threshold=n,
                alerts_raised=len(flags),
                recall=result["Recall"],
                precision=result["Precision"],
            )
        )
    return rows


import numpy as np
from sklearn.metrics import auc, precision_recall_curve
from .config import TH


def ranking(
    scored: pd.DataFrame, truth: dict, noise: float, rng: np.random.Generator
) -> tuple:
    """Flip binary customer labels after ranking, keeping scores fixed."""
    if not 0 <= noise <= 1:
        raise ValueError("noise must be between zero and one")
    ranked = scored.sort_values(
        ["composite_risk_score", "customer_id"], ascending=[False, True]
    )
    labels = ranked.customer_id.isin(set.union(*truth.values())).to_numpy(copy=True)

    def measure(y: np.ndarray) -> tuple:
        precision, recall, _ = precision_recall_curve(y, ranked.composite_risk_score)
        return {
            "PR-AUC": float(auc(recall, precision)),
            **{f"P@{k}": float(y[:k].mean()) for k in (25, 50, 100)},
        }, (recall, precision)

    clean, curve = measure(labels)
    idx = rng.choice(len(labels), int(len(labels) * noise), replace=False)
    labels[idx] = ~labels[idx]
    noisy, _ = measure(labels)
    return clean, curve, dict(flips=len(idx), **noisy)


def table(m: dict) -> str:
    """Render stored values without percentage rounding."""
    a, b = m["dev"], m["holdout"]
    lines = ["| Metric | Dev | Holdout |", "|---|---:|---:|"]
    for k in [
        "customers",
        "transactions",
        "flags",
        "alert rate",
        "base rate",
        "flagged customers",
        "alerts per 1,000",
        "PR-AUC",
        "P@25",
        "P@50",
        "P@100",
    ]:
        lines.append(f"| {k} | {a[k]} | {b[k]} |")
    return "\n".join(lines)


def summary(m: dict) -> str:
    """Report clean and perturbed results alongside development sensitivity."""
    lines = [
        "# Frozen-threshold synthetic holdout",
        table(m),
        "Alerts count rule hits. Ranking labels indicate any injected typology. PR-AUC uses trapezoidal integration. Ties break by customer ID.",
        "## Per-typology results",
        "| Rule | Dev precision | Holdout precision | Dev recall | Holdout recall | Dev FPR | Holdout FPR |\n|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a, b in zip(m["dev"]["rules"], m["holdout"]["rules"]):
        lines[-1] += (
            "\n| "
            + a["Typology"]
            + " | "
            + " | ".join(
                str(row[k])
                for k in ("Precision", "Recall", "FalsePositiveRate")
                for row in (a, b)
            )
            + " |"
        )
    lines += [
        "## Label noise",
        "Random flips affect only the binary ranking target. Compare with clean values above.",
        "| Metric | Dev after flips | Holdout after flips |\n|---|---:|---:|",
    ]
    for k in m["dev"]["noise"]:
        lines[-1] += f"\n| {k} | {m['dev']['noise'][k]} | {m['holdout']['noise'][k]} |"
    lines += [
        "## Development structuring sweep",
        "| Minimum count | Alerts | Recall | Precision |\n|---|---:|---:|---:|",
    ]
    for row in m["dev"]["sweep"]:
        lines[-1] += "\n| " + " | ".join(map(str, row.values())) + " |"
    r = m["holdout"]["rules"][0]
    lines.append(
        f"At the preselected count of {m['count']}, holdout structuring precision is {r['Precision']} and recall is {r['Recall']}."
    )
    return "\n\n".join(lines) + "\n"
