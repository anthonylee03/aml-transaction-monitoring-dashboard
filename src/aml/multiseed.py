"""Reproducible evaluation under the committed, pre-holdout plan."""

from pathlib import Path
import json, hashlib
from statistics import mean, stdev
from concurrent.futures import ProcessPoolExecutor
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
COHORTS = ("dev", "holdout")
METRICS = (
    "alert rate",
    "base rate",
    "PR-AUC",
    "P@25",
    "P@50",
    "P@100",
    "benign exposed customers",
    "benign exposed value",
)
FIELDS = ("Injected", "Precision", "Recall", "FalsePositiveRate")


def frozen_plan() -> dict:
    """Fail before evaluation if the frozen implementation or seed partition changes."""
    plan = json.loads((ROOT / "evaluation.json").read_text())
    for file, expected in plan["sha256"].items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"Frozen file changed: {file}. Register fresh holdouts before evaluating."
            )
    seeds = plan["dev"] + plan["holdout"]
    if (
        len(set(seeds)) != 40
        or len(plan["dev"]) != 20
        or len(plan["holdout"]) != 20
        or set(seeds) & set(plan["retired"])
    ):
        raise ValueError("Invalid seed partition")
    return plan


def pair(seeds: tuple) -> dict:
    """Evaluate one development fit and its paired holdout without writing demo files."""
    from .run import run

    result = run(seeds[0], None, holdout_seed=seeds[1])
    return {name: result[name] for name in COHORTS}


def spread(values: list) -> dict:
    """Unweighted mean and sample standard deviation over seeds."""
    return dict(mean=mean(values), sd=stdev(values))


def aggregate(runs: list) -> dict:
    """Summarize cohorts without pooling customers across fits."""
    result = {}
    for name in COHORTS:
        cohort = [r[name] for r in runs]
        stats = {k: spread([r[k] for r in cohort]) for k in METRICS}
        by_rule = {}
        for rule in cohort[0]["rules"]:
            key = rule["Typology"]
            rows = [next(x for x in r["rules"] if x["Typology"] == key) for r in cohort]
            by_rule[key] = {k: spread([x[k] for x in rows]) for k in FIELDS}
        result[name] = dict(stats=stats, rules=by_rule)
    return result


def tables(data: dict) -> str:
    """Use the JSON values verbatim."""

    def cell(s: dict) -> str:
        return f"{s['mean']} ± {s['sd']}"

    a = data["aggregate"]
    rows = ["| Metric | Dev | Holdout |", "|---|---:|---:|"]
    for k in METRICS:
        rows.append(
            "| "
            + k
            + " | "
            + " | ".join(cell(a[name]["stats"][k]) for name in COHORTS)
            + " |"
        )
    rows += [
        "",
        "| Typology | Cohort | n positive | Precision | Recall | FPR |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for typ in a["dev"]["rules"]:
        for name in COHORTS:
            rows.append(
                f"| {typ} | {name} | "
                + " | ".join(cell(a[name]["rules"][typ][k]) for k in FIELDS)
                + " |"
            )
    return "\n".join(rows)


def multi(out: Path) -> dict:
    """Run the prespecified pairs. Each worker fits only on its own dev cohort."""
    plan = frozen_plan()
    with ProcessPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(pair, zip(plan["dev"], plan["holdout"])))
    out.mkdir(exist_ok=True, parents=True)
    path = out / "metrics_multiseed.json"
    result = dict(
        plan=plan,
        pairs=len(runs),
        thresholds=json.loads((ROOT / "thresholds.json").read_text()),
        aggregate=aggregate(runs),
        runs=runs,
    )
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    data = json.loads(path.read_text())
    (out / "validation_summary.md").write_text(
        f"""# Frozen-threshold synthetic evaluation

Across {data['pairs']} seed pairs, entries show the mean ± sample standard deviation. Each seed has equal weight. Counts are unique injected customers per typology per seed. Precision is scored as zero on a seed with no predicted positives.

{tables(data)}

The alert rate counts unique customers with any flag, including screening. Base rate counts customers with any injected typology. PR-AUC uses trapezoidal integration. Precision at k ranks by descending score then ascending ID. Benign exposure fractions use ordinary and hard-negative payments only, measured by distinct sender and payment value.

Partial rings count as positives. Screening and splitting have no independent injected labels. The JSON includes each seed's counts, label noise and development-only sweep.
"""
    )
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, k in zip(axes, METRICS[:3]):
        for i, name in enumerate(COHORTS):
            vals = [r[name][k] for r in runs]
            ax.scatter(
                [i] * len(vals), vals, color=["#086c70", "#b04e28"][i], alpha=0.6
            )
            ax.hlines(mean(vals), i - 0.18, i + 0.18, color="#222")
        ax.set(
            xticks=[0, 1],
            xticklabels=COHORTS,
            title=k,
            xlim=(-0.5, 1.5),
            ylim=(0, None),
        )
    fig.suptitle("Each point represents a seed · bars show means")
    fig.tight_layout()
    fig.savefig(figs / "seeds.png")
    plt.close(fig)
    return data
