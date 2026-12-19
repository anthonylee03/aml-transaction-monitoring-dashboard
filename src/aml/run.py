import argparse, json
from pathlib import Path
from .data_gen import generate, generator
from .enrichment import enrich, customer_level_features
from .rules import detect
from .scoring import score
from .validation import evaluate, sweep
from .casefile import build_case_file
from .plotting import dashboard


from .config import TH
from .validation import ranking, table, summary
from .plotting import precision_recall


def run(
    seed: int,
    out: Path | None,
    hard_share: float = 0.12,
    noise: float = 0.02,
    holdout_seed: int | None = None,
    geo_customers: float = 0.05,
    geo_value: float = 0.015,
) -> dict:
    """Evaluate development first and apply the frozen pipeline to new customers."""
    from .multiseed import frozen_plan

    plan = frozen_plan()
    if holdout_seed is None:
        holdout_seed = plan["holdout"][0]
    if holdout_seed not in plan["holdout"] or seed in plan["holdout"] + plan["retired"]:
        raise ValueError("Use separate development and registered holdout seeds")
    figures = Path(out) / "figures" if out is not None else None
    fitted = None
    curves = {}
    m = dict(
        original=json.loads(Path(__file__).with_name("original.json").read_text()),
        count=TH["count"],
        hard_share=hard_share,
        geo_customers=geo_customers,
        geo_value=geo_value,
        noise_fraction=noise,
    )
    for name, s in [("dev", seed), ("holdout", holdout_seed)]:
        customers, raw, truth, mix = generate(
            generator(s), name == "holdout", hard_share, geo_customers, geo_value
        )
        tx = enrich(raw)
        feat = customer_level_features(tx, customers)
        flags, cycles, g = detect(tx, customers, feat)
        scored, fitted = score(feat, flags, seed, fitted)
        clean, curves[name], perturbed = ranking(scored, truth, noise, generator(s + 1))
        hits = flags.customer_id.value_counts()
        m[name] = dict(
            seed=s,
            customers=len(customers),
            transactions=len(tx),
            flags=len(flags),
            hard_negatives=mix,
            rules=evaluate(flags, truth, set(customers.customer_id)),
            noise=perturbed,
            **clean,
        )
        m[name]["flagged customers"] = len(hits)
        m[name]["alerts per 1,000"] = 1000 * len(flags) / len(customers)
        m[name]["alert rate"] = len(hits) / len(customers)
        m[name]["base rate"] = len(set.union(*truth.values())) / len(customers)
        benign = tx[tx.typology.isin(["normal", *mix])]
        exposed = benign[benign.is_high_risk_counterparty_geo]
        m[name]["benign exposed customers"] = exposed.customer_id.nunique() / len(
            customers
        )
        m[name]["benign exposed value"] = float(
            exposed.amount.sum() / benign.amount.sum()
        )
        if name == "dev":
            dev_ids = set(customers.customer_id)
        elif dev_ids.intersection(customers.customer_id):
            raise ValueError("Cohort IDs overlap")
        if name == "dev":
            m[name]["sweep"] = sweep(tx, truth)
            if out is None:
                continue
            high = set(
                scored.loc[scored.risk_tier.isin(["High", "Critical"]), "customer_id"]
            ) & set(hits.index)
            counts = [
                len(customers),
                len(hits),
                len(high),
                len(high & set(hits[hits >= 2].index)),
            ]
            dashboard(figures, cycles, g, counts)
            build_case_file(scored, flags).to_csv(out / "case_file.csv", index=False)
    if out is None:
        return m
    precision_recall(figures, curves)
    path = out / "metrics.json"
    path.write_text(json.dumps(m, indent=2) + "\n")
    result = json.loads(path.read_text())
    (out / "demo_summary.md").write_text(summary(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--hard-share", type=float, default=0.12)
    parser.add_argument("--noise", type=float, default=0.02)
    parser.add_argument("--geo-customers", type=float, default=0.05)
    parser.add_argument("--geo-value", type=float, default=0.015)
    parser.add_argument(
        "--multi",
        action="store_true",
        help="Run the frozen evaluation plan with its defaults",
    )
    args = vars(parser.parse_args())
    if args.pop("multi"):
        from .multiseed import multi

        if any(args[k] != parser.get_default(k) for k in args if k != "out"):
            parser.error("The frozen evaluation accepts only --out")
        result = multi(args["out"])
        print(f"Evaluated {result['pairs']} frozen seed pairs")
        for name, cohort in result["aggregate"].items():
            print(
                name,
                "alert rate",
                cohort["stats"]["alert rate"],
                "PR-AUC",
                cohort["stats"]["PR-AUC"],
            )
        print(f"Reports written to {args['out']}/")
        raise SystemExit(0)
    print(table(run(**args)))
    print(f"Reports written to {args['out']}/")
