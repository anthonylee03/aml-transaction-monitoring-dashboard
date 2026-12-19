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


def run(seed: int, out: Path, hard_share: float = 0.12, noise: float = 0.02) -> dict:
    """Evaluate development first and apply the frozen pipeline to new customers."""
    out = Path(out)
    figures = out / "figures"
    fitted = None
    curves = {}
    m = dict(
        original=json.loads(Path(__file__).with_name("original.json").read_text()),
        count=TH["count"],
        hard_share=hard_share,
        noise_fraction=noise,
    )
    for name, s in [("dev", seed), ("holdout", seed + 1000)]:
        customers, raw, truth, mix = generate(
            generator(s), name == "holdout", hard_share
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
        if name == "dev":
            m[name]["sweep"] = sweep(tx, truth)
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
    precision_recall(figures, curves)
    path = out / "metrics.json"
    path.write_text(json.dumps(m, indent=2) + "\n")
    result = json.loads(path.read_text())
    (out / "validation_summary.md").write_text(summary(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--hard-share", type=float, default=0.12)
    parser.add_argument("--noise", type=float, default=0.02)
    args = parser.parse_args()
    print(table(run(**vars(args))))
    print(f"Reports written to {args.out}/")
