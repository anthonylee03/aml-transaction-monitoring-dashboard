from .config import TH
import pandas as pd
import numpy as np
from .network import detect_round_tripping
from .enrichment import sanctions


def detect_structuring(tx: pd.DataFrame, min_count: int = TH["count"]) -> pd.DataFrame:
    """Flag customers with >=4 transactions in the $8,500-$9,999 band within any 7-day window."""
    flags = []
    for cid, sub in tx[tx.near_ctr_threshold].groupby("customer_id"):
        sub = sub.sort_values("timestamp")
        ts = sub["timestamp"].values.astype("datetime64[ns]")
        for i in range(len(ts)):
            window = sub[
                (sub.timestamp >= ts[i])
                & (sub.timestamp <= ts[i] + pd.Timedelta(days=TH["days"]))
            ]
            if len(window) >= min_count:
                flags.append(
                    {
                        "customer_id": cid,
                        "rule": "STRUCTURING",
                        "reason": f"{len(window)} transactions of $8,500-$9,999 within 7 days "
                        f"(threshold avoidance pattern near $10k CTR line)",
                    }
                )
                break
    return pd.DataFrame(
        flags, columns=["customer_id", "rule", "reason"]
    ).drop_duplicates(subset=["customer_id", "rule"])


def detect_velocity_burst(tx: pd.DataFrame) -> pd.DataFrame:
    """Flag customers whose single-day transaction count is a large multiple of their own daily average."""
    flags = []
    daily = tx.groupby(["customer_id", "date"]).size().reset_index(name="n")
    for cid, sub in daily.groupby("customer_id"):
        avg = sub["n"].mean()
        mx = sub["n"].max()
        if mx >= TH["velocity"] and mx > TH["multiple"] * max(avg, 1):
            flags.append(
                {
                    "customer_id": cid,
                    "rule": "VELOCITY_BURST",
                    "reason": f"Single-day tx count spiked to {mx} vs. daily avg of {avg:.1f} "
                    f"({mx/max(avg,1):.1f}x baseline)",
                }
            )
    return pd.DataFrame(flags, columns=["customer_id", "rule", "reason"])


def detect_high_risk_geo(
    tx: pd.DataFrame,
    min_count: int = TH["geo_count"],
    min_share: float = TH["geo_share"],
) -> pd.DataFrame:
    """Flag customers with material exposure to fixture-listed high-risk jurisdictions."""
    g = tx.groupby("customer_id")
    flags = []
    for cid, sub in g:
        share = sub["is_high_risk_counterparty_geo"].mean()
        cnt = sub["is_high_risk_counterparty_geo"].sum()
        if cnt >= min_count and share >= min_share:
            flags.append(
                {
                    "customer_id": cid,
                    "rule": "HIGH_RISK_GEOGRAPHY",
                    "reason": f"{cnt} transactions ({share:.0%} of activity) tied to "
                    f"fixture-listed high-risk/monitored jurisdictions",
                }
            )
    return pd.DataFrame(flags, columns=["customer_id", "rule", "reason"])


def detect_round_number_clustering(
    tx: pd.DataFrame,
    min_ratio: float = TH["round_ratio"],
    min_count: int = TH["round_count"],
) -> pd.DataFrame:
    """Check round payment share."""
    g = tx.groupby("customer_id")
    flags = []
    for cid, sub in g:
        ratio = sub["is_round_number"].mean()
        cnt = sub["is_round_number"].sum()
        if ratio >= min_ratio and cnt >= min_count:
            flags.append(
                {
                    "customer_id": cid,
                    "rule": "ROUND_NUMBER_CLUSTERING",
                    "reason": f"{cnt} transactions ({ratio:.0%}) in suspiciously round amounts",
                }
            )
    return pd.DataFrame(flags, columns=["customer_id", "rule", "reason"])


def detect_threshold_splitting(
    tx: pd.DataFrame,
    threshold: int = TH["split_amount"],
    window_days: int = TH["split_days"],
    min_sum_ratio: float = TH["split_ratio"],
) -> pd.DataFrame:
    """Detect a cluster of sub-threshold transactions that sum to well above the reporting
    threshold within a short window -- distinct from classic structuring by looking at cumulative sum.
    """
    flags = []
    for cid, sub in tx.groupby("customer_id"):
        sub = sub[sub.amount < threshold].sort_values("timestamp")
        if len(sub) < TH["split_count"]:
            continue
        ts = sub["timestamp"].values.astype("datetime64[ns]")
        amounts = sub["amount"].values
        for i in range(len(ts)):
            mask = (sub.timestamp >= ts[i]) & (
                sub.timestamp <= ts[i] + pd.Timedelta(days=window_days)
            )
            window_sum = amounts[mask.values].sum()
            if (
                window_sum >= threshold * min_sum_ratio
                and mask.sum() >= TH["split_count"]
            ):
                flags.append(
                    {
                        "customer_id": cid,
                        "rule": "THRESHOLD_SPLITTING",
                        "reason": f"{int(mask.sum())} sub-threshold txns summing to "
                        f"${window_sum:,.0f} within {window_days} days",
                    }
                )
                break
    return pd.DataFrame(flags, columns=["customer_id", "rule", "reason"])


def detect_counterparty_concentration(
    feat: pd.DataFrame, hhi_threshold: float = TH["hhi"], min_tx: int = TH["minimum_tx"]
) -> pd.DataFrame:
    """Check concentration by volume."""
    flags = []
    for _, row in feat.iterrows():
        if row.counterparty_hhi >= hhi_threshold and row.tx_count >= min_tx:
            flags.append(
                {
                    "customer_id": row.customer_id,
                    "rule": "COUNTERPARTY_CONCENTRATION",
                    "reason": f"Counterparty HHI={row.counterparty_hhi:.2f} across {int(row.tx_count)} "
                    f"txns — activity funneled through a narrow set of counterparties",
                }
            )
    return pd.DataFrame(flags, columns=["customer_id", "rule", "reason"])


from difflib import SequenceMatcher


def detect_sanctions_pep(
    customers: pd.DataFrame,
    sdn_df: pd.DataFrame,
    feat: pd.DataFrame,
    fuzzy_threshold: float = TH["similarity"],
    max_sdn_compare: int = TH["comparison_limit"],
) -> pd.DataFrame:
    """Screen fictional names and report the independent PEP indicator."""
    flags = []
    sdn_names_all = sdn_df["sdn_name"].dropna().str.lower().str.strip()
    sdn_names = sdn_names_all.head(max_sdn_compare).tolist()
    for _, row in customers.iterrows():
        name = row.display_name.lower().strip()
        best_score, best_match = 0.0, None
        for sdn_name in sdn_names:
            score = SequenceMatcher(None, name, sdn_name).ratio()
            if score > best_score:
                best_score, best_match = score, sdn_name
        if best_score >= fuzzy_threshold:
            match_type = "Exact" if best_score >= 0.999 else "Fuzzy"
            flags.append(
                {
                    "customer_id": row.customer_id,
                    "rule": "SANCTIONS_NAME_MATCH",
                    "reason": f"{match_type} name-similarity match ({best_score:.0%}) to synthetic "
                    f"entry '{best_match}' — requires Level 2 analyst disambiguation",
                }
            )
        if row.is_pep:
            flags.append(
                {
                    "customer_id": row.customer_id,
                    "rule": "PEP_STATUS",
                    "reason": "Customer flagged as a Politically Exposed Person — enhanced due diligence required",
                }
            )
    return pd.DataFrame(flags, columns=["customer_id", "rule", "reason"])


def detect(
    transactions: pd.DataFrame, customers: pd.DataFrame, cust_features: pd.DataFrame
) -> tuple:
    """Collect rule evidence and wire graph."""
    sdn_df = sanctions()
    structuring_flags = detect_structuring(transactions)
    velocity_flags = detect_velocity_burst(transactions)
    roundtrip_flags, cycles_found, tx_graph = detect_round_tripping(transactions)
    geo_flags = detect_high_risk_geo(transactions)
    roundnum_flags = detect_round_number_clustering(transactions)
    splitting_flags = detect_threshold_splitting(transactions)
    concentration_flags = detect_counterparty_concentration(cust_features)
    sanctions_pep_flags = detect_sanctions_pep(customers, sdn_df, cust_features)

    all_flags = pd.concat(
        [
            structuring_flags,
            velocity_flags,
            roundtrip_flags,
            geo_flags,
            roundnum_flags,
            splitting_flags,
            concentration_flags,
            sanctions_pep_flags,
        ],
        ignore_index=True,
    )
    return all_flags, cycles_found, tx_graph
