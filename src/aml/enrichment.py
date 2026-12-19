from .config import TH
import pandas as pd
import numpy as np
import requests


def sanctions(url: str | None = None) -> pd.DataFrame:
    """Use fictional aliases only, even when probing endpoint availability."""
    if url:
        try:
            with requests.get(url, timeout=10, stream=True) as response:
                response.raise_for_status()
        except requests.RequestException as exc:
            print(f"Sanctions endpoint unavailable ({exc}). Using offline fixture.")
    return pd.DataFrame(
        {
            "sdn_name": [
                f"Example {x} Holdings"
                for x in ("Amber", "Blue", "Coral", "Denim", "Elm", "Fern")
            ]
        }
    )


def fetch_fatf_high_risk() -> pd.DataFrame:
    """FATF-style high-risk / increased-monitoring jurisdiction list.
    Uses a maintained offline snapshot (FATF's published lists change ~3x/year and are
    published as PDF/HTML press releases rather than a stable machine-readable API endpoint,
    so we snapshot them here; update periodically from https://www.fatf-gafi.org)."""
    high_risk_call_for_action = ["Iran", "North Korea", "Myanmar"]
    increased_monitoring = [
        "Bulgaria",
        "Burkina Faso",
        "Cameroon",
        "Croatia",
        "Democratic Republic of the Congo",
        "Haiti",
        "Kenya",
        "Mali",
        "Mozambique",
        "Namibia",
        "Nigeria",
        "Philippines",
        "Senegal",
        "South Africa",
        "South Sudan",
        "Syria",
        "Tanzania",
        "Vietnam",
        "Yemen",
    ]
    df = pd.DataFrame(
        [
            {"country": c, "fatf_status": "Call for Action", "risk_weight": 1.0}
            for c in high_risk_call_for_action
        ]
        + [
            {"country": c, "fatf_status": "Increased Monitoring", "risk_weight": 0.6}
            for c in increased_monitoring
        ]
    )

    return df


fatf_df = fetch_fatf_high_risk()
countries_high_risk = fatf_df.country.tolist()
N_DAYS = 180


def enrich(transactions: pd.DataFrame) -> pd.DataFrame:
    """Add transaction indicators without mutating the source."""
    transactions = transactions.copy()
    transactions["date"] = transactions["timestamp"].dt.date
    transactions["hour"] = transactions["timestamp"].dt.hour
    transactions["is_round_number"] = transactions["amount"].apply(
        lambda x: x == round(x) and x % TH["round_unit"] == 0
    )
    transactions["near_ctr_threshold"] = transactions["amount"].between(*TH["band"])

    transactions["is_high_risk_counterparty_geo"] = transactions[
        "counterparty_country"
    ].isin(countries_high_risk)

    # Merge FATF risk weight for the counterparty country
    transactions = transactions.merge(
        fatf_df[["country", "risk_weight"]],
        left_on="counterparty_country",
        right_on="country",
        how="left",
    )
    transactions["risk_weight"] = transactions["risk_weight"].fillna(0.0)
    transactions.drop(columns=["country"], inplace=True)

    return transactions


def customer_level_features(tx: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """Aggregate behavior and join customer profiles."""
    g = tx.groupby("customer_id")
    feat = g.agg(
        tx_count=("tx_id", "count"),
        total_volume=("amount", "sum"),
        avg_amount=("amount", "mean"),
        std_amount=("amount", "std"),
        max_amount=("amount", "max"),
        near_ctr_count=("near_ctr_threshold", "sum"),
        round_number_count=("is_round_number", "sum"),
        high_risk_geo_count=("is_high_risk_counterparty_geo", "sum"),
        high_risk_geo_exposure=("risk_weight", "mean"),
        unique_counterparties=("counterparty_id", "nunique"),
        active_days=("date", "nunique"),
    ).fillna(0)

    # Counterparty concentration: Herfindahl-Hirschman Index on counterparty share of volume
    partners = tx.groupby(["customer_id", "counterparty_id"]).amount.agg(
        ["sum", "size"]
    )
    shares = partners["sum"] / partners.groupby(level=0)["sum"].transform("sum")
    feat["counterparty_hhi"] = shares.pow(2).groupby(level=0).sum()
    leaders = partners.sort_values("sum", ascending=False).groupby(level=0).first()
    feat["dominant_payments"] = leaders["size"]

    # Near-CTR ratio: how much of a customer's activity sits suspiciously under the threshold
    feat["near_ctr_ratio"] = (feat["near_ctr_count"] / feat["tx_count"]).fillna(0)
    feat["round_number_ratio"] = (feat["round_number_count"] / feat["tx_count"]).fillna(
        0
    )

    # Velocity: max transactions in any single day (burst indicator)
    daily_counts = (
        tx.groupby(["customer_id", "date"]).size().reset_index(name="daily_tx")
    )
    max_daily = daily_counts.groupby("customer_id")["daily_tx"].max()
    feat["max_daily_tx"] = max_daily

    feat = feat.reset_index().merge(customers, on="customer_id", how="left")
    feat["volume_vs_expected"] = feat["total_volume"] / (
        feat["expected_monthly_volume"] * (N_DAYS / 30) + 1
    )
    return feat
