from .config import TH
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
from .enrichment import countries_high_risk
from .data_gen import generator


def score(
    cust_features: pd.DataFrame,
    all_flags: pd.DataFrame,
    seed: int,
    fitted: tuple | None = None,
) -> tuple:
    """Combine rule evidence, anomaly and KYC scores."""
    # Unsupervised anomaly score as one input signal
    model_features = [
        "tx_count",
        "total_volume",
        "avg_amount",
        "std_amount",
        "max_amount",
        "near_ctr_ratio",
        "round_number_ratio",
        "high_risk_geo_exposure",
        "counterparty_hhi",
        "max_daily_tx",
        "volume_vs_expected",
    ]
    X = cust_features[model_features].fillna(0)
    if fitted is None:
        scaler = MinMaxScaler().fit(X)
        X_scaled = scaler.transform(X)
        iso = IsolationForest(
            n_estimators=300, contamination=0.08, random_state=seed
        ).fit(X_scaled)
        normalizer = MinMaxScaler(clip=True).fit(-iso.score_samples(X_scaled)[:, None])
        fitted = (scaler, iso, normalizer)
    scaler, iso, normalizer = fitted
    X_scaled = scaler.transform(X)
    raw = -iso.score_samples(X_scaled)
    cust_features = cust_features.copy()
    cust_features["anomaly_score_raw"] = raw
    cust_features["anomaly_score"] = normalizer.transform(raw[:, None]).ravel() * 100

    # Rule-hit score: weighted by typology severity
    rule_weights = {
        "SANCTIONS_NAME_MATCH": 40,
        "ROUND_TRIPPING": 25,
        "STRUCTURING": 22,
        "THRESHOLD_SPLITTING": 20,
        "HIGH_RISK_GEOGRAPHY": 15,
        "PEP_STATUS": 12,
        "VELOCITY_BURST": 12,
        "COUNTERPARTY_CONCENTRATION": 10,
        "ROUND_NUMBER_CLUSTERING": 8,
    }
    rule_score = all_flags.copy()
    rule_score["points"] = rule_score["rule"].map(rule_weights)
    rule_points = (
        rule_score.groupby("customer_id")["points"].sum().rename("rule_score_raw")
    )
    cust_features = cust_features.merge(rule_points, on="customer_id", how="left")
    cust_features["rule_score_raw"] = cust_features["rule_score_raw"].fillna(0)
    cust_features["rule_score"] = np.minimum(cust_features["rule_score_raw"], 100)

    # Composite: 55% rule-based (deterministic, explainable), 30% anomaly (ML, catches unknown unknowns),
    # 15% static KYC risk (PEP + jurisdiction of residence)
    cust_features["kyc_geo_risk"] = (
        cust_features["country"].isin(countries_high_risk).astype(int) * 60
    )
    cust_features["kyc_pep_risk"] = cust_features["is_pep"].astype(int) * 100
    cust_features["kyc_score"] = (
        cust_features["kyc_geo_risk"] * 0.5 + cust_features["kyc_pep_risk"] * 0.5
    )

    cust_features["composite_risk_score"] = (
        0.55 * cust_features["rule_score"]
        + 0.30 * cust_features["anomaly_score"]
        + 0.15 * cust_features["kyc_score"]
    ).round(1)

    cust_features["risk_tier"] = pd.cut(
        cust_features["composite_risk_score"],
        bins=TH["tier_bins"],
        labels=["Low", "Medium", "High", "Critical"],
    )

    return cust_features, fitted


def permutation_importance_anomaly(
    model: IsolationForest,
    X: np.ndarray,
    feature_names: list,
    stream: np.random.Generator,
    n_repeats: int = 15,
) -> pd.Series:
    """Shuffle each feature column and measure the average absolute shift in anomaly score.
    Larger shift = the model relies more heavily on that feature to separate anomalous customers
    from the baseline population."""
    rng = np.random.RandomState(stream.bit_generator)
    baseline = -model.score_samples(X)
    importances = {}
    for j, fname in enumerate(feature_names):
        deltas = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            rng.shuffle(X_perm[:, j])
            perturbed = -model.score_samples(X_perm)
            deltas.append(np.mean(np.abs(perturbed - baseline)))
        importances[fname] = float(np.mean(deltas))
    return pd.Series(importances).sort_values(ascending=False)
