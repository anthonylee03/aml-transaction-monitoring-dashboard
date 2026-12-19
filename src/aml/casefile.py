import pandas as pd
import numpy as np


def build_case_file(
    cust_features: pd.DataFrame, all_flags: pd.DataFrame, top_n: int = 25
) -> pd.DataFrame:
    """Rank customers with rule evidence."""
    cases = []
    reasons_by_cust = all_flags.groupby("customer_id")["reason"].apply(list).to_dict()
    rules_by_cust = all_flags.groupby("customer_id")["rule"].apply(list).to_dict()
    ranked = cust_features.sort_values(
        ["composite_risk_score", "customer_id"], ascending=[False, True]
    ).head(top_n)
    for _, row in ranked.iterrows():
        cases.append(
            {
                "customer_id": row.customer_id,
                "display_name": row.display_name,
                "segment": row.segment,
                "country": row.country,
                "is_pep": row.is_pep,
                "composite_risk_score": row.composite_risk_score,
                "risk_tier": row.risk_tier,
                "rules_triggered": rules_by_cust.get(row.customer_id, []),
                "n_rules_triggered": len(rules_by_cust.get(row.customer_id, [])),
                "reason_codes": reasons_by_cust.get(row.customer_id, []),
                "tx_count": int(row.tx_count),
                "total_volume": round(row.total_volume, 2),
            }
        )
    return pd.DataFrame(cases)


def render_case_narrative(case_row: pd.Series) -> str:
    """Summarize a simulated case."""
    reasons = "\n".join([f"    - {r}" for r in case_row["reason_codes"]])
    narrative = f"""
CASE ID: {case_row['customer_id']}
SUBJECT: {case_row['display_name']}  |  Segment: {case_row['segment']}  |  Country: {case_row['country']}
PEP STATUS: {'YES' if case_row['is_pep'] else 'No'}
COMPOSITE RISK SCORE: {case_row['composite_risk_score']} ({case_row['risk_tier']} tier)
ACTIVITY SUMMARY: {case_row['tx_count']} transactions totaling ${case_row['total_volume']:,.2f} in the review period.
RULES TRIGGERED ({case_row['n_rules_triggered']}): {', '.join(case_row['rules_triggered'])}

REASON CODES / EVIDENCE:
{reasons}

RECOMMENDATION: {'Escalate to Level 2 investigator' if case_row['n_rules_triggered'] >= 2 or case_row['risk_tier']=='Critical' else 'Enhanced monitoring, request source-of-funds documentation'}
"""
    return narrative
