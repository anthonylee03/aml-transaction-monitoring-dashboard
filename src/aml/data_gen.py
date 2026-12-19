import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from .enrichment import countries_high_risk, N_DAYS, sanctions

N_CUSTOMERS = 500

START_DATE = datetime(2026, 1, 1)

countries_low_risk = [
    "United States",
    "United Kingdom",
    "Germany",
    "South Korea",
    "Japan",
    "Canada",
    "Australia",
    "France",
    "Netherlands",
    "Singapore",
]

all_countries = countries_low_risk + countries_high_risk

segments = ["Retail", "SME", "Corporate"]
occupations = [
    "Salaried Employee",
    "Business Owner",
    "Self-Employed",
    "Retired",
    "Government Official",
    "Student",
    "Import/Export Trader",
    "Real Estate Agent",
]
channels = ["Wire", "ACH", "Cash", "Card", "Crypto"]


def generator(seed: int) -> np.random.Generator:
    """Seed MT19937 with the original notebook initialization."""
    bits = np.random.MT19937()
    bits.state = np.random.RandomState(seed).get_state(legacy=False)
    return np.random.Generator(bits)


def generate(
    rng: np.random.Generator, holdout: bool = False, hard_share: float = 0.12
) -> tuple:
    """Simulate profiles and ledgers with one shared legacy distribution cache."""
    draws = np.random.RandomState(rng.bit_generator)
    sdn_df = sanctions()

    def gen_customers(n):
        rows = []
        for i in range(n):
            cid = f"CUSTH{i:05d}" if holdout else f"CUST{i:05d}"
            segment = draws.choice(segments, p=[0.70, 0.22, 0.08])
            country = draws.choice(
                all_countries,
                p=[0.62 / len(countries_low_risk)] * len(countries_low_risk)
                + [0.38 / len(countries_high_risk)] * len(countries_high_risk),
            )
            is_pep = draws.rand() < 0.02
            occupation = draws.choice(occupations)
            onboard = START_DATE - timedelta(days=int(draws.exponential(400)))
            expected_monthly_volume = {
                "Retail": draws.gamma(2, 1500),
                "SME": draws.gamma(3, 8000),
                "Corporate": draws.gamma(4, 40000),
            }[segment]
            rows.append(
                {
                    "customer_id": cid,
                    "segment": segment,
                    "country": country,
                    "is_pep": is_pep,
                    "occupation": occupation,
                    "onboarding_date": onboard,
                    "expected_monthly_volume": round(expected_monthly_volume, 2),
                }
            )
        return pd.DataFrame(rows)

    customers = gen_customers(N_CUSTOMERS)

    # Sanctions-name-collision seeding: give a handful of synthetic entities names that
    # fuzzy-match SDN entries, to exercise the screening logic downstream.
    sanction_like_names = (
        sdn_df["sdn_name"].sample(min(6, len(sdn_df)), random_state=1).tolist()
    )
    flagged_customer_ids = (
        customers["customer_id"]
        .sample(len(sanction_like_names), random_state=1)
        .tolist()
    )
    customers["display_name"] = [f"Entity {i}" for i in range(len(customers))]
    for cid, name in zip(flagged_customer_ids, sanction_like_names):
        customers.loc[customers.customer_id == cid, "display_name"] = name

    def gen_holdout_wave(customers, seed_offset=1000):
        holdout_customers = customers.sample(
            len(customers), random_state=seed_offset
        ).reset_index(drop=True)
        next_hid, rows = 900000, []

        for _, cust in holdout_customers.iterrows():
            n_tx = max(
                1,
                int(draws.poisson(cust.expected_monthly_volume / 2000 * (N_DAYS / 30))),
            )
            for _ in range(n_tx):
                ts = START_DATE + timedelta(
                    days=int(draws.randint(0, N_DAYS)), hours=int(draws.randint(0, 24))
                )
                amount = max(
                    10,
                    draws.lognormal(
                        mean=np.log(max(cust.expected_monthly_volume / 8, 50)),
                        sigma=0.9,
                    ),
                )
                rows.append(
                    {
                        "tx_id": f"HTX{next_hid:07d}",
                        "customer_id": cust.customer_id,
                        "timestamp": ts,
                        "amount": round(amount, 2),
                        "channel": draws.choice(
                            channels, p=[0.28, 0.30, 0.12, 0.25, 0.05]
                        ),
                        "counterparty_country": draws.choice(all_countries),
                        "counterparty_id": f"CP{draws.randint(0,4000):05d}",
                        "typology": "normal",
                    }
                )
                next_hid += 1

        holdout_actors = {}

        actors = holdout_customers.sample(10, random_state=seed_offset + 1)
        holdout_actors["STRUCTURING"] = set(actors.customer_id)
        for _, cust in actors.iterrows():
            burst_day = draws.randint(10, N_DAYS - 10)
            for k in range(draws.randint(3, 10)):
                ts = START_DATE + timedelta(
                    days=int(burst_day) + int(k // 3), hours=int(draws.randint(9, 18))
                )
                rows.append(
                    {
                        "tx_id": f"HTX{next_hid:07d}",
                        "customer_id": cust.customer_id,
                        "timestamp": ts,
                        "amount": round(draws.uniform(8000, 9950), 2),
                        "channel": draws.choice(["Cash", "ACH"]),
                        "counterparty_country": cust.country,
                        "counterparty_id": f"CP{draws.randint(0,4000):05d}",
                        "typology": "structuring",
                    }
                )
                next_hid += 1

        ring_members_h = []
        for r in range(4):
            size = draws.randint(3, 6)
            ring = holdout_customers.sample(
                size, random_state=seed_offset + 10 + r
            ).customer_id.tolist()
            ring_members_h.append(ring)
            amt = round(draws.uniform(30000, 220000), 2)
            start_day = draws.randint(15, N_DAYS - 15)
            for hop in range(size):
                sender, receiver = ring[hop], ring[(hop + 1) % size]
                ts = START_DATE + timedelta(
                    days=int(start_day) + hop * 2, hours=int(draws.randint(9, 17))
                )
                amt *= draws.uniform(0.92, 0.99)
                rows.append(
                    {
                        "tx_id": f"HTX{next_hid:07d}",
                        "customer_id": sender,
                        "timestamp": ts,
                        "amount": round(amt, 2),
                        "channel": "Wire",
                        "counterparty_country": customers.set_index("customer_id").loc[
                            receiver, "country"
                        ],
                        "counterparty_id": receiver,
                        "typology": "round_tripping",
                    }
                )
                next_hid += 1
        holdout_actors["ROUND_TRIPPING"] = set(
            c for ring in ring_members_h for c in ring
        )

        actors = holdout_customers.sample(8, random_state=seed_offset + 2)
        holdout_actors["HIGH_RISK_GEOGRAPHY"] = set(actors.customer_id)
        for _, cust in actors.iterrows():
            start_day = draws.randint(20, N_DAYS - 10)
            for k in range(draws.randint(3, 7)):
                ts = START_DATE + timedelta(
                    days=int(start_day) + k * draws.randint(2, 5),
                    hours=int(draws.randint(9, 17)),
                )
                rows.append(
                    {
                        "tx_id": f"HTX{next_hid:07d}",
                        "customer_id": cust.customer_id,
                        "timestamp": ts,
                        "amount": round(draws.uniform(12000, 90000), 2),
                        "channel": "Wire",
                        "counterparty_country": draws.choice(countries_high_risk),
                        "counterparty_id": f"CP{draws.randint(0,4000):05d}",
                        "typology": "high_risk_geo",
                    }
                )
                next_hid += 1

        actors = holdout_customers.sample(8, random_state=seed_offset + 3)
        holdout_actors["VELOCITY_BURST"] = set(actors.customer_id)
        for _, cust in actors.iterrows():
            burst_day = draws.randint(20, N_DAYS - 5)
            for k in range(draws.randint(12, 34)):
                ts = START_DATE + timedelta(
                    days=int(burst_day), hours=int(draws.randint(0, 24))
                )
                rows.append(
                    {
                        "tx_id": f"HTX{next_hid:07d}",
                        "customer_id": cust.customer_id,
                        "timestamp": ts,
                        "amount": round(draws.uniform(400, 4200), 2),
                        "channel": draws.choice(["Card", "Crypto", "ACH"]),
                        "counterparty_country": draws.choice(all_countries),
                        "counterparty_id": f"CP{draws.randint(0,4000):05d}",
                        "typology": "velocity_burst",
                    }
                )
                next_hid += 1

        actors = holdout_customers.sample(6, random_state=seed_offset + 4)
        holdout_actors["ROUND_NUMBER_CLUSTERING"] = set(actors.customer_id)
        denoms = [500, 1500, 3000, 6000, 12000, 25000]
        for _, cust in actors.iterrows():
            for k in range(draws.randint(5, 11)):
                ts = START_DATE + timedelta(
                    days=int(draws.randint(0, N_DAYS)), hours=int(draws.randint(9, 18))
                )
                rows.append(
                    {
                        "tx_id": f"HTX{next_hid:07d}",
                        "customer_id": cust.customer_id,
                        "timestamp": ts,
                        "amount": float(draws.choice(denoms)),
                        "channel": "Wire",
                        "counterparty_country": cust.country,
                        "counterparty_id": f"CP{draws.randint(0,4000):05d}",
                        "typology": "round_number",
                    }
                )
                next_hid += 1

        actors = holdout_customers.sample(6, random_state=seed_offset + 5)
        holdout_actors["COUNTERPARTY_CONCENTRATION"] = set(actors.customer_id)
        for _, cust in actors.iterrows():
            funnel_cp = f"CP{draws.randint(0,4000):05d}"
            for k in range(draws.randint(9, 22)):
                ts = START_DATE + timedelta(
                    days=int(draws.randint(0, N_DAYS)), hours=int(draws.randint(9, 18))
                )
                rows.append(
                    {
                        "tx_id": f"HTX{next_hid:07d}",
                        "customer_id": cust.customer_id,
                        "timestamp": ts,
                        "amount": round(draws.uniform(900, 9200), 2),
                        "channel": draws.choice(["ACH", "Wire"]),
                        "counterparty_country": cust.country,
                        "counterparty_id": funnel_cp,
                        "typology": "counterparty_concentration",
                    }
                )
                next_hid += 1

        holdout_tx = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
        return holdout_tx, holdout_actors

    if holdout:
        tx, truth = gen_holdout_wave(customers)
        return add_legitimate(customers, tx, truth, rng, hard_share, True)

    def gen_normal_transactions(customers, n_days):
        """Baseline legitimate transaction activity for all customers."""
        rows = []
        tx_id = 0
        for _, cust in customers.iterrows():
            n_tx = max(
                1,
                int(draws.poisson(cust.expected_monthly_volume / 2000 * (n_days / 30))),
            )
            for _ in range(n_tx):
                day_offset = draws.randint(0, n_days)
                ts = START_DATE + timedelta(
                    days=int(day_offset),
                    hours=int(draws.randint(0, 24)),
                    minutes=int(draws.randint(0, 60)),
                )
                amount = max(
                    10,
                    draws.lognormal(
                        mean=np.log(max(cust.expected_monthly_volume / 8, 50)),
                        sigma=0.9,
                    ),
                )
                rows.append(
                    {
                        "tx_id": f"TX{tx_id:07d}",
                        "customer_id": cust.customer_id,
                        "timestamp": ts,
                        "amount": round(amount, 2),
                        "channel": draws.choice(
                            channels, p=[0.28, 0.30, 0.12, 0.25, 0.05]
                        ),
                        "counterparty_country": draws.choice(all_countries),
                        "counterparty_id": f"CP{draws.randint(0, 4000):05d}",
                        "typology": "normal",
                    }
                )
                tx_id += 1
        return pd.DataFrame(rows), tx_id

    normal_tx, next_id = gen_normal_transactions(customers, N_DAYS)

    def inject_structuring(customers, next_id, n_actors=12):
        """Structuring/smurfing: multiple cash/ACH deposits just under the $10,000 CTR threshold,
        clustered in short bursts."""
        rows = []
        actors = customers.sample(n_actors, random_state=2)
        for _, cust in actors.iterrows():
            burst_day = draws.randint(10, N_DAYS - 10)
            n_deposits = draws.randint(4, 9)
            for k in range(n_deposits):
                ts = START_DATE + timedelta(
                    days=int(burst_day) + int(k // 3),
                    hours=int(draws.randint(9, 18)),
                    minutes=int(draws.randint(0, 60)),
                )
                amount = draws.uniform(8700, 9900)
                rows.append(
                    {
                        "tx_id": f"TX{next_id:07d}",
                        "customer_id": cust.customer_id,
                        "timestamp": ts,
                        "amount": round(amount, 2),
                        "channel": draws.choice(["Cash", "ACH"]),
                        "counterparty_country": cust.country,
                        "counterparty_id": f"CP{draws.randint(0,4000):05d}",
                        "typology": "structuring",
                    }
                )
                next_id += 1
        return pd.DataFrame(rows), next_id, actors.customer_id.tolist()

    def inject_round_tripping(customers, next_id, n_rings=5, ring_size=4):
        """Round-tripping / circular transfers: money moves A->B->C->D->A within days,
        a classic layering pattern and shell-network indicator."""
        rows = []
        ring_members = []
        for r in range(n_rings):
            ring = customers.sample(
                ring_size, random_state=100 + r
            ).customer_id.tolist()
            ring_members.append(ring)
            principal = round(draws.uniform(40000, 250000), 2)
            start_day = draws.randint(15, N_DAYS - 15)
            amt = principal
            for hop in range(ring_size):
                sender = ring[hop]
                receiver = ring[(hop + 1) % ring_size]
                ts = START_DATE + timedelta(
                    days=int(start_day) + hop * 2, hours=int(draws.randint(9, 17))
                )
                amt = amt * draws.uniform(0.94, 0.99)  # slight fee/skim each hop
                rows.append(
                    {
                        "tx_id": f"TX{next_id:07d}",
                        "customer_id": sender,
                        "timestamp": ts,
                        "amount": round(amt, 2),
                        "channel": "Wire",
                        "counterparty_country": customers.set_index("customer_id").loc[
                            receiver, "country"
                        ],
                        "counterparty_id": receiver,
                        "typology": "round_tripping",
                    }
                )
                next_id += 1
        return pd.DataFrame(rows), next_id, ring_members

    def inject_high_risk_geo_burst(customers, next_id, n_actors=10):
        """Sudden concentration of large wires to/from FATF high-risk jurisdictions,
        inconsistent with customer's onboarded profile."""
        rows = []
        actors = customers.sample(n_actors, random_state=3)
        for _, cust in actors.iterrows():
            n_wires = draws.randint(3, 6)
            start_day = draws.randint(20, N_DAYS - 10)
            for k in range(n_wires):
                ts = START_DATE + timedelta(
                    days=int(start_day) + k * 3, hours=int(draws.randint(9, 17))
                )
                amount = draws.uniform(15000, 80000)
                rows.append(
                    {
                        "tx_id": f"TX{next_id:07d}",
                        "customer_id": cust.customer_id,
                        "timestamp": ts,
                        "amount": round(amount, 2),
                        "channel": "Wire",
                        "counterparty_country": draws.choice(countries_high_risk),
                        "counterparty_id": f"CP{draws.randint(0,4000):05d}",
                        "typology": "high_risk_geo",
                    }
                )
                next_id += 1
        return pd.DataFrame(rows), next_id, actors.customer_id.tolist()

    def inject_velocity_burst(customers, next_id, n_actors=10):
        """Sudden, sharp spike in transaction velocity relative to the customer's own baseline
        (dormant account suddenly hyperactive) — a classic account-takeover / mule indicator.
        """
        rows = []
        actors = customers.sample(n_actors, random_state=4)
        for _, cust in actors.iterrows():
            burst_day = draws.randint(20, N_DAYS - 5)
            n_tx = draws.randint(15, 30)
            for k in range(n_tx):
                ts = START_DATE + timedelta(
                    days=int(burst_day),
                    hours=int(draws.randint(0, 24)),
                    minutes=int(draws.randint(0, 60)),
                )
                amount = draws.uniform(500, 4000)
                rows.append(
                    {
                        "tx_id": f"TX{next_id:07d}",
                        "customer_id": cust.customer_id,
                        "timestamp": ts,
                        "amount": round(amount, 2),
                        "channel": draws.choice(["Card", "Crypto", "ACH"]),
                        "counterparty_country": draws.choice(all_countries),
                        "counterparty_id": f"CP{draws.randint(0,4000):05d}",
                        "typology": "velocity_burst",
                    }
                )
                next_id += 1
        return pd.DataFrame(rows), next_id, actors.customer_id.tolist()

    def inject_round_number_clustering(customers, next_id, n_actors=8):
        """Frequent, suspiciously round-number transactions (e.g., exactly $5,000.00) — often
        associated with informal value transfer / hawala-style settlement or fraud proceeds.
        """
        rows = []
        actors = customers.sample(n_actors, random_state=5)
        round_amounts = [1000, 2000, 5000, 7500, 10000, 15000, 20000]
        for _, cust in actors.iterrows():
            n_tx = draws.randint(6, 12)
            for k in range(n_tx):
                day = draws.randint(0, N_DAYS)
                ts = START_DATE + timedelta(
                    days=int(day), hours=int(draws.randint(9, 18))
                )
                rows.append(
                    {
                        "tx_id": f"TX{next_id:07d}",
                        "customer_id": cust.customer_id,
                        "timestamp": ts,
                        "amount": float(draws.choice(round_amounts)),
                        "channel": "Wire",
                        "counterparty_country": cust.country,
                        "counterparty_id": f"CP{draws.randint(0,4000):05d}",
                        "typology": "round_number",
                    }
                )
                next_id += 1
        return pd.DataFrame(rows), next_id, actors.customer_id.tolist()

    def inject_counterparty_concentration(customers, next_id, n_actors=8):
        """Unusually concentrated activity with a single counterparty (potential funnel account /
        money-mule collection point)."""
        rows = []
        actors = customers.sample(n_actors, random_state=6)
        for _, cust in actors.iterrows():
            funnel_cp = f"CP{draws.randint(0,4000):05d}"
            n_tx = draws.randint(10, 20)
            for k in range(n_tx):
                day = draws.randint(0, N_DAYS)
                ts = START_DATE + timedelta(
                    days=int(day), hours=int(draws.randint(9, 18))
                )
                amount = draws.uniform(1000, 9000)
                rows.append(
                    {
                        "tx_id": f"TX{next_id:07d}",
                        "customer_id": cust.customer_id,
                        "timestamp": ts,
                        "amount": round(amount, 2),
                        "channel": draws.choice(["ACH", "Wire"]),
                        "counterparty_country": cust.country,
                        "counterparty_id": funnel_cp,
                        "typology": "counterparty_concentration",
                    }
                )
                next_id += 1
        return pd.DataFrame(rows), next_id, actors.customer_id.tolist()

    structuring_tx, next_id, structuring_actors = inject_structuring(customers, next_id)
    roundtrip_tx, next_id, ring_members = inject_round_tripping(customers, next_id)
    geo_tx, next_id, geo_actors = inject_high_risk_geo_burst(customers, next_id)
    velocity_tx, next_id, velocity_actors = inject_velocity_burst(customers, next_id)
    roundnum_tx, next_id, roundnum_actors = inject_round_number_clustering(
        customers, next_id
    )
    concentration_tx, next_id, concentration_actors = inject_counterparty_concentration(
        customers, next_id
    )

    transactions = pd.concat(
        [
            normal_tx,
            structuring_tx,
            roundtrip_tx,
            geo_tx,
            velocity_tx,
            roundnum_tx,
            concentration_tx,
        ],
        ignore_index=True,
    )
    transactions = transactions.sort_values("timestamp").reset_index(drop=True)

    ground_truth = {
        "STRUCTURING": set(structuring_actors),
        "ROUND_TRIPPING": set([c for ring in ring_members for c in ring]),
        "HIGH_RISK_GEOGRAPHY": set(geo_actors),
        "VELOCITY_BURST": set(velocity_actors),
        "ROUND_NUMBER_CLUSTERING": set(roundnum_actors),
        "COUNTERPARTY_CONCENTRATION": set(concentration_actors),
    }

    return add_legitimate(customers, transactions, ground_truth, rng, hard_share, False)


def add_legitimate(
    customers: pd.DataFrame,
    tx: pd.DataFrame,
    truth: dict,
    rng: np.random.Generator,
    share: float,
    holdout: bool,
) -> tuple:
    """Add routine activity to a share of customers without injected labels."""
    eligible = customers[~customers.customer_id.isin(set.union(*truth.values()))]
    if not 0 <= share <= 1:
        raise ValueError("hard share must be between zero and one")
    chosen = eligible.sample(int(share * len(eligible)), random_state=rng)
    rows = []
    mix = ["payroll", "rent", "merchant", "remittance", "business"]
    mix += ["remittance", "business", "merchant"] if holdout else ["rent", "payroll"]
    kinds = rng.permutation([mix[i % len(mix)] for i in range(len(chosen))])
    for cust, kind in zip(chosen.itertuples(), kinds):
        cid = cust.customer_id
        if kind in ("business", "merchant", "payroll"):
            customers.loc[customers.customer_id == cid, "segment"] = "SME"
        start = int(rng.integers(0, 20))
        country = (
            rng.choice(countries_high_risk) if kind == "remittance" else cust.country
        )
        count = {
            "payroll": 24,
            "rent": 6,
            "merchant": 36,
            "remittance": 12,
            "business": 22,
        }[kind]
        for j in range(count):
            day = {
                "payroll": 30 * (j // 4),
                "rent": 30 * j,
                "merchant": 4 * j,
                "remittance": 13 * j,
                "business": 0,
            }[kind]
            amount = {
                "payroll": 9000,
                "rent": 1500,
                "merchant": rng.uniform(3000, 8000),
                "remittance": 500,
                "business": rng.uniform(100, 1600),
            }[kind]
            cp = j % 4 if kind == "payroll" else j if kind == "business" else 0
            rows.append(
                dict(
                    tx_id=f"LEG{len(rows)}",
                    customer_id=cid,
                    timestamp=START_DATE
                    + timedelta(days=start + day, minutes=540 + j * 5),
                    amount=round(amount, 2),
                    channel="Wire" if kind == "remittance" else "ACH",
                    counterparty_country=country,
                    counterparty_id=f"LEG-{cid}-{cp}",
                    typology=kind,
                )
            )
    if rows:
        tx = (
            pd.concat([tx, pd.DataFrame(rows)], ignore_index=True)
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
    return customers, tx, truth, pd.Series(kinds, dtype=str).value_counts().to_dict()
