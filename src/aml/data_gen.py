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
    rng: np.random.Generator,
    holdout: bool = False,
    hard_share: float = 0.12,
    geo_customers: float = 0.05,
    geo_value: float = 0.015,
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
                countries_high_risk if draws.random() < 0.015 else countries_low_risk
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
        sdn_df["sdn_name"].sample(min(6, len(sdn_df)), random_state=rng).tolist()
    )
    flagged_customer_ids = (
        customers["customer_id"]
        .sample(len(sanction_like_names), random_state=rng)
        .tolist()
    )
    customers["display_name"] = [f"Entity {i}" for i in range(len(customers))]
    for cid, name in zip(flagged_customer_ids, sanction_like_names):
        customers.loc[customers.customer_id == cid, "display_name"] = name

    def gen_holdout_wave(customers):
        holdout_customers = customers.sample(
            len(customers), random_state=rng
        ).reset_index(drop=True)
        next_hid, rows = 900000, []

        holdout_actors = {}

        actors = holdout_customers.sample(10, random_state=rng)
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
            ring = holdout_customers.sample(size, random_state=rng).customer_id.tolist()
            ring_members_h.append(ring)
            amt = round(draws.uniform(30000, 220000), 2)
            start_day = draws.randint(15, N_DAYS - 45)
            delay = int(draws.randint(1, 9 if holdout else 6))
            for hop in range(size - int(r == 0)):
                sender, receiver = ring[hop], ring[(hop + 1) % size]
                ts = START_DATE + timedelta(
                    days=int(start_day) + hop * delay, hours=int(draws.randint(9, 17))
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

        actors = holdout_customers.sample(8, random_state=rng)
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

        actors = holdout_customers.sample(8, random_state=rng)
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

        actors = holdout_customers.sample(6, random_state=rng)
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

        actors = holdout_customers.sample(6, random_state=rng)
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
        return add_legitimate(
            customers, tx, truth, rng, hard_share, True, geo_customers, geo_value
        )

    next_id = 0

    def inject_structuring(customers, next_id, n_actors=12):
        """Structuring/smurfing: multiple cash/ACH deposits just under the $10,000 CTR threshold,
        clustered in short bursts."""
        rows = []
        actors = customers.sample(n_actors, random_state=rng)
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
            ring = customers.sample(ring_size, random_state=rng).customer_id.tolist()
            ring_members.append(ring)
            principal = round(draws.uniform(40000, 250000), 2)
            start_day = draws.randint(15, N_DAYS - 45)
            delay = int(draws.randint(1, 9 if holdout else 6))
            amt = principal
            for hop in range(ring_size - int(r == 0)):
                sender = ring[hop]
                receiver = ring[(hop + 1) % ring_size]
                ts = START_DATE + timedelta(
                    days=int(start_day) + hop * delay, hours=int(draws.randint(9, 17))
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
        actors = customers.sample(n_actors, random_state=rng)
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
        actors = customers.sample(n_actors, random_state=rng)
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
        actors = customers.sample(n_actors, random_state=rng)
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
        actors = customers.sample(n_actors, random_state=rng)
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

    return add_legitimate(
        customers,
        transactions,
        ground_truth,
        rng,
        hard_share,
        False,
        geo_customers,
        geo_value,
    )


def add_legitimate(
    customers: pd.DataFrame,
    tx: pd.DataFrame,
    truth: dict,
    rng: np.random.Generator,
    share: float,
    holdout: bool,
    geo_customers: float,
    geo_value: float,
) -> tuple:
    """Add routine activity to a share of customers without injected labels."""
    eligible = customers[~customers.customer_id.isin(set.union(*truth.values()))]
    if not 0 <= share <= 1:
        raise ValueError("hard share must be between zero and one")
    chosen = eligible.sample(int(share * len(eligible)), random_state=rng)
    rows = []
    # Related companies settle internal balances. Some settle quickly enough to resemble layering.
    related = chosen.iloc[: min(6, len(chosen) // 3 * 3)]
    chosen = chosen.iloc[len(related) :]
    customers.loc[related.index, "segment"] = "SME"
    for start in range(0, len(related), 3):
        group = related.customer_id.iloc[start : start + 3].tolist()
        amount = rng.uniform(18000, 60000)
        interval = int(rng.choice([2, 15, 30]))
        for j, cid in enumerate(group):
            amount *= rng.uniform(0.88, 1.06)
            rows.append(
                dict(
                    tx_id=f"LEG{len(rows)}",
                    customer_id=cid,
                    timestamp=START_DATE + timedelta(days=20 + j * interval),
                    amount=round(amount, 2),
                    channel="Wire",
                    counterparty_country=countries_low_risk[0],
                    counterparty_id=group[(j + 1) % 3],
                    typology="treasury",
                )
            )
    mix = ["payroll", "rent", "merchant", "remittance", "business"]
    mix += ["remittance", "business", "merchant"] if holdout else ["rent", "payroll"]
    kinds = rng.permutation([mix[i % len(mix)] for i in range(len(chosen))])
    for cust, kind in zip(chosen.itertuples(), kinds):
        cid = cust.customer_id
        if kind in ("business", "merchant", "payroll"):
            customers.loc[customers.customer_id == cid, "segment"] = "SME"
        start = int(rng.integers(0, 20))
        country = (
            rng.choice(countries_low_risk) if kind == "remittance" else cust.country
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
                "payroll": rng.uniform(1800, 9200),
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
                    + timedelta(
                        days=start + day,
                        minutes=540
                        + (int(rng.integers(0, 180)) if kind == "business" else j * 5),
                    ),
                    amount=round(amount, 2),
                    channel="Wire" if kind == "remittance" else "ACH",
                    counterparty_country=country,
                    counterparty_id=f"LEG-{cid}-{cp}",
                    typology=kind,
                )
            )

    mix_counts = pd.Series(kinds, dtype=str).value_counts().to_dict()
    if len(related):
        mix_counts["treasury"] = len(related)
    ordinary = baseline(customers, rng)
    benign = pd.concat([ordinary, pd.DataFrame(rows)], ignore_index=True)
    assign_exposure(benign, rng, geo_customers, geo_value)
    ledger = (
        pd.concat([tx, benign], ignore_index=True)
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return customers, ledger, truth, mix_counts


def baseline(customers: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Allocate a six-month volume budget across segment-specific payment counts."""
    counts = rng.poisson(
        customers.segment.map({"Retail": 48, "SME": 100, "Corporate": 240}).to_numpy()
    ).clip(1)
    idx = np.repeat(np.arange(len(customers)), counts)
    size = len(idx)
    weights = rng.lognormal(0, 1, size)
    total = np.bincount(idx, weights)
    amount = (
        weights
        / total[idx]
        * customers.expected_monthly_volume.to_numpy()[idx]
        * N_DAYS
        / 30
    )
    return pd.DataFrame(
        dict(
            tx_id=[f"B{i}" for i in range(size)],
            customer_id=customers.customer_id.to_numpy()[idx],
            timestamp=START_DATE
            + pd.to_timedelta(rng.integers(0, N_DAYS * 1440, size), unit="m"),
            amount=amount.clip(0.01).round(2),
            channel=rng.choice(channels, size, p=[0.14, 0.30, 0.12, 0.42, 0.02]),
            counterparty_country=rng.choice(countries_low_risk, size),
            counterparty_id=np.char.add("CP", rng.integers(0, 4000, size).astype(str)),
            typology="normal",
        )
    )


def assign_exposure(
    tx: pd.DataFrame,
    rng: np.random.Generator,
    customer_share: float,
    value_share: float,
) -> None:
    """Cap benign exposure by customer count and value, prioritizing remittance corridors."""
    if not 0 <= customer_share <= 1 or not 0 <= value_share <= 1:
        raise ValueError("Exposure fractions must be in [0,1]")
    tx.loc[
        tx.counterparty_country.isin(countries_high_risk), "counterparty_country"
    ] = countries_low_risk[0]
    rem = tx.typology.eq("remittance")
    ids = tx.customer_id.unique()
    chosen = list(rng.permutation(tx.loc[rem, "customer_id"].unique()))
    chosen.extend(rng.permutation(ids[~np.isin(ids, chosen)]))
    allowed = tx.customer_id.isin(chosen[: int(len(ids) * customer_share)])
    candidates = tx[
        allowed & (rem | (tx.channel.eq("Wire") & tx.typology.eq("normal")))
    ]
    order = candidates.sample(frac=1, random_state=rng).sort_values(
        "typology", ascending=False, kind="stable"
    )
    selected = order.index[order.amount.cumsum() <= tx.amount.sum() * value_share]
    tx.loc[selected, "counterparty_country"] = rng.choice(
        countries_high_risk, len(selected)
    )
