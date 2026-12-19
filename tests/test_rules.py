import pandas as pd
import pytest
import requests
from aml import rules as r
from aml.enrichment import sanctions
from aml.data_gen import generator, generate


@pytest.mark.parametrize("positive", [True, False])
def test_detectors(positive):
    n = 4 if positive else 3
    tx = pd.DataFrame(
        dict(
            customer_id=["CUST1"] * n,
            timestamp=pd.date_range("2026-01-01", periods=n),
            near_ctr_threshold=True,
            amount=4500 if positive else 2000,
            is_high_risk_counterparty_geo=positive,
        )
    )
    for rule in (
        r.detect_structuring,
        r.detect_threshold_splitting,
        r.detect_high_risk_geo,
    ):
        assert rule(tx).empty != positive
    rounds = pd.DataFrame(dict(customer_id=["CUST1"] * 6, is_round_number=positive))
    assert r.detect_round_number_clustering(rounds).empty != positive
    daily = pd.DataFrame(
        dict(
            customer_id="CUST1",
            date=[0] * (13 if positive else 11) + list(range(1, 12)),
        )
    )
    assert r.detect_velocity_burst(daily).empty != positive
    profile = pd.DataFrame(
        [
            dict(
                customer_id="CUST1",
                counterparty_hhi=0.6 if positive else 0.3,
                tx_count=10,
                display_name="Example Amber Holdings" if positive else "XYZ",
                is_pep=positive,
            )
        ]
    )
    assert r.detect_counterparty_concentration(profile).empty != positive
    assert set(r.detect_sanctions_pep(profile, sanctions(), profile).rule) == (
        {"SANCTIONS_NAME_MATCH", "PEP_STATUS"} if positive else set()
    )
    wires = pd.DataFrame(
        dict(
            customer_id=["CUST1", "CUST2", "CUST3"],
            counterparty_id=["CUST2", "CUST3", "CUST1" if positive else "CP"],
            channel="Wire",
            amount=100,
        )
    )
    assert r.detect_round_tripping(wires)[0].empty != positive


def test_offline(monkeypatch):
    def fail(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", fail)
    pd.testing.assert_frame_equal(sanctions("https://example.invalid"), sanctions())


def test_seed():
    a, b = [generate(generator(42)) for _ in range(2)]
    for x, y in zip(a[:2], b[:2]):
        pd.testing.assert_frame_equal(x, y)
    assert a[2] == b[2]


def test_cohorts():
    dev = generate(generator(42))
    hold = generate(generator(1042), holdout=True)
    assert set(dev[0].customer_id).isdisjoint(hold[0].customer_id)
    assert dev[3] != hold[3]
    for customers, tx, truth, mix in (dev, hold):
        assert set(mix) == {"payroll", "rent", "merchant", "remittance", "business"}
        hard = set(tx.loc[tx.typology.isin(mix), "customer_id"])
        assert hard.isdisjoint(set.union(*truth.values()))
        assert len(hard) == sum(mix.values())


def test_noise():
    from aml.validation import ranking

    scored = pd.DataFrame(dict(customer_id=range(100), composite_risk_score=range(100)))
    clean, _, noisy = ranking(
        scored, {"rule": set(range(75, 100))}, 0.02, generator(42)
    )
    assert clean["P@25"] == 1 and noisy["flips"] == 2
    assert noisy["PR-AUC"] != clean["PR-AUC"]
