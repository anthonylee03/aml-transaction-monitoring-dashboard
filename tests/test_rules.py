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
            near_ctr_threshold=positive,
            channel="Cash",
            amount=9000 if positive else 2000,
            is_high_risk_counterparty_geo=positive,
        )
    )
    for rule in (
        r.detect_structuring,
        r.detect_threshold_splitting,
    ):
        assert rule(tx).empty != positive
    assert r.detect_high_risk_geo(tx.assign(channel="Wire")).empty != positive
    rounds = pd.DataFrame(
        dict(
            customer_id=["CUST1"] * 6,
            channel="Wire",
            counterparty_id=list("abcdef"),
            is_round_number=positive,
        )
    )
    assert r.detect_round_number_clustering(rounds).empty != positive
    daily = pd.DataFrame(
        dict(
            customer_id="CUST1",
            date=[0] * (13 if positive else 11) + list(range(1, 12)),
        )
    )
    daily["channel"] = "ACH"
    daily["timestamp"] = (
        pd.Timestamp("2026-01-01")
        + pd.to_timedelta(daily.date, unit="D")
        + pd.to_timedelta(daily.groupby("date").cumcount(), unit="h")
    )
    assert r.detect_velocity_burst(
        daily.assign(timestamp=daily.timestamp.dt.normalize())
    ).empty
    assert r.detect_velocity_burst(daily).empty != positive
    profile = pd.DataFrame(
        [
            dict(
                customer_id="CUST1",
                counterparty_hhi=0.6 if positive else 0.3,
                tx_count=10,
                dominant_payments=5,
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
            timestamp=pd.date_range("2026-01-01", periods=3),
        )
    )
    assert r.detect_round_tripping(wires)[0].empty != positive


def test_offline(monkeypatch):
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", fail)
    pd.testing.assert_frame_equal(sanctions("https://example.invalid"), sanctions())
    assert calls == [("https://example.invalid",)]


def test_seed():
    a, b = [generate(generator(42)) for _ in range(2)]
    for x, y in zip(a[:2], b[:2]):
        pd.testing.assert_frame_equal(x, y)
    assert a[2] == b[2]


def test_cohorts():
    dev = generate(generator(42))
    hold = generate(generator(43))
    assert not dev[1].equals(hold[1])
    for customers, tx, truth, mix in (dev, hold):
        assert set(mix) == {
            "payroll",
            "rent",
            "merchant",
            "remittance",
            "business",
            "treasury",
        }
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


def test_screen_independent():
    frame = pd.DataFrame(
        dict(
            customer_id=["a", "b"],
            display_name=["Example Amber Holdings", "XYZ"],
            is_pep=[False, True],
        )
    )
    assert r.detect_sanctions_pep(frame, sanctions(), frame).set_index(
        "customer_id"
    ).rule.to_dict() == {"a": "SANCTIONS_NAME_MATCH", "b": "PEP_STATUS"}


def test_geo_window_and_value():
    frame = pd.DataFrame(
        dict(
            customer_id="x",
            channel="Wire",
            is_high_risk_counterparty_geo=True,
            amount=15000,
            timestamp=pd.date_range("2026-01-01", periods=3),
        )
    )
    assert r.detect_high_risk_geo(frame.assign(amount=500)).empty
    assert r.detect_high_risk_geo(
        frame.assign(timestamp=pd.date_range("2026-01-01", periods=3, freq="10D"))
    ).empty
    diluted = pd.concat(
        [
            frame,
            frame.iloc[:1].assign(amount=200000, is_high_risk_counterparty_geo=False),
        ],
        ignore_index=True,
    )
    assert r.detect_high_risk_geo(diluted).empty


def test_cycle_constraints():
    wires = pd.DataFrame(
        dict(
            customer_id=list("abc"),
            counterparty_id=list("bca"),
            channel="Wire",
            timestamp=pd.date_range("2026-01-01", periods=3),
            amount=[100, 96, 93],
        )
    )
    assert len(r.detect_round_tripping(wires)[0]) == 3
    assert r.detect_round_tripping(wires.assign(amount=[100, 96, 40]))[0].empty
    assert r.detect_round_tripping(
        wires.assign(timestamp=pd.date_range("2026-01-01", periods=3, freq="8D"))
    )[0].empty


def test_round_denominator():
    wire = pd.DataFrame(
        dict(
            customer_id="a",
            counterparty_id=list("abcde"),
            channel="Wire",
            is_round_number=True,
        )
    )
    other = wire.assign(channel="Card", is_round_number=False)
    assert len(r.detect_round_number_clustering(pd.concat([wire, other, other]))) == 1
    assert r.detect_round_number_clustering(
        wire.assign(counterparty_id="landlord")
    ).empty
