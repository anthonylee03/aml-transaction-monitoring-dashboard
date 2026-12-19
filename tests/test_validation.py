import json
from pathlib import Path
import pytest
from aml import multiseed
from aml.run import run
from aml.data_gen import generate, generator
from aml.enrichment import enrich


def test_freeze_and_retirement(tmp_path, monkeypatch):
    plan = multiseed.frozen_plan()
    with pytest.raises(ValueError, match="registered"):
        run(plan["dev"][0], None, holdout_seed=1042)
    for f in ["evaluation.json", *plan["sha256"]]:
        (tmp_path / f).write_bytes((multiseed.ROOT / f).read_bytes())
    (tmp_path / "thresholds.json").write_text("{}")
    monkeypatch.setattr(multiseed, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="Frozen file changed"):
        multiseed.frozen_plan()


def test_exposure_limits():
    for share, value in [(0, 0), (0.04, 0.003)]:
        customers, raw, truth, mix = generate(
            generator(42), geo_customers=share, geo_value=value
        )
        tx = enrich(raw)
        benign = tx[tx.typology.isin(["normal", *mix])]
        exposed = benign[benign.is_high_risk_counterparty_geo]
        assert exposed.customer_id.nunique() / len(customers) <= share
        assert exposed.amount.sum() / benign.amount.sum() <= value


def test_report_consistency():
    root = Path(__file__).resolve().parents[1] / "reports"
    data = json.loads((root / "metrics_multiseed.json").read_text())
    assert data["plan"] == multiseed.frozen_plan()
    assert data["aggregate"] == multiseed.aggregate(data["runs"])
    demo = json.loads((root / "metrics.json").read_text())
    for name in multiseed.COHORTS:
        assert [pair[name]["seed"] for pair in data["runs"]] == data["plan"][name]
        assert data["runs"][0][name] == demo[name]
        for pair in data["runs"]:
            cohort = pair[name]
            assert (
                cohort["alert rate"]
                == cohort["flagged customers"] / cohort["customers"]
            )
            assert ("sweep" in cohort) == (name == "dev")
