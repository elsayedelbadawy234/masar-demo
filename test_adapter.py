"""Adapter checks: 14-day lower-bound proxy and finite/range validation."""
import math, pytest
from masar_adapter import to_intervention_record

def row(**kw):
    r = {"id_student": 1, "code_module": "GGG", "code_presentation": "2014J", "probability": 0.8, "severity": 0.5,
         "driver1": "clicks_last_14d", "driver1_value": 0, "driver1_shap": 0.3, "driver1_direction": "increases_risk"}
    r.update(kw); return r

def test_zero_clicks_is_14_day_lower_bound():
    rec = to_intervention_record(row())
    assert rec["drivers"]["days_since_last_activity"] == 14   # R1 needs > 14, so it does not fire from the proxy alone
    assert rec["presentation"] == "2014J"

@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -3, "abc", None])
def test_bad_clicks_not_mapped(bad):
    assert "days_since_last_activity" not in to_intervention_record(row(driver1_value=bad))["drivers"]

@pytest.mark.parametrize("bad", [-1, 101, float("nan"), "x"])
def test_bad_avg_score_not_mapped(bad):
    r = row(driver1="avg_score", driver1_value=bad)
    assert "avg_score_so_far" not in to_intervention_record(r)["drivers"]

@pytest.mark.parametrize("p", [float("nan"), float("inf"), 1.5, -0.1, "x"])
def test_bad_probability_rejected(p):
    with pytest.raises(ValueError): to_intervention_record(row(probability=p))
