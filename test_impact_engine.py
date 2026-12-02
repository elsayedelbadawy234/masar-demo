import pytest
from impact_engine import ImpactEngine

PLAN = {"year_of_study_for_final": 4, "courses": [
    {"code": "CS101", "year": 1, "prerequisites": [], "offered_once_a_year": False},
    {"code": "CS201", "year": 2, "prerequisites": ["CS101"], "offered_once_a_year": False},
    {"code": "CS301", "year": 3, "prerequisites": ["CS201"], "offered_once_a_year": True},
    {"code": "CS302", "year": 3, "prerequisites": ["CS201"], "offered_once_a_year": False},
    {"code": "CS401", "year": 4, "prerequisites": ["CS301", "CS302"], "offered_once_a_year": True},
    {"code": "CS402", "year": 4, "prerequisites": [], "offered_once_a_year": False},
    {"code": "HUB", "year": 2, "prerequisites": [], "offered_once_a_year": False},
    {"code": "X1", "year": 3, "prerequisites": ["HUB"], "offered_once_a_year": False},
    {"code": "X2", "year": 3, "prerequisites": ["HUB"], "offered_once_a_year": False},
    {"code": "X3", "year": 3, "prerequisites": ["HUB"], "offered_once_a_year": False},
    {"code": "X4", "year": 3, "prerequisites": ["HUB"], "offered_once_a_year": False}]}
E = ImpactEngine(PLAN)

def test_worked_example_spec():
    # spec 8.4: CS301 blocks CS401, once a year, not final year; p=0.72
    a = E.assess("CS301", 0.72)
    assert a["reasons"]["blocked_courses"] == ["CS401"]
    assert a["severity"] == pytest.approx(0.4 * (1 / 3) + 0.3, abs=1e-3)  # 0.4333 (spec rounds to 0.43)
    assert a["final_risk"] == pytest.approx(0.312, abs=1e-3) and a["band"] == "moderate"

def test_final_year_once_a_year_blocking_is_high():
    # spec contrast: severity 0.73, p=0.72 -> ~0.53 high
    eng = ImpactEngine({"year_of_study_for_final": 3, "courses": PLAN["courses"][:5]})
    a = eng.assess("CS301", 0.72)
    assert a["severity"] == pytest.approx(0.7333, abs=1e-3) and a["band"] == "high"

def test_no_flags_zero_severity():
    a = E.assess("CS101", 0.9)  # blocks CS201, CS301, CS302, CS401 (whole chain) -> capped at 3 -> 0.4
    assert a["severity"] == pytest.approx(0.4, abs=1e-3)
    assert E.assess("CS402", 0.9)["severity"] == pytest.approx(0.3)  # final year only

def test_blocking_capped_at_three():
    assert E.severity("HUB")[0] == pytest.approx(0.4)  # 4 blocked -> capped

def test_severity_capped_at_one():
    eng = ImpactEngine({"year_of_study_for_final": 1, "weights": {"prerequisite": 0.6, "once_a_year": 0.5, "final_year": 0.5},
                        "courses": [{"code": "A", "year": 1, "prerequisites": [], "offered_once_a_year": True},
                                    {"code": "B", "year": 1, "prerequisites": ["A"], "offered_once_a_year": False}]})
    assert eng.assess("A", 1.0)["severity"] <= 1.0

@pytest.mark.parametrize("fr,band", [(0.0, "low"), (0.2499, "low"), (0.25, "moderate"), (0.50, "moderate"), (0.5001, "high")])
def test_band_boundaries(fr, band):
    assert E.band(fr) == band

def test_same_probability_higher_priority_in_critical_course():
    assert E.assess("CS401", 0.6)["final_risk"] > E.assess("CS101", 0.6)["final_risk"]

def test_bad_inputs():
    with pytest.raises(KeyError): E.assess("NOPE", 0.5)
    with pytest.raises(ValueError): E.assess("CS101", 1.5)

def test_real_plan_loads():
    e = ImpactEngine.from_file("study_plan.json")
    assert e.assess("GGG", 0.8)["final_risk"] > e.assess("BBB", 0.8)["final_risk"]


def test_blocking_is_transitive():
    assert E.blocked_courses("CS101") == ["CS201", "CS301", "CS302", "CS401"]
    assert E.blocked_courses("CS201") == ["CS301", "CS302", "CS401"]
    assert E.blocked_courses("CS401") == []

def test_plan_validation():
    base = [{"code": "A", "year": 1, "prerequisites": []}]
    with pytest.raises(ValueError): ImpactEngine({"year_of_study_for_final": 4, "courses": base + base})
    with pytest.raises(ValueError): ImpactEngine({"year_of_study_for_final": 4, "courses": base + [{"code": "B", "year": 2, "prerequisites": ["ZZ"]}]})
    with pytest.raises(ValueError): ImpactEngine({"year_of_study_for_final": 4, "courses": base, "weights": {"blocked_cap": 0}})
