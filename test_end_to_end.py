"""End-to-end: risk-side row -> adapter -> proposal -> advisor approval -> follow-up -> close suggestion.
Run: python test_end_to_end.py   (writes audit_log.jsonl)"""
import datetime as dt, json
from impact_engine import ImpactEngine
from masar_interventions import InterventionService
from masar_adapter import to_intervention_record

t = [dt.datetime(2026, 12, 4, 10, 0, 0)]
def clock():
    t[0] += dt.timedelta(minutes=5); return t[0]

eng = ImpactEngine.from_file("study_plan.json")

def risk_row(sid, course, p, avg, clicks, subs):
    """Same shape as one score_students.py output row (synthetic values)."""
    a = eng.assess(course, p)
    return {"id_student": sid, "code_module": course, "code_presentation": "2014J",
            "probability": a["probability"], "severity": a["severity"], "priority": a["final_risk"], "band": a["band"],
            "driver1": "avg_score", "driver1_value": avg, "driver1_shap": 0.61, "driver1_direction": "increases_risk",
            "driver2": "clicks_last_14d", "driver2_value": clicks, "driver2_shap": 0.42, "driver2_direction": "increases_risk",
            "driver3": "assessments_submitted", "driver3_value": subs, "driver3_shap": 0.18, "driver3_direction": "increases_risk"}

svc = InterventionService(advisors=["advisor_01"], clock=clock)

# 1. risk side output (high risk)
r1 = risk_row(100234, "GGG", 0.90, 32.0, 0, 1)
assert r1["band"] == "high", r1
# 2. adapter
rec = to_intervention_record(r1, eng)
print("ADAPTED:", json.dumps(rec, indent=1))
assert rec["drivers"] == {"avg_score_so_far": 32.0, "days_since_last_activity": 14}
# 14 is a lower bound (0 clicks in 14 days), so R1 (> 14 days) must NOT fire from this proxy
assert "assessments_late" not in rec["drivers"]
# 3. proposal
cases = svc.propose(rec)
rules = sorted(svc.cases[c]["rule"] for c in cases)
print("CASES:", cases, rules)
assert rules == ["R3", "R4"], rules
# 4. advisor approval (R1 edited, R3 dismissed with reason, R4 approved)
c_r3 = [c for c in cases if svc.cases[c]["rule"] == "R3"][0]
c_r4 = [c for c in cases if svc.cases[c]["rule"] == "R4"][0]
from masar_interventions import InterventionError
try:
    svc.approve(c_r3, "intruder"); raise SystemExit("unauthorised approve should fail")
except InterventionError as e:
    print("blocked as expected:", e)
assert svc.cases[c_r3]["status"] == "suggested"
svc.approve(c_r3, "advisor_01", edited_action="Refer to the instructor today and agree a remedial plan", note="phone first")
# a second propose() while the cases are still open must not create duplicates
assert svc.propose(rec) == [], "duplicate proposal"
svc.reject(c_r4, "advisor_01", "Instructor already contacted him")
svc.start(c_r3, "advisor_01")
# 5. follow-up with improved record (goes through the adapter too)
r2 = risk_row(100234, "GGG", 0.40, 58.0, 85, 4)
rec2 = to_intervention_record(r2, eng)
print("ADAPTED FOLLOW-UP:", rec2["drivers"], "band", rec2["band"])
case = svc.follow_up(c_r3, "advisor_01", rec2, outcome_note="back online, submitted 3 tasks")
print("FOLLOW-UP:", case["delta"], case["verdict"], case.get("close_suggestion"))
assert case["verdict"] == "improved" and case.get("close_suggestion")
# 6. close
svc.close(c_r3, "advisor_01", "student re-engaged")
assert svc.cases[c_r3]["status"] == "done"
# 7. audit
assert svc.log.verify()
events = [e["event"] for e in svc.log.entries]
print("AUDIT EVENTS:", events)
for need in ["suggested", "edited", "approved", "dismissed", "in_progress", "follow_up_check", "close_suggested", "done"]:
    assert need in events, need
svc.log.save("audit_log.jsonl")
print("OK: joined flow ran, hash chain valid,", len(events), "audit entries")
