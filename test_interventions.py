"""End-to-end test on synthetic students. Run: python test_interventions.py  (writes demo_audit_log.jsonl)"""
import datetime as dt
from masar_interventions import InterventionService, InterventionError

now = [dt.datetime(2026, 12, 2, 10, 0)]
def clock():
    now[0] += dt.timedelta(minutes=1); return now[0]

def rec(sid, course, p, sev, **drv):
    return {"student_id": sid, "course_code": course, "probability": p, "severity": sev,
            "final_risk": round(p * sev, 4), "drivers": drv, "reasons": {"offered_once_a_year": drv.pop("once", False)} }

def raises(fn, *a, **k):
    try: fn(*a, **k)
    except InterventionError as e: return str(e)
    raise AssertionError("expected InterventionError")

svc = InterventionService(advisors={"dr.salma"}, clock=clock)
# synthetic students
s1 = {"student_id": "S001", "course_code": "CS301", "probability": 0.85, "severity": 0.70,
      "drivers": {"days_since_last_activity": 20, "assessments_late": 3, "avg_score_so_far": 35}, "reasons": {"offered_once_a_year": True}}
s2 = {"student_id": "S002", "course_code": "MA201", "probability": 0.70, "severity": 0.40,
      "drivers": {"assessments_late": 2}, "reasons": {}}
s3 = {"student_id": "S003", "course_code": "CS101", "probability": 0.90, "severity": 0.50,
      "drivers": {"avg_score_so_far": 38}, "reasons": {}}
s4 = {"student_id": "S004", "course_code": "EL100", "probability": 0.10, "severity": 0.10, "drivers": {"days_since_last_activity": 30}}

ids1 = svc.propose(s1); ids2 = svc.propose(s2); ids3 = svc.propose(s3); ids4 = svc.propose(s4)
assert len(ids1) == 4 and len(ids2) == 1 and len(ids3) == 1
assert ids4 == [], "low-risk student must not get a case"
print("proposed:", ids1, ids2, ids3, "low-risk none")

# nothing auto-applies
assert all(c["status"] == "suggested" for c in svc.cases.values())

# approve one (non-advisor refused)
print("non-advisor:", raises(svc.approve, ids1[3], "random.user"))
svc.approve(ids1[3], "dr.salma", note="Meeting booked Thursday")
assert svc.cases[ids1[3]]["status"] == "approved" and svc.cases[ids1[3]]["followup_due"] == "2026-12-09"

# reject without reason must fail (empty and whitespace), status unchanged
print("no reason:", raises(svc.reject, ids2[0], "dr.salma", ""))
print("blank reason:", raises(svc.reject, ids2[0], "dr.salma", "   "))
assert svc.cases[ids2[0]]["status"] == "suggested"
# reject with reason
svc.reject(ids2[0], "dr.salma", "Student already agreed a plan with the instructor")
assert svc.cases[ids2[0]]["status"] == "dismissed"
print("double decision:", raises(svc.approve, ids2[0], "dr.salma"))

# follow-up: before/after delta
svc.start(ids1[3], "dr.salma")
print("close before follow-up:", raises(svc.close, ids1[3], "dr.salma", "x"))
after = dict(s1, probability=0.45, drivers={"days_since_last_activity": 2, "assessments_late": 0, "avg_score_so_far": 58})
c = svc.follow_up(ids1[3], "dr.salma", after, "Student re-engaged")
print("delta:", c["priority_before"], "->", c["priority_after"], c["delta"], c["verdict"])
assert c["priority_before"] == 0.595 and c["priority_after"] == 0.315 and c["delta"] == -0.28 and c["verdict"] == "improved"
assert c.get("close_suggestion")
svc.close(ids1[3], "dr.salma", "Resolved")
svc.approve(ids3[0], "dr.salma")
print("wrong student follow-up:", raises(svc.follow_up, ids3[0], "dr.salma", s1))
svc.cases[ids3[0]]["status"] = "suggested"; svc.cases[ids3[0]]["followup_due"] = None

# bad input contract
print("bad input:", raises(svc.propose, dict(s1, final_risk=0.99)))
print("bad input:", raises(svc.propose, {"student_id": "x"}))

# overdue detection
svc.approve(ids3[0], "dr.salma")
now[0] += dt.timedelta(days=8)
assert svc.overdue() == [ids3[0]]
print("overdue:", svc.overdue())
print("outcomes:", svc.outcomes())

# audit
assert svc.log.verify()
svc.log.save("demo_audit_log.jsonl")
svc.log.entries[2]["details"]["tampered"] = 1
assert not svc.log.verify(); print("tamper detected")
print("ALL TESTS PASSED")

# ---- review fixes: duplicate guard, band boundaries, close outcome, input validation
now2 = [dt.datetime(2026, 12, 2, 10, 0)]
svc2 = InterventionService(advisors={"dr.salma"}, clock=lambda: now2[0])
d = {"student_id": "S9", "course_code": "CS301", "probability": 0.9, "severity": 0.9,
     "drivers": {"days_since_last_activity": 20}, "reasons": {}}
first = svc2.propose(d)
assert first and svc2.propose(d) == [], "duplicate open case must be skipped"
svc2.reject(first[0], "dr.salma", "handled elsewhere")
assert svc2.propose(d), "a dismissed case must not block a new proposal"
from masar_interventions import band
assert band(0.5) == "moderate" and band(0.5001) == "high" and band(0.25) == "moderate" and band(0.2499) == "low"
cid = svc2.cases and [c for c in svc2.cases if svc2.cases[c]["status"] == "suggested"][0]
svc2.approve(cid, "dr.salma"); svc2.start(cid, "dr.salma")
svc2.follow_up(cid, "dr.salma", dict(d, probability=0.3))
print("empty outcome:", raises(svc2.close, cid, "dr.salma", "  "))
assert svc2.propose(dict(d, student_id="S10", drivers=None, reasons=None)) is not None  # None dicts tolerated
print("non-dict drivers:", raises(svc2.propose, dict(d, drivers="x")))
print("nan probability:", raises(svc2.propose, dict(d, probability=float("nan"))))
print("text probability:", raises(svc2.propose, dict(d, probability="abc")))
print("empty student:", raises(svc2.propose, dict(d, student_id=" ")))
print("REVIEW FIXES OK")
