"""Masar Smart Interventions: advisor-approved actions, audit trail, follow-up, priority delta.

Input contract (per spec sections 8-9): one record per student-course
  {student_id, course_code, probability, severity, final_risk (=probability*severity),
   band?, drivers?: {days_since_last_activity, assessments_late, avg_score_so_far}, reasons?: {offered_once_a_year}}
priority == final_risk. Nothing is applied automatically: every action needs an advisor.
Lifecycle: suggested -> approved -> in_progress -> done ; suggested -> dismissed (reason required).
"""
import hashlib, json, math, datetime as dt

# Same boundaries as impact_engine.ImpactEngine.band (study_plan.json bands): above 0.50 is high,
# 0.25 up to 0.50 is moderate, below 0.25 is low.
def band(p):
    if p > 0.50:
        return "high"
    if p >= 0.25:
        return "moderate"
    return "low"

RULES = [  # configurable; an advisor can add one without touching the code
    {"id": "R1", "when": lambda r: r["drivers"].get("days_since_last_activity", 0) > 14,
     "action": "Call the student; check for personal or technical blockers", "priority": "High"},
    {"id": "R2", "when": lambda r: r["drivers"].get("assessments_late", 0) >= 2,
     "action": "Meeting to rebuild a submission plan", "priority": "High"},
    {"id": "R3", "when": lambda r: r["drivers"].get("avg_score_so_far", 100) < 40,
     "action": "Refer to the course instructor for remedial material", "priority": "High"},
    {"id": "R4", "when": lambda r: r["band"] == "high" and r.get("reasons", {}).get("offered_once_a_year"),
     "action": "Immediate meeting; explain the cost of failing this course", "priority": "Critical"},
]
ACTIVE_STATUSES = {"suggested", "approved", "in_progress"}
CLOSE_RULE = {"id": "R6", "action": "Close the case; record what worked", "priority": "Low"}

class InterventionError(Exception):
    pass

class AuditLog:
    """Append-only, hash-chained: editing any past entry breaks verify()."""
    def __init__(self, clock):
        self.entries, self.clock = [], clock
    def add(self, actor, event, case_id, **details):
        prev = self.entries[-1]["hash"] if self.entries else "GENESIS"
        e = {"seq": len(self.entries) + 1, "ts": self.clock().isoformat(timespec="seconds"),
             "actor": actor, "event": event, "case_id": case_id, "details": details, "prev": prev}
        e["hash"] = hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest()[:16]
        self.entries.append(e)
    def verify(self):
        prev = "GENESIS"
        for e in self.entries:
            body = {k: v for k, v in e.items() if k != "hash"}
            if e["prev"] != prev or hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16] != e["hash"]:
                return False
            prev = e["hash"]
        return True
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            for e in self.entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

def _num(rec, key):
    try:
        v = float(rec[key])
    except (TypeError, ValueError):
        raise InterventionError(f"'{key}' must be a number, got {rec[key]!r}")
    if not math.isfinite(v):
        raise InterventionError(f"'{key}' must be a finite number")
    return v

def normalise(rec):
    if not isinstance(rec, dict):
        raise InterventionError("input record must be a dict")
    for k in ("student_id", "course_code", "probability", "severity"):
        if k not in rec:
            raise InterventionError(f"input record missing '{k}'")
    for k in ("student_id", "course_code"):
        if rec[k] is None or not str(rec[k]).strip():
            raise InterventionError(f"'{k}' must not be empty")
    p, s = _num(rec, "probability"), _num(rec, "severity")
    if not (0 <= p <= 1 and 0 <= s <= 1):
        raise InterventionError("probability and severity must be in [0,1]")
    fr = round(p * s, 4)
    if "final_risk" in rec and abs(_num(rec, "final_risk") - fr) > 0.005:
        raise InterventionError(f"final_risk {rec['final_risk']} != probability x severity {fr}")
    for k in ("drivers", "reasons"):
        if rec.get(k) is None:
            rec = dict(rec, **{k: {}})
        elif not isinstance(rec[k], dict):
            raise InterventionError(f"'{k}' must be a dict")
    out = dict(rec, probability=p, severity=s, final_risk=fr)
    out["band"] = band(fr)
    return out

class InterventionService:
    def __init__(self, advisors, clock=None, followup_days=7):
        self.advisors = set(advisors)
        self.clock = clock or (lambda: dt.datetime.now())
        self.followup_days = followup_days
        self.cases, self.log, self._n = {}, AuditLog(self.clock), 0

    def _advisor(self, who):
        if who not in self.advisors:
            raise InterventionError(f"'{who}' is not an authorised advisor")

    def propose(self, record):
        """System step: only high/moderate-risk records with a matching rule get a case."""
        r = normalise(record)
        if r["band"] == "low":
            return []
        out = []
        # one open case per (student, course, rule): do not create a duplicate while one is still active
        active = {(c["student_id"], c["course_code"], c["rule"]) for c in self.cases.values()
                  if c["status"] in ACTIVE_STATUSES}
        for rule in RULES:
            if rule["when"](r):
                if (r["student_id"], r["course_code"], rule["id"]) in active:
                    continue
                self._n += 1
                cid = f"IV-{self._n:03d}"
                self.cases[cid] = {"id": cid, "student_id": r["student_id"], "course_code": r["course_code"],
                    "rule": rule["id"], "action": rule["action"], "priority_label": rule["priority"],
                    "status": "suggested", "priority_before": r["final_risk"], "priority_after": None,
                    "delta": None, "followup_due": None, "notes": [], "reject_reason": None}
                self.log.add("system", "suggested", cid, student=r["student_id"], course=r["course_code"],
                             rule=rule["id"], action=rule["action"], priority=r["final_risk"])
                out.append(cid)
        return out

    def _get(self, cid, allowed):
        c = self.cases.get(cid)
        if not c:
            raise InterventionError(f"unknown case {cid}")
        if c["status"] not in allowed:
            raise InterventionError(f"case {cid} is '{c['status']}', needs {allowed}")
        return c

    def approve(self, cid, advisor, edited_action=None, note=None):
        self._advisor(advisor); c = self._get(cid, {"suggested"})
        if edited_action and edited_action != c["action"]:
            self.log.add(advisor, "edited", cid, old=c["action"], new=edited_action)
            c["action"] = edited_action
        c["status"] = "approved"
        c["followup_due"] = (self.clock() + dt.timedelta(days=self.followup_days)).date().isoformat()
        if note: c["notes"].append(note)
        self.log.add(advisor, "approved", cid, followup_due=c["followup_due"], note=note)

    def reject(self, cid, advisor, reason):
        self._advisor(advisor); c = self._get(cid, {"suggested"})
        if not reason or not reason.strip():
            self.log.add(advisor, "reject_refused_no_reason", cid)
            raise InterventionError("a rejection reason is mandatory")
        c["status"], c["reject_reason"] = "dismissed", reason.strip()
        self.log.add(advisor, "dismissed", cid, reason=c["reject_reason"])

    def start(self, cid, advisor):
        self._advisor(advisor); c = self._get(cid, {"approved"})
        c["status"] = "in_progress"; self.log.add(advisor, "in_progress", cid)

    def follow_up(self, cid, advisor, new_record, outcome_note=None):
        """Re-score the student with fresh risk output; record before/after priority delta."""
        self._advisor(advisor); c = self._get(cid, {"approved", "in_progress"})
        r = normalise(new_record)
        if (r["student_id"], r["course_code"]) != (c["student_id"], c["course_code"]):
            raise InterventionError("follow-up record is for a different student/course")
        c["priority_after"] = r["final_risk"]
        c["delta"] = round(r["final_risk"] - c["priority_before"], 4)
        c["verdict"] = "improved" if c["delta"] < -0.02 else "worse" if c["delta"] > 0.02 else "unchanged"
        if outcome_note: c["notes"].append(outcome_note)
        self.log.add(advisor, "follow_up_check", cid, before=c["priority_before"], after=c["priority_after"],
                     delta=c["delta"], verdict=c["verdict"], band_after=r["band"])
        if c["verdict"] == "improved" and r["band"] != "high":
            c["close_suggestion"] = CLOSE_RULE["action"]
            self.log.add("system", "close_suggested", cid, rule=CLOSE_RULE["id"])
        return c

    def close(self, cid, advisor, outcome):
        self._advisor(advisor); c = self._get(cid, {"approved", "in_progress"})
        if not outcome or not str(outcome).strip():
            raise InterventionError("an outcome is required to close a case")
        if c["delta"] is None:
            raise InterventionError("run a follow-up check before closing")
        c["status"] = "done"; self.log.add(advisor, "done", cid, outcome=str(outcome).strip())

    def overdue(self):
        today = self.clock().date().isoformat()
        return [c["id"] for c in self.cases.values()
                if c["status"] in ("approved", "in_progress") and c["delta"] is None and c["followup_due"] < today]

    def outcomes(self):
        d = [c for c in self.cases.values() if c["delta"] is not None]
        return {"checked": len(d), "improved": sum(c["verdict"] == "improved" for c in d)}
