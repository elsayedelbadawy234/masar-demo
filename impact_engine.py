"""Masar academic-impact engine (rule-based).
final_risk = failure_probability x severity
severity = min(1, 0.40*prereq_blocking + 0.30*once_a_year + 0.30*final_year)
prereq_blocking = min(1, blocked_courses / 3)
Weights, bands and the study plan live in study_plan.json, not in code.
"""
import json
from pathlib import Path

DEFAULT_WEIGHTS = {"prerequisite": 0.40, "once_a_year": 0.30, "final_year": 0.30, "blocked_cap": 3}
DEFAULT_BANDS = {"moderate_from": 0.25, "high_from": 0.50}
ACTIONS = {
    "low": "Monitor.",
    "moderate": "Watch this student and plan a check-in this week.",
    "high": "Act this week: meet the student and explain the cost of failing this course.",
}


class ImpactEngine:
    def __init__(self, plan):
        codes = [c["code"] for c in plan["courses"]]
        dup = sorted({c for c in codes if codes.count(c) > 1})
        if dup:
            raise ValueError(f"duplicate course codes in study plan: {dup}")
        self.courses = {c["code"]: c for c in plan["courses"]}
        for c in self.courses.values():
            missing = [p for p in c.get("prerequisites", []) if p not in self.courses]
            if missing:
                raise ValueError(f"course {c['code']} lists unknown prerequisites: {missing}")
        self.final_year = plan["year_of_study_for_final"]
        self.w = {**DEFAULT_WEIGHTS, **plan.get("weights", {})}
        self.bands = {**DEFAULT_BANDS, **plan.get("bands", {})}
        if self.w["blocked_cap"] <= 0:
            raise ValueError("weights.blocked_cap must be > 0")
        if not self.bands["moderate_from"] <= self.bands["high_from"]:
            raise ValueError("bands.moderate_from must be <= bands.high_from")

    @classmethod
    def from_file(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def blocked_courses(self, code):
        """Every course that cannot be taken until `code` is passed: direct dependents and the
        whole prerequisite chain behind them (CS101 -> CS201 -> CS301 blocks both)."""
        seen, stack = set(), [code]
        while stack:
            cur = stack.pop()
            for c in self.courses.values():
                if cur in c.get("prerequisites", []) and c["code"] not in seen:
                    seen.add(c["code"])
                    stack.append(c["code"])
        return sorted(seen)

    def band(self, final_risk):
        if final_risk > self.bands["high_from"]:
            return "high"
        if final_risk >= self.bands["moderate_from"]:
            return "moderate"
        return "low"

    def severity(self, code):
        if code not in self.courses:
            raise KeyError(f"unknown course: {code}")
        c = self.courses[code]
        blocked = self.blocked_courses(code)
        pb = min(1.0, len(blocked) / self.w["blocked_cap"])
        once = 1.0 if c.get("offered_once_a_year") else 0.0
        fin = 1.0 if c["year"] >= self.final_year else 0.0
        sev = min(1.0, self.w["prerequisite"] * pb + self.w["once_a_year"] * once + self.w["final_year"] * fin)
        return sev, {"blocked_courses": blocked, "offered_once_a_year": bool(once), "final_year": bool(fin)}

    def assess(self, course_code, probability):
        if not 0.0 <= probability <= 1.0:
            raise ValueError("probability must be in [0, 1]")
        sev, reasons = self.severity(course_code)
        fr = probability * sev
        b = self.band(fr)
        return {"course_code": course_code, "probability": round(probability, 4),
                "severity": round(sev, 4), "final_risk": round(fr, 4), "band": b,
                "reasons": reasons, "recommended_action": ACTIONS[b]}
