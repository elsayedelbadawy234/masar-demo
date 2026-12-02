"""Masar adapter: risk-side record (score_students.py row) -> interventions input contract.

Design rule: only emit a driver key when the risk side measured something that
honestly means it. Missing key = "unknown" (rules use .get defaults, so the rule
simply does not fire). We never invent a value to make a rule fire.

Mapping (see MAPPING_REPORT.md):
  avg_score             -> drivers.avg_score_so_far        HONEST (same quantity, 0-100 scale)
  clicks_last_14d == 0  -> drivers.days_since_last_activity = 14   PROXY, LOWER BOUND (never fires R1 by itself)
  clicks_last_14d > 0   -> (omitted)                       no honest day count exists
  assessments_submitted -> drivers.assessments_late        NO EQUIVALENT, never mapped
  any other driver name -> not mapped (kept in risk_drivers for display only)
"""

INACTIVE_PROXY_DAYS = 14  # LOWER BOUND: 0 clicks in the last 14 days proves at least 14 days of inactivity, not more.
# R1 fires on > 14, so this proxy alone never triggers R1: it only counts when a real day count is supplied.
import math

def _finite(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None

def _drivers_from_risk(rec):
    """Return (drivers_for_interventions, mapping_notes, raw_risk_drivers)."""
    out, notes, raw = {}, [], []
    for k in (1, 2, 3):
        name = rec.get(f"driver{k}")
        if name is None:
            continue
        val = rec.get(f"driver{k}_value")
        raw.append({"name": name, "value": val, "shap": rec.get(f"driver{k}_shap"),
                    "direction": rec.get(f"driver{k}_direction")})
        if name == "avg_score":
            v = _finite(val)
            if v is None or not 0 <= v <= 100:
                notes.append("avg_score: missing or outside 0-100, not mapped")
            else:
                out["avg_score_so_far"] = v
                notes.append("avg_score -> avg_score_so_far (direct, honest)")
        elif name == "clicks_last_14d":
            v = _finite(val)
            if v is None or v < 0:
                notes.append("clicks_last_14d: missing or invalid, not mapped")
            elif v == 0:
                out["days_since_last_activity"] = INACTIVE_PROXY_DAYS
                notes.append("clicks_last_14d=0 -> days_since_last_activity=14 (PROXY, lower bound: at least 14 days, exact count unknown)")
            else:
                notes.append("clicks_last_14d>0: student was active, days_since_last_activity left unknown (omitted)")
        elif name == "assessments_submitted":
            notes.append("assessments_submitted: no honest equivalent of assessments_late, omitted")
        else:
            notes.append(f"{name}: no interventions equivalent, omitted")
    return out, notes, raw

def to_intervention_record(rec, impact_engine=None):
    """rec: dict with id_student, code_module, probability, severity, priority (or final_risk), band,
    driver1..3 (+_value/_shap/_direction). impact_engine (optional) supplies reasons.offered_once_a_year."""
    for k in ("id_student", "code_module", "probability", "severity"):
        if k not in rec:
            raise ValueError(f"risk record missing '{k}'")
    p, s = _finite(rec["probability"]), _finite(rec["severity"])
    if p is None or s is None or not (0 <= p <= 1 and 0 <= s <= 1):
        raise ValueError("probability and severity must be finite numbers in [0, 1]")
    drivers, notes, raw = _drivers_from_risk(rec)
    out = {
        "student_id": str(rec["id_student"]),
        "course_code": rec["code_module"],
        "presentation": rec.get("code_presentation"),
        "probability": float(rec["probability"]),
        "severity": float(rec["severity"]),
        "final_risk": float(rec.get("final_risk", rec.get("priority", float(rec["probability"]) * float(rec["severity"])))),
        "band": rec.get("band"),
        "drivers": drivers,
        "reasons": {},
        "risk_drivers": raw,          # extra keys are ignored by the interventions rules; for UI display
        "mapping_notes": notes,
    }
    if impact_engine is not None:
        _, reasons = impact_engine.severity(rec["code_module"])
        out["reasons"] = {"offered_once_a_year": reasons["offered_once_a_year"]}
    return out
