"""Masar adapter: risk-side record (score_students.py row) -> interventions input contract.

Design rule: only emit a driver key when the risk side measured something that
honestly means it. Missing key = "unknown" (rules use .get defaults, so the rule
simply does not fire). We never invent a value to make a rule fire.

Mapping (see MAPPING_REPORT.md):
  avg_score             -> drivers.avg_score_so_far        HONEST (same quantity, 0-100 scale)
  clicks_last_14d == 0  -> drivers.days_since_last_activity = 15   PROXY / PARTLY A GUESS
  clicks_last_14d > 0   -> (omitted)                       no honest day count exists
  assessments_submitted -> drivers.assessments_late        NO EQUIVALENT, never mapped
  any other driver name -> not mapped (kept in risk_drivers for display only)
"""

INACTIVE_PROXY_DAYS = 15  # R1 fires on > 14; 0 clicks in 14 days means >= 14, 15 is a conservative stand-in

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
            if val is None or val != val:
                notes.append("avg_score: value missing, not mapped")
            else:
                out["avg_score_so_far"] = float(val)
                notes.append("avg_score -> avg_score_so_far (direct, honest)")
        elif name == "clicks_last_14d":
            if val is not None and float(val) == 0:
                out["days_since_last_activity"] = INACTIVE_PROXY_DAYS
                notes.append("clicks_last_14d=0 -> days_since_last_activity=15 (PROXY, boundary is a guess)")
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
    drivers, notes, raw = _drivers_from_risk(rec)
    out = {
        "student_id": str(rec["id_student"]),
        "course_code": rec["code_module"],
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
