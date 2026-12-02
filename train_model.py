# Train the Masar demo risk model on OULAD (same recipe as masar_risk_model.py v2).
# Step 1: build dataset (fast, usecols + early filter). Step 2: train and save pkl.
import sys
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("/tmp/masar_app/data/oulad")
CUTOFF_DAYS = 60
TRAIN_YEAR, TEST_YEAR = "2013", "2014"
RANDOM_STATE = 42
KEY = ["code_module", "code_presentation", "id_student"]


def build_dataset() -> pd.DataFrame:
    info = pd.read_csv(DATA / "studentInfo.csv")
    info["target"] = info["final_result"].isin(["Fail", "Withdrawn"]).astype(int)

    reg = pd.read_csv(DATA / "studentRegistration.csv",
                      usecols=KEY + ["date_unregistration"])
    reg["date_unregistration"] = pd.to_numeric(reg["date_unregistration"], errors="coerce")
    early = reg[reg["date_unregistration"].notna() & (reg["date_unregistration"] <= CUTOFF_DAYS)]
    early_keys = early[KEY].drop_duplicates()
    info = info.merge(early_keys.assign(_drop=1), on=KEY, how="left")
    info = info[info["_drop"].isna()].drop(columns="_drop")

    # studentVle is ~10.6M rows; read in chunks and keep only date <= CUTOFF
    chunks = []
    for ch in pd.read_csv(DATA / "studentVle.csv",
                          usecols=KEY + ["id_site", "date", "sum_click"],
                          chunksize=2_000_000):
        ch = ch[ch["date"] <= CUTOFF_DAYS]
        if len(ch):
            chunks.append(ch)
    vle = pd.concat(chunks, ignore_index=True)
    del chunks
    vle_agg = vle.groupby(KEY).agg(
        total_clicks=("sum_click", "sum"),
        active_days=("date", "nunique"),
        vle_items_used=("id_site", "nunique"),
    ).reset_index()
    recent = (vle[vle["date"] > CUTOFF_DAYS - 14]
              .groupby(KEY)["sum_click"].sum().rename("clicks_last_14d").reset_index())
    del vle

    sa = pd.read_csv(DATA / "studentAssessment.csv")
    a = pd.read_csv(DATA / "assessments.csv")
    sa = sa.merge(a[["id_assessment", "code_module", "code_presentation", "date"]],
                  on="id_assessment", how="left")
    for c in ["date_submitted", "score", "date"]:
        sa[c] = pd.to_numeric(sa[c], errors="coerce")
    sa = sa[sa["date_submitted"] <= CUTOFF_DAYS]
    sa["is_late"] = (sa["date_submitted"] > sa["date"]).astype(int)
    ass = sa.groupby(KEY).agg(
        assessments_submitted=("id_assessment", "count"),
        avg_score=("score", "mean"),
        late_submissions=("is_late", "sum"),
    ).reset_index()

    cols = KEY + ["target", "highest_education", "age_band",
                  "num_of_prev_attempts", "studied_credits"]
    df = (info[cols].merge(vle_agg, on=KEY, how="left")
                    .merge(recent, on=KEY, how="left")
                    .merge(ass, on=KEY, how="left"))
    zero = ["total_clicks", "active_days", "vle_items_used", "clicks_last_14d",
            "assessments_submitted", "late_submissions"]
    df[zero] = df[zero].fillna(0)
    df = pd.get_dummies(df, columns=["highest_education", "age_band"])
    df.columns = [c.replace("<=", "le_").replace("<", "lt_").replace(">=", "ge_")
                  .replace(">", "gt_").replace("[", "").replace("]", "")
                  .replace(" ", "_") for c in df.columns]
    return df


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "build"
    if step == "build":
        df = build_dataset()
        df.to_pickle("/tmp/masar_app/dataset.pkl")
        print("saved dataset.pkl", df.shape)
        print(sorted(df.columns))
