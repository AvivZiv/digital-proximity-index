"""Per-recording DPI export with clinical metadata."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_PROD = _HERE.parent
sys.path.insert(0, str(_PROD))
from pipeline.dpi_pipeline import GAIT_META_XLSX, BEAT_META_XLSX

RESULTS_DIR = _PROD / "results"
DATE_WINDOW_DAYS = 183


def load_ppmi_meta():
    cols = ["PATNO", "EVENT_ID", "visit_date",
            "updrs1_score", "updrs2_score", "updrs3_score", "updrs_totscore",
            "moca", "rem", "upsit",
            "DATSCAN_PUTAMEN_L", "DATSCAN_PUTAMEN_R",
            "EDUCYRS"]
    df = pd.read_excel(GAIT_META_XLSX, usecols=lambda c: c in cols)
    df["vd"] = pd.to_datetime(df["visit_date"], errors="coerce")
    df["DAT_putamen"] = df[["DATSCAN_PUTAMEN_L", "DATSCAN_PUTAMEN_R"]].mean(axis=1)
    return df


def load_beat_meta():
    df = pd.read_excel(BEAT_META_XLSX)
    df = df.dropna(subset=["subject id"]).copy()
    df["subject id"] = pd.to_numeric(df["subject id"], errors="coerce")
    df["year number"] = pd.to_numeric(df["year number"], errors="coerce")
    out = pd.DataFrame({
        "sid":           df["subject id"].astype("Int64"),
        "year":          df["year number"].astype("Int64"),
        "AGE":           pd.to_numeric(df["AGE"], errors="coerce"),
        "updrs_total":   pd.to_numeric(df.get("MDS-UPDRS Total"), errors="coerce"),
        "moca":          pd.to_numeric(df.get("MocaTotal"), errors="coerce"),
        "rbdq":          pd.to_numeric(df.get("RBDQTotal"), errors="coerce"),
        "educyrs":       df.get("YearsofEducation"),
    })
    BUCKET = {"1-8 years (elementary school)": 4.5,
              "9-12 years (high school)":      10.5,
              "13-16 years (academic)":        14.5,
              "17-20+ years (MD, PhD)":        18.5}
    out["educyrs"] = out["educyrs"].map(lambda v: BUCKET.get(v, pd.to_numeric(v, errors="coerce")))
    return out


def main():
    dpi = pd.read_csv(RESULTS_DIR / "all_dpi_scores.csv")
    dpi["StartTime"] = pd.to_datetime(dpi["StartTime"], errors="coerce")
    dpi["SubjectID_int"] = pd.to_numeric(dpi["SubjectID"], errors="coerce").astype("Int64")
    dpi["source_split"] = np.where(dpi["SubjectID_int"] >= 1000, "PPMI", "BeAT")
    n = len(dpi)
    print(f"Loaded {n} DPI rows; PPMI: {(dpi['source_split']=='PPMI').sum()}, "
          f"BeAT: {(dpi['source_split']=='BeAT').sum()}")

    ppmi_meta = load_ppmi_meta()
    ppmi_meta = ppmi_meta.dropna(subset=["vd"]).sort_values(["PATNO", "vd"])
    ppmi_by = {int(p): g for p, g in ppmi_meta.groupby("PATNO")}

    PPMI_FIELDS = ["updrs1_score", "updrs2_score", "updrs3_score", "updrs_totscore",
                   "moca", "rem", "upsit", "DAT_putamen", "EDUCYRS"]
    out_vals = {f: [np.nan]*n for f in PPMI_FIELDS}

    def nearest_ppmi(patno, axivity_time, field):
        g = ppmi_by.get(int(patno))
        if g is None: return np.nan
        sub = g.dropna(subset=[field])
        if len(sub) == 0: return np.nan
        diffs = (sub["vd"] - axivity_time).abs()
        idx = diffs.idxmin()
        if diffs.loc[idx] > pd.Timedelta(days=DATE_WINDOW_DAYS):
            return np.nan
        return float(sub.loc[idx, field])

    beat_meta = load_beat_meta()
    beat_by = {int(p): g for p, g in beat_meta.groupby("sid")}

    BEAT_FIELDS = {"updrs_totscore": "updrs_total",
                   "moca":           "moca",
                   "rem":            "rbdq",
                   "EDUCYRS":        "educyrs"}

    def nearest_beat(sid, visit_num, our_field):
        g = beat_by.get(int(sid))
        if g is None or pd.isna(visit_num): return np.nan
        beat_col = BEAT_FIELDS.get(our_field)
        if beat_col is None: return np.nan
        sub = g.dropna(subset=[beat_col])
        if len(sub) == 0: return np.nan
        target = int(visit_num)
        m = sub[sub["year"] == target]
        if len(m) == 1: return float(m[beat_col].iloc[0])
        diffs = (sub["year"] - target).abs()
        idx = diffs.idxmin()
        if diffs.loc[idx] > 1: return np.nan
        return float(sub.loc[idx, beat_col])

    for i, row in dpi.iterrows():
        sid = row["SubjectID_int"]; t = row["StartTime"]
        if pd.isna(sid) or pd.isna(t): continue
        if row["source_split"] == "PPMI":
            for f in PPMI_FIELDS:
                out_vals[f][i] = nearest_ppmi(int(sid), t, f)
        else:
            for our in ("updrs_totscore", "moca", "rem", "EDUCYRS"):
                out_vals[our][i] = nearest_beat(int(sid), row.get("visit_num"), our)

    for f in PPMI_FIELDS:
        dpi[f] = out_vals[f]

    dpi = dpi.rename(columns={
        "updrs1_score":   "UPDRS_I",
        "updrs2_score":   "UPDRS_II",
        "updrs3_score":   "UPDRS_III",
        "updrs_totscore": "UPDRS_Total",
        "moca":           "MoCA",
        "rem":            "RBDQ",
        "upsit":          "UPSIT",
        "DAT_putamen":    "DAT_putamen_SBR",
        "EDUCYRS":        "Education_yrs",
    })

    keep_cols = (
        ["SubjectID", "source", "Group", "NSD_STAGE",
         "Visit", "visit_num", "Visit_Num", "visit_ordinal", "DPI",
         "Age", "Sex", "Education_yrs", "StartTime", "StopTime"]
        + ["UPDRS_I", "UPDRS_II", "UPDRS_III", "UPDRS_Total",
           "MoCA", "RBDQ", "UPSIT", "DAT_putamen_SBR"]
        + ["NumberofDays", "ValidDays6HR", "ValidDays12HR",
           "NonWearDetected", "UpSideDownDetected",
           "Site", "DeviceID", "SessionID", "pct_missing"]
    )
    keep_cols = [c for c in keep_cols if c in dpi.columns]
    out = dpi[keep_cols]
    out_path = RESULTS_DIR / "all_dpi_scores_with_metadata.csv"
    out.to_csv(out_path, index=False)
    print(f"\nwrote {out_path}")
    print(f"  rows: {len(out)}  cols: {len(out.columns)}")
    print()
    print("Coverage on the metadata columns (non-null counts):")
    for f in ["UPDRS_I","UPDRS_II","UPDRS_III","UPDRS_Total",
              "MoCA","RBDQ","UPSIT","DAT_putamen_SBR","Education_yrs"]:
        if f in out.columns:
            n_p = out.loc[out["source"].str.startswith("PPMI", na=False), f].notna().sum()
            n_b = out.loc[out["source"]=="BeAT", f].notna().sum()
            print(f"  {f:18s}  PPMI: {n_p:>3d}/{(out['source'].str.startswith('PPMI', na=False)).sum():>3d}   "
                  f"BeAT: {n_b:>3d}/{(out['source']=='BeAT').sum():>3d}")


if __name__ == "__main__":
    main()
