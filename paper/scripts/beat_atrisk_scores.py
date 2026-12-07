"""Score BeaT at-risk relatives with the fitted model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_PROD = _HERE.parent
sys.path.insert(0, str(_PROD))

from pipeline.dpi_pipeline import (
    BEAT_AXIVITY_XLSX, DATA_DIR_DEFAULT, run_pipeline,
)

from pipeline.dpi_pipeline import BEAT_META_XLSX
from pipeline.paths import EXCLUDE_ATRISK
RESULTS_DIR = _PROD / "results"
OUT_CSV = RESULTS_DIR / "beat_atrisk_dpi_per_visit.csv"


def _verify_artifacts(artifacts):
    ref = json.loads((RESULTS_DIR / "model_artifacts.json").read_text())
    assert artifacts.rfe_selected == ref["rfe_selected_features"], "RFE feature list mismatch"
    assert np.allclose(artifacts.lr_coef, ref["lr_coef"], atol=1e-8), "LR coefficient mismatch"
    assert np.isclose(artifacts.lr_intercept, ref["lr_intercept"], atol=1e-8), "LR intercept mismatch"
    for k, v in ref["anchor"].items():
        assert np.isclose(getattr(artifacts, k), v, atol=1e-8), f"anchor {k} mismatch"
    print("  Verified: refit matches results/model_artifacts.json "
          f"({len(artifacts.rfe_selected)} features, anchors OK)")


def _fill_age_from_metadata(sub: pd.DataFrame, median_age: float) -> pd.Series:
    meta = pd.read_excel(BEAT_META_XLSX, usecols=["subject id", "visit date", "AGE"])
    meta["visit date"] = pd.to_datetime(meta["visit date"], errors="coerce")
    meta["AGE"] = pd.to_numeric(meta["AGE"], errors="coerce")
    meta = meta.dropna(subset=["visit date", "AGE"])

    age = pd.to_numeric(sub["Age"], errors="coerce").copy()
    start = pd.to_datetime(sub["StartTime"], errors="coerce")
    n_meta = n_median = 0
    for i in sub.index[age.isna()]:
        rows = meta[meta["subject id"] == sub.at[i, "SubjectID"]]
        if len(rows) and pd.notna(start.at[i]):
            gap_days = (start.at[i] - rows["visit date"]).dt.days
            j = gap_days.abs().idxmin()
            age.at[i] = rows.at[j, "AGE"] + gap_days.at[j] / 365.25
            n_meta += 1
        else:
            age.at[i] = median_age
            n_median += 1
    print(f"  Age fill: {n_meta} from metadata, {n_median} set to median_age={median_age}")
    return age


def main():
    print("Running production pipeline (in-memory refit) ...")
    artifacts, res = run_pipeline()
    _verify_artifacts(artifacts)
    d = res["d"]

    print("Selecting BeAT at-risk (1st-*) visits ...")
    ax = pd.read_excel(BEAT_AXIVITY_XLSX)
    groups = (pd.read_excel(BEAT_META_XLSX, usecols=["subject id", "group"])
                .dropna().drop_duplicates("subject id"))
    ax = ax.merge(groups, left_on="SubjectID", right_on="subject id", how="left")
    sub = ax[ax["group"].astype(str).str.startswith("1st")].copy()
    sub["StartTime"] = pd.to_datetime(sub["StartTime"], errors="coerce")
    sub = sub.sort_values(["SubjectID", "StartTime"]).reset_index(drop=True)
    print(f"  {len(sub)} visits / {sub['SubjectID'].nunique()} subjects "
          f"({sub.groupby('group')['SubjectID'].nunique().to_dict()})")

    features = list(d["numeric_features"])
    ages_f = _fill_age_from_metadata(sub, artifacts.median_age).values.astype(float)
    n = len(sub)
    mat = np.zeros((n, len(features)), dtype=float)
    for j, f in enumerate(features):
        v = pd.to_numeric(sub[f], errors="coerce").values.astype(float) \
            if f in sub.columns else np.full(n, np.nan)
        v = np.where(np.isfinite(v), v, artifacts.impute_medians.get(f, 0.0))
        m = artifacts.age_models[f]
        mat[:, j] = v - (m["slope"] * ages_f + m["intercept"])
    scaled = d["scaler"].transform(mat)
    score = scaled[:, artifacts.rfe_idx] @ artifacts.lr_coef + artifacts.lr_intercept
    sub["DPI"] = res["to_dpi"](score)
    sub["Age_used"] = ages_f
    sub["visit_ordinal"] = sub.groupby("SubjectID").cumcount() + 1
    sub["excluded"] = sub["SubjectID"].isin(EXCLUDE_ATRISK)

    out_cols = ["SubjectID", "group", "visit_ordinal", "Visit", "StartTime",
                "DPI", "Age_used", "Sex", "NumberofDays", "ValidDays6HR",
                "ValidDays12HR", "QC_DuplicateSubjectVisit", "excluded"]
    out = sub[[c for c in out_cols if c in sub.columns]]
    out.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}  ({len(out)} rows)")

    print("\nBaseline (first visit per subject) DPI by group:")
    base = out.drop_duplicates("SubjectID")
    print(base.groupby("group")["DPI"].agg(n="size", mean="mean", median="median",
                                           std="std").round(2).to_string())


if __name__ == "__main__":
    main()
