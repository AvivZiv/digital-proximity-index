"""Per-recording DPI export."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_PROD = _HERE.parent
sys.path.insert(0, str(_PROD))

from pipeline.dpi_pipeline import (
    BEAT_AXIVITY_XLSX, PPMI_AXIVITY_XLSX, VISIT_ORDER,
)

RESULTS_DIR = _PROD / "results"


def _load_axivity(path: Path, source: str):
    df = pd.read_excel(path)
    meta_keep = ["SubjectID", "Visit", "Visit_Num", "Sex", "Age", "Cohort",
                 "StartTime", "StopTime", "NumberofDays",
                 "ValidDays6HR", "ValidDays12HR",
                 "NonWearDetected", "UpSideDownDetected",
                 "Site", "DeviceID", "SessionID",
                 "NSD", "NSD_STAGE"]
    for c in meta_keep:
        if c not in df.columns: df[c] = np.nan
    df = df[meta_keep].copy()
    df["source"] = source
    df["SubjectID"] = pd.to_numeric(df["SubjectID"], errors="coerce")
    return df


def main():
    print("Loading per-visit DPI scores from the model ...")
    dpi = pd.read_csv(RESULTS_DIR / "dpi_per_visit.csv")
    dpi["SubjectID"] = pd.to_numeric(dpi["SubjectID"], errors="coerce")
    dpi["visit_num"] = pd.to_numeric(dpi["visit_num"], errors="coerce")

    print("Loading PPMI + BeAT axivity meta (StartTime, NumberofDays, etc.) ...")
    ppmi = _load_axivity(PPMI_AXIVITY_XLSX, "PPMI_Run10")
    beat = _load_axivity(BEAT_AXIVITY_XLSX, "BeAT")
    axiv = pd.concat([ppmi, beat], ignore_index=True)

    dpi["_visit_norm"] = dpi["Visit"].astype(str).str.lower().str.strip()
    axiv["_visit_norm"] = axiv["Visit"].astype(str).str.lower().str.strip()
    ax_cols = axiv.drop(columns=["Cohort", "NSD", "NSD_STAGE", "Age", "Sex"], errors="ignore")
    has_vn = dpi["Visit_Num"].notna() if "Visit_Num" in dpi.columns else pd.Series(False, index=dpi.index)
    m_vn = dpi[has_vn].merge(ax_cols[ax_cols["Visit_Num"].notna()].drop(columns=["_visit_norm"]),
                             on=["SubjectID", "Visit_Num"], how="left", suffixes=("", "_ax"))
    m_lbl = dpi[~has_vn].drop(columns=["Visit_Num"], errors="ignore").merge(
        ax_cols[ax_cols["Visit_Num"].isna()].drop(columns=["Visit_Num"]),
        on=["SubjectID", "_visit_norm"], how="left", suffixes=("", "_ax"))
    merged = pd.concat([m_vn, m_lbl], ignore_index=True)
    assert len(merged) == len(dpi), f"visit join changed row count {len(dpi)} -> {len(merged)}"
    merged.drop(columns=["_visit_norm", "Visit_ax"], inplace=True, errors="ignore")

    merged = merged.sort_values(["SubjectID", "visit_num", "Visit_Num"])
    merged["visit_ordinal"] = merged.groupby("SubjectID").cumcount() + 1

    out_cols = ["SubjectID", "source", "Group", "NSD_STAGE", "Visit",
                "visit_num", "Visit_Num", "visit_ordinal", "DPI",
                "Age", "Sex", "StartTime", "StopTime", "NumberofDays",
                "ValidDays6HR", "ValidDays12HR",
                "NonWearDetected", "UpSideDownDetected",
                "Site", "DeviceID", "SessionID", "pct_missing"]
    for c in out_cols:
        if c not in merged.columns: merged[c] = np.nan

    final = merged[out_cols].copy()
    final = final.sort_values(["source", "SubjectID", "visit_ordinal"])
    out = RESULTS_DIR / "all_dpi_scores.csv"
    final.to_csv(out, index=False)

    print(f"\nWrote {out}")
    print(f"  Total rows: {len(final)}")
    print(f"  Unique subjects: {final['SubjectID'].nunique()}")
    print("\nRow counts by source × group:")
    print(final.groupby(["source", "Group"], dropna=False).size().reset_index(name="rows").to_string(index=False))
    vc = final.groupby("SubjectID").size()
    print("\nVisits-per-subject distribution:")
    print(vc.value_counts().sort_index())


if __name__ == "__main__":
    main()
