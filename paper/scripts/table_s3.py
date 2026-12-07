"""Supplementary Table S3."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from scipy.stats import t as tdist

_HERE = Path(__file__).resolve().parent
_PROD = _HERE.parent
sys.path.insert(0, str(_PROD))

from pipeline.dpi_pipeline import GAIT_META_XLSX, VISIT_ORDER, _chron_key

RESULTS_DIR = _PROD / "results"
META_CSV = RESULTS_DIR / "all_dpi_scores_with_metadata.csv"
OUT_DIR = RESULTS_DIR
CHRON = True
MAIN_ONLY = True
from pipeline.paths import BEAT_UPDRS3_XLSM
OUT_CSV = OUT_DIR / "stage_dat_dpi_updrs_summary.csv"

STAGE_ORDER = ["HC", "NSD 0", "NSD 2a", "NSD 2b", "PD"]


def stage_of(group, nsd):
    if group == "Healthy":
        return "HC"
    if group == "Sick":
        return "PD"
    if group == "Prodromal":
        if np.isclose(nsd, 0.0):
            return "NSD 0"
        if np.isclose(nsd, 2.1):
            return "NSD 2a"
        if np.isclose(nsd, 2.2):
            return "NSD 2b"
    return "Other"


def first_recordings() -> pd.DataFrame:
    df = pd.read_csv(META_CSV)
    df["visit_num"] = pd.to_numeric(df["visit_num"], errors="coerce").fillna(999)
    df["NSD_STAGE_f"] = pd.to_numeric(df["NSD_STAGE"], errors="coerce")
    df["_ord"] = _chron_key(df) if CHRON else df["visit_num"]
    fv = (df.sort_values(["SubjectID", "_ord"])
            .drop_duplicates("SubjectID", keep="first"))
    fv["stage"] = fv.apply(lambda r: stage_of(r["Group"], r["NSD_STAGE_f"]),
                           axis=1)
    return fv


def baseline_dat() -> pd.Series:
    gm = pd.read_excel(GAIT_META_XLSX,
                       usecols=["PATNO", "EVENT_ID",
                                "DATSCAN_PUTAMEN_L", "DATSCAN_PUTAMEN_R"])
    gm["_vn"] = pd.to_numeric(
        gm["EVENT_ID"].astype(str).str.lower().str.strip().map(VISIT_ORDER),
        errors="coerce")
    gm["dat"] = gm[["DATSCAN_PUTAMEN_L", "DATSCAN_PUTAMEN_R"]] \
        .apply(pd.to_numeric, errors="coerce").mean(axis=1)
    gm = gm.dropna(subset=["dat"]).sort_values(["PATNO", "_vn"])
    return gm.drop_duplicates("PATNO", keep="first").set_index("PATNO")["dat"]


def beat_updrs3() -> pd.Series:
    df = pd.read_excel(BEAT_UPDRS3_XLSM)
    df["subject id"] = pd.to_numeric(df["subject id"], errors="coerce")
    bl = df[(pd.to_numeric(df["visit number"], errors="coerce") == 1) |
            (df["Study type"].astype(str).str.lower().str.startswith("cross"))]
    bl = bl.drop_duplicates("subject id", keep="first")
    return bl.set_index("subject id")["TOTAL_MDS_UPDRS_PART_3"]


def main() -> None:
    fv = first_recordings()
    if MAIN_ONLY:
        fv = fv[fv["stage"] != "Other"].copy()
    sid_num = pd.to_numeric(fv["SubjectID"], errors="coerce")

    is_ppmi = fv["source"] == "PPMI_Run10"
    fv["DaT"] = np.where(is_ppmi, sid_num.map(baseline_dat()), np.nan)

    fv["UPDRS3"] = pd.to_numeric(fv["UPDRS_III"], errors="coerce")
    is_beat = fv["source"] == "BeAT"
    beat_fill = sid_num.map(beat_updrs3())
    fv.loc[is_beat & fv["UPDRS3"].isna(), "UPDRS3"] = \
        beat_fill[is_beat & fv["UPDRS3"].isna()]

    rows = []
    for st in STAGE_ORDER:
        sub = fv[fv["stage"] == st]
        row = {"stage": st, "n_subjects": len(sub)}
        for col, label in [("DaT", "DaT putamen SBR"), ("DPI", "DPI"),
                           ("UPDRS3", "UPDRS-III")]:
            v = pd.to_numeric(sub[col], errors="coerce").dropna()
            row[f"{label} n"] = len(v)
            row[f"{label} mean"] = v.mean() if len(v) else np.nan
            row[f"{label} median"] = v.median() if len(v) else np.nan
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}\n")
    with pd.option_context("display.width", 200, "display.float_format",
                           lambda x: f"{x:.2f}"):
        print(out.to_string(index=False))

    for meas, out_name in [("DPI", "stage_dpi_dat_correlation.csv"),
                           ("UPDRS3", "stage_updrs_dat_correlation.csv")]:
        both = fv.dropna(subset=["DaT", meas])
        corr_rows = []
        prodromal = both[both["stage"].isin(["NSD 0", "NSD 2a", "NSD 2b"])]
        for label, sub in ([("All", both), ("Prodromal pooled", prodromal)] +
                           [(st, both[both["stage"] == st])
                            for st in STAGE_ORDER]):
            if len(sub) < 3:
                corr_rows.append({"scope": label, "n": len(sub)})
                continue
            pr, pp = pearsonr(sub["DaT"], sub[meas])
            sr, sp = spearmanr(sub["DaT"], sub[meas])
            corr_rows.append({"scope": label, "n": len(sub),
                              "pearson_r": pr, "pearson_p": pp,
                              "spearman_rho": sr, "spearman_p": sp})
        def _stage_adjusted(frame, label):
            if len(frame) <= 10:
                return None
            X = pd.get_dummies(frame["stage"], drop_first=True).astype(float).values
            X = np.column_stack([np.ones(len(frame)), X])
            k = X.shape[1] - 1

            def _partial(y, x):
                ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
                rx = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
                r, _ = pearsonr(ry, rx)
                dfree = len(y) - 2 - k
                tstat = r * np.sqrt(dfree / (1 - r ** 2))
                return r, 2 * tdist.sf(abs(tstat), dfree)

            y = frame[meas].values.astype(float)
            x = frame["DaT"].values.astype(float)
            r_p, p_p = _partial(y, x)
            r_s, p_s = _partial(pd.Series(y).rank().values,
                                pd.Series(x).rank().values)
            return {"scope": label, "n": len(frame),
                    "pearson_r": r_p, "pearson_p": p_p,
                    "spearman_rho": r_s, "spearman_p": p_s}

        row = _stage_adjusted(both, "All (stage-adjusted)")
        if row: corr_rows.insert(1, row)
        row = _stage_adjusted(prodromal, "Prodromal (stage-adjusted)")
        if row: corr_rows.insert(3, row)
        corr = pd.DataFrame(corr_rows)
        corr.to_csv(OUT_DIR / out_name, index=False)
        print(f"\n{meas} vs DaT putamen SBR (first recording, subjects with both):")
        with pd.option_context("display.width", 200, "display.float_format",
                               lambda x: f"{x:.4f}"):
            print(corr.to_string(index=False))

    hc = fv.loc[fv["stage"] == "HC", "DaT"].dropna()
    test_rows = []
    for st in STAGE_ORDER[1:]:
        v = fv.loc[fv["stage"] == st, "DaT"].dropna()
        p = (float(mannwhitneyu(v, hc, alternative="two-sided").pvalue)
             if len(v) >= 3 and len(hc) >= 3 else np.nan)
        test_rows.append({"stage": st, "n_stage": len(v), "n_HC": len(hc),
                          "median_stage": v.median(), "median_HC": hc.median(),
                          "mannwhitney_p": p})
    tests = pd.DataFrame(test_rows)
    tests.to_csv(OUT_DIR / "stage_dat_vs_hc_tests.csv", index=False)
    print("\nDaT putamen SBR vs HC (Mann-Whitney two-sided):")
    with pd.option_context("display.width", 200, "display.float_format",
                           lambda x: f"{x:.4f}"):
        print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
