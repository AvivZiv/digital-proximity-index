"""Table 1."""
from __future__ import annotations

import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kruskal, fisher_exact, chi2_contingency

warnings.filterwarnings("ignore")

_HERE = Path(__file__).resolve().parent
_PROD = _HERE.parent
sys.path.insert(0, str(_PROD))

from pipeline.dpi_pipeline import (
    BEAT_AXIVITY_XLSX, GAIT_META_XLSX, PPMI_AXIVITY_XLSX, VISIT_ORDER, _chron_key,
)

RESULTS_DIR = _PROD / "results"
from pipeline.paths import BEAT_META_XLSX, BEAT_UPDRS3_XLSM

STAGE_ORDER_5 = ["HC", "NSD0", "NSD2a", "NSD2b", "PD"]
STAGE_LABEL_5 = {"HC": "HC", "NSD0": "Non-NSD", "NSD2a": "NSD 2a",
                 "NSD2b": "NSD 2b", "PD": "PD"}
STAGE_ORDER_3 = ["HC", "Prodromal", "PD"]


def stage_of(group, nsd):
    if group == "Healthy": return "HC"
    if group == "Sick":    return "PD"
    if group == "Prodromal":
        if np.isclose(nsd, 0.0): return "NSD0"
        if np.isclose(nsd, 2.1): return "NSD2a"
        if np.isclose(nsd, 2.2): return "NSD2b"
    return "Other"


def first_visit_cohort():
    df = pd.read_csv(RESULTS_DIR / "dpi_per_visit.csv")
    df["visit_num"] = pd.to_numeric(df["visit_num"], errors="coerce").fillna(999)
    df["NSD_STAGE_f"] = pd.to_numeric(df.get("NSD_STAGE"), errors="coerce")
    df["_ord"] = _chron_key(df)
    fv = (df.sort_values(["SubjectID", "_ord"])
            .drop_duplicates("SubjectID", keep="first"))
    fv["SubjectID"] = pd.to_numeric(fv["SubjectID"], errors="coerce")
    fv["stage5"] = fv.apply(lambda r: stage_of(r["Group"], r["NSD_STAGE_f"]), axis=1)
    fv["stage3"] = fv["Group"].map({"Healthy": "HC", "Prodromal": "Prodromal", "Sick": "PD"})
    fv["SubjectID_int"] = pd.to_numeric(fv["SubjectID"], errors="coerce")
    fv["source"] = np.where(fv["SubjectID_int"] >= 1000, "PPMI", "BeAT")
    return fv[["SubjectID", "SubjectID_int", "stage5", "stage3", "source"]]


def load_axivity_age_sex():
    rows = []
    for src, path in (("PPMI", PPMI_AXIVITY_XLSX), ("BeAT", BEAT_AXIVITY_XLSX)):
        df = pd.read_excel(path)
        df = df.dropna(subset=["Cohort"]).copy()
        df["Cohort"] = df["Cohort"].astype(int)
        df["visit_num"] = df["Visit"].map(VISIT_ORDER).fillna(999)
        df["_ord"] = _chron_key(df)
        fv = (df.sort_values(["SubjectID", "_ord"])
                .drop_duplicates("SubjectID", keep="first"))
        rows.append(fv[["SubjectID", "Age", "Sex"]])
    out = pd.concat(rows, ignore_index=True)
    out["SubjectID"] = pd.to_numeric(out["SubjectID"], errors="coerce")
    out["Age"] = pd.to_numeric(out["Age"], errors="coerce")
    def _norm_sex(v):
        s = str(v).strip().upper()
        if s in ("F", "FEMALE", "0", "0.0"):
            return 0
        if s in ("M", "MALE", "1", "1.0"):
            return 1
        return np.nan
    out["Sex"] = out["Sex"].map(_norm_sex)
    return out


def load_gait_meta():
    keep = ["PATNO", "EVENT_ID", "EDUCYRS", "moca", "updrs_totscore",
            "updrs1_score", "updrs2_score", "updrs3_score",
            "upsit", "rem", "duration_yrs",
            "DATSCAN_PUTAMEN_L", "DATSCAN_PUTAMEN_R"]
    df = pd.read_excel(GAIT_META_XLSX, usecols=lambda c: c in keep)
    df["EVENT_ID_lc"] = df["EVENT_ID"].astype(str).str.lower().str.strip()
    df["_vn"] = pd.to_numeric(df["EVENT_ID_lc"].map(VISIT_ORDER), errors="coerce")
    df = df.sort_values(["PATNO", "_vn"])
    df["DAT_putamen"] = df[["DATSCAN_PUTAMEN_L", "DATSCAN_PUTAMEN_R"]].mean(axis=1)

    variables = ["EDUCYRS", "moca", "updrs_totscore",
                 "updrs1_score", "updrs2_score", "updrs3_score",
                 "upsit", "rem", "duration_yrs", "DAT_putamen"]
    out = pd.DataFrame({"SubjectID": pd.to_numeric(df["PATNO"], errors="coerce").unique()})
    out = out.dropna(subset=["SubjectID"]).reset_index(drop=True)
    for v in variables:
        if v not in df.columns: continue
        first_non_null = (df[df[v].notna()]
                          .drop_duplicates("PATNO", keep="first")
                          [["PATNO", v]]
                          .rename(columns={"PATNO": "SubjectID"}))
        first_non_null["SubjectID"] = pd.to_numeric(first_non_null["SubjectID"],
                                                     errors="coerce")
        out = out.merge(first_non_null, on="SubjectID", how="left")
    return out


EDU_BUCKET_MIDPOINT = {
    "1-8 years (elementary school)": 4.5,
    "9-12 years (high school)":      10.5,
    "13-16 years (academic)":        14.5,
    "17-20+ years (MD, PhD)":        18.5,
}


def load_beat_updrs3():
    df = pd.read_excel(BEAT_UPDRS3_XLSM)
    df["subject id"] = pd.to_numeric(df["subject id"], errors="coerce")
    df["visit number"] = pd.to_numeric(df["visit number"], errors="coerce")
    bl = df[(df["visit number"] == 1) |
            (df["Study type"].astype(str).str.lower().str.startswith("cross"))]
    bl = bl.drop_duplicates("subject id", keep="first")
    return bl[["subject id", "TOTAL_MDS_UPDRS_PART_3"]].rename(
        columns={"subject id": "SubjectID",
                 "TOTAL_MDS_UPDRS_PART_3": "updrs3_score_beat"})


def load_beat_meta():
    df = pd.read_excel(BEAT_META_XLSX)
    df = df.dropna(subset=["subject id"]).copy()
    df["subject id"] = pd.to_numeric(df["subject id"], errors="coerce")
    df["year number"] = pd.to_numeric(df["year number"], errors="coerce")
    fv = (df.sort_values(["subject id", "year number"])
            .drop_duplicates("subject id", keep="first"))
    fv["EDUCYRS_beat"] = fv["YearsofEducation"].map(
        lambda v: EDU_BUCKET_MIDPOINT.get(v, pd.to_numeric(v, errors="coerce")))
    fv["updrs_totscore_beat"] = pd.to_numeric(fv["MDS-UPDRS Total"], errors="coerce")
    fv["moca_beat"]           = pd.to_numeric(fv["MocaTotal"], errors="coerce")
    fv["rem_beat"]            = pd.to_numeric(fv["RBDQTotal"], errors="coerce")
    fv["duration_yrs_beat"] = (pd.to_numeric(fv["AGE"], errors="coerce")
                               - pd.to_numeric(fv["AgeDiagnosedPD"], errors="coerce"))
    fv = fv.rename(columns={"subject id": "SubjectID"})
    return fv[["SubjectID", "EDUCYRS_beat", "updrs_totscore_beat",
               "moca_beat", "rem_beat", "duration_yrs_beat"]]


def _coalesce(df, primary, secondary, target=None):
    target = target or primary
    df[target] = pd.to_numeric(df[primary], errors="coerce").combine_first(
        pd.to_numeric(df[secondary], errors="coerce"))
    return df


def fmt_iqr(x):
    x = pd.to_numeric(x, errors="coerce").dropna()
    if len(x) == 0: return "—"
    med = float(np.median(x))
    q1, q3 = float(np.percentile(x, 25)), float(np.percentile(x, 75))
    return f"{med:.1f} [{q1:.1f}, {q3:.1f}]"


def cont_row_value(series, n_total):
    x = pd.to_numeric(series, errors="coerce").dropna()
    if len(x) == 0: return "—"
    base = fmt_iqr(x)
    return base if len(x) == n_total else f"{base} (n={len(x)})"


def kw_pvalue(groups):
    samples = [pd.to_numeric(g, errors="coerce").dropna().values for g in groups]
    samples = [s for s in samples if len(s) >= 3]
    if len(samples) < 2: return np.nan
    try: return float(kruskal(*samples).pvalue)
    except Exception: return np.nan


def fisher_or_chi2(counts):
    tab = []
    for n_pos, n_tot in counts:
        if n_tot is None or n_tot == 0: continue
        tab.append([int(n_pos), int(n_tot - n_pos)])
    if len(tab) < 2: return np.nan
    arr = np.array(tab)
    try:
        if arr.shape == (2, 2):
            _, p = fisher_exact(arr); return float(p)
        _, p, _, _ = chi2_contingency(arr); return float(p)
    except Exception:
        return np.nan


def fmt_p(p):
    if not np.isfinite(p): return "—"
    if p < 0.001: return "<0.001"
    return f"{p:.3f}"


def build_table(merged, stage_col, stage_order, stage_labels, sex_female_value=2):
    rows = []
    n_by_stage = {st: int((merged[stage_col] == st).sum()) for st in stage_order}
    header = ["Variable"] + [f"{stage_labels[st]} (n={n_by_stage[st]})" for st in stage_order] + ["p"]

    src_vals = []
    for st in stage_order:
        sub = merged[merged[stage_col] == st]
        n_ppmi = int((sub["source"] == "PPMI").sum())
        n_beat = int((sub["source"] == "BeAT").sum())
        src_vals.append(f"{n_ppmi} / {n_beat}")
    rows.append(["Source split (PPMI / BeAT)"] + src_vals + ["—"])

    def add_continuous(label, col):
        vals = []
        groups = []
        for st in stage_order:
            sub = merged[merged[stage_col] == st]
            n = len(sub)
            vals.append(cont_row_value(sub[col], n))
            groups.append(sub[col])
        p = kw_pvalue(groups)
        rows.append([label] + vals + [fmt_p(p)])

    def add_binary_female(label, col):
        vals = []
        counts = []
        for st in stage_order:
            sub = merged[merged[stage_col] == st]
            s = pd.to_numeric(sub[col], errors="coerce").dropna()
            n_fem = int((s == 0).sum())
            n_tot = int(len(s))
            pct = (100.0 * n_fem / n_tot) if n_tot else float("nan")
            vals.append(f"{n_fem} ({pct:.0f}%)" if n_tot else "—")
            counts.append((n_fem, n_tot))
        rows.append([label] + vals + [fmt_p(fisher_or_chi2(counts))])

    add_continuous("Age, yr",           "Age")
    add_binary_female("Female, n (%)",  "Sex")
    add_continuous("Education, yr",     "EDUCYRS")
    add_continuous("MoCA",              "moca")
    add_continuous("MDS-UPDRS Total",   "updrs_totscore")
    add_continuous("MDS-UPDRS Part I",  "updrs1_score")
    add_continuous("MDS-UPDRS Part II", "updrs2_score")
    add_continuous("MDS-UPDRS Part III","updrs3_score")
    add_continuous("UPSIT",             "upsit")
    add_continuous("RBDQ",              "rem")
    add_continuous("DAT putamen SBR (bilateral mean)", "DAT_putamen")
    dur_vals = []
    for st in stage_order:
        sub = merged[merged[stage_col] == st]
        if st == "PD":
            dur_vals.append(cont_row_value(sub["duration_yrs"], len(sub)))
        else:
            dur_vals.append("—")
    rows.append(["Disease duration, yr"] + dur_vals + ["—"])

    return header, rows


def main():
    fv = first_visit_cohort()
    ax = load_axivity_age_sex()
    gm = load_gait_meta()
    bm = load_beat_meta()
    bu = load_beat_updrs3()
    merged = (fv.merge(ax, on="SubjectID", how="left")
                .merge(gm, on="SubjectID", how="left")
                .merge(bm, on="SubjectID", how="left")
                .merge(bu, on="SubjectID", how="left"))
    merged = _coalesce(merged, "moca", "moca_beat")
    merged = _coalesce(merged, "updrs_totscore", "updrs_totscore_beat")
    merged = _coalesce(merged, "updrs3_score",   "updrs3_score_beat")
    merged = _coalesce(merged, "rem", "rem_beat")
    merged = _coalesce(merged, "EDUCYRS", "EDUCYRS_beat")
    merged = _coalesce(merged, "duration_yrs", "duration_yrs_beat")
    print(f"Total first-visit subjects in production cohort: {len(merged)}")
    print(merged.groupby("stage5").size())
    print()
    beat_only = merged[merged["source"] == "BeAT"]
    print(f"BeAT subjects with MoCA from BeAT meta: "
          f"{int(beat_only['moca_beat'].notna().sum())} / {len(beat_only)}")
    print(f"BeAT subjects with UPDRS-Total from BeAT meta: "
          f"{int(beat_only['updrs_totscore_beat'].notna().sum())} / {len(beat_only)}")
    print(f"BeAT subjects with RBDQ from BeAT meta: "
          f"{int(beat_only['rem_beat'].notna().sum())} / {len(beat_only)}")
    print()

    header5, rows5 = build_table(merged, "stage5", STAGE_ORDER_5, STAGE_LABEL_5)
    out5 = RESULTS_DIR / "Table1_baseline_5col.csv"
    pd.DataFrame(rows5, columns=header5).to_csv(out5, index=False)
    print(f"Wrote {out5}")

    header3, rows3 = build_table(
        merged, "stage3", STAGE_ORDER_3,
        {"HC": "HC", "Prodromal": "Prodromal", "PD": "PD"})
    out3 = RESULTS_DIR / "Table1_baseline_3col.csv"
    pd.DataFrame(rows3, columns=header3).to_csv(out3, index=False)
    print(f"Wrote {out3}")

    print("\n5-column Table 1:\n")
    print(pd.DataFrame(rows5, columns=header5).to_string(index=False))
    print("\n3-column Table 1:\n")
    print(pd.DataFrame(rows3, columns=header3).to_string(index=False))


if __name__ == "__main__":
    main()
