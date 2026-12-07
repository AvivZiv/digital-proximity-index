"""Supplementary Table S2 (BeaT columns)."""
from pathlib import Path

import numpy as np
import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.paths import BEAT_META_XLSX as BEAT_META
PKG = ROOT / "results"
CSV = PKG / "Supplementary_Table_S2_other_prodromal.csv"
ATRISK = PKG / "beat_atrisk_dpi_per_visit.csv"

GROUPS = {"1st-GBA": "BeaT GBA1 relatives", "1st-LRRK2": "BeaT LRRK2 relatives"}
EDU = {"1-8 years (elementary school)": 4.5, "9-12 years (high school)": 10.5,
       "13-16 years (academic)": 14.5, "17-20+ years (MD, PhD)": 18.5}
META_COLS = {"Education, yr": "edu", "MoCA": "moca", "MDS-UPDRS Total": "updrs",
             "RBDQ": "rbdq"}
NA_ROWS = ["MDS-UPDRS Part I", "MDS-UPDRS Part II", "MDS-UPDRS Part III", "UPSIT",
           "DAT putamen SBR (bilateral mean)", "Analytic subgroup, A / B / C / none"]


def load_meta():
    m = pd.read_excel(BEAT_META)
    m = m.dropna(subset=["subject id"])
    return pd.DataFrame({
        "sid": pd.to_numeric(m["subject id"], errors="coerce"),
        "year": pd.to_numeric(m["year number"], errors="coerce"),
        "female": m["gender"].map({"Female": 1.0, "Male": 0.0}),
        "edu": m["YearsofEducation"].map(lambda v: EDU.get(v, pd.to_numeric(v, errors="coerce"))),
        "moca": pd.to_numeric(m["MocaTotal"], errors="coerce"),
        "updrs": pd.to_numeric(m["MDS-UPDRS Total"], errors="coerce"),
        "rbdq": pd.to_numeric(m["RBDQTotal"], errors="coerce"),
    })


def nearest(meta_by, sid, visit, col):
    g = meta_by.get(sid)
    if g is None or pd.isna(visit):
        return np.nan
    g = g.dropna(subset=[col])
    if g.empty:
        return np.nan
    exact = g[g["year"] == int(visit)]
    if len(exact) == 1:
        return float(exact[col].iloc[0])
    d = (g["year"] - int(visit)).abs()
    return float(g.loc[d.idxmin(), col]) if d.min() <= 1 else np.nan


def med_iqr(s, n_total):
    s = s.dropna()
    if s.empty:
        return "—"
    txt = f"{s.median():.1f} [{s.quantile(.25):.1f}, {s.quantile(.75):.1f}]"
    return txt + (f" (n={len(s)})" if len(s) < n_total else "")


def main():
    a = pd.read_csv(ATRISK)
    a = a[a["group"].isin(GROUPS) & ~a["excluded"] & ~a["QC_DuplicateSubjectVisit"]]
    first = a.sort_values("visit_ordinal").groupby("SubjectID", as_index=False).first()

    meta = load_meta()
    meta_by = {int(k): g for k, g in meta.groupby("sid")}
    sid = first["SubjectID"].astype(int)
    for col in ["female", *META_COLS.values()]:
        first[col] = [nearest(meta_by, s, v, col) for s, v in zip(sid, first["Visit"])]
    any_sex = meta.dropna(subset=["female"]).groupby("sid")["female"].first()
    first["female"] = first["female"].fillna(sid.map(any_sex))

    table = pd.read_csv(CSV)
    for grp, label in GROUPS.items():
        g = first[first["group"] == grp]
        n = len(g)
        vals = {"Age, yr": med_iqr(g["Age_used"], n)}
        fem = g["female"].dropna()
        vals["Female, n (%)"] = (f"{int(fem.sum())} ({100 * fem.mean():.0f}%)"
                                 + (f" (n={len(fem)})" if len(fem) < n else ""))
        for row, col in META_COLS.items():
            vals[row] = med_iqr(g[col], n)
        for row in NA_ROWS:
            vals[row] = "—"
        table[f"{label} (n={n})"] = table["Variable"].map(vals)
        assert table[f"{label} (n={n})"].notna().all(), f"unfilled row for {label}"
        print(f"{label}: n={n}")
    table.to_csv(CSV, index=False)

    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
