"""Group comparisons for Figure 2 (Kruskal-Wallis, Mann-Whitney)."""
from __future__ import annotations

import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, kruskal, spearmanr

warnings.filterwarnings("ignore")

_HERE = Path(__file__).resolve().parent
_PROD = _HERE.parent
sys.path.insert(0, str(_PROD))

from pipeline.dpi_pipeline import GAIT_META_XLSX, VISIT_ORDER, _chron_key

RESULTS_DIR = _PROD / "results"
META_CSV = RESULTS_DIR / "all_dpi_scores_with_metadata.csv"
from pipeline.paths import BEAT_UPDRS3_XLSM


def stage_of(group, nsd):
    if group == "Healthy": return "HC"
    if group == "Sick":    return "PD"
    if group == "Prodromal":
        if np.isclose(nsd, 0.0): return "NSD0"
        if np.isclose(nsd, 2.1): return "NSD2a"
        if np.isclose(nsd, 2.2): return "NSD2b"
    return "Other"


def fmt_iqr(v):
    v = np.asarray(v, dtype=float); v = v[np.isfinite(v)]
    if len(v) == 0: return "—"
    med = np.median(v); q1, q3 = np.percentile(v, [25, 75])
    return f"{med:.1f} [{q1:.1f}, {q3:.1f}]"


def fmt_p(p):
    if not np.isfinite(p): return "NA"
    if p < 0.001: return "<0.001"
    return f"{p:.3f}"


def sig_marker(p):
    if not np.isfinite(p): return "NA"
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def pairwise_p(a, b):
    a = np.asarray(a, dtype=float); a = a[np.isfinite(a)]
    b = np.asarray(b, dtype=float); b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3: return float("nan")
    try:
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except Exception:
        return float("nan")


def first_visit_updrs3() -> pd.Series:
    df = pd.read_csv(META_CSV)
    df["visit_num"] = pd.to_numeric(df["visit_num"], errors="coerce").fillna(999)
    df["_ord"] = _chron_key(df)
    fv = (df.sort_values(["SubjectID", "_ord"])
            .drop_duplicates("SubjectID", keep="first"))
    sid = pd.to_numeric(fv["SubjectID"], errors="coerce")
    upd = pd.to_numeric(fv["UPDRS_III"], errors="coerce")

    beat = pd.read_excel(BEAT_UPDRS3_XLSM)
    beat["subject id"] = pd.to_numeric(beat["subject id"], errors="coerce")
    bl = beat[(pd.to_numeric(beat["visit number"], errors="coerce") == 1) |
              (beat["Study type"].astype(str).str.lower().str.startswith("cross"))]
    bl = bl.drop_duplicates("subject id", keep="first")
    beat_map = bl.set_index("subject id")["TOTAL_MDS_UPDRS_PART_3"]

    is_beat = (fv["source"] == "BeAT").values
    fill = sid.map(beat_map)
    upd = upd.where(~(is_beat & upd.isna()), fill)
    return pd.Series(upd.values, index=sid.values).dropna()


def build_table(label_order, group_to_vals, label_for_col,
                group_to_updrs=None):
    rows = []
    keys = [k for k, _ in label_order]
    header = ["Group", "n", "Median DPI [IQR]"]
    if group_to_updrs is not None:
        header += ["n (UPDRS)", "Median MDS-UPDRS Part III [IQR]"]
    header += [label_for_col[k] for k in keys]
    for i, (k, row_label) in enumerate(label_order):
        v = group_to_vals[k]
        cells = [row_label, int(len(v)), fmt_iqr(v)]
        if group_to_updrs is not None:
            u = np.asarray(group_to_updrs[k], dtype=float)
            u = u[np.isfinite(u)]
            cells += [int(len(u)), fmt_iqr(u)]
        for j, ck in enumerate(keys):
            if ck == k:
                cells.append("—")
            else:
                p = pairwise_p(v, group_to_vals[ck])
                cells.append(fmt_p(p) if j > i else sig_marker(p))
        rows.append(cells)
    return pd.DataFrame(rows, columns=header)


def omnibus_stats(label, group_to_vals, order):
    groups = [np.asarray(group_to_vals[k], dtype=float) for k in order]
    groups = [g[np.isfinite(g)] for g in groups]
    H, p_kw = kruskal(*groups)
    n = sum(len(g) for g in groups); k = len(groups)
    eps2 = (H - k + 1) / (n - k)
    ranks = np.concatenate([[i] * len(g) for i, g in enumerate(groups)])
    rho, p_rho = spearmanr(ranks, np.concatenate(groups))
    return {"table": label, "n": n, "KW_H": round(H, 2), "KW_p": p_kw,
            "epsilon2": round(eps2, 3), "spearman_rho": round(rho, 3),
            "spearman_p": p_rho}


import os
PPMI_ONLY = True
SUFFIX = "_PPMI" if PPMI_ONLY else ""


def main():
    dpi = pd.read_csv(RESULTS_DIR / "dpi_per_visit.csv")
    dpi["visit_num"] = pd.to_numeric(dpi["visit_num"], errors="coerce").fillna(999)
    dpi["_ord"] = _chron_key(dpi)
    dpi["NSD_STAGE_f"] = pd.to_numeric(dpi.get("NSD_STAGE"), errors="coerce")
    fv = (dpi.sort_values(["SubjectID", "_ord"])
            .drop_duplicates("SubjectID", keep="first"))
    fv["SubjectID"] = pd.to_numeric(fv["SubjectID"], errors="coerce")
    fv["stage"] = fv.apply(lambda r: stage_of(r["Group"], r["NSD_STAGE_f"]), axis=1)
    if PPMI_ONLY:
        fv = fv[fv["SubjectID"] >= 1000].copy()

    nsd_keys = ["HC", "NSD0", "NSD2a", "NSD2b", "PD"]
    nsd_label_for_col = {"HC": "HC", "NSD0": "NSD 0", "NSD2a": "NSD 2a",
                         "NSD2b": "NSD 2b", "PD": "PD"}
    nsd_label_for_row = {"HC": "HC", "NSD0": "Non-NSD", "NSD2a": "NSD 2a",
                         "NSD2b": "NSD 2b", "PD": "PD"}
    nsd_vals = {k: fv.loc[fv["stage"] == k, "DPI"].dropna().values for k in nsd_keys}
    upd_map = first_visit_updrs3()
    fv["UPDRS3"] = fv["SubjectID"].map(upd_map)
    nsd_upd = {k: fv.loc[fv["stage"] == k, "UPDRS3"].dropna().values for k in nsd_keys}
    t2 = build_table([(k, nsd_label_for_row[k]) for k in nsd_keys],
                     nsd_vals, nsd_label_for_col, group_to_updrs=nsd_upd)
    out2 = RESULTS_DIR / f"Table2_NSD_spectrum{SUFFIX}.csv"
    t2.to_csv(out2, index=False)
    print(f"Wrote {out2}")
    print(t2.to_string(index=False))

    gm = pd.read_excel(GAIT_META_XLSX,
                       usecols=lambda c: c in ("PATNO", "EVENT_ID", "analytic_subgroup"))
    gm["EVENT_ID_lc"] = gm["EVENT_ID"].astype(str).str.lower().str.strip()
    gm["_vn"] = pd.to_numeric(gm["EVENT_ID_lc"].map(VISIT_ORDER), errors="coerce")
    gm_fv = (gm.sort_values(["PATNO", "_vn"])
               .drop_duplicates("PATNO", keep="first")
               .rename(columns={"PATNO": "SubjectID"}))
    gm_fv["SubjectID"] = pd.to_numeric(gm_fv["SubjectID"], errors="coerce")
    fv_sg = fv.merge(gm_fv[["SubjectID", "analytic_subgroup"]],
                     on="SubjectID", how="left")
    def subg_label(r):
        if r["stage"] == "HC": return "HC"
        if r["stage"] == "PD": return "PD"
        s = str(r.get("analytic_subgroup", "")).strip().upper()
        if s in ("A1", "A2"): return "A"
        if s == "B":          return "B"
        if s == "C":          return "C"
        return "Other"
    fv_sg["subgroup"] = fv_sg.apply(subg_label, axis=1)
    sg_keys = ["HC", "C", "B", "A", "PD"]
    sg_label_for_col = {k: k for k in sg_keys}
    sg_label_for_row = {k: k for k in sg_keys}
    sg_vals = {k: fv_sg.loc[fv_sg["subgroup"] == k, "DPI"].dropna().values
               for k in sg_keys}
    t3 = build_table([(k, sg_label_for_row[k]) for k in sg_keys],
                     sg_vals, sg_label_for_col)
    out3 = RESULTS_DIR / f"Table3_Subgroup_spectrum{SUFFIX}.csv"
    t3.to_csv(out3, index=False)
    print(f"\nWrote {out3}")
    print(t3.to_string(index=False))

    stats = pd.DataFrame([
        omnibus_stats("Table2_NSD", nsd_vals, nsd_keys),
        omnibus_stats("Table3_Subgroup", sg_vals, sg_keys),
    ])
    out_s = RESULTS_DIR / f"spectrum_stats{SUFFIX}.csv"
    stats.to_csv(out_s, index=False)
    print(f"\nWrote {out_s}")
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
