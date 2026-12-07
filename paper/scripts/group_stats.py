"""Group statistics for Figures 1b and 3a (first recording per participant)."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

warnings.filterwarnings("ignore")
_PROD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROD)); sys.path.insert(0, str(_PROD / "scripts"))
from pipeline.dpi_pipeline import _chron_key, _first_row, run_pipeline  # noqa: E402
from fit_model import _assign_stage  # noqa: E402

RESULTS_DIR = _PROD / "results"


def group_statistics(res):
    print("\nGroup statistics for Figures 1b and 3a ...")
    long = res["long"].copy()
    long["NSD_STAGE_f"] = pd.to_numeric(long.get("NSD_STAGE"), errors="coerce")
    pd.DataFrame([dict(group=lab, n=len(v), median_DPI=float(np.median(v)))
                  for lab, v in ((lab, _first_row(long[long["Group"] == g])["DPI"].values)
                                 for g, lab in (("Healthy", "HC"), ("Prodromal", "Prodromal"), ("Sick", "PD")))]
                 ).to_csv(RESULTS_DIR / "figure1b_first_recording.csv", index=False)

    meta = pd.read_csv(RESULTS_DIR / "all_dpi_scores_with_metadata.csv")
    meta = meta[meta["source"] == "PPMI_Run10"].copy()
    meta["visit_num"] = pd.to_numeric(meta["visit_num"], errors="coerce").fillna(999)
    meta["NSD_STAGE_f"] = pd.to_numeric(meta["NSD_STAGE"], errors="coerce")
    meta["_ord"] = _chron_key(meta)
    fv_p = (meta.sort_values(["SubjectID", "_ord"])
                .drop_duplicates("SubjectID", keep="first"))
    fv_p["stage"] = fv_p.apply(_assign_stage, axis=1)
    fv_p["UPDRS3"] = pd.to_numeric(fv_p["UPDRS_III"], errors="coerce")

    F1_STAGES = ["HC", "NSD0", "NSD2a", "NSD2b", "PD"]
    dpi_dists = [fv_p.loc[fv_p["stage"] == st, "DPI"].dropna().values
                 for st in F1_STAGES]
    updrs_dists = [fv_p.loc[fv_p["stage"] == st, "UPDRS3"].dropna().values
                   for st in F1_STAGES]
    actual_dpi = np.array([float(np.median(v)) if len(v) else 0.0
                           for v in dpi_dists])
    actual_updrs = np.array([float(np.median(v)) if len(v) else 0.0
                             for v in updrs_dists])

    pd.DataFrame({
        "stage": F1_STAGES,
        "n_DPI": [len(v) for v in dpi_dists],
        "median_DPI": actual_dpi,
        "n_UPDRS3": [len(v) for v in updrs_dists],
        "median_UPDRS3": actual_updrs,
    }).to_csv(RESULTS_DIR / "figure3a_stage_medians.csv", index=False)

    fv_paired = (fv_p.rename(columns={"UPDRS3": "updrs3_score"})
                     .dropna(subset=["DPI", "updrs3_score", "stage"]))
    hc_dpi_med = float(fv_paired.loc[fv_paired["stage"] == "HC", "DPI"].median())
    pd_dpi_med = float(fv_paired.loc[fv_paired["stage"] == "PD", "DPI"].median())
    hc_upd_med = float(fv_paired.loc[fv_paired["stage"] == "HC", "updrs3_score"].median())
    pd_upd_med = float(fv_paired.loc[fv_paired["stage"] == "PD", "updrs3_score"].median())
    paired_ps = []
    for st in ("HC", "NSD0", "NSD2a", "NSD2b", "PD"):
        sub = fv_paired[fv_paired["stage"] == st]
        if len(sub) < 5:
            paired_ps.append(np.nan); continue
        dpi_n = (sub["DPI"] - hc_dpi_med) / (pd_dpi_med - hc_dpi_med) * 100
        upd_n = (sub["updrs3_score"] - hc_upd_med) / (pd_upd_med - hc_upd_med) * 100
        try:
            p = float(wilcoxon(dpi_n, upd_n, alternative="two-sided").pvalue)
        except Exception:
            p = np.nan
        paired_ps.append(p)

    pd.DataFrame({
        "stage": F1_STAGES,
        "DPI_pct_of_PD": (actual_dpi - actual_dpi[0]) / (actual_dpi[-1] - actual_dpi[0]) * 100,
        "UPDRS3_pct_of_PD": (actual_updrs - actual_updrs[0]) / (actual_updrs[-1] - actual_updrs[0]) * 100,
        "p_DPI_vs_HC": [np.nan] + [_stage_p(dpi_dists[0], v) for v in dpi_dists[1:]],
        "p_UPDRS3_vs_HC": [np.nan] + [_stage_p(updrs_dists[0], v) for v in updrs_dists[1:]],
        "p_DPI_vs_UPDRS3_paired": paired_ps,
    }).to_csv(RESULTS_DIR / "figure3a_stage_tests.csv", index=False)


def _stage_p(dist_hc, dist_stage):
    a = np.asarray(dist_hc, dtype=float); a = a[np.isfinite(a)]
    b = np.asarray(dist_stage, dtype=float); b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3: return np.nan
    try: return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except Exception: return np.nan


if __name__ == "__main__":
    _, res = run_pipeline()
    group_statistics(res)
