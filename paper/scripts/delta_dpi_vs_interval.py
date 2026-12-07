"""DPI change vs interval in healthy controls (Results)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PACKAGE_ROOT / "results"

META_CSV = RESULTS_DIR / "all_dpi_scores_with_metadata.csv"
REG_OUT = RESULTS_DIR / "delta_dpi_vs_interval_regression.csv"

YEAR_SEC = 365.25 * 86400

GROUPS = [
    ("Prodromal NSD 2a+2b", "#e67e22",
     lambda p: (p["source"] == "PPMI_Run10") & (p["Group"] == "Prodromal")
               & p["nsd_baseline"].isin([2.1, 2.2])),
    ("HC", "#27ae60", lambda p: p["Group"] == "Healthy"),
    ("PD", "#e74c3c", lambda p: p["Group"] == "Sick"),
]


def build_pairs(quality_filter: bool) -> pd.DataFrame:
    df = pd.read_csv(META_CSV)
    df = df[df["source"].isin(["PPMI_Run10", "BeAT"])].copy()
    df["StartTime"] = pd.to_datetime(df["StartTime"], errors="coerce")
    df["NSD_STAGE"] = pd.to_numeric(df["NSD_STAGE"], errors="coerce")
    df = df.dropna(subset=["StartTime", "DPI"])
    rec = (df.groupby(["source", "Group", "SubjectID", "StartTime"],
                      as_index=False)
             .agg(DPI=("DPI", "mean"),
                  NSD_STAGE=("NSD_STAGE", "first"),
                  ValidDays6HR=("ValidDays6HR", "max")))
    if quality_filter:
        rec = rec[rec["ValidDays6HR"] >= 4]
    rows = []
    for (src, grp, sid), g in (rec.sort_values("StartTime")
                                  .groupby(["source", "Group", "SubjectID"])):
        if len(g) < 2:
            continue
        first, last = g.iloc[0], g.iloc[-1]
        interval = (last["StartTime"] - first["StartTime"]).total_seconds() \
            / YEAR_SEC
        rows.append({
            "source": src, "Group": grp, "SubjectID": sid,
            "nsd_baseline": first["NSD_STAGE"],
            "t_first": first["StartTime"], "t_last": last["StartTime"],
            "n_recordings": len(g),
            "interval_yr": interval,
            "dpi_first": first["DPI"], "dpi_last": last["DPI"],
            "dpi_delta": last["DPI"] - first["DPI"],
        })
    return pd.DataFrame(rows)


def ols(sub: pd.DataFrame) -> dict:
    x, y = sub["interval_yr"].to_numpy(), sub["dpi_delta"].to_numpy()
    n = len(sub)
    if n < 3:
        return {"n": n}
    fit = sps.linregress(x, y)
    tcrit = sps.t.ppf(0.975, n - 2)
    return {
        "n": n,
        "interval_min": x.min(), "interval_max": x.max(),
        "slope": fit.slope,
        "slope_lo": fit.slope - tcrit * fit.stderr,
        "slope_hi": fit.slope + tcrit * fit.stderr,
        "slope_p": fit.pvalue,
        "intercept": fit.intercept,
        "intercept_lo": fit.intercept - tcrit * fit.intercept_stderr,
        "intercept_hi": fit.intercept + tcrit * fit.intercept_stderr,
        "r2": fit.rvalue ** 2,
    }


def main() -> None:
    pairs = build_pairs(quality_filter=True)
    rows = []
    for label, _colour, mask_fn in GROUPS:
        sub = pairs[mask_fn(pairs)]
        rows.append({"group": label, **ols(sub)})
    reg = pd.DataFrame(rows)
    reg.to_csv(REG_OUT, index=False)
    print(reg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
