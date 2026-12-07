"""Two-year sample-size scenarios (Supplementary Figure S2)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr, multivariate_normal as mvn
from scipy.optimize import brentq

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE_ROOT))

from pipeline.dat_progression_stats import _load_curated

RESULTS_DIR = PACKAGE_ROOT / "results"
from pipeline.paths import EXCLUDE_CHANGE as EXCLUDE  # noqa: E402
META_CSV = RESULTS_DIR / "all_dpi_scores_with_metadata.csv"
OUT_CSV = RESULTS_DIR / "sample_size_2yr_sd_scenarios.csv"

ALPHA, POWER, PCT, MIN_VD = 0.10, 0.80, 0.30, 4
ZA, ZB = norm.ppf(1 - ALPHA), norm.ppf(POWER)
WINDOW = (0.5, 1.5)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
COMPL_MAX = 0.20


def ancova(b, f) -> tuple:
    b, f = np.asarray(b, float), np.asarray(f, float)
    slope, inter = np.polyfit(b, f, 1)
    return float(np.mean(f - b)), float(np.std(f - (inter + slope * b), ddof=1))


def n_arm(mu, sd) -> float:
    return 2 * (ZA + ZB) ** 2 * sd ** 2 / (PCT * abs(mu)) ** 2


def n_disj(mu1, sd1, mu2, sd2, rho) -> float:
    def shortfall(n):
        d1 = np.sqrt(n * (PCT * abs(mu1)) ** 2 / (2 * sd1 ** 2))
        d2 = np.sqrt(n * (PCT * abs(mu2)) ** 2 / (2 * sd2 ** 2))
        p = 1 - mvn.cdf([ZA - d1, ZA - d2], mean=[0, 0],
                        cov=[[1, rho], [rho, 1]])
        return p - POWER
    try:
        return float(brentq(shortfall, 2, 200000))
    except Exception:
        return float("nan")


def dpi_pairs(min_vd) -> pd.DataFrame:
    df = pd.read_csv(META_CSV)
    df = df[(df["source"] == "PPMI_Run10") & (df["Group"] == "Prodromal")].copy()
    df["StartTime"] = pd.to_datetime(df["StartTime"], errors="coerce")
    df["NSD_STAGE"] = pd.to_numeric(df["NSD_STAGE"], errors="coerce")
    df = df.dropna(subset=["StartTime", "DPI"])
    if "pct_missing" not in df: df["pct_missing"] = 0.0
    rec = (df.groupby(["SubjectID", "StartTime"], as_index=False)
             .agg(DPI=("DPI", "mean"), NSD_STAGE=("NSD_STAGE", "first"),
                  vd=("ValidDays6HR", "max"), miss=("pct_missing", "max")))
    rows = []
    for sid, g in rec.sort_values("StartTime").groupby("SubjectID"):
        if len(g) < 2 or int(sid) in EXCLUDE:
            continue
        st = g.iloc[0]["NSD_STAGE"]
        if not (np.isclose(st, 2.1) or np.isclose(st, 2.2)):
            continue
        if min_vd and not (g.vd.iloc[0] >= min_vd and g.vd.iloc[1] >= min_vd):
            continue
        if COMPL_MAX is not None and not (g.miss.iloc[0] <= COMPL_MAX and g.miss.iloc[1] <= COMPL_MAX):
            continue
        yr = (g.StartTime.iloc[1] - g.StartTime.iloc[0]).days / 365.25
        if WINDOW[0] <= yr <= WINDOW[1]:
            rows.append({"PATNO": int(sid),
                         "b": g.DPI.iloc[0], "f": g.DPI.iloc[1]})
    return pd.DataFrame(rows)


def curated_pairs(cur: pd.DataFrame, valcol: str, window: int) -> pd.DataFrame:
    bl_stage = (cur[cur.YEAR == 0].dropna(subset=["NSD_STAGE"])
                   .set_index("PATNO").NSD_STAGE)
    d = cur.dropna(subset=[valcol])
    b = d[d.YEAR == 0][["PATNO", valcol]].drop_duplicates("PATNO") \
        .rename(columns={valcol: "b"})
    f = d[d.YEAR == window][["PATNO", valcol]].drop_duplicates("PATNO") \
        .rename(columns={valcol: "f"})
    m = b.merge(f, on="PATNO")
    return m[m["PATNO"].map(bl_stage).isin(["2a", "2b"])]


def main() -> None:
    cur = _load_curated()

    dpi = dpi_pairs(MIN_VD)
    dpi_nf = dpi_pairs(None)
    mu1, sd1 = ancova(dpi["b"], dpi["f"])
    mu1_nf, sd1_nf = ancova(dpi_nf["b"], dpi_nf["f"])

    u1 = curated_pairs(cur, "updrs3_score", 1)
    u2 = curated_pairs(cur, "updrs3_score", 2)
    t1 = curated_pairs(cur, "MIA_PUTAMEN_BILAT", 1)
    t2 = curated_pairs(cur, "MIA_PUTAMEN_BILAT", 2)
    UP1, UP2 = ancova(u1["b"], u1["f"]), ancova(u2["b"], u2["f"])
    DAT1, DAT2 = ancova(t1["b"], t1["f"]), ancova(t2["b"], t2["f"])
    r_updrs = UP2[1] / UP1[1]
    r_dat = DAT2[1] / DAT1[1]

    ud2 = (u2.set_index("PATNO").eval("f - b")
             .to_frame("du").join(t2.set_index("PATNO").eval("f - b")
                                    .to_frame("dt"))).dropna()
    rho_ud2 = float(-pearsonr(ud2["du"], ud2["dt"])[0])
    dd = (dpi.set_index("PATNO").eval("f - b")
             .to_frame("dd").join(t1.set_index("PATNO").eval("f - b")
                                    .to_frame("dt"))).dropna()
    rho_dpi_dat = float(-pearsonr(dd["dd"], dd["dt"])[0]) if len(dd) > 4 else 0.0

    n_up2 = n_arm(*UP2)
    n_dat2 = n_arm(*DAT2)
    n_updat2 = n_disj(*UP2, *DAT2, rho_ud2)

    print(f"design: n/arm @ {POWER:.0%} power, {PCT:.0%} slowing, "
          f"1-sided a={ALPHA}, ANCOVA-adjusted SD; pooled baseline NSD 2a+2b\n")
    print(f"DPI 1-yr (vd>={MIN_VD}, primary):  pairs={len(dpi)}  "
          f"mu={mu1:+.3f}  sd={sd1:.3f}  n/arm={n_arm(mu1, sd1):.0f}")
    print(f"DPI 1-yr (no filter):        pairs={len(dpi_nf)}  "
          f"mu={mu1_nf:+.3f}  sd={sd1_nf:.3f}  n/arm={n_arm(mu1_nf, sd1_nf):.0f}")
    print(f"UPDRS-III 1-yr: pairs={len(u1)}  mu={UP1[0]:+.3f} sd={UP1[1]:.3f} "
          f"n/arm={n_arm(*UP1):.0f}")
    print(f"UPDRS-III 2-yr: pairs={len(u2)}  mu={UP2[0]:+.3f} sd={UP2[1]:.3f} "
          f"n/arm={n_up2:.0f}   sd ratio 2yr/1yr = {r_updrs:.3f}")
    print(f"DaT SBR   1-yr: pairs={len(t1)}  mu={DAT1[0]:+.4f} sd={DAT1[1]:.4f} "
          f"n/arm={n_arm(*DAT1):.0f}")
    print(f"DaT SBR   2-yr: pairs={len(t2)}  mu={DAT2[0]:+.4f} sd={DAT2[1]:.4f} "
          f"n/arm={n_dat2:.0f}   sd ratio 2yr/1yr = {r_dat:.3f}")
    print(f"rho(dUPDRS,-dDaT) 2-yr = {rho_ud2:+.3f} (n={len(ud2)})   "
          f"rho(dDPI,-dDaT) 1-yr = {rho_dpi_dat:+.3f} (n={len(dd)})")
    print(f"UPDRS+DaT 2-yr disjunctive n/arm = {n_updat2:.0f}\n")

    scenarios = [
        ("flat (x1.0)", 1.0),
        ("+20% (x1.2)", 1.2),
        ("+40% (x1.4)", 1.4),
        (f"UPDRS-matched (x{r_updrs:.2f})", r_updrs),
        (f"DaT-matched (x{r_dat:.2f})", r_dat),
        ("linear (x2.0)", 2.0),
    ]
    scenarios.sort(key=lambda t: t[1])

    rows = []
    hdr = (f"{'sd_2yr scenario':<24} {'sd2':>6} {'DPI':>6} {'DPI+DaT':>8} "
           f"{'/UPDRS':>7} {'/UP+DaT':>8}")
    print(hdr)
    print("-" * len(hdr))
    for label, fac in scenarios:
        mu2, sd2 = 2 * mu1, fac * sd1
        n_dpi = n_arm(mu2, sd2)
        n_dpidat = n_disj(mu2, sd2, *DAT2, rho_dpi_dat)
        rows.append({"scenario": label, "sd_factor": fac,
                     "mu_2yr": mu2, "sd_2yr": sd2,
                     "n_dpi_alone": n_dpi, "n_dpi_plus_dat": n_dpidat,
                     "n_updrs_2yr": n_up2, "n_updrs_plus_dat_2yr": n_updat2,
                     "n_dat_2yr": n_dat2,
                     "ratio_dpi_vs_updrs": n_dpi / n_up2,
                     "ratio_dpidat_vs_updat": n_dpidat / n_updat2})
        print(f"{label:<24} {sd2:>6.2f} {n_dpi:>6.0f} {n_dpidat:>8.0f} "
              f"{n_dpi / n_up2:>6.0%} {n_dpidat / n_updat2:>7.0%}")

    out = pd.DataFrame(rows)
    out.insert(1, "dpi_pairs", len(dpi))
    out.insert(2, "mu_1yr", mu1)
    out.insert(3, "sd_1yr", sd1)
    out["rho_dpi_dat"] = rho_dpi_dat
    out["rho_updrs_dat"] = rho_ud2
    out.to_csv(OUT_CSV, index=False)
    print(f"\nwrote {OUT_CSV}")


if __name__ == "__main__":
    main()
