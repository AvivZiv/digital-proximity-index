"""PPMI curated-data helpers for MDS-UPDRS III and DaT SBR change."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PACKAGE_ROOT / "results"
import os as _os, sys as _sys
_sys.path.insert(0, str(PACKAGE_ROOT))
from pipeline.paths import PPMI_CURATED_XLSX as CURATED_XLSX, PPMI_SBR_CSV as XING_CSV
_sheet = _os.environ.get("DPI_PPMI_CURATED_SHEET", "0")
CURATED_SHEET = int(_sheet) if (_sheet.isdigit() and len(_sheet) <= 2) else _sheet
CACHE_JSON = RESULTS_DIR / "dat_progression_stats.json"

WINDOWS = (1, 2)
SCREENING_EVENTS = {"SC", "SC99", "U01"}
DEFAULT_COHORT = "NSD 2a+2b · started & stayed"


def _load_curated() -> pd.DataFrame:
    df = pd.read_excel(CURATED_XLSX, sheet_name=CURATED_SHEET)
    return df[["PATNO", "EVENT_ID", "YEAR", "NSD_STAGE",
               "MIA_PUTAMEN_BILAT", "updrs3_score"]].copy()


def _load_xing_aligned(curated: pd.DataFrame) -> pd.DataFrame:
    xing = pd.read_csv(XING_CSV, encoding="latin-1")
    yr_map = curated[["PATNO", "EVENT_ID", "YEAR"]].drop_duplicates()
    xj = xing.merge(yr_map, on=["PATNO", "EVENT_ID"], how="left")
    scr = xj.YEAR.isna() & xj.EVENT_ID.isin(SCREENING_EVENTS)
    xj.loc[scr, "YEAR"] = 0
    xj = xj.dropna(subset=["YEAR", "PUTAMEN_REF_CWM"])
    xj["YEAR"] = xj.YEAR.astype(int)
    xj = xj.sort_values("EVENT_ID").drop_duplicates(["PATNO", "YEAR"], keep="first")
    return xj.rename(columns={"PUTAMEN_REF_CWM": "PUTAMEN"})[["PATNO", "YEAR", "PUTAMEN"]]


def _cohort_baseline(curated: pd.DataFrame, window: int) -> set:
    bl = curated[curated.YEAR == 0].set_index("PATNO").NSD_STAGE
    return set(bl[bl.isin(["2a", "2b"])].index)


def _cohort_started_stayed(curated: pd.DataFrame, window: int) -> set:
    sub = curated[curated.YEAR <= window]
    bl = sub[sub.YEAR == 0].set_index("PATNO").NSD_STAGE
    started = set(bl[bl.isin(["2a", "2b"])].index)
    g = sub[sub.PATNO.isin(started)].dropna(subset=["NSD_STAGE"])
    stayed = g.groupby("PATNO").NSD_STAGE.apply(lambda s: s.isin(["2a", "2b"]).all())
    return set(stayed[stayed].index)


COHORTS = {
    "NSD 2a+2b · started & stayed": _cohort_started_stayed,
    "NSD 2a+2b · baseline": _cohort_baseline,
}


def _paired_change(df: pd.DataFrame, valcol: str, window: int, subjects: set):
    d = df[df.PATNO.isin(subjects)].dropna(subset=[valcol])
    b = d[d.YEAR == 0][["PATNO", valcol]].rename(columns={valcol: "b"})
    f = d[d.YEAR == window][["PATNO", valcol]].rename(columns={valcol: "f"})
    m = b.merge(f, on="PATNO")
    ch = m.f - m.b
    if len(m) < 2:
        return {"n": int(len(m)), "mu": float("nan"), "sigma": float("nan")}
    return {"n": int(len(m)), "mu": float(ch.mean()), "sigma": float(ch.std(ddof=1))}


def compute_stats() -> dict:
    curated = _load_curated()
    xing = _load_xing_aligned(curated)
    out = {}
    for cohort_name, cohort_fn in COHORTS.items():
        out[cohort_name] = {}
        for w in WINDOWS:
            subs = cohort_fn(curated, w)
            out[cohort_name][str(w)] = {
                "curated": _paired_change(curated, "MIA_PUTAMEN_BILAT", w, subs),
                "xing": _paired_change(xing, "PUTAMEN", w, subs),
                "updrs3_off": _paired_change(curated, "updrs3_score", w, subs),
                "n_cohort": int(len(subs)),
            }
    return out


def _load_cache(refresh: bool = False) -> dict:
    if refresh or not CACHE_JSON.exists():
        stats = compute_stats()
        CACHE_JSON.write_text(json.dumps(stats, indent=2))
        return stats
    return json.loads(CACHE_JSON.read_text())


def get_dat(cohort: str = DEFAULT_COHORT, window: int = 1,
            source: str = "curated", refresh: bool = False):
    stats = _load_cache(refresh)
    rec = stats[cohort][str(window)][source]
    return rec["mu"], rec["sigma"], rec["n"]


def get_dat_dict(cohort: str = DEFAULT_COHORT, source: str = "curated",
                 refresh: bool = False) -> dict:
    return {w: get_dat(cohort, w, source, refresh)[:2] for w in WINDOWS}


def get_updrs(cohort: str = DEFAULT_COHORT, window: int = 1,
              refresh: bool = False):
    stats = _load_cache(refresh)
    rec = stats[cohort][str(window)]["updrs3_off"]
    return rec["mu"], rec["sigma"], rec["n"]


def get_updrs_dict(cohort: str = DEFAULT_COHORT, refresh: bool = False) -> dict:
    return {w: get_updrs(cohort, w, refresh)[:2] for w in WINDOWS}


if __name__ == "__main__":
    stats = _load_cache(refresh=True)
    print(f"wrote {CACHE_JSON}\n")
    for cohort, by_w in stats.items():
        print(cohort)
        for w, rec in by_w.items():
            c, x = rec["curated"], rec["xing"]
            print(f"  {w}-yr  cohort_n={rec['n_cohort']:>4}  "
                  f"curated: n={c['n']:>4} mu={c['mu']:+.4f} sd={c['sigma']:.4f}   "
                  f"xing: n={x['n']:>4} mu={x['mu']:+.4f} sd={x['sigma']:.4f}")
        print()
