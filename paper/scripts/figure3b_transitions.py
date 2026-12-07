"""Figure 3b: one-year NSD stage transitions and ΔDPI in prodromal participants; follow-up vs no follow-up."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

import os
import sys

_HERE = Path(__file__).resolve().parent
_PROD = _HERE.parent
META_CSV = _PROD / "results" / "all_dpi_scores_with_metadata.csv"
OUT_CSV = _PROD / "results" / "figure3b_transitions_stats.csv"
MIN_VD = 4
MAIN_STAGES = ("0", "2a", "2b")
MAIN_ONLY = True
ONE_YEAR = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
COMPL_MAX = 0.20
from pipeline.paths import EXCLUDE_CHANGE as EXCLUDE  # noqa: E402

ORDER = ["4", "3", "2b", "2a", "1", "0"]
LABEL = {"4": "NSD 4", "3": "NSD 3", "2b": "NSD 2b", "2a": "NSD 2a",
         "1": "NSD 1", "0": "Non-NSD"}
RANK = {"0": 0, "1": 1, "2a": 2, "2b": 3, "3": 4, "4": 5}
SMAP = {0.0: "0", 1.0: "1", 1.1: "1", 1.2: "1", 2.1: "2a", 2.2: "2b",
        3.0: "3", 4.0: "4"}


def load_subjects() -> pd.DataFrame:
    df = pd.read_csv(META_CSV)
    df = df[df["Group"] == "Prodromal"].copy()
    df = (df.groupby(["SubjectID", "StartTime"], as_index=False)
            .agg(DPI=("DPI", "mean"), NSD_STAGE=("NSD_STAGE", "first"),
                 vd=("ValidDays6HR", "max"),
                 miss=("pct_missing", "max") if "pct_missing" in df.columns else ("DPI", lambda v: 0.0)))
    df["StartTime"] = pd.to_datetime(df["StartTime"], errors="coerce")
    df["st"] = pd.to_numeric(df["NSD_STAGE"], errors="coerce")
    df = df.dropna(subset=["StartTime", "DPI"]).sort_values(
        ["SubjectID", "StartTime"])
    rows = []
    for sid, g in df.groupby("SubjectID"):
        if len(g) < 2 or int(sid) in EXCLUDE:
            continue
        fr, lr = g.iloc[0], (g.iloc[1] if ONE_YEAR else g.iloc[-1])
        if ONE_YEAR and not 0.5 <= (lr["StartTime"] - fr["StartTime"]).days / 365.25 <= 1.5:
            continue
        if not (fr["vd"] >= MIN_VD and lr["vd"] >= MIN_VD):
            continue
        if COMPL_MAX is not None and not (fr["miss"] <= COMPL_MAX and lr["miss"] <= COMPL_MAX):
            continue
        fn = SMAP.get(round(float(fr["st"]), 1)) if pd.notna(fr["st"]) else None
        ln = SMAP.get(round(float(lr["st"]), 1)) if pd.notna(lr["st"]) else None
        if fn is None or ln is None:
            continue
        if MAIN_ONLY and fn not in MAIN_STAGES:
            continue
        rows.append(dict(
            SubjectID=int(sid), first_node=fn, last_node=ln,
            first_DPI=float(fr["DPI"]), last_DPI=float(lr["DPI"]),
            delta=float(lr["DPI"] - fr["DPI"]),
            span_yr=(lr["StartTime"] - fr["StartTime"]).days / 365.25))
    tr = pd.DataFrame(rows)
    return tr


def _ci(v) -> str:
    from scipy.stats import t as tdist
    v = np.asarray(v, float); n = len(v)
    if n < 2:
        return "NA"
    h = tdist.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return f"[{v.mean()-h:+.1f}, {v.mean()+h:+.1f}]"


def stats_block(tr: pd.DataFrame) -> pd.DataFrame:
    tr = tr.copy()
    tr["moved"] = tr.first_node != tr.last_node
    tr["dir"] = np.sign([RANK[b] - RANK[a] for a, b in
                         zip(tr.first_node, tr.last_node)])
    stable = tr[~tr.moved]
    rows = [dict(item="n_subjects", value=len(tr)),
            dict(item="median_span_yr", value=round(tr.span_yr.median(), 2)),
            dict(item="mean_dDPI", value=round(tr.delta.mean(), 2)),
            dict(item="mean_dDPI_95CI", value=_ci(tr.delta)),
            dict(item="median_dDPI", value=round(tr.delta.median(), 2)),
            dict(item="worsened_n", value=int((tr.delta > 0).sum())),
            dict(item="worsened_pct", value=round(100 * (tr.delta > 0).mean(), 1)),
            dict(item="stage_changed_n", value=int(tr.moved.sum())),
            dict(item="forward_n", value=int((tr["dir"] > 0).sum())),
            dict(item="reverse_n", value=int((tr["dir"] < 0).sum())),
            dict(item="stable_n", value=len(stable)),
            dict(item="stable_mean_dDPI", value=round(stable.delta.mean(), 2)),
            dict(item="stable_mean_dDPI_95CI", value=_ci(stable.delta)),
            dict(item="stable_median_dDPI", value=round(stable.delta.median(), 2)),
            dict(item="stable_worsened_pct",
                 value=round(100 * (stable.delta > 0).mean(), 1)),
            dict(item="stable_wilcoxon_p",
                 value=float(wilcoxon(stable.delta).pvalue)),
            dict(item="other_stages_in_overall",
                 value="; ".join(f"NSD{s} n={int((tr.first_node==s).sum())}"
                                 for s in ("1", "3", "4")))]
    adv = tr[tr["dir"] > 0]; reg = tr[tr["dir"] < 0]
    adv_up = adv[adv.delta > 0]
    rows += [dict(item="advances_n", value=len(adv)),
             dict(item="advances_dpi_up_n", value=len(adv_up)),
             dict(item="advances_dpi_up_mean",
                  value=round(adv_up.delta.mean(), 2) if len(adv_up) else "NA"),
             dict(item="regressions_dpi_down_n",
                  value=int((reg.delta < 0).sum())),
             dict(item="movers_concordant",
                  value=f"{int((adv.delta>0).sum()) + int((reg.delta<0).sum())}"
                        f"/{len(adv)+len(reg)}")]
    for s in [k for k in ORDER[::-1] if k in MAIN_STAGES]:
        sub = tr[tr.first_node == s]
        if not len(sub):
            continue
        self_flow = sub[~sub.moved]
        fwd = int(((sub["dir"] > 0)).sum())
        rows.append(dict(
            item=f"stage_{s}",
            value=f"n={len(sub)} worsened={100*(sub.delta>0).mean():.0f}% "
                  f"forward={fwd} reverse={int((sub['dir']<0).sum())} | "
                  f"stage-stable n={len(self_flow)} "
                  f"mean_dDPI={self_flow.delta.mean():+.1f} "
                  f"CI={_ci(self_flow.delta)} "
                  f"worsened={100*(self_flow.delta>0).mean():.0f}%"))
    for _, r in tr[tr.moved].iterrows():
        rows.append(dict(item="transition",
                         value=f"{r.first_node}->{r.last_node} "
                               f"(dDPI {r.delta:+.1f})"))
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}")
    return out


def flows(tr: pd.DataFrame) -> None:
    f = (tr.groupby(["first_node", "last_node"])
           .agg(n=("SubjectID", "size"), mean_dDPI=("delta", "mean")).reset_index())
    f["first_node"] = f.first_node.map(LABEL); f["last_node"] = f.last_node.map(LABEL)
    f.rename(columns={"first_node": "baseline_stage", "last_node": "one_year_stage"}).to_csv(
        _PROD / "results" / "figure3b_flows.csv", index=False)


def followup_comparison(tr: pd.DataFrame) -> None:
    df = pd.read_csv(META_CSV)
    df = df[df["Group"] == "Prodromal"]
    df = (df.groupby(["SubjectID", "StartTime"], as_index=False)
            .agg(DPI=("DPI", "mean"), NSD_STAGE=("NSD_STAGE", "first")))
    df["StartTime"] = pd.to_datetime(df["StartTime"], errors="coerce")
    df = df.dropna(subset=["StartTime", "DPI"]).sort_values(["SubjectID", "StartTime"])
    b = df.groupby("SubjectID").first().reset_index()
    b["node"] = [SMAP.get(round(float(s), 1)) if pd.notna(s) else None for s in b.NSD_STAGE]
    b = b[b.node.isin(MAIN_STAGES)]
    fu = b.SubjectID.isin(tr.SubjectID)
    y, n = b.loc[fu, "DPI"], b.loc[~fu, "DPI"]
    pd.DataFrame([dict(n_baseline=len(b), n_followup=len(y), n_no_followup=len(n),
                       median_DPI_followup=float(y.median()), median_DPI_no_followup=float(n.median()),
                       mannwhitney_p=float(mannwhitneyu(y, n).pvalue))]).to_csv(
        _PROD / "results" / "figure3b_followup_vs_none.csv", index=False)


if __name__ == "__main__":
    tr = load_subjects()
    stats_block(tr)
    flows(tr)
    followup_comparison(tr)
