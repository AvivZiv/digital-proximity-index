"""Sample-size inputs: one-year DPI pairs, ANCOVA change statistics, clinical pairs, power functions."""
import numpy as np, pandas as pd
from scipy.stats import norm, pearsonr, multivariate_normal as mvn
from scipy.optimize import brentq
from pathlib import Path

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "scripts"))
from pipeline.dat_progression_stats import _load_curated
from sample_size_pairs import curated_pairs, COMPL_MAX, EXCLUDE
za, zb = norm.ppf(.90), norm.ppf(.80); PCT = 0.30; MIN_VD = 4
def ancova(x, y): x, y = np.asarray(x, float), np.asarray(y, float); b, a = np.polyfit(x, y, 1); return np.mean(y - x), np.std(y - (a + b * x), ddof=1)
def n_marg(mu, sd): return 2 * (za + zb) ** 2 * sd ** 2 / (PCT * abs(mu)) ** 2
def marg_power(n, mu, sd): return norm.cdf(np.sqrt(np.asarray(n, float) * (PCT * abs(mu)) ** 2 / (2 * sd ** 2)) - za)
def n_disj(m1, s1, m2, s2, rho):
    def f(n):
        d1 = np.sqrt(n*(PCT*abs(m1))**2/(2*s1**2)); d2 = np.sqrt(n*(PCT*abs(m2))**2/(2*s2**2))
        return 1 - mvn.cdf([za-d1, za-d2], mean=[0,0], cov=[[1,rho],[rho,1]]) - 0.80
    try: return brentq(f, 2, 200000)
    except Exception: return np.nan
def disj_power(n, m1, s1, m2, s2, rho):
    out = np.empty_like(np.atleast_1d(n).astype(float))
    for i, nn in enumerate(np.atleast_1d(n).astype(float)):
        d1 = np.sqrt(nn*(PCT*abs(m1))**2/(2*s1**2)); d2 = np.sqrt(nn*(PCT*abs(m2))**2/(2*s2**2))
        out[i] = 1 - mvn.cdf([za-d1, za-d2], mean=[0,0], cov=[[1,rho],[rho,1]])
    return out

CUR = _load_curated()
score = pd.read_csv(HERE.parent / "results" / "all_dpi_scores_with_metadata.csv")
score = (score.groupby(["SubjectID", "StartTime"], as_index=False)
              .agg({"DPI": "mean", "Group": "first", "NSD_STAGE": "first",
                    "ValidDays6HR": "first",
                    **({"pct_missing": "max"} if "pct_missing" in score.columns else {})}))
pro = score[score.Group == "Prodromal"].copy()
pro["st"] = pd.to_numeric(pro["NSD_STAGE"], errors="coerce")
pro["StartTime"] = pd.to_datetime(pro["StartTime"], errors="coerce")
pro["vd"] = pd.to_numeric(pro.get("ValidDays6HR"), errors="coerce")
pro = pro.dropna(subset=["DPI", "StartTime"]).sort_values(["SubjectID", "StartTime"])
xb, yf, ids = [], [], []
for sid, g in pro.groupby("SubjectID"):
    if len(g) < 2 or int(sid) in EXCLUDE or not (np.isclose(g.iloc[0].st, 2.1) or np.isclose(g.iloc[0].st, 2.2)): continue
    if not (g.vd.iloc[0] >= MIN_VD and g.vd.iloc[1] >= MIN_VD): continue
    if COMPL_MAX is not None and not (g.pct_missing.iloc[0] <= COMPL_MAX and g.pct_missing.iloc[1] <= COMPL_MAX): continue
    yr = (g.StartTime.iloc[1] - g.StartTime.iloc[0]).days / 365.25
    if 0.5 <= yr <= 1.5: xb.append(g.DPI.iloc[0]); yf.append(g.DPI.iloc[1]); ids.append(int(sid))
xb, yf = np.array(xb, float), np.array(yf, float); muD, sdD = ancova(xb, yf)

def clin(wsfx):
    w = {"y1": 1, "y2": 2}[wsfx]
    u = curated_pairs(CUR, "updrs3_score", w)
    t = curated_pairs(CUR, "MIA_PUTAMEN_BILAT", w)
    UP = ancova(u["b"], u["f"]); DAT = ancova(t["b"], t["f"])
    ud = u.merge(t, on="PATNO", suffixes=("_u", "_t"))
    rho_ud = -pearsonr(ud["f_u"] - ud["b_u"], ud["f_t"] - ud["b_t"])[0]
    dpichg = pd.Series(yf - xb, index=ids)
    dat_chg = (t.set_index("PATNO")["f"] - t.set_index("PATNO")["b"]).rename("t")
    j = pd.concat([dpichg.rename("d"), dat_chg], axis=1).dropna()
    rho_rd = -pearsonr(j.d, j.t)[0] if len(j) > 4 else 0.0
    return UP, DAT, rho_ud, rho_rd
