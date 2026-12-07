"""Supplementary Table S4 and sample sizes reported in the text."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import multivariate_normal as mvn
from scipy.stats import norm

P = Path(__file__).resolve().parents[1]; OUT = P / "results"
sys.path.insert(0, str(P)); sys.path.insert(0, str(P / "scripts"))
import sample_size_inputs as S  # noqa: E402
G = vars(S)
xb, yf = G["xb"], G["yf"]; anc, clin, nm, nd = G["ancova"], G["clin"], G["n_marg"], G["n_disj"]
cp = G["curated_pairs"]; CUR = G["CUR"]
mu, sd = anc(xb, yf); UP1, DAT1, rud1, rrd1 = clin("y1"); UP2, DAT2, rud2, rrd2 = clin("y2")
rows = [dict(endpoint="DPI", horizon="1-year", n=len(xb), mu=mu, sigma_anc=sd, snr=mu / sd),
        dict(endpoint="DPI", horizon="2-year (projected)", n=len(xb), mu=2 * mu, sigma_anc=sd, snr=2 * mu / sd)]
for e, col in (("MDS-UPDRS III", "updrs3_score"), ("DaT putamen SBR", "MIA_PUTAMEN_BILAT")):
    for w in (1, 2):
        c = cp(CUR, col, w); m, s = anc(c.b, c.f)
        rows.append(dict(endpoint=e, horizon=f"{w}-year", n=len(c), mu=m, sigma_anc=s, snr=m / s))
pd.DataFrame(rows).round(4).to_csv(OUT / "sample_size_change_stats.csv", index=False)
n1 = dict(DPI=nm(mu, sd), DPI_DaT=nd(mu, sd, *DAT1, rrd1), UPDRS=nm(*UP1), UPDRS_DaT=nd(*UP1, *DAT1, rud1))
n2 = dict(DPI=nm(2 * mu, sd), DPI_DaT=nd(2 * mu, sd, *DAT2, rrd2), UPDRS=nm(*UP2), UPDRS_DaT=nd(*UP2, *DAT2, rud2))
za = norm.ppf(.90)
mp = lambda n, m, s: norm.cdf(np.sqrt(n * (0.3 * abs(m)) ** 2 / (2 * s ** 2)) - za)


def dp_(n, m1, s1, m2, s2, r):
    d1 = np.sqrt(n * (0.3 * abs(m1)) ** 2 / (2 * s1 ** 2)); d2 = np.sqrt(n * (0.3 * abs(m2)) ** 2 / (2 * s2 ** 2))
    return 1 - mvn.cdf([za - d1, za - d2], mean=[0, 0], cov=[[1, r], [r, 1]])


head = pd.DataFrame([dict(horizon="1-year", **{k: round(v) for k, v in n1.items()}),
                     dict(horizon="2-year (DPI projected)", **{k: round(v) for k, v in n2.items()})])
hz = [(n1["UPDRS_DaT"], mu, DAT1, rrd1, UP1), (n2["UPDRS_DaT"], 2 * mu, DAT2, rrd2, UP2)]
head["power_at_UPDRS_DaT_n80_DPI_DaT"] = [round(100 * dp_(n, m, sd, *DT, r)) for n, m, DT, r, _ in hz]
head["power_at_UPDRS_DaT_n80_DPI"] = [round(100 * mp(n, m, sd)) for n, m, _, _, _ in hz]
head["power_at_UPDRS_DaT_n80_UPDRS"] = [round(100 * mp(n, *U)) for n, _, _, _, U in hz]
head.to_csv(OUT / "sample_size_headline.csv", index=False)
r_sd = UP2[1] / UP1[1]; grid = []
for fl, f in (("flat", 1.0), ("UPDRS-matched", r_sd), ("+40%", 1.4), ("linear", 2.0)):
    for rl, r in (("observed", rrd2), ("UPDRS-matched", rud2), ("legacy", 0.30), ("stress", 0.50)):
        grid.append(dict(sd_scenario=fl, sd_factor=round(f, 3), rho_scenario=rl, rho=round(r, 3),
                         n_DPI=round(nm(2 * mu, f * sd)), n_DPI_DaT=round(nd(2 * mu, f * sd, *DAT2, r)),
                         n_UPDRS=round(n2["UPDRS"]), n_UPDRS_DaT=round(n2["UPDRS_DaT"])))
g = pd.DataFrame(grid); g.to_csv(OUT / "sample_size_2yr_grid16.csv", index=False)
z2 = (norm.ppf(.975) + norm.ppf(.80)) ** 2
n2s = lambda m, s, e: 2 * z2 * s ** 2 / (e * m) ** 2


def nd2(m1, s1, m2, s2, r, e, a=.05):
    z = norm.ppf(1 - a / 2)
    f = lambda n: 1 - mvn.cdf([z - np.sqrt(n * (e * abs(m1)) ** 2 / (2 * s1 ** 2)),
                               z - np.sqrt(n * (e * abs(m2)) ** 2 / (2 * s2 ** 2))],
                              mean=[0, 0], cov=[[1, r], [r, 1]]) - 0.8
    return brentq(f, 2, 1e6)


cells = [(1, .3), (2, .3), (1, .5), (2, .5)]
pk = lambda y, a, b: a if y == 1 else b
cn = ["1-yr, 30% slowing", "2-yr, 30% slowing", "1-yr, 50% slowing", "2-yr, 50% slowing"]
sup = [["DPI alone"] + [f"{n2s(y * mu, sd, e):.0f}" for y, e in cells],
       ["DPI + DaT"] + [f"{nd2(y * mu, sd, *pk(y, DAT1, DAT2), pk(y, rrd1, rrd2), e):.0f} "
                        f"({nd2(y * mu, sd, *pk(y, DAT1, DAT2), pk(y, rrd1, rrd2), e, .025):.0f})" for y, e in cells],
       ["UPDRS-III alone"] + [f"{n2s(*pk(y, UP1, UP2), e):.0f}" for y, e in cells],
       ["UPDRS-III + DaT"] + [f"{nd2(*pk(y, UP1, UP2), *pk(y, DAT1, DAT2), pk(y, rud1, rud2), e):.0f} "
                              f"({nd2(*pk(y, UP1, UP2), *pk(y, DAT1, DAT2), pk(y, rud1, rud2), e, .025):.0f})" for y, e in cells],
       ["DaT alone"] + [f"{n2s(*pk(y, DAT1, DAT2), e):.0f}" for y, e in cells]]
pd.DataFrame(sup, columns=["Endpoint"] + cn).to_csv(OUT / "supp_sample_size_table_two_sided.csv", index=False)
print(pd.read_csv(OUT / "sample_size_change_stats.csv").to_string(index=False)); print(head.to_string(index=False))
print(f"grid: DPI {g.n_DPI.min()}-{g.n_DPI.max()} beats UPDRS {int((g.n_DPI < g.n_UPDRS).sum())}/16; "
      f"DPI+DaT {g.n_DPI_DaT.min()}-{g.n_DPI_DaT.max()} beats UPDRS+DaT {int((g.n_DPI_DaT < g.n_UPDRS_DaT).sum())}/16")
