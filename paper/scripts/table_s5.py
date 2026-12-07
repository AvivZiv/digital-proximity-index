"""Supplementary Table S5."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f as fdist
from scipy.stats import levene

P = Path(__file__).resolve().parents[1]; RES = P / "results"
sys.path.insert(0, str(P)); sys.path.insert(0, str(P / "scripts"))
import sample_size_inputs as S  # noqa: E402
G = vars(S)
xb, yf = G["xb"], G["yf"]
_, sd1 = G["ancova"](xb, yf)

ba = pd.read_csv(RES / "beat_atrisk_dpi_per_visit.csv", parse_dates=["StartTime"])
ba = ba[~ba.excluded].sort_values(["SubjectID", "StartTime"])
rows, resid = [], []
for lab, (lo, hi) in zip(["~1 yr", "~2 yr", "~3 yr", "~4 yr"], [(0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5)]):
    prs = []
    for _, gg in ba.groupby("SubjectID"):
        if len(gg) < 2 or gg.ValidDays6HR.iloc[0] < 4:
            continue
        for _, r in gg.iloc[1:].iterrows():
            gap = (r.StartTime - gg.StartTime.iloc[0]).days / 365.25
            if lo <= gap < hi and r.ValidDays6HR >= 4:
                prs.append((gg.DPI.iloc[0], r.DPI)); break
    x = np.array([q[0] for q in prs]); c = np.array([q[1] - q[0] for q in prs])
    b_, a_ = np.polyfit(x, c, 1); e = c - (a_ + b_ * x); resid.append(e)
    rows.append(dict(window=lab, n=len(prs), sigma_anc=float(np.std(e, ddof=1))))
bf_p = levene(*resid, center="median").pvalue

ratio = rows[0]["sigma_anc"] / sd1; d1, d2 = rows[0]["n"] - 2, len(xb) - 2
ci = (np.sqrt(ratio ** 2 / fdist.ppf(.975, d1, d2)), np.sqrt(ratio ** 2 / fdist.ppf(.025, d1, d2)))
out = pd.DataFrame(rows)
out["brown_forsythe_p"] = bf_p
out["sd_ratio_beat_1yr_vs_ppmi"] = ratio
out["sd_ratio_ci_lo"], out["sd_ratio_ci_hi"] = ci
out.to_csv(RES / "table_s5_variance_stability.csv", index=False)
print(out.round(3).to_string(index=False))
