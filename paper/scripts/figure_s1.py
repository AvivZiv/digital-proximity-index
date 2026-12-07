"""Supplementary Figure S1: first-recording DPI by stage and the Non-NSD split by baseline DaT deficit."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pipeline.dpi_pipeline import _first_row  # noqa: E402
from pipeline.paths import PPMI_CURATED_XLSX  # noqa: E402
from fit_model import _assign_stage  # noqa: E402

RES = ROOT / "results"
LO, HI = 35, 65

m = pd.read_csv(RES / "all_dpi_scores_with_metadata.csv")
m["visit_num"] = pd.to_numeric(m["visit_num"], errors="coerce")
m["NSD_STAGE_f"] = pd.to_numeric(m["NSD_STAGE"], errors="coerce")
fv = _first_row(m.dropna(subset=["visit_num"]))
fv["stage"] = fv.apply(_assign_stage, axis=1)
c = pd.read_excel(PPMI_CURATED_XLSX, sheet_name=0, usecols=["PATNO", "visit_date", "Stage_D"])
c["vd"] = pd.to_datetime(c.visit_date, errors="coerce")
bl = c.dropna(subset=["Stage_D"]).sort_values("vd").drop_duplicates("PATNO").set_index("PATNO").Stage_D
fv["Stage_D"] = fv.index.map(bl) if "SubjectID" not in fv.columns else fv.SubjectID.map(bl)

rows = []
for lbl, st in [("HC", "HC"), ("Non-NSD", "NSD0"), ("NSD 2a", "NSD2a"), ("NSD 2b", "NSD2b"), ("PD", "PD")]:
    v = fv[fv.stage == st].DPI.values
    rows.append(dict(group=lbl, n=len(v), median_DPI=float(np.median(v)),
                     n_below_35=int((v < LO).sum()), n_above_65=int((v > HI).sum())))
nn = fv[fv.stage == "NSD0"].copy()
nn["male"] = nn.Sex.astype(str).map({"M": 1, "F": 0, "1.0": 1, "0.0": 0})
for code, lbl in [(0, "Non-NSD, DaT normal"), (1, "Non-NSD, DaT deficient")]:
    v = nn[nn.Stage_D == code].DPI.values
    rows.append(dict(group=lbl, n=len(v), median_DPI=float(np.median(v))))
pd.DataFrame(rows).to_csv(RES / "figureS1_groups.csv", index=False)

p_mw = mannwhitneyu(nn[nn.Stage_D == 1].DPI, nn[nn.Stage_D == 0].DPI).pvalue
ols = smf.ols("DPI ~ Stage_D + male + Age", nn).fit()
pd.DataFrame([dict(n_DaT_missing=int(nn.Stage_D.isna().sum()), mannwhitney_p=float(p_mw),
                   adjusted_difference_DPI=float(ols.params["Stage_D"]),
                   adjusted_p=float(ols.pvalues["Stage_D"]))]
             ).to_csv(RES / "figureS1_nonnsd_dat_tests.csv", index=False)
print(pd.read_csv(RES / "figureS1_groups.csv").to_string(index=False))
print(f"Mann-Whitney p={p_mw:.4f}  adjusted (age, sex) +{ols.params['Stage_D']:.1f} DPI, p={ols.pvalues['Stage_D']:.4f}")
