"""Supplementary Table S1."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
a = json.load(open(RES / "model_artifacts.json"))
sel = a["rfe_selected_features"]; coef = np.ravel(a["lr_coef"])
assert len(sel) == len(coef)
fg = pd.read_csv(RES / "feature_groups.csv").set_index("feature")
icc = pd.read_csv(RES / "per_feature_icc.csv").set_index("feature")["icc_hc_only"]
t = pd.DataFrame({"Feature": sel, "Coefficient": coef})
t["Domain"] = t.Feature.map(fg.domain); t["Base metric"] = t.Feature.map(fg.meaning)
t["Axis"] = t.Feature.map(fg.axis); t["Window"] = t.Feature.map(fg.window); t["Statistic"] = t.Feature.map(fg.stat)
t["ICC(2,1)"] = t.Feature.map(icc).round(2)
t["Share of model weight (%)"] = (100 * t.Coefficient.abs() / t.Coefficient.abs().sum()).round(2)
dw = t.groupby("Domain")["Share of model weight (%)"].sum().sort_values(ascending=False)
t["_d"] = t.Domain.map({d: i for i, d in enumerate(dw.index)})
t = t.sort_values(["_d", "Coefficient"], key=lambda s: s if s.name == "_d" else -s.abs()).drop(columns="_d")
t["Coefficient"] = t.Coefficient.round(4)
t = t[["Domain", "Base metric", "Axis", "Window", "Statistic", "Feature", "Coefficient",
       "Share of model weight (%)", "ICC(2,1)"]]
t.to_csv(RES / "Supplementary_Table_S1_features.csv", index=False)
with pd.ExcelWriter(RES / "Supplementary_Table_S1_features.xlsx") as w:
    t.to_excel(w, index=False, sheet_name="Table S1")
print("Domain weight (%):"); print(dw.round(1).to_string())
