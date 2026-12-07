"""Supplementary Table S2 (PPMI columns)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P)); sys.path.insert(0, str(P / "scripts"))
import table1 as T
from pipeline.dpi_pipeline import GAIT_META_XLSX, VISIT_ORDER

OUT = P / "results" / "Supplementary_Table_S2_other_prodromal.csv"
fv = T.first_visit_cohort()
dpi = pd.read_csv(T.RESULTS_DIR / "dpi_per_visit.csv")
dpi["_ord"] = T._chron_key(dpi); dpi["SubjectID"] = pd.to_numeric(dpi.SubjectID, errors="coerce")
f1 = dpi.sort_values(["SubjectID", "_ord"]).drop_duplicates("SubjectID").set_index("SubjectID")
fv = fv[fv.stage5 == "Other"].copy()
st = pd.to_numeric(fv.SubjectID.map(f1.NSD_STAGE), errors="coerce")


def lab(s):
    if pd.isna(s):
        return "unstaged"
    return {1: "NSD 1", 3: "NSD 3", 4: "NSD 4", 5: "NSD 5"}.get(int(np.floor(s)), f"NSD {s}")


fv["stage_o"] = st.map(lab).str.replace(" ", "")
order = ["NSD1", "NSD3", "NSD4", "NSD5", "unstaged"]
m = (fv.merge(T.load_axivity_age_sex(), on="SubjectID", how="left")
       .merge(T.load_gait_meta(), on="SubjectID", how="left")
       .merge(T.load_beat_meta(), on="SubjectID", how="left")
       .merge(T.load_beat_updrs3(), on="SubjectID", how="left"))
for a, b in [("moca", "moca_beat"), ("updrs_totscore", "updrs_totscore_beat"), ("updrs3_score", "updrs3_score_beat"),
             ("rem", "rem_beat"), ("EDUCYRS", "EDUCYRS_beat"), ("duration_yrs", "duration_yrs_beat")]:
    m = T._coalesce(m, a, b)
labels = {"NSD1": "NSD 1", "NSD3": "NSD 3", "NSD4": "NSD 4", "NSD5": "NSD 5", "unstaged": "Unstaged"}
hdr, rows = T.build_table(m, "stage_o", order, labels)
t = pd.DataFrame(rows, columns=hdr).drop(columns="p")
t = t[~t.Variable.isin(["Disease duration, yr", "Source split (PPMI / BeAT)"])]
gm = pd.read_excel(GAIT_META_XLSX, usecols=["PATNO", "EVENT_ID", "analytic_subgroup"])
gm["_vn"] = pd.to_numeric(gm.EVENT_ID.astype(str).str.lower().str.strip().map(VISIT_ORDER), errors="coerce")
sg = (gm.sort_values(["PATNO", "_vn"]).drop_duplicates("PATNO").set_index("PATNO")
        .analytic_subgroup.astype(str).str.upper().str.strip())
m["sg"] = m.SubjectID.map(sg).replace({"A1": "A", "A2": "A", "NAN": None}).fillna("none")
row = ["Analytic subgroup, A / B / C / none"] + [
    " / ".join(str(int((m[m.stage_o == k].sg == g).sum())) for g in ("A", "B", "C", "none")) for k in order]
t = pd.concat([t, pd.DataFrame([row], columns=t.columns)], ignore_index=True)
c = [x for x in t.columns if x.startswith("NSD 5")][0]
t[c] = t[c].astype(str).str.replace(r"^(-?[\d.]+) \[[^\]]+\]", r"\1", regex=True)
t.to_csv(OUT, index=False)
print(t.to_string(index=False))
