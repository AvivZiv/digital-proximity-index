"""Map the 117 model features to behavioural domains; Figure 1c share of model weight."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from pipeline.dpi_pipeline import load_and_preprocess

RESULTS = REPO / "results"

WINDOWS = ("10sec", "30sec", "60sec")
STATS = ("Prc10", "Prc90", "STD", "Kurtosis", "Skewness")

DOMAIN_MAP = {
    "StepLength":      ("Gait pace & rhythm", "step length"),
    "StepTime":        ("Gait pace & rhythm", "step duration"),
    "StrideTime":      ("Gait pace & rhythm", "stride duration"),
    "CadenceTime":     ("Gait pace & rhythm", "cadence (time-based)"),
    "CadenceFreqency": ("Gait pace & rhythm", "cadence (frequency-based)"),
    "frqAP":           ("Gait pace & rhythm", "dominant frequency, antero-posterior"),
    "frqML":           ("Gait pace & rhythm", "dominant frequency, medio-lateral"),
    "frqV":            ("Gait pace & rhythm", "dominant frequency, vertical"),
    "CVSteplength":    ("Gait variability", "step-length CV"),
    "CVSteptime":      ("Gait variability", "step-time CV"),
    "AniCVStrideTime": ("Gait variability", "stride-time CV (anisotropy-normalized)"),
    "CVStrideTime":    ("Gait variability", "stride-time CV"),
    "stepAsymML":      ("Gait asymmetry", "step asymmetry, medio-lateral"),
    "stepAsymV":       ("Gait asymmetry", "step asymmetry, vertical"),
    "stepAsymAP":      ("Gait asymmetry", "step asymmetry, antero-posterior"),
    "strRegML":        ("Gait regularity & smoothness", "stride regularity, medio-lateral"),
    "stpRegML":        ("Gait regularity & smoothness", "step regularity, medio-lateral"),
    "stpRegAP":        ("Gait regularity & smoothness", "step regularity, antero-posterior"),
    "stpRegV":         ("Gait regularity & smoothness", "step regularity, vertical"),
    "SampEntropyAP":   ("Gait regularity & smoothness", "sample entropy, antero-posterior"),
    "rmsML":           ("Gait regularity & smoothness", "trunk acceleration RMS, medio-lateral (sway)"),
    "rngV":            ("Gait regularity & smoothness", "trunk acceleration range, vertical"),
    "SparcML":         ("Gait regularity & smoothness", "movement smoothness (SPARC), medio-lateral"),
    "SparcV":          ("Gait regularity & smoothness", "movement smoothness (SPARC), vertical"),
    "HRap":            ("Gait regularity & smoothness", "harmonic ratio, antero-posterior"),
    "HRv":             ("Gait regularity & smoothness", "harmonic ratio, vertical"),
    "ampML":           ("Spectral rhythmicity", "dominant-peak amplitude, medio-lateral"),
    "ampV":            ("Spectral rhythmicity", "dominant-peak amplitude, vertical"),
    "wdML":            ("Spectral rhythmicity", "dominant-peak width, medio-lateral"),
    "slpML":           ("Spectral rhythmicity", "dominant-peak slope, medio-lateral"),
    "slpV":            ("Spectral rhythmicity", "dominant-peak slope, vertical"),
    "TransitionMinAccl_Day": ("Postural transitions", "transition minimum acceleration"),
    "TransitionRmsJerk":     ("Postural transitions", "transition RMS jerk"),
    "TransitionRmsJerk_Day": ("Postural transitions", "transition RMS jerk (daily)"),
    "StepCount_Day":                          ("Daily activity", "daily step count"),
    "NumberOfSteps03TO04Oclock":              ("Daily activity", "steps 03:00-04:00"),
    "NumberOfSteps05TO06Oclock":              ("Daily activity", "steps 05:00-06:00"),
    "NumberOfStepsInTheLongestBouts":         ("Daily activity", "steps in longest bouts"),
    "NumberOfStepsInTheLongestBouts_Day":     ("Daily activity", "steps in longest bouts (daily)"),
    "NumBouts_above120sec_Day":               ("Daily activity", "walking bouts >120 s per day"),
    "PeakActivityIndex_StepsPerMin":          ("Daily activity", "peak activity index"),
    "Active_Average_bout_duration_sec_Activity": ("Daily activity", "mean active-bout duration"),
    "LIPA":                                   ("Daily activity", "light physical activity time"),
    "SumSVM":                                 ("Daily activity", "total movement (summed SVM)"),
    "M10":                                    ("Daily activity", "activity in most active 10 h"),
    "OtherTime_Day":                          ("Daily activity", "other-activity time per day"),
}

DOMAIN_ORDER = [
    "Gait pace & rhythm",
    "Spectral rhythmicity",
    "Gait regularity & smoothness",
    "Gait variability",
    "Gait asymmetry",
    "Postural transitions",
    "Daily activity",
]


def parse_feature(name: str):
    stat = "mean"
    window = ""
    base = name
    m = re.search(r"_(Prc10|Prc90|STD|Kurtosis|Skewness)$", base)
    if m:
        stat = m.group(1)
        base = base[: m.start()]
    m = re.search(r"_(10sec|30sec|60sec)$", base)
    if m:
        window = m.group(1)
        base = base[: m.start()]
    axis = ""
    m = re.search(r"(ML|AP|V|ap|v)$", base)
    if m and base not in ("frqV",):
        pass
    for ax, tag in (("ML", "ML"), ("AP", "AP"), ("V", "V")):
        if re.search(rf"{tag}$", base) or re.search(rf"{tag.lower()}$", base):
            axis = ax
            break
    return base, axis, window, stat


def main():
    artifacts = json.loads((RESULTS / "model_artifacts.json").read_text())
    feats = artifacts["rfe_selected_features"]
    assert len(feats) == len(artifacts["lr_coef"])

    rows = []
    for f in feats:
        base, axis, window, stat = parse_feature(f)
        if base not in DOMAIN_MAP:
            raise KeyError(f"unmapped base metric {base!r} (feature {f})")
        domain, meaning = DOMAIN_MAP[base]
        rows.append({
            "feature": f, "domain": domain, "base_metric": base,
            "meaning": meaning, "axis": axis, "window": window, "stat": stat,
        })
    mapping = pd.DataFrame(rows)
    mapping["domain"] = pd.Categorical(mapping["domain"], DOMAIN_ORDER, ordered=True)
    mapping = mapping.sort_values(["domain", "base_metric", "window", "stat"],
                                  kind="stable").reset_index(drop=True)
    mapping.to_csv(RESULTS / "feature_groups.csv", index=False)

    d = load_and_preprocess()
    idx = [d["numeric_features"].index(f) for f in mapping["feature"]]
    X = d["all_scaled"][:, idx]
    corr = np.corrcoef(X, rowvar=False)
    doms = mapping["domain"].to_numpy()

    absr = np.abs(corr)
    off = ~np.eye(len(feats), dtype=bool)
    summary = []
    for dom in DOMAIN_ORDER:
        sel = doms == dom
        n = int(sel.sum())
        within = absr[np.ix_(sel, sel)][off[np.ix_(sel, sel)]]
        between = absr[np.ix_(sel, ~sel)]
        summary.append({
            "domain": dom,
            "n_features": n,
            "n_base_metrics": mapping.loc[sel, "base_metric"].nunique(),
            "mean_abs_r_within": float(within.mean()) if within.size else np.nan,
            "mean_abs_r_between": float(between.mean()),
        })
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(RESULTS / "feature_groups_summary.csv", index=False)

    Xc = X - X.mean(axis=0)
    ev = np.linalg.svd(Xc, compute_uv=False) ** 2
    var = ev / ev.sum()
    cum = np.cumsum(var)
    stats = {
        "n_features": len(feats),
        "n_base_metrics": int(mapping["base_metric"].nunique()),
        "n_domains": len(DOMAIN_ORDER),
        "pcs_for_80pct_variance": int(np.searchsorted(cum, 0.80) + 1),
        "pcs_for_90pct_variance": int(np.searchsorted(cum, 0.90) + 1),
        "variance_first_7_pcs": float(cum[6]),
        "variance_first_pc": float(var[0]),
        "mean_abs_r_within_all": float(np.mean([s["mean_abs_r_within"] for s in summary
                                                if np.isfinite(s["mean_abs_r_within"])])),
        "mean_abs_r_between_all": float(absr[off & (doms[:, None] != doms[None, :])].mean()),
        "counts_by_stat": mapping["stat"].value_counts().to_dict(),
        "counts_by_window": mapping["window"].replace("", "daily/recording").value_counts().to_dict(),
        "counts_by_domain": {s["domain"]: s["n_features"] for s in summary},
    }
    (RESULTS / "feature_groups_stats.json").write_text(json.dumps(stats, indent=2))

    art = json.loads((RESULTS / "model_artifacts.json").read_text())
    w = mapping["feature"].map(dict(zip(art["rfe_selected_features"], art["lr_coef"]))).abs()
    wm = mapping.assign(w=100 * w / w.sum())
    wm.groupby(["domain", "base_metric"], observed=True)["w"].sum().rename("share_of_model_weight_pct") \
      .reset_index().to_csv(RESULTS / "figure1c_model_weight_by_metric.csv", index=False)
    wm.groupby("domain", observed=True).agg(share_of_model_weight_pct=("w", "sum"), n_features=("feature", "size"),
                                           n_base_metrics=("base_metric", "nunique")) \
      .sort_values("share_of_model_weight_pct", ascending=False).reset_index() \
      .to_csv(RESULTS / "figure1c_model_weight_by_domain.csv", index=False)

    print(mapping.groupby("domain", observed=True)
                 .agg(n_features=("feature", "size"),
                      n_base=("base_metric", "nunique")))
    print()
    print(summary_df.to_string(index=False))
    print()
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
