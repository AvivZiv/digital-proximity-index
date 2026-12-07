"""Fit the paper model; per-recording DPI, LOSO metrics, stage medians (Figure 2)."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")

_HERE = Path(__file__).resolve().parent
_PROD = _HERE.parent
sys.path.insert(0, str(_PROD))

from pipeline.dpi_pipeline import (
    BEAT_AXIVITY_XLSX, COHORT_MAP, COHORT_OFFSET_DTHRESH,
    GAIT_META_XLSX, RELIABILITY_LAMBDA, EARLY_PD_MAX_YEARS, AGE_FIX,
    ICC_THRESHOLD, K_RFE, META_COLS, PPMI_AXIVITY_XLSX,
    PipelineArtifacts, RANDOM_STATE, VISIT_ORDER,
    _first_visit, _first_row, _icc_vec, _chron_key,
    calibrate_dpi, cohort_offset_drop, fit_model,
    load_and_preprocess, per_feature_icc_hc_only, run_pipeline,
)

RESULTS_DIR = _PROD / "results"
RESULTS_DIR.mkdir(exist_ok=True)



def save_artifacts_and_results(artifacts: PipelineArtifacts, res: dict):
    print("\nSaving model artifacts and results CSVs ...")

    pd.DataFrame({
        "feature": artifacts.rfe_selected,
        "lr_coef": list(artifacts.lr_coef),
    }).to_csv(RESULTS_DIR / "feature_list.csv", index=False)
    print(f"  results/feature_list.csv  ({len(artifacts.rfe_selected)} features)")

    long = res["long"].copy()
    cols = ["source"] if "source" in long.columns else []
    cols += ["SubjectID", "Visit", "Group", "NSD_STAGE", "Age", "Sex",
             "visit_num", "Visit_Num", "DPI", "pct_missing"]
    cols = [c for c in cols if c in long.columns]
    long[cols].to_csv(RESULTS_DIR / "dpi_per_visit.csv", index=False)
    print(f"  results/dpi_per_visit.csv")

    long["NSD_STAGE_f"] = pd.to_numeric(long.get("NSD_STAGE"), errors="coerce")
    fv = _first_row(long.dropna(subset=["visit_num"]))
    fv["stage"] = fv.apply(_assign_stage, axis=1)
    stage_rows = []
    for stage in ["HC", "NSD0", "NSD2a", "NSD2b", "PD"]:
        sub = fv[fv["stage"] == stage]
        stage_rows.append({
            "stage": stage, "n": len(sub),
            "median_DPI": float(sub["DPI"].median()) if len(sub) else np.nan,
            "iqr25": float(np.percentile(sub["DPI"], 25)) if len(sub) else np.nan,
            "iqr75": float(np.percentile(sub["DPI"], 75)) if len(sub) else np.nan,
            "SD": float(sub["DPI"].std()) if len(sub) >= 2 else np.nan,
        })
    pd.DataFrame(stage_rows).to_csv(RESULTS_DIR / "stage_medians.csv", index=False)
    print(f"  results/stage_medians.csv")

    res["cohort_diff_df"].to_csv(RESULTS_DIR / "cohort_diff.csv", index=False)
    pd.DataFrame({
        "feature": list(artifacts.per_feature_icc.keys()),
        "icc_hc_only": list(artifacts.per_feature_icc.values()),
        "in_cohort_drop": [f in artifacts.cohort_offset_drop_set for f in artifacts.per_feature_icc.keys()],
        "kept_after_icc_filter": [f in artifacts.icc_kept_features for f in artifacts.per_feature_icc.keys()],
        "selected_in_K66": [f in set(artifacts.rfe_selected) for f in artifacts.per_feature_icc.keys()],
    }).to_csv(RESULTS_DIR / "per_feature_icc.csv", index=False)
    print(f"  results/cohort_diff.csv, per_feature_icc.csv")

    print("  Computing LOSO metrics ...")
    from pipeline.dpi_pipeline import C_LR, CHOICE_1_NO_TRANSITIONS
    loso = _loso_metrics(res["d"], artifacts)
    pd.DataFrame([loso]).to_csv(RESULTS_DIR / "loso_metrics.csv", index=False)
    print(f"  results/loso_metrics.csv  (LOSO AUC = {loso['loso_auc']:.4f})")


    import json
    locked = {
        "version": "paper model (K=117, lambda=0.944, C=0.005, early-PD reference)",
        "numeric_features": artifacts.numeric_features,
        "impute_medians": {k: float(v) for k, v in artifacts.impute_medians.items()},
        "age_models": artifacts.age_models,
        "median_age": artifacts.median_age,
        "cohort_offset_drop_list": sorted(artifacts.cohort_offset_drop_set),
        "per_feature_icc": {k: (float(v) if v == v else None)
                            for k, v in artifacts.per_feature_icc.items()},
        "rfe_selected_features": artifacts.rfe_selected,
        "lr_coef": list(float(c) for c in artifacts.lr_coef),
        "lr_intercept": artifacts.lr_intercept,
        "anchor": {
            "anchor_h": artifacts.anchor_h,
            "anchor_s": artifacts.anchor_s,
            "smin": artifacts.smin,
            "smax": artifacts.smax,
        },
        "config": {
            "C_LR": C_LR, "K_RFE": K_RFE, "ICC_THRESHOLD": ICC_THRESHOLD,
            "COHORT_OFFSET_DTHRESH": COHORT_OFFSET_DTHRESH,
            "CHOICE_1_NO_TRANSITIONS": CHOICE_1_NO_TRANSITIONS,
            "RANDOM_STATE": RANDOM_STATE,
            "RELIABILITY_LAMBDA": RELIABILITY_LAMBDA,
            "EARLY_PD_MAX_YEARS": EARLY_PD_MAX_YEARS, "AGE_FIX": AGE_FIX,
        },
    }
    (RESULTS_DIR / "model_artifacts.json").write_text(json.dumps(locked, indent=2))
    print(f"  results/model_artifacts.json")
    return loso


def _assign_stage(row):
    g = row.get("Group"); s = row.get("NSD_STAGE_f", np.nan)
    if g == "Healthy": return "HC"
    if g == "Sick":    return "PD"
    if g == "Prodromal":
        if np.isclose(s, 0.0): return "NSD0"
        if np.isclose(s, 2.1): return "NSD2a"
        if np.isclose(s, 2.2): return "NSD2b"
    return "Other"


def _loso_metrics(d, artifacts):
    ref_subjects = d["ref"]["SubjectID"].values
    features = list(d["numeric_features"])
    y_ref = d["y_ref"]
    ref_scaled = d["ref_scaled"]
    y_true, y_prob = [], []
    drop_set = artifacts.cohort_offset_drop_set
    icc_map = artifacts.per_feature_icc
    for held in np.unique(ref_subjects):
        tr = ref_subjects != held; te = ref_subjects == held
        if len(np.unique(y_ref[tr])) < 2: continue
        try:
            rfe_idx, lr, _ = fit_model({**d, "ref_scaled": ref_scaled[tr], "y_ref": y_ref[tr],
                                           "ref_mask": d.get("ref_mask", np.ones(len(y_ref), bool))[tr]},
                                       drop_set, icc_map)
        except Exception:
            continue
        y_true.extend(y_ref[te].tolist())
        y_prob.extend(lr.predict_proba(ref_scaled[te][:, rfe_idx])[:, 1].tolist())
    y_true_a = np.asarray(y_true); y_prob_a = np.asarray(y_prob)
    pred = (y_prob_a > 0.5).astype(int)
    return {
        "loso_auc": float(roc_auc_score(y_true_a, y_prob_a)),
        "loso_bal_acc": float(balanced_accuracy_score(y_true_a, pred)),
        "hc_sensitivity": float((pred[y_true_a == 0] == 0).mean()),
        "pd_sensitivity": float((pred[y_true_a == 1] == 1).mean()),
    }


def main():
    print("=" * 70)
    print("Fitting the DPI paper model and writing results/")
    print("=" * 70)

    artifacts, res = run_pipeline()
    loso = save_artifacts_and_results(artifacts, res)

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
    print(f"  results/ {len(list(RESULTS_DIR.glob('*.csv')))} CSVs + model_artifacts.json")
    print(f"  LOSO AUC: {loso['loso_auc']:.4f}")


if __name__ == "__main__":
    main()
