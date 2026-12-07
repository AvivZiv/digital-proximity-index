"""Write model/model_artifacts.json (locked model for scoring new data)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pipeline.dpi_pipeline as dp

OUT = ROOT.parent / "model" / "model_artifacts.json"


def main():
    art, res = dp.run_pipeline()
    sc = res["d"]["scaler"]; feats = res["d"]["numeric_features"]
    sel = art.rfe_selected
    idx = [feats.index(f) for f in sel]
    pct = np.arange(0, 101)
    grid = np.percentile(sc.quantiles_[:, idx], pct, axis=0)

    def _icc(f):
        v = art.per_feature_icc.get(f)
        return None if v is None or v != v else float(v)

    out = {
        "model": "Digital Proximity Index (DPI) - paper model (K=117, lambda=0.944, C=0.005, early-PD reference)",
        "n_features": len(sel),
        "features": sel,
        "impute_medians": {f: float(art.impute_medians[f]) for f in sel},
        "age_adjustment": {"median_age_for_missing": float(art.median_age),
                           "models": {f: art.age_models[f] for f in sel}},
        "quantile_scaling": {
            "percentiles": pct.tolist(),
            "values": {f: grid[:, j].tolist() for j, f in enumerate(sel)},
            "note": ("Per-feature percentiles (0-100) of the age-adjusted reference cohort "
                     "(60 HC + 270 PD, first recordings). The fitted model used sklearn "
                     "QuantileTransformer with 330 quantiles; only this 101-point aggregate grid is published."),
        },
        "logistic_regression": {"coef": [float(c) for c in art.lr_coef], "intercept": float(art.lr_intercept)},
        "calibration": {"anchor_hc": art.anchor_h, "anchor_pd": art.anchor_s, "u_min": art.smin, "u_max": art.smax,
                        "formula": ("u = 100*(s - anchor_hc)/(anchor_pd - anchor_hc); "
                                    "DPI = clip(100*(u - u_min)/(u_max - u_min), 0, 100)")},
        "per_feature_icc": {f: _icc(f) for f in sel},
        "config": {"RELIABILITY_LAMBDA": dp.RELIABILITY_LAMBDA, "K": dp.K_RFE, "C_LR": dp.C_LR,
                   "COHORT_OFFSET_DTHRESH": dp.COHORT_OFFSET_DTHRESH,
                   "ICC_SCREEN": None if dp.ICC_THRESHOLD < -1e8 else dp.ICC_THRESHOLD,
                   "EARLY_PD_MAX_YEARS": dp.EARLY_PD_MAX_YEARS, "AGE_FIX": dp.AGE_FIX,
                   "TRANSITIONS_INCLUDED": not dp.CHOICE_1_NO_TRANSITIONS,
                   "RANDOM_STATE": dp.RANDOM_STATE,
                   "reference_cohort": "first recording of 60 HC + 270 PD (PPMI + BeaT)",
                   "classifier_training": "60 HC vs 170 early PD (disease duration <= 2 y)"},
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
