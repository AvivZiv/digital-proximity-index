"""Score new recordings with the locked DPI model (no retraining).

Usage
-----
    python -m dpi.score --input my_features.csv --output my_dpi.csv
    python -m dpi.score --input my_features.xlsx --output my_dpi.csv --model model/model_artifacts.json
    python -m dpi.score --check     # verify the installation on the bundled example recordings

The input table needs one row per recording with an ``Age`` column (years, at
that recording) and
the 117 feature columns listed in ``model_artifacts.json["features"]`` (MobGap
feature names, see docs/INPUT_FORMAT.md). Any other columns (IDs, visit
labels, ...) are copied to the output unchanged. Missing feature values are
imputed with the stored reference medians; recordings with >20% of the 117
features missing are flagged (``pct_missing``), as in the paper, where they
were excluded from longitudinal analyses.

Steps (all parameters read from the JSON, nothing re-estimated):
  1. median imputation
  2. age adjustment   x - (slope * age + intercept); missing age -> median age
  3. quantile scaling to [0, 1] against the reference percentile grid
  4. logistic-regression score  s = w.x + b
  5. calibration      DPI = clip(100 (u - u_min) / (u_max - u_min), 0, 100),
                      u = 100 (s - a_HC) / (a_PD - a_HC)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "model" / "model_artifacts.json"
EXAMPLES = ROOT / "examples"


def load_model(path: str | Path = DEFAULT_MODEL) -> dict:
    with open(path) as fh:
        return json.load(fh)


def _quantile_scale(x: np.ndarray, grid: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Map values to [0, 1] by piecewise-linear interpolation on the percentile
    grid. Ties in the grid are handled like sklearn's QuantileTransformer
    (average of forward and backward interpolation); values outside the
    reference range are clipped to 0 / 1."""
    fwd = np.interp(x, grid, probs)
    bwd = -np.interp(-x, -grid[::-1], -probs[::-1])
    return np.clip(0.5 * (fwd + bwd), 0.0, 1.0)


def score(df: pd.DataFrame, model: dict) -> pd.DataFrame:
    feats = model["features"]
    missing_cols = [f for f in feats if f not in df.columns]
    if missing_cols:
        raise ValueError(f"{len(missing_cols)} model features missing from input, e.g. {missing_cols[:5]}")
    if "Age" not in df.columns:
        raise ValueError("input needs an 'Age' column (years at recording)")

    X = df[feats].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    pct_missing = np.isnan(X).mean(axis=1)

    med = np.array([model["impute_medians"][f] for f in feats])
    X = np.where(np.isnan(X), med[None, :], X)

    age_cfg = model["age_adjustment"]
    age = pd.to_numeric(df["Age"], errors="coerce").to_numpy(dtype=float)
    age = np.where(np.isfinite(age), age, age_cfg["median_age_for_missing"])
    slope = np.array([age_cfg["models"][f]["slope"] for f in feats])
    icpt = np.array([age_cfg["models"][f]["intercept"] for f in feats])
    X = X - (age[:, None] * slope[None, :] + icpt[None, :])

    qs = model["quantile_scaling"]
    probs = np.asarray(qs["percentiles"], dtype=float) / 100.0
    Z = np.column_stack([_quantile_scale(X[:, j], np.asarray(qs["values"][f]), probs)
                         for j, f in enumerate(feats)])

    lr = model["logistic_regression"]
    s = Z @ np.asarray(lr["coef"]) + lr["intercept"]

    cal = model["calibration"]
    u = 100.0 * (s - cal["anchor_hc"]) / (cal["anchor_pd"] - cal["anchor_hc"])
    dpi = np.clip(100.0 * (u - cal["u_min"]) / (cal["u_max"] - cal["u_min"]), 0, 100)

    out = df.drop(columns=feats).copy()
    out["DPI"] = dpi
    out["logit_score"] = s
    out["pct_missing"] = pct_missing
    out["flag_incomplete"] = pct_missing > 0.20
    return out


def _read(path: str) -> pd.DataFrame:
    return pd.read_excel(path) if str(path).lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)


def check(model: dict) -> bool:
    got = score(pd.read_csv(EXAMPLES / "example_recordings.csv"), model)
    exp = pd.read_csv(EXAMPLES / "expected_dpi.csv")
    diff = np.abs(got["DPI"].to_numpy() - exp["DPI"].to_numpy())
    for eid, g, e in zip(exp["ExampleID"], got["DPI"], exp["DPI"]):
        print(f"{eid}: DPI {g:.6f} (expected {e:.6f})")
    ok = bool(np.all(diff < 1e-6))
    print("PASS: installation reproduces the expected DPI." if ok else
          f"FAIL: largest difference {diff.max():.2e}. Check package versions against requirements.txt.")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="CSV or XLSX, one row per recording")
    ap.add_argument("--output", help="output CSV")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="model_artifacts.json")
    ap.add_argument("--check", action="store_true", help="score the bundled examples and compare with expected DPI")
    a = ap.parse_args()
    if a.check:
        raise SystemExit(0 if check(load_model(a.model)) else 1)
    if not (a.input and a.output):
        ap.error("--input and --output are required (or use --check)")
    res = score(_read(a.input), load_model(a.model))
    res.to_csv(a.output, index=False)
    print(f"Scored {len(res)} recordings -> {a.output} "
          f"({int(res['flag_incomplete'].sum())} flagged >20% features missing)")


if __name__ == "__main__":
    main()
