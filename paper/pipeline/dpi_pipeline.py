"""DPI model fitting (Supplementary Methods S1)."""
from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PACKAGE_ROOT

from pipeline.paths import (
    DATA_DIR as DATA_DIR_DEFAULT, PPMI_AXIVITY_XLSX, BEAT_AXIVITY_XLSX,
    GAIT_META_XLSX, BEAT_META_XLSX,
)

VISIT_ORDER = {
    "bl": 0, "v01": 1, "v1": 1, "v02": 2, "v2": 2, "v04": 4, "v4": 4,
    "v05": 5, "v5": 5, "v06": 6, "v6": 6, "v08": 8, "v8": 8, "v10": 10,
    "vbl": 0, "not in gait": -1,
    0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8,
    99: 99, 100: 100, "99": 99, "100": 100,
}
COHORT_MAP = {1: "Healthy", 2: "Prodromal", 3: "Sick"}
META_COLS = [
    "SubjectID", "Visit", "Cohort", "Sex", "Age", "DeviceID", "SessionID",
    "StartTime", "StopTime", "NumberofDays", "ValidDays6HR", "ValidDays12HR",
    "NonWearDetected", "UpSideDownDetected", "NSD", "NSD_STAGE",
]


RANDOM_STATE = 42
C_LR = 0.005
K_RFE = 117
RFE_POOL = 150
COHORT_OFFSET_DTHRESH = 0.8
ICC_THRESHOLD = -1e9
PD_GAP_YEARS = 1.5
ANCHOR_MAD_K = 2.5
TUKEY_K = 1.5
CHOICE_1_NO_TRANSITIONS = False
RELIABILITY_LAMBDA = 0.9437643077209616

FIT_RUN_MAX = None
AGE_FIX = True
EARLY_PD_MAX_YEARS = 2.0
EARLY_PD_REF = False


def _fix_stale_ages(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy(); st = pd.to_datetime(df["StartTime"], errors="coerce"); age = pd.to_numeric(df["Age"], errors="coerce")
    for _, g in df.assign(_st=st).dropna(subset=["_st"]).sort_values("_st").groupby("SubjectID"):
        a0, t0 = age[g.index[0]], g["_st"].iloc[0]
        if not np.isfinite(a0): continue
        for i, t in zip(g.index[1:], g["_st"].iloc[1:]):
            gap = (t - t0).days / 365.25
            if gap >= 0.5 and (not np.isfinite(age[i]) or abs(age[i] - a0) < 0.05):
                age[i] = a0 + gap
    df["Age"] = age
    return df


def _pd_duration_years(ref: pd.DataFrame) -> np.ndarray:
    out = np.full(len(ref), np.nan)
    g = pd.read_excel(GAIT_META_XLSX, usecols=["PATNO", "visit_date", "duration_yrs"])
    g["visit_date"] = pd.to_datetime(g["visit_date"], errors="coerce")
    bm = (pd.read_excel(BEAT_META_XLSX, usecols=["subject id", "AgeDiagnosedPD"]).dropna()
            .drop_duplicates("subject id").set_index("subject id")["AgeDiagnosedPD"])
    for i, r in ref.reset_index(drop=True).iterrows():
        if r["Group"] != "Sick": continue
        if pd.to_numeric(r["SubjectID"], errors="coerce") > 999:
            s_ = g[g["PATNO"] == int(r["SubjectID"])].dropna(subset=["visit_date"])
            if len(s_):
                j = (s_["visit_date"] - pd.to_datetime(r["StartTime"])).abs().idxmin(); out[i] = s_.at[j, "duration_yrs"]
        else:
            age = pd.to_numeric(r["Age"], errors="coerce")
            out[i] = (age if np.isfinite(age) else np.nan) - bm.get(r["SubjectID"], np.nan)
    return out


def _first_visit(grp: pd.DataFrame) -> pd.DataFrame:
    g = grp.copy()
    g["_vn"] = g["Visit"].map(VISIT_ORDER).fillna(999)
    return (g.sort_values(["SubjectID", "_vn"])
             .drop_duplicates("SubjectID", keep="first")
             .reset_index(drop=True))


def _chron_key(df):
    vn = pd.to_numeric(df["visit_num"], errors="coerce")
    if "Visit_Num" in df.columns:
        return pd.to_numeric(df["Visit_Num"], errors="coerce").fillna(vn)
    return vn


def _first_row(df_subset, sort_col="visit_num"):
    if sort_col == "visit_num":
        df_subset = df_subset.assign(_ord=_chron_key(df_subset)); sort_col = "_ord"
    return (df_subset.sort_values(["SubjectID", sort_col])
                     .drop_duplicates("SubjectID", keep="first")
                     .set_index("SubjectID"))


def _icc_vec(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        arr = arr[None]
    B, n, k = arr.shape
    grand = arr.mean(axis=(1, 2))
    sub_means = arr.mean(axis=2)
    rater_means = arr.mean(axis=1)
    SST = ((arr - grand[:, None, None]) ** 2).sum(axis=(1, 2))
    SS_btw_sub = k * ((sub_means - grand[:, None]) ** 2).sum(axis=1)
    SS_btw_rater = n * ((rater_means - grand[:, None]) ** 2).sum(axis=1)
    SS_err = SST - SS_btw_sub - SS_btw_rater
    BMS = SS_btw_sub / max(n - 1, 1)
    JMS = SS_btw_rater / max(k - 1, 1)
    EMS = SS_err / max((n - 1) * (k - 1), 1)
    denom = BMS + (k - 1) * EMS + k * (JMS - EMS) / n
    return np.where(denom > 0, (BMS - EMS) / denom, np.nan)


@dataclass
class PipelineArtifacts:
    numeric_features: list = field(default_factory=list)
    impute_medians: dict = field(default_factory=dict)
    age_models: dict = field(default_factory=dict)
    median_age: float = 0.0
    cohort_offset_drop_set: set = field(default_factory=set)
    per_feature_icc: dict = field(default_factory=dict)
    icc_kept_features: set = field(default_factory=set)
    rfe_selected: list = field(default_factory=list)
    rfe_idx: np.ndarray = field(default_factory=lambda: np.array([]))
    lr_coef: np.ndarray = field(default_factory=lambda: np.array([]))
    lr_intercept: float = 0.0
    anchor_h: float = 0.0
    anchor_s: float = 0.0
    smin: float = 0.0
    smax: float = 0.0


def load_and_preprocess():
    df1 = pd.read_excel(PPMI_AXIVITY_XLSX)
    df2 = pd.read_excel(BEAT_AXIVITY_XLSX)
    if "NSD_STAGE" not in df1.columns and "NSD_Stage" in df1.columns:
        df1["NSD_STAGE"] = pd.to_numeric(df1["NSD_Stage"].replace({"Not NSD": 0}), errors="coerce")
        df1 = df1.drop(columns="NSD_Stage")

    df1 = df1.dropna(subset=["Cohort"]).copy(); df1["Cohort"] = df1["Cohort"].astype(int)
    df1["Group"] = df1["Cohort"].map(COHORT_MAP)
    df2 = df2.dropna(subset=["Cohort"]).copy(); df2["Cohort"] = df2["Cohort"].astype(int)
    df2["Group"] = df2["Cohort"].map(COHORT_MAP)

    shared_cols = sorted(set(df1.columns) & set(df2.columns))
    feature_cols = [c for c in shared_cols if c not in META_COLS]

    use_cols = list(shared_cols)
    for col in ("Group", "NSD", "NSD_STAGE", "Visit_Num", "Run"):
        if col not in use_cols and col in df1.columns: use_cols.append(col)
    df1_s = df1[[c for c in use_cols if c in df1.columns]].copy()
    df2_s = df2[[c for c in use_cols if c in df2.columns]].copy()
    for col in ("NSD", "NSD_STAGE", "Visit_Num", "Run"):
        if col not in df2_s.columns: df2_s[col] = np.nan
    if AGE_FIX:
        df1_s = _fix_stale_ages(df1_s); df2_s = _fix_stale_ages(df2_s)
    for df_ in (df1_s, df2_s):
        df_["_fit"] = ~(pd.to_numeric(df_["Run"], errors="coerce") > FIT_RUN_MAX) if FIT_RUN_MAX else True

    hc_all = pd.concat([df1_s[df1_s.Group == "Healthy"], df2_s[df2_s.Group == "Healthy"]], ignore_index=True)
    sick_all = pd.concat([df1_s[df1_s.Group == "Sick"], df2_s[df2_s.Group == "Sick"]], ignore_index=True)
    prod_all = df1_s[df1_s.Group == "Prodromal"].copy()

    hc_first = _first_visit(hc_all[hc_all["_fit"]]); sick_first = _first_visit(sick_all[sick_all["_fit"]])
    ref = pd.concat([hc_first, sick_first], ignore_index=True)
    if EARLY_PD_REF:
        _dur = _pd_duration_years(ref)
        ref = ref[(ref["Group"] != "Sick").values | (_dur <= EARLY_PD_MAX_YEARS)].reset_index(drop=True)

    numeric_features = [
        c for c in feature_cols
        if pd.api.types.is_numeric_dtype(ref[c]) and ref[c].isna().mean() < 0.5
    ]

    all_groups = pd.concat([hc_all, sick_all, prod_all], ignore_index=True)
    all_features = all_groups[numeric_features].copy()
    ref_features = ref[numeric_features].copy()

    impute_medians = {}
    for c in numeric_features:
        med = ref_features[c].median(); impute_medians[c] = med
        all_features[c] = all_features[c].fillna(med); ref_features[c] = ref_features[c].fillna(med)

    near_zero = ref_features.std() < 1e-10
    drop_cols = near_zero[near_zero].index.tolist()
    if drop_cols:
        ref_features = ref_features.drop(columns=drop_cols)
        all_features = all_features.drop(columns=drop_cols)
        numeric_features = [c for c in numeric_features if c not in drop_cols]
        for c in drop_cols: impute_medians.pop(c, None)

    if CHOICE_1_NO_TRANSITIONS:
        trans_drop = [c for c in numeric_features if "Transition" in c]
        if trans_drop:
            ref_features = ref_features.drop(columns=trans_drop)
            all_features = all_features.drop(columns=trans_drop)
            numeric_features = [c for c in numeric_features if c not in trans_drop]
            for c in trans_drop: impute_medians.pop(c, None)

    ref_ages = ref["Age"].values; all_ages = all_groups["Age"].values
    median_age = float(np.nanmedian(ref_ages))
    ref_ages_f = np.where(np.isfinite(ref_ages), ref_ages, median_age).reshape(-1, 1)
    all_ages_f = np.where(np.isfinite(all_ages), all_ages, median_age).reshape(-1, 1)
    age_models = {}
    for c in numeric_features:
        m = LinearRegression().fit(ref_ages_f, ref_features[c].values); age_models[c] = m
        ref_features[c] = ref_features[c].values - m.predict(ref_ages_f)
        all_features[c] = all_features[c].values - m.predict(all_ages_f)

    scaler = QuantileTransformer(output_distribution="uniform", random_state=RANDOM_STATE)
    ref_scaled = scaler.fit_transform(ref_features.values)
    all_scaled = scaler.transform(all_features.values)
    y_ref = (ref["Group"].values == "Sick").astype(int)
    ref_mask = np.ones(len(ref), bool)
    if EARLY_PD_MAX_YEARS is not None:
        ref_mask = (y_ref == 0) | (_pd_duration_years(ref) <= EARLY_PD_MAX_YEARS)

    return {
        "ref_mask": ref_mask,
        "all_groups": all_groups,
        "ref": ref,
        "y_ref": y_ref,
        "numeric_features": numeric_features,
        "ref_features_adj": ref_features,
        "all_features_adj": all_features,
        "ref_scaled": ref_scaled,
        "all_scaled": all_scaled,
        "impute_medians": impute_medians,
        "age_models": age_models,
        "scaler": scaler,
        "median_age": median_age,
    }


def cohort_offset_drop(d):
    features = list(d["numeric_features"])
    long = d["all_groups"].copy()
    long = long[long["_fit"].astype(bool)] if "_fit" in long else long
    long["_vn"] = long["Visit"].map(VISIT_ORDER).fillna(999)
    hc = long[long["Group"] == "Healthy"].sort_values(["SubjectID", "_vn"])

    is_ppmi = lambda sid: pd.to_numeric(sid, errors="coerce") > 999
    v0_p, age_p, v0_b, age_b = [], [], [], []
    for sid, sub in hc.groupby("SubjectID"):
        first = sub.iloc[0]
        vec = first[features].values.astype(float)
        a = float(first["Age"]) if np.isfinite(first["Age"]) else d["median_age"]
        if is_ppmi(sid):
            v0_p.append(vec); age_p.append(a)
        else:
            v0_b.append(vec); age_b.append(a)
    V0_p = np.vstack(v0_p) if v0_p else np.empty((0, len(features)))
    V0_b = np.vstack(v0_b) if v0_b else np.empty((0, len(features)))
    A0_p, A0_b = np.array(age_p), np.array(age_b)

    slopes = np.array([float(d["age_models"][f].coef_[0]) for f in features])
    intercepts = np.array([float(d["age_models"][f].intercept_) for f in features])
    V0_p_adj = V0_p - (A0_p[:, None] * slopes[None, :] + intercepts[None, :]) if len(V0_p) else V0_p
    V0_b_adj = V0_b - (A0_b[:, None] * slopes[None, :] + intercepts[None, :]) if len(V0_b) else V0_b

    rows = []
    for j, feat in enumerate(features):
        p = V0_p_adj[:, j] if len(V0_p_adj) else np.array([])
        b = V0_b_adj[:, j] if len(V0_b_adj) else np.array([])
        p = p[np.isfinite(p)]; b = b[np.isfinite(b)]
        if len(p) < 3 or len(b) < 3:
            cd = np.nan
        else:
            mp, mb = p.mean(), b.mean()
            vp, vb = p.var(ddof=1), b.var(ddof=1)
            np_, nb = len(p), len(b)
            pooled = ((np_ - 1) * vp + (nb - 1) * vb) / (np_ + nb - 2)
            cd = (mp - mb) / np.sqrt(pooled) if pooled > 0 else np.nan
        rows.append({"feature": feat, "cohen_d": cd, "abs_d": abs(cd) if cd == cd else np.nan})
    df = pd.DataFrame(rows)
    drop_set = set(df[df["abs_d"] > COHORT_OFFSET_DTHRESH]["feature"].tolist())
    return drop_set, df


def per_feature_icc_hc_only(d, allowed: set):
    features = list(d["numeric_features"])
    long = d["all_groups"].copy()
    long = long[long["_fit"].astype(bool)] if "_fit" in long else long
    long["_vn"] = pd.to_numeric(long["Visit"].map(VISIT_ORDER), errors="coerce")
    long = long.dropna(subset=["_vn"])
    hc = long[long["Group"] == "Healthy"].sort_values(["SubjectID", "_vn"])

    is_ppmi = lambda sid: pd.to_numeric(sid, errors="coerce") > 999
    v0, v1, a0, a1, n_ppmi, n_beat = [], [], [], [], 0, 0
    for sid, sub in hc.groupby("SubjectID"):
        if len(sub) < 2: continue
        v0.append(sub.iloc[0][features].values.astype(float))
        v1.append(sub.iloc[1][features].values.astype(float))
        a0.append(float(sub.iloc[0]["Age"]) if np.isfinite(sub.iloc[0]["Age"]) else d["median_age"])
        a1.append(float(sub.iloc[1]["Age"]) if np.isfinite(sub.iloc[1]["Age"]) else d["median_age"])
        if is_ppmi(sid): n_ppmi += 1
        else: n_beat += 1

    V0 = np.vstack(v0); V1 = np.vstack(v1)
    A0, A1 = np.array(a0), np.array(a1)

    slopes = np.array([float(d["age_models"][f].coef_[0]) for f in features])
    intercepts = np.array([float(d["age_models"][f].intercept_) for f in features])
    V0_adj = V0 - (A0[:, None] * slopes[None, :] + intercepts[None, :])
    V1_adj = V1 - (A1[:, None] * slopes[None, :] + intercepts[None, :])

    icc = {}
    for j, feat in enumerate(features):
        if feat not in allowed:
            icc[feat] = np.nan; continue
        pair = np.column_stack([V0_adj[:, j], V1_adj[:, j]])
        mask = np.isfinite(pair).all(axis=1)
        if mask.sum() < 8: icc[feat] = np.nan; continue
        icc[feat] = float(_icc_vec(pair[mask][None])[0])
    return icc, n_ppmi, n_beat


def fit_model(d, drop_set: set, icc_map: dict):
    X = d["ref_scaled"]; y = d["y_ref"]
    rm = d.get("ref_mask")
    if rm is not None and len(rm) == len(y): X, y = X[rm], y[rm]
    features = list(d["numeric_features"])
    iccs_raw = np.array([icc_map.get(c, np.nan) for c in features])
    med = np.nanmedian(iccs_raw[np.isfinite(iccs_raw)])
    iccs = np.where(np.isfinite(iccs_raw), iccs_raw, med)
    drop_mask = np.array([f in drop_set for f in features])
    iccs[drop_mask] = -np.inf
    keep_idx = np.where(iccs >= ICC_THRESHOLD)[0]
    if len(keep_idx) < K_RFE + 1:
        raise RuntimeError(f"Only {len(keep_idx)} features survive ICC>={ICC_THRESHOLD}")

    X_keep = X[:, keep_idx]
    if RELIABILITY_LAMBDA is not None:
        Fst, _ = f_classif(X_keep, y)
        disc = np.nan_to_num(Fst, nan=0.0)
        rel = np.clip(iccs[keep_idx], 0.01, 1.0)
        nz = lambda v: 0.01 + 0.99 * (v - np.min(v)) / (np.ptp(v) + 1e-12)
        comb = nz(disc) ** (1 - RELIABILITY_LAMBDA) * nz(rel) ** RELIABILITY_LAMBDA
        top = np.argsort(-comb)[:K_RFE]
        rfe_idx = keep_idx[top]
    else:
        pool = min(RFE_POOL, X_keep.shape[1])
        pre = SelectKBest(f_classif, k=pool).fit(X_keep, y)
        pool_local = pre.get_support(indices=True)
        Xp = X_keep[:, pool_local]
        base = LogisticRegression(penalty="l2", C=C_LR, solver="lbfgs", max_iter=10000,
                                  random_state=RANDOM_STATE, class_weight="balanced")
        n_rem = Xp.shape[1] - K_RFE
        step = max(1, min(25, max(1, n_rem // 12)))
        rfe = RFE(estimator=clone(base), n_features_to_select=K_RFE, step=step)
        rfe.fit(Xp, y)
        rfe_idx = keep_idx[pool_local[rfe.support_]]
    lr = LogisticRegression(penalty="l2", C=C_LR, solver="lbfgs", max_iter=10000,
                            random_state=RANDOM_STATE, class_weight="balanced")
    lr.fit(X[:, rfe_idx], y)
    return rfe_idx, lr, set(keep_idx.tolist())


def calibrate_dpi(score_ref, score_all, y_ref, all_groups):
    ah = float(np.median(score_ref[y_ref == 0]))
    asick = float(np.median(score_ref[y_ref == 1]))
    denom_a = asick - ah
    if abs(denom_a) < 1e-12:
        return (lambda r: np.zeros_like(r, dtype=float)), ah, asick, 0.0, 0.0

    def to_anchor(r): return (r - ah) / denom_a * 100.0
    anchor_all = to_anchor(score_all)
    ag = all_groups.copy()
    ag["DPI_anchor"] = anchor_all
    if "_fit" in ag: ag = ag[ag["_fit"].astype(bool)]
    ag["_vn"] = pd.to_numeric(ag["Visit"].map(VISIT_ORDER), errors="coerce").fillna(999)
    first_anchor = (ag.sort_values("_vn").groupby("SubjectID").first()["DPI_anchor"].values)
    q1, q3 = np.percentile(first_anchor, [25, 75])
    iqr = q3 - q1; lo, hi = q1 - TUKEY_K * iqr, q3 + TUKEY_K * iqr
    valid = first_anchor[(first_anchor >= lo) & (first_anchor <= hi)]
    if len(valid) >= 2:
        smin, smax = float(valid.min()), float(valid.max())
    else:
        smin, smax = float(first_anchor.min()), float(first_anchor.max())
    span = smax - smin
    if span <= 1e-12:
        return (lambda r: np.zeros_like(r, dtype=float)), ah, asick, smin, smax

    def to_dpi(r):
        x = ((r - ah) / denom_a * 100.0 - smin) / span * 100.0
        return np.clip(x, 0, 100)
    return to_dpi, ah, asick, smin, smax


def run_pipeline() -> tuple[PipelineArtifacts, dict]:
    print("Stage 1-13: load and preprocess ...")
    d = load_and_preprocess()
    print(f"  Numeric features: {len(d['numeric_features'])}")

    print("Stage 14-15: cohort-offset diagnostic ...")
    drop_set, cohort_df = cohort_offset_drop(d)
    print(f"  Cohort-offset drops: {len(drop_set)} features")

    print("Stage 16-17: HC-only ICC ...")
    surviving = set(d["numeric_features"]) - drop_set
    icc_map, n_ppmi_hc, n_beat_hc = per_feature_icc_hc_only(d, allowed=surviving)
    print(f"  ICC cohort: {n_ppmi_hc} PPMI HC + {n_beat_hc} BeAT HC pairs")

    print("Stage 18-20: feature selection + LR fit ...")
    rfe_idx, lr, kept_idx = fit_model(d, drop_set, icc_map)
    features = list(d["numeric_features"])
    rfe_features = [features[i] for i in rfe_idx]
    print(f"  K selected: {len(rfe_idx)} (any Transition? {sum(1 for f in rfe_features if 'Transition' in f)})")

    print("Stage 21-23: anchor + calibrate ...")
    rm = d.get("ref_mask", np.ones(len(d["y_ref"]), bool))
    s_ref = lr.decision_function(d["ref_scaled"][rm][:, rfe_idx])
    s_all = lr.decision_function(d["all_scaled"][:, rfe_idx])
    to_dpi, ah, asick, smin, smax = calibrate_dpi(s_ref, s_all, d["y_ref"][rm], d["all_groups"])
    dpi_all = to_dpi(s_all)
    print(f"  anchor_h={ah:.3f} anchor_s={asick:.3f} smin={smin:.3f} smax={smax:.3f}")

    long = d["all_groups"].copy()
    long["DPI"] = dpi_all
    long["pct_missing"] = d["all_groups"][rfe_features].isna().mean(axis=1).values
    long["visit_num"] = long["Visit"].map(VISIT_ORDER).fillna(999)

    artifacts = PipelineArtifacts(
        numeric_features=features,
        impute_medians=d["impute_medians"],
        age_models={f: {"slope": float(d["age_models"][f].coef_[0]),
                        "intercept": float(d["age_models"][f].intercept_)}
                    for f in features},
        median_age=d["median_age"],
        cohort_offset_drop_set=drop_set,
        per_feature_icc=icc_map,
        icc_kept_features=set(features[i] for i in kept_idx),
        rfe_selected=rfe_features,
        rfe_idx=rfe_idx,
        lr_coef=lr.coef_.ravel(),
        lr_intercept=float(lr.intercept_[0]),
        anchor_h=ah, anchor_s=asick, smin=smin, smax=smax,
    )
    results = {
        "d": d, "lr": lr, "long": long, "to_dpi": to_dpi,
        "cohort_diff_df": cohort_df,
    }
    return artifacts, results


if __name__ == "__main__":
    artifacts, res = run_pipeline()
    print("\nDone. Use artifacts and results to generate downstream outputs.")
