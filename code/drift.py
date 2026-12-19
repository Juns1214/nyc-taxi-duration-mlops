"""Drift statistics. Each method is chosen for a variable type (see report, Part E):

  PSI                       numeric + categorical   effect size; the DECISION metric (0.10 moderate, 0.25 major)
  KS statistic D            numeric                 shape difference; D is used, not the p-value, because with
                                                    tens of thousands of trips every tiny shift is "significant"
  Wasserstein distance      numeric                 size of the shift in the variable's own units (minutes, miles)
  Chi-square test           categorical             do category frequencies differ? (reported with its p-value)
  Jensen-Shannon distance   categorical             bounded 0-1 size of a frequency change
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

EPS = 1e-4  # avoids log(0) in PSI for empty bins

NUMERIC = ["route_median_distance"]
CATEGORICAL = ["pulocationid", "dolocationid", "pu_borough", "do_borough", "same_zone", "is_airport_trip",
               "pickup_hour", "pickup_dow", "is_weekend", "is_holiday", "vendorid", "is_app_dispatched"]
TARGET_COL, PRED_COL = "y_true", "y_pred"
HIGH_CARDINALITY_MIN_SHARE = 0.005  # zones below 0.5% of reference trips are pooled into "other"


def _psi(p: np.ndarray, q: np.ndarray) -> float:
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def numeric_drift(ref: pd.Series, cur: pd.Series, bins: int = 10) -> dict:
    ref, cur = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    ks = stats.ks_2samp(ref, cur)
    return {"PSI": _psi(p, q), "KS_D": float(ks.statistic), "KS_p": float(ks.pvalue),
            "Wasserstein": float(stats.wasserstein_distance(ref, cur)),
            "ref_mean": float(ref.mean()), "cur_mean": float(cur.mean()),
            "ref_median": float(np.median(ref)), "cur_median": float(np.median(cur))}


def categorical_drift(ref: pd.Series, cur: pd.Series) -> dict:
    ref, cur = ref.astype(str), cur.astype(str)
    ref_share = ref.value_counts(normalize=True)
    keep = ref_share[ref_share >= HIGH_CARDINALITY_MIN_SHARE].index
    ref_g = ref.where(ref.isin(keep), "other")
    cur_g = cur.where(cur.isin(keep), "other")
    cats = sorted(set(ref_g) | set(cur_g))
    rc = ref_g.value_counts().reindex(cats, fill_value=0).to_numpy()
    cc = cur_g.value_counts().reindex(cats, fill_value=0).to_numpy()
    p, q = rc / rc.sum(), cc / cc.sum()
    table = np.vstack([rc, cc])
    table = table[:, table.sum(axis=0) > 0]
    chi = stats.chi2_contingency(table) if table.shape[1] > 1 else None
    top = pd.Series(q - p, index=cats).abs().sort_values(ascending=False)
    return {"PSI": _psi(p, q), "chi2": float(chi.statistic) if chi else 0.0,
            "chi2_p": float(chi.pvalue) if chi else 1.0, "JS": float(jensenshannon(p, q, base=2)),
            "categories": len(cats), "largest_change": f"{top.index[0]}: {100*p[cats.index(top.index[0])]:.1f}% -> "
                                                       f"{100*q[cats.index(top.index[0])]:.1f}%"}


def severity(psi: float, params: dict) -> str:
    d = params["drift"]
    return "major" if psi >= d["psi_major"] else ("moderate" if psi >= d["psi_moderate"] else "none")


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame, params: dict, include_labels: bool = True) -> pd.DataFrame:
    """All monitored variables for one batch. Target/performance-related rows only when labels exist."""
    d = params["drift"]
    rows = []
    for col in NUMERIC:
        rows.append({"variable": col, "kind": "feature (numeric)", **numeric_drift(ref[col], cur[col], d["psi_bins"])})
    for col in CATEGORICAL:
        rows.append({"variable": col, "kind": "feature (categorical)", **categorical_drift(ref[col], cur[col])})
    rows.append({"variable": "prediction", "kind": "prediction", **numeric_drift(ref[PRED_COL], cur[PRED_COL], d["psi_bins"])})
    if include_labels:
        rows.append({"variable": "target (actual duration)", "kind": "target",
                     **numeric_drift(ref[TARGET_COL], cur[TARGET_COL], d["psi_bins"])})
    t = pd.DataFrame(rows)
    t["severity"] = t["PSI"].apply(lambda v: severity(v, params))
    ks_flag = np.where(t["KS_D"] >= d["ks_d_critical"], "critical", np.where(t["KS_D"] >= d["ks_d_warning"], "warning", "-"))
    js_flag = np.where(t["JS"] >= d["js_critical"], "critical", np.where(t["JS"] >= d["js_warning"], "warning", "-"))
    t["KS_level"] = np.where(t["KS_D"].notna(), ks_flag, "")
    t["JS_level"] = np.where(t["JS"].notna(), js_flag, "")
    t["p_value_says_drift"] = np.where(t["KS_p"].notna(), t["KS_p"] < 0.05, t["chi2_p"] < 0.05)
    return t


def aa_noise_floor(ref: pd.DataFrame, params: dict, batch_size: int, repeats: int = 20, seed: int = 0) -> pd.DataFrame:
    """A/A test: compare the reference with random reference subsets of batch size. Any 'drift'
    found here is pure sampling noise, so thresholds must sit well above these values."""
    rng = np.random.default_rng(seed)
    out = []
    for r in range(repeats):
        idx = rng.choice(len(ref), size=batch_size, replace=False)
        rest = np.setdiff1d(np.arange(len(ref)), idx)  # disjoint halves: no trip is compared with itself
        t = drift_table(ref.iloc[rest], ref.iloc[idx], params)
        t["repeat"] = r
        out.append(t)
    a = pd.concat(out)
    return a.groupby("variable").agg(PSI_max=("PSI", "max"), KS_D_max=("KS_D", "max"), JS_max=("JS", "max"),
                                     p_value_false_alarm_rate=("p_value_says_drift", "mean")).reset_index()
