"""Evaluation stage: model tests, segment errors, bootstrap confidence intervals and the BLESS gate.

Usage:  python code/evaluate.py   (uses the saved predictions, no retraining)
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common import ROLES, SPLIT, load_params, out_path, read_json, specs_dir, write_json

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# ---------------------------------------------------------------- metrics
def bootstrap_ci(abs_err: np.ndarray, sq_err: np.ndarray, n_boot: int, seed: int) -> dict:
    """95% percentile bootstrap intervals for MAE and RMSE (resampling trips with replacement)."""
    rng = np.random.default_rng(seed)
    n = len(abs_err)
    maes, rmses = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        maes[b] = abs_err[idx].mean()
        rmses[b] = np.sqrt(sq_err[idx].mean())
    return {"MAE_ci_low": float(np.percentile(maes, 2.5)), "MAE_ci_high": float(np.percentile(maes, 97.5)),
            "RMSE_ci_low": float(np.percentile(rmses, 2.5)), "RMSE_ci_high": float(np.percentile(rmses, 97.5))}


def summarise(df: pd.DataFrame) -> dict:
    err = df["y_pred"] - df["y_true"]
    ss_res = float((err ** 2).sum())
    ss_tot = float(((df["y_true"] - df["y_true"].mean()) ** 2).sum())
    mean_y = float(df["y_true"].mean())
    mae = float(err.abs().mean())
    return {"n": int(len(df)), "mean_duration_min": mean_y, "MAE_min": mae,
            "RMSE_min": float(np.sqrt((err ** 2).mean())), "R2": 1 - ss_res / ss_tot if ss_tot else np.nan,
            "bias_min": float(err.mean()), "relative_MAE_pct": 100 * mae / mean_y,
            "within_5min_pct": float(100 * (err.abs() <= 5).mean())}


# ---------------------------------------------------------------- segments
def add_segments(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    ev = params["evaluation"]
    out = df.copy()
    labels, edges = [], [0]
    for name, (lo, hi) in ev["hour_bands"].items():
        labels.append(name)
        edges.append(hi)
    out["hour_band"] = pd.cut(out["pickup_hour"], bins=edges, labels=labels, right=False).astype(str)
    out["day_of_week"] = out["pickup_dow"].map(dict(enumerate(DOW)))
    out["day_type"] = np.where(out["is_weekend"] == 1, "weekend", "weekday")
    b = ev["distance_bands_mi"]
    out["distance_band"] = pd.cut(out["trip_distance"], bins=b,
                                  labels=[f"{b[i]}-{b[i+1]} mi" for i in range(len(b) - 1)], right=False).astype(str)
    out["airport"] = np.where(out["is_airport_trip"] == 1, "airport", "non-airport")
    out["booking"] = np.where(out["is_app_dispatched"] == 1, "app-dispatched", "street hail")
    return out


SEGMENTS = ["pu_borough", "hour_band", "day_of_week", "day_type", "distance_band", "airport", "booking", "route_level"]


def segment_table(df: pd.DataFrame, month: str, min_size: int) -> pd.DataFrame:
    overall = df["y_pred"].sub(df["y_true"]).abs().mean()
    rows = []
    for seg in SEGMENTS:
        for val, g in df.groupby(seg, observed=True):
            s = summarise(g)
            rows.append({"month": month, "segment": seg, "value": str(val), "n": s["n"],
                         "share_pct": 100 * s["n"] / len(df), "mean_duration_min": s["mean_duration_min"],
                         "MAE_min": s["MAE_min"], "relative_MAE_pct": s["relative_MAE_pct"], "bias_min": s["bias_min"],
                         "MAE_ratio_vs_overall": s["MAE_min"] / overall, "reliable_size": s["n"] >= min_size})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- gates
def bless(champion: pd.DataFrame, challenger: pd.DataFrame, params: dict) -> dict:
    """BLESS gate. Both frames must contain the same trips. The challenger passes only if its overall MAE
    is lower and no large segment is more than max_segment_degradation worse. A person still approves it."""
    gate = params["bless_gate"]
    min_size = params["evaluation"]["min_segment_size"]
    ch_mae = champion["y_pred"].sub(champion["y_true"]).abs().mean()
    cl_mae = challenger["y_pred"].sub(challenger["y_true"]).abs().mean()
    reasons = []
    if gate["challenger_must_beat_champion_mae"] and not cl_mae < ch_mae:
        reasons.append(f"overall MAE not improved ({cl_mae:.3f} vs champion {ch_mae:.3f})")
    seg_checks = []
    for seg in gate["segments"]:
        a = champion.assign(ae=champion["y_pred"].sub(champion["y_true"]).abs()).groupby(seg, observed=True)["ae"]
        b = challenger.assign(ae=challenger["y_pred"].sub(challenger["y_true"]).abs()).groupby(seg, observed=True)["ae"]
        t = pd.DataFrame({"n": a.size(), "champion_MAE": a.mean(), "challenger_MAE": b.mean()})
        t = t[t["n"] >= min_size]
        t["change_pct"] = 100 * (t["challenger_MAE"] / t["champion_MAE"] - 1)
        for val, r in t.iterrows():
            seg_checks.append({"segment": seg, "value": str(val), **{k: float(v) for k, v in r.items()}})
            if r["change_pct"] > 100 * gate["max_segment_degradation"]:
                reasons.append(f"{seg}={val} worse by {r['change_pct']:.1f}%")
    return {"blessed": not reasons, "decision": "BLESSED" if not reasons else "NOT_BLESSED",
            "champion_MAE": float(ch_mae), "challenger_MAE": float(cl_mae),
            "improvement_pct": float(100 * (1 - cl_mae / ch_mae)), "reasons": reasons, "segment_checks": seg_checks}


def model_tests(summary: pd.DataFrame, seg: pd.DataFrame, metrics_csv: pd.DataFrame, cv_mae: float,
                val_month: str, params: dict) -> pd.DataFrame:
    """Automated model performance tests on the validation month."""
    t = params["evaluation"]["model_tests"]
    v = summary.set_index("month").loc[val_month]
    base = metrics_csv[(metrics_csv["model"] == "route median duration") & (metrics_csv["month"] == val_month)]
    base_mae = float(base["MAE_min"].iloc[0]) if len(base) else np.nan
    improvement = 1 - v["MAE_min"] / base_mae
    gap = v["MAE_min"] / cv_mae - 1
    big = seg[(seg["month"] == val_month) & seg["reliable_size"]].copy()
    big["rel_ratio"] = big["relative_MAE_pct"] / v["relative_MAE_pct"]
    worst = big.sort_values("rel_ratio", ascending=False).iloc[0]
    worst_abs = big.sort_values("MAE_ratio_vs_overall", ascending=False).iloc[0]
    rows = [
        ("beats route-median rule", f">= {t['min_improvement_vs_route_baseline']:.0%} lower MAE",
         f"{improvement:.1%} (baseline {base_mae:.2f})", improvement >= t["min_improvement_vs_route_baseline"]),
        ("explains variance", f"R2 >= {t['min_r2_validation']}", f"{v['R2']:.3f}", v["R2"] >= t["min_r2_validation"]),
        ("unbiased", f"|bias| <= {t['max_abs_bias_min']} min", f"{v['bias_min']:+.2f} min",
         abs(v["bias_min"]) <= t["max_abs_bias_min"]),
        ("generalises beyond training month", f"validation MAE <= CV MAE + {t['max_cv_to_validation_gap']:.0%}",
         f"+{gap:.1%} (CV {cv_mae:.2f} -> {v['MAE_min']:.2f})", gap <= t["max_cv_to_validation_gap"]),
        ("no badly served large segment", f"segment relative MAE <= {t['max_segment_relative_mae_ratio']}x overall",
         f"worst {worst['segment']}={worst['value']}: {worst['rel_ratio']:.2f}x "
         f"(absolute view: {worst_abs['segment']}={worst_abs['value']} {worst_abs['MAE_ratio_vs_overall']:.2f}x)",
         worst["rel_ratio"] <= t["max_segment_relative_mae_ratio"]),
    ]
    return pd.DataFrame(rows, columns=["test", "threshold", "observed", "passed"])


# ---------------------------------------------------------------- figures
def figures(seg: pd.DataFrame, preds: dict, out_dir) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(exist_ok=True)
    saved = []
    for segname, fname, order in [
        ("hour_band", "mae_by_hour_band.png", ["night", "am_peak", "midday", "pm_peak", "evening"]),
        ("distance_band", "mae_by_distance_band.png", None),
        ("pu_borough", "mae_by_borough.png", None),
    ]:
        d = seg[(seg["segment"] == segname) & seg["reliable_size"]]
        p = d.pivot(index="value", columns="month", values="MAE_min")
        p = p.reindex(order) if order else p.sort_values(p.columns[-1])
        ax = p.plot(kind="bar", figsize=(7, 3.6), width=0.8)
        ax.set_ylabel("MAE (minutes)")
        ax.set_xlabel("")
        ax.set_title(f"Prediction error by {segname.replace('_', ' ')}")
        ax.legend(title="month", fontsize=8)
        plt.xticks(rotation=0 if segname != "pu_borough" else 20)
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=150)
        plt.close()
        saved.append(fname)
    m = sorted(preds)[-1]
    d = preds[m]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    hb = ax.hexbin(d["y_true"], d["y_pred"], gridsize=60, extent=(0, 90, 0, 90), mincnt=1, bins="log", cmap="Blues")
    ax.plot([0, 90], [0, 90], color="black", lw=0.8)
    ax.set_xlabel("actual duration (min)")
    ax.set_ylabel("predicted duration (min)")
    ax.set_title(f"Predicted vs actual, {m}")
    fig.colorbar(hb, ax=ax, label="trips (log)")
    plt.tight_layout()
    plt.savefig(out_dir / "pred_vs_actual.png", dpi=150)
    plt.close()
    saved.append("pred_vs_actual.png")
    return saved


def flaml_search_figure(log_path, out_dir, budget_s: float) -> str | None:
    """Plot every FLAML trial (CV MAE against time) by model family, with the best MAE so far."""
    if not log_path.exists():
        return None
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    trials = [r for r in (json.loads(line) for line in log_path.read_text().splitlines() if line.strip())
              if "trial_time" in r]
    colours = {"catboost": "#1f77b4", "lgbm": "#2ca02c", "xgboost": "#ff7f0e", "rf": "#9467bd", "extra_tree": "#8c564b"}
    names = {"catboost": "CatBoost", "lgbm": "LightGBM", "xgboost": "XGBoost", "rf": "Random Forest",
             "extra_tree": "Extra Trees"}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    best, bx, by = float("inf"), [], []
    for r in trials:
        ax.scatter(r["wall_clock_time"], r["validation_loss"], s=22, alpha=0.8, zorder=3,
                   color=colours.get(r["learner"], "grey"))
        best = min(best, r["validation_loss"])
        bx.append(r["wall_clock_time"])
        by.append(best)
    ax.step(bx, by, where="post", color="black", lw=1.2, label="Best so far", zorder=4)
    for k, c in colours.items():
        if any(r["learner"] == k for r in trials):
            ax.scatter([], [], color=c, s=22, label=names[k])
    lo = min(by)
    ax.set_ylim(lo - 0.15, lo + 3.65)  # zoom in; a few very poor early trials are above this range
    ax.axvline(budget_s, color="grey", ls="--", lw=1)
    ax.text(budget_s * 0.985, lo + 0.3, f"{budget_s:.0f} s budget", fontsize=8, color="grey", ha="right")
    ax.set_xlabel("Elapsed search time (s)")
    ax.set_ylabel("5-fold CV MAE (min)")
    ax.set_title("FLAML search on the training sample", fontsize=10)
    ax.legend(fontsize=7.5, ncol=3, loc="upper right", frameon=False)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "flaml_search.png", dpi=150)
    plt.close()
    return "flaml_search.png"


# ---------------------------------------------------------------- main
def pace_tables(preds: dict, ref_month: str, min_route_trips: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pace per month (minutes per metered mile) and the change in median duration on routes with at least
    min_route_trips trips in both months. Metered distance is used only here, never as a model feature."""
    pace = pd.DataFrame([{
        "month": m, "n": len(d), "mean_duration_min": d["y_true"].mean(),
        "mean_metered_distance_mi": d["trip_distance"].mean(),
        "aggregate_min_per_mile": d["y_true"].sum() / d["trip_distance"].sum(),
        "median_min_per_mile": (d["y_true"] / d["trip_distance"]).median()} for m, d in preds.items()])
    keys = ["pulocationid", "dolocationid"]
    ref = preds[ref_month].groupby(keys)["y_true"].agg(["median", "size"])
    rows = []
    for m, d in preds.items():
        if m == ref_month:
            continue
        j = pd.merge(ref, d.groupby(keys)["y_true"].agg(["median", "size"]), left_index=True, right_index=True,
                     how="inner", suffixes=("_ref", "_new"))
        j = j[(j["size_ref"] >= min_route_trips) & (j["size_new"] >= min_route_trips)]
        change = 100 * (j["median_new"] / j["median_ref"] - 1)
        rows.append({"comparison": f"{ref_month} vs {m}", "routes_compared": len(j),
                     "trips_covered_new_month": int(j["size_new"].sum()),
                     "median_route_change_pct": change.median(),
                     "trip_weighted_mean_change_pct": float(np.average(change, weights=j["size_new"])),
                     "share_of_routes_slower_pct": 100 * (change > 0).mean(),
                     "min_trips_per_route_each_month": min_route_trips})
    return pace, pd.DataFrame(rows)


def main() -> int:
    params = load_params()
    specs = specs_dir(params)
    months = {r: params["months"][r] for r in ROLES}
    n_boot, seed = params["evaluation"]["bootstrap_resamples"], params["seed"]
    min_size = params["evaluation"]["min_segment_size"]

    preds = {m: add_segments(pd.read_parquet(out_path(params, "predictions", f"pred_main_{m}.parquet")), params)
             for m in months.values()}

    # 1. Overall metrics with 95% bootstrap confidence intervals
    rows = []
    for role, m in months.items():
        d = preds[m]
        err = (d["y_pred"] - d["y_true"]).to_numpy()
        rows.append({"month": m, "split": SPLIT[role], **summarise(d),
                     **bootstrap_ci(np.abs(err), err ** 2, n_boot, seed)})
    summary = pd.DataFrame(rows)
    summary.to_csv(out_path(params, "evaluation", "eval_overall_with_ci.csv"), index=False, float_format="%.4f")

    # 2. Validation baseline used by the retraining trigger (fixed BEFORE October is examined)
    val = summary.set_index("month").loc[months["validation"]]
    write_json({"month": months["validation"], "MAE_min": val["MAE_min"], "MAE_ci_low": val["MAE_ci_low"],
                "MAE_ci_high": val["MAE_ci_high"], "RMSE_min": val["RMSE_min"], "n": int(val["n"]),
                "bootstrap_resamples": n_boot}, specs / "validation_baseline.json")

    # 3. Segmented error analysis
    seg = pd.concat([segment_table(preds[m], m, min_size) for m in months.values()], ignore_index=True)
    seg.to_csv(out_path(params, "evaluation", "segment_errors.csv"), index=False, float_format="%.4f")

    # 4. Automated model performance tests
    best = read_json(specs / "best_config_main.json")
    tests = model_tests(summary, seg, pd.read_csv(out_path(params, "training", "metrics_main.csv")), best["cv_MAE_min"],
                        months["validation"], params)
    tests.to_csv(out_path(params, "evaluation", "model_tests.csv"), index=False)

    # 5. Leakage comparison on identical trips (if the demo was run)
    leak_rows = []
    for m in (months["validation"], months["production"]):
        f = out_path(params, "predictions", f"pred_leakage_demo_{m}.parquet")
        if f.exists():
            lk = pd.read_parquet(f)
            leak_rows.append({"month": m, "main_MAE": summarise(preds[m])["MAE_min"],
                              "leakage_demo_MAE": summarise(lk)["MAE_min"]})
    if leak_rows:
        lk = pd.DataFrame(leak_rows)
        lk["optimism_pct"] = 100 * (1 - lk["leakage_demo_MAE"] / lk["main_MAE"])
        lk.to_csv(out_path(params, "evaluation", "leakage_comparison.csv"), index=False, float_format="%.4f")

    # 6. Post-trip pace analysis (metered distance used only here, never as a feature)
    pace, route_change = pace_tables(preds, months["reference"],
                                     params["features"]["route_lookup"]["min_trips_route"])
    pace.to_csv(out_path(params, "evaluation", "pace_by_month.csv"), index=False, float_format="%.4f")
    route_change.to_csv(out_path(params, "evaluation", "route_duration_change.csv"), index=False, float_format="%.4f")

    figs = figures(seg, preds, out_path(params, "figures"))
    search_fig = flaml_search_figure(out_path(params, "training", "flaml_log_main.jsonl"),
                                     out_path(params, "figures"), params["automl"]["time_budget_s"])
    if search_fig:
        figs.append(search_fig)

    # Print a short summary
    pd.set_option("display.width", 200)
    print("Overall performance with 95% bootstrap CI:")
    print(summary[["month", "split", "n", "MAE_min", "MAE_ci_low", "MAE_ci_high", "RMSE_min", "R2", "bias_min",
                   "relative_MAE_pct", "within_5min_pct"]].round(3).to_string(index=False))
    print("\nModel performance tests (validation month):")
    print(tests.to_string(index=False))
    for s in ("hour_band", "distance_band", "pu_borough", "airport", "booking", "day_type"):
        d = seg[(seg["segment"] == s) & seg["reliable_size"]]
        p = d.pivot(index="value", columns="month", values="MAE_min").round(2)
        p["share_pct_" + months["production"]] = d[d["month"] == months["production"]].set_index("value")["share_pct"].round(1)
        print(f"\nMAE by {s}:\n{p.to_string()}")
    if leak_rows:
        print("\nLeakage comparison (same trips):\n" + lk.round(3).to_string(index=False))
    print("\nPace by month (post-trip analysis; metered distance is not a model feature):\n"
          + pace.round(2).to_string(index=False))
    print("\nSame routes, median duration change vs reference month:\n" + route_change.round(1).to_string(index=False))
    print(f"\nValidation baseline for the trigger: MAE {val['MAE_min']:.3f} "
          f"(95% CI {val['MAE_ci_low']:.3f}-{val['MAE_ci_high']:.3f}) -> specs/validation_baseline.json")
    print(f"Figures: {figs}")
    print("ALL MODEL TESTS PASSED" if tests["passed"].all() else "SOME MODEL TESTS FAILED (see model_tests.csv)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
