"""Training stage (equivalent of the TFX Trainer): FLAML AutoML on the reference month.

Usage:
  python code/train.py                   main model: pre-trip features only (deployable candidate)
  python code/train.py --leakage-demo    same pipeline + actual trip_distance (NOT deployable)
  python code/train.py --refit           rebuild the saved best config from the FLAML log, no new search;
                                         writes only metrics to pipeline_output/evidence/refit_check/
  python code/train.py --time-budget 60  quick test run
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from common import ROOT, load_params, month_file, out_path, setup_mlflow, specs_dir, write_json, zone_file
from features import (BASE_FEATURES, apply_route_lookup, build_route_lookup, load_zones,
                      make_features, save_lookup)
from ingest import PICKUP, TARGET, read_month
from validate import row_checks

ROLES = ("reference", "validation", "production")


def regression_metrics(y, yhat) -> dict:
    err = np.abs(np.asarray(y) - np.asarray(yhat))
    return {
        "MAE_min": float(mean_absolute_error(y, yhat)),
        "RMSE_min": float(np.sqrt(mean_squared_error(y, yhat))),
        "R2": float(r2_score(y, yhat)),
        "MedianAE_min": float(np.median(err)),
        "within_5min_pct": float(100 * np.mean(err <= 5)),
    }


def load_sample(params, month) -> pd.DataFrame:
    return pd.read_parquet(out_path(params, "samples", f"sample_{month}.parquet"))


def history_rows(params, months: list[str]) -> pd.DataFrame:
    """Valid trips of the given months that are NOT in that month's training sample."""
    parts = []
    for m in months:
        df = read_month(month_file(params, m))
        valid = ~row_checks(df, m, params)["invalid"]
        sampled = set(load_sample(params, m)["row_id"])
        keep = valid & ~df["row_id"].isin(sampled)
        parts.append(df.loc[keep, ["pulocationid", "dolocationid", "trip_distance", TARGET]])
        del df
    return pd.concat(parts, ignore_index=True)


def leaderboard_from_log(log_path, automl) -> pd.DataFrame:
    """Best cross-validated MAE per model family, plus how many configurations FLAML tried."""
    trials = [json.loads(l) for l in open(log_path, encoding="utf-8") if '"learner"' in l]
    t = pd.DataFrame(trials)
    counts = t.groupby("learner").size() if len(t) else pd.Series(dtype=int)
    rows = []
    for est, loss in automl.best_loss_per_estimator.items():
        rows.append({
            "model_family": est,
            "best_cv_MAE_min": None if loss is None or not np.isfinite(loss) else round(float(loss), 4),
            "configs_tried": int(counts.get(est, 0)),
            "best_config": json.dumps(automl.best_config_per_estimator.get(est)),
        })
    lb = pd.DataFrame(rows).sort_values("best_cv_MAE_min", na_position="last").reset_index(drop=True)
    lb.insert(0, "rank", range(1, len(lb) + 1))
    lb["selected"] = lb["model_family"] == automl.best_estimator
    return lb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leakage-demo", action="store_true")
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--time-budget", type=int)
    args = ap.parse_args()

    from flaml import AutoML

    params = load_params()
    cfg = params["automl"]
    variant = "leakage_demo" if args.leakage_demo else "main"
    tag = f"{variant}_refit" if args.refit else variant  # refit never overwrites the original outputs
    budget = args.time_budget or cfg["time_budget_s"]
    seed = params["seed"]
    specs = specs_dir(params)
    # a refit only checks reproducibility: its metrics go to evidence/, nothing else is written
    result_dir = out_path(params, "evidence", "refit_check") if args.refit else out_path(params, "training")
    result_dir.mkdir(parents=True, exist_ok=True)
    months = {r: params["months"][r] for r in ROLES}
    ref = months["reference"]
    rl = params["features"]["route_lookup"]

    # 1. Route lookups from NON-sampled August trips (feature + rule-based baseline)
    t0 = time.time()
    hist = history_rows(params, [ref])
    lookup = build_route_lookup(hist, rl["min_trips_route"], rl["min_trips_zone"], "trip_distance")
    base_lookup = build_route_lookup(hist, rl["min_trips_route"], rl["min_trips_zone"], TARGET)
    global_median_duration = float(hist[TARGET].median())
    if not args.refit:
        save_lookup(lookup, specs / f"route_lookup_{ref}.csv")
    print(f"Route lookup: {lookup['meta']} ({time.time() - t0:.0f}s)")
    del hist

    # 2. Features for each month's sample (all encoded with the AUGUST lookup)
    zones = load_zones(zone_file(params))
    data = {}
    for role, m in months.items():
        df = load_sample(params, m)
        X, level = make_features(df, lookup, zones, params["features"]["holidays"],
                                 include_actual_distance=args.leakage_demo)
        data[role] = (df, X, df[TARGET].astype(float), level)
    X_tr, y_tr = data["reference"][1], data["reference"][2]
    print(f"Training on {len(X_tr):,} August trips, {X_tr.shape[1]} features: {list(X_tr.columns)}")

    # 3. FLAML AutoML: 5-fold CV on August, optimise MAE
    log_path = out_path(params, "training", f"flaml_log_{variant}.jsonl")
    settings = dict(task=cfg["task"], metric=cfg["metric"], eval_method=cfg["eval_method"],
                    n_splits=cfg["n_splits"], time_budget=budget, estimator_list=cfg["estimator_list"],
                    seed=seed, log_file_name=str(log_path), log_type="all", verbose=1)
    caps = cfg.get("catboost_caps")
    if caps:  # bound the most expensive learner so no single trial can overrun the budget
        from flaml import tune
        settings["custom_hp"] = {"catboost": {
            "learning_rate": {"domain": tune.loguniform(caps["learning_rate_min"], caps["learning_rate_max"]),
                              "init_value": 0.1},
            "n_estimators": {"domain": caps["n_estimators"], "init_value": caps["n_estimators"]},
        }}
    automl = AutoML()
    t0 = time.time()
    if args.refit:
        automl.retrain_from_log(log_file_name=str(log_path), X_train=X_tr, y_train=y_tr, task=cfg["task"],
                                train_full=True)
        print(f"Refitted best config from {log_path.name}")
    else:
        automl.fit(X_train=X_tr, y_train=y_tr, **settings)
    train_secs = time.time() - t0
    if args.refit:  # FLAML does not restore these attributes after retrain_from_log
        saved = json.loads((specs / f"best_config_{variant}.json").read_text(encoding="utf-8"))
        best_name, best_loss, best_cfg = saved["best_estimator"], saved["cv_MAE_min"], saved["best_config"]
    else:
        best_name, best_loss, best_cfg = automl.best_estimator, float(automl.best_loss), automl.best_config
    print(f"FLAML done in {train_secs:.0f}s: best = {best_name}, CV MAE = {best_loss:.3f} min")

    # 4. Leaderboard + saved configuration (the reproducible result of the search)
    if not args.refit:
        lb = leaderboard_from_log(log_path, automl)
        lb.to_csv(out_path(params, "training", f"automl_leaderboard_{variant}.csv"), index=False)
        print(lb.drop(columns="best_config").to_string(index=False))
        write_json({"variant": variant, "best_estimator": best_name,
                    "best_config": best_cfg, "cv_MAE_min": best_loss,
                    "features": list(X_tr.columns), "settings": {k: v for k, v in settings.items() if k not in ("verbose", "custom_hp")},
                    "catboost_caps": caps,
                    "train_rows": int(len(X_tr)), "search_seconds": round(train_secs, 1)},
                   specs / f"best_config_{variant}.json")

    # 5. Predictions + metrics on Aug (in-sample), Sep, Oct, with two simple baselines
    metrics, level_stats = [], {}
    if not args.refit:
        metrics.append({"variant": variant, "model": f"FLAML {best_name}", "month": ref,
                        "split": "train (5-fold CV)", "MAE_min": best_loss})
    for role, (df, X, y, level) in data.items():
        m = months[role]
        yhat = automl.predict(X)
        split = {"reference": "train (in-sample)", "validation": "validation", "production": "future test"}[role]
        metrics.append({"variant": variant, "model": f"FLAML {best_name}", "month": m, "split": split,
                        **regression_metrics(y, yhat)})
        if variant == "main" and role != "reference":
            base_route, _ = apply_route_lookup(df, base_lookup)
            metrics.append({"variant": "baseline", "model": "route median duration", "month": m, "split": split,
                            **regression_metrics(y, base_route)})
            metrics.append({"variant": "baseline", "model": "global median duration", "month": m, "split": split,
                            **regression_metrics(y, np.full(len(y), global_median_duration))})
        level_stats[m] = level.value_counts(normalize=True).round(4).to_dict()
        pred = pd.DataFrame({
            "row_id": df["row_id"], "pickup_datetime": df[PICKUP], "y_true": y.to_numpy(), "y_pred": yhat,
            "trip_distance": df["trip_distance"], "route_level": level.to_numpy(),
            **{c: X[c].to_numpy() for c in BASE_FEATURES},
        })
        if not args.refit:
            pred.to_parquet(out_path(params, "predictions", f"pred_{tag}_{m}.parquet"), index=False)

    mt = pd.DataFrame(metrics)
    metrics_path = result_dir / f"metrics_{tag}.csv"
    mt.to_csv(metrics_path, index=False, float_format="%.4f")
    write_json({"lookup_meta": lookup["meta"], "route_level_share_by_month": level_stats},
               result_dir / f"route_lookup_stats_{tag}.json")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(mt.to_string(index=False))
    print("Route-lookup level used (share of trips):", level_stats)

    model_path = out_path(params, "models", f"{tag}.pkl")
    if not args.refit:
        with open(model_path, "wb") as f:
            pickle.dump(automl, f)

    # 6. Experiment tracking
    exp_name = "nyc-taxi-duration"
    mlflow = setup_mlflow(params, exp_name)
    with mlflow.start_run(run_name=f"{variant}{'-refit' if args.refit else ''}"):
        mlflow.set_tags({"variant": variant, "deployable": str(variant == "main"), "stage": "train"})
        mlflow.log_params({"tool": "flaml", "best_estimator": best_name, "metric": cfg["metric"],
                           "eval_method": cfg["eval_method"], "n_splits": cfg["n_splits"], "time_budget_s": budget,
                           "train_month": ref, "train_rows": len(X_tr), "n_features": X_tr.shape[1], "seed": seed})
        mlflow.log_params({f"cfg_{k}": v for k, v in (best_cfg or {}).items()})
        for _, r in mt[mt["variant"] == variant].iterrows():
            # own name ('tag' must keep pointing at metrics_{tag}.csv); CV and in-sample get distinct prefixes
            split_key = {"train (5-fold CV)": "train_cv", "train (in-sample)": "train_in_sample",
                         "future test": "future"}.get(r["split"], r["split"].split(" ")[0])
            for k in ("MAE_min", "RMSE_min", "R2", "within_5min_pct"):
                if k in r and pd.notna(r[k]):
                    mlflow.log_metric(f"{split_key}_{k}", float(r[k]))
        for p in (metrics_path, out_path(params, "training", f"automl_leaderboard_{variant}.csv"),
                  specs / f"best_config_{variant}.json", model_path):
            if p.exists():
                mlflow.log_artifact(str(p))
    saved_to = metrics_path if args.refit else model_path
    print(f"Logged to MLflow experiment '{exp_name}'. Saved {saved_to.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
