"""Retraining stage: train a CHALLENGER with FLAML on an expanding window (Aug + Sep).
Called by monitor.py only when the trigger reaches RETRAIN_RECOMMENDED; can also be run on its own:
  python code/retrain.py [--time-budget 120]
The challenger is never promoted here: it goes to the BLESSED gate and then to a human for approval.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import pandas as pd

from common import load_params, out_path, specs_dir, write_json, zone_file
from features import BASE_FEATURES, build_route_lookup, load_zones, make_features, save_lookup
from ingest import PICKUP, TARGET
from train import history_rows, leaderboard_from_log, load_sample, regression_metrics


def train_challenger(params: dict, time_budget: int | None = None, log=print) -> dict:
    from flaml import AutoML, tune

    cfg, rc = params["automl"], params["retrain"]
    months = rc["training_months"]
    prod = params["months"]["production"]
    specs = specs_dir(params)
    rl = params["features"]["route_lookup"]
    budget = time_budget or rc["time_budget_s"]

    # Route lookup from NON-sampled trips of all training months (still nothing from October)
    hist = history_rows(params, months)
    lookup = build_route_lookup(hist, rl["min_trips_route"], rl["min_trips_zone"], "trip_distance")
    save_lookup(lookup, specs / f"route_lookup_{'_'.join(months)}.csv")
    del hist
    zones = load_zones(zone_file(params))
    train_df = pd.concat([load_sample(params, m) for m in months], ignore_index=True)
    X, _ = make_features(train_df, lookup, zones, params["features"]["holidays"])
    y = train_df[TARGET].astype(float)
    log(f"Challenger: {len(X):,} trips from {months}, budget {budget}s")

    settings = dict(task=cfg["task"], metric=cfg["metric"], eval_method=cfg["eval_method"], n_splits=cfg["n_splits"],
                    time_budget=budget, estimator_list=cfg["estimator_list"], seed=params["seed"],
                    log_file_name=str(out_path(params, "training", "flaml_log_challenger.jsonl")), log_type="all", verbose=1)
    caps = cfg.get("catboost_caps")
    if caps:
        settings["custom_hp"] = {"catboost": {
            "learning_rate": {"domain": tune.loguniform(caps["learning_rate_min"], caps["learning_rate_max"]),
                              "init_value": 0.1},
            "n_estimators": {"domain": caps["n_estimators"], "init_value": caps["n_estimators"]}}}
    champion_path = out_path(params, "models", "main.pkl")
    if rc.get("warm_start_from_champion") and champion_path.exists():
        with open(champion_path, "rb") as f:
            champ = pickle.load(f)
        settings["starting_points"] = {k: v for k, v in champ.best_config_per_estimator.items() if v}
        log(f"Warm start from champion configurations: {list(settings['starting_points'])}")

    automl = AutoML()
    t0 = time.time()
    automl.fit(X_train=X, y_train=y, **settings)
    secs = time.time() - t0
    log(f"Challenger search done in {secs:.0f}s: best = {automl.best_estimator}, CV MAE = {automl.best_loss:.3f}")
    lb = leaderboard_from_log(out_path(params, "training", "flaml_log_challenger.jsonl"), automl)
    lb.to_csv(out_path(params, "training", "automl_leaderboard_challenger.csv"), index=False)

    # Predict the production month with the challenger (features use the Aug+Sep lookup)
    prod_df = load_sample(params, prod)
    Xp, level = make_features(prod_df, lookup, zones, params["features"]["holidays"])
    pred = pd.DataFrame({"row_id": prod_df["row_id"], "pickup_datetime": prod_df[PICKUP],
                         "y_true": prod_df[TARGET].to_numpy(), "y_pred": automl.predict(Xp),
                         "trip_distance": prod_df["trip_distance"], "route_level": level.to_numpy(),
                         **{c: Xp[c].to_numpy() for c in BASE_FEATURES}})
    pred.to_parquet(out_path(params, "predictions", f"pred_challenger_{prod}.parquet"), index=False)
    with open(out_path(params, "models", "challenger.pkl"), "wb") as f:
        pickle.dump(automl, f)
    info = {"best_estimator": automl.best_estimator, "best_config": automl.best_config,
            "cv_MAE_min": float(automl.best_loss), "training_months": months, "train_rows": int(len(X)),
            "search_seconds": round(secs, 1), "time_budget_s": budget,
            "full_production_month": regression_metrics(pred["y_true"], pred["y_pred"])}
    write_json(info, specs / "best_config_challenger.json")
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-budget", type=int)
    args = ap.parse_args()
    info = train_challenger(load_params(), args.time_budget)
    print(info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
