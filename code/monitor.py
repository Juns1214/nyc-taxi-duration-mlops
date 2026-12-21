"""Step 5 runner: replay the production month as weekly batches through data validation, drift
detection, performance monitoring and the retraining trigger. On RETRAIN_RECOMMENDED it trains a
challenger, runs the BLESSED gate on LATER batches only, and writes an approval request for a human.

Usage:
  python code/monitor.py                       full run (trains the challenger when the trigger fires)
  python code/monitor.py --reuse-challenger    reuse an existing challenger (no new AutoML search)
  python code/monitor.py --challenger-budget 120
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import pandas as pd

from common import load_params, month_file, out_path, read_json, specs_dir, write_json
from drift import CATEGORICAL, NUMERIC, aa_noise_floor, drift_table
from evaluate import add_segments, bless, bootstrap_ci
from ingest import PICKUP, file_schema, read_month
from trigger import TriggerState, decide
from validate import validate_batch

FEATURES = NUMERIC + CATEGORICAL


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init_registry(specs, params) -> dict:
    path = specs / "model_registry.json"
    if path.exists():
        return read_json(path)
    best = read_json(specs / "best_config_main.json")
    reg = {"champion": "v1", "versions": {"v1": {
        "model_file": "pipeline_output/models/main.pkl", "estimator": best["best_estimator"],
        "trained_on": [params["months"]["reference"]], "cv_MAE_min": best["cv_MAE_min"],
        "status": "champion", "registered_utc": now(), "approved_by": "initial deployment"}}}
    write_json(reg, path)
    return reg


def evaluation_batches(batches: list, retrain_at: int | None, rejected: set) -> list:
    """Batches used to judge the challenger: those AFTER the trigger batch that passed the data contract.
    Batch numbers start at 1. Returns [] when no retraining was recommended or no usable batch is left."""
    if retrain_at is None:
        return []
    return [b for j, b in enumerate(batches, 1) if j > retrain_at and j not in rejected]


def week_slice(df: pd.DataFrame, start: str, end: str, col: str = PICKUP) -> pd.DataFrame:
    lo, hi = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    return df[(df[col] >= lo) & (df[col] < hi)]


def figures(perf: pd.DataFrame, baseline: dict, month_drift: pd.DataFrame, out_dir, params) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(exist_ok=True)
    x = np.arange(len(perf))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    a1.axhspan(baseline["MAE_ci_low"], baseline["MAE_ci_high"], color="grey", alpha=0.25, label="Sep 95% CI")
    a1.axhline(baseline["MAE_min"] * (1 + params["trigger"]["retrain_recommended"]["mae_relative_increase_ge"]),
               color="red", ls="--", lw=1, label="MAE trigger (+10%)")
    a1.errorbar(x, perf["MAE_min"], yerr=[perf["MAE_min"] - perf["MAE_ci_low"], perf["MAE_ci_high"] - perf["MAE_min"]],
                fmt="o-", color="tab:blue", capsize=3, label="weekly MAE")
    a1.set_xticks(x, perf["batch"], fontsize=8)
    a1.set_ylabel("MAE (min)")
    a1.set_title("Performance vs validation baseline")
    a1.legend(fontsize=7)
    lim = params["trigger"]["retrain_recommended"]["max_abs_bias_min"]
    a2.axhspan(-lim, lim, color="green", alpha=0.12, label=f"tolerated bias (+/-{lim} min)")
    a2.plot(x, perf["bias_min"], "o-", color="tab:red", label="mean(pred - actual)")
    a2.axhline(0, color="black", lw=0.6)
    a2.set_xticks(x, perf["batch"], fontsize=8)
    a2.set_ylabel("bias (min)")
    a2.set_title("Systematic under-prediction (concept drift)")
    a2.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_dir / "monitoring_timeline.png", dpi=150)
    plt.close()

    d = month_drift[month_drift["comparison"] == "Aug vs Oct"].set_index("variable")["PSI"].sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh(d.index, d.values, color=["tab:red" if v >= 0.25 else "tab:orange" if v >= 0.1 else "tab:blue" for v in d.values])
    ax.axvline(params["drift"]["psi_moderate"], color="orange", ls="--", lw=1, label="moderate (0.10)")
    ax.axvline(params["drift"]["psi_major"], color="red", ls="--", lw=1, label="major (0.25)")
    ax.set_xlabel("PSI, August vs October")
    ax.set_title("Population Stability Index by monitored variable")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_dir / "psi_aug_vs_oct.png", dpi=150)
    plt.close()
    return ["monitoring_timeline.png", "psi_aug_vs_oct.png"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-challenger", action="store_true")
    ap.add_argument("--challenger-budget", type=int)
    args = ap.parse_args()

    params = load_params()
    specs = specs_dir(params)
    m = params["months"]
    ref_m, val_m, prod_m = m["reference"], m["validation"], m["production"]
    contract = read_json(specs / "schema.json")
    baseline = read_json(specs / "validation_baseline.json")
    registry = init_registry(specs, params)
    seed = params["seed"]

    P = lambda month, v="main": pd.read_parquet(out_path(params, "predictions", f"pred_{v}_{month}.parquet"))
    ref, val, prod = P(ref_m), P(val_m), P(prod_m)

    # 1. Month-level drift (analysis) and the A/A noise floor (false-alarm evidence)
    month_drift = pd.concat([drift_table(ref, val, params).assign(comparison="Aug vs Sep"),
                             drift_table(ref, prod, params).assign(comparison="Aug vs Oct")], ignore_index=True)
    month_drift.to_csv(out_path(params, "monitoring", "drift_month_level.csv"), index=False, float_format="%.5f")
    batches = params["monitoring"]["october_batches"]
    batch_size = int(np.median([len(week_slice(prod, a, b, "pickup_datetime")) for a, b in batches]))
    aa = aa_noise_floor(ref, params, batch_size, params["drift"]["aa_test_repeats"], seed)
    aa.to_csv(out_path(params, "monitoring", "drift_aa_noise_floor.csv"), index=False, float_format="%.5f")

    # 2. Replay the production month batch by batch
    raw = read_month(month_file(params, prod_m))
    schema = file_schema(month_file(params, prod_m))
    state, log, perf_rows, drift_rows = TriggerState(), [], [], []
    retrain_at = None
    rejected = set()  # batches that failed the data contract: logged, but never scored or used for evaluation
    for i, (start, end) in enumerate(batches, 1):
        name = f"W{i}"
        dq = validate_batch(week_slice(raw, start, end), schema, contract, prod_m, params)
        dq.pop("_valid_mask", None)
        if dq["status"] == "REJECT":
            d = decide({"dq_status": "REJECT", "dq_reasons": dq.get("reject_reasons", [])}, state, baseline, params)
            rejected.add(i)
            log.append({"timestamp_utc": now(), "batch": name, "window": f"{start} to {end}", "trips_scored": 0,
                        "invalid_rate_pct": round(100 * dq.get("invalid_rate", float("nan")), 3),
                        "dq_status": dq["status"], **d})
            print(f"{name} {start}..{end}: {d['level']:<20} batch excluded (not scored, no weekly drift, no evaluation) | "
                  + "; ".join(d["reasons"]))
            continue  # later batches are still processed
        wk = week_slice(prod, start, end, "pickup_datetime")
        dt = drift_table(ref, wk, params).assign(batch=name)
        drift_rows.append(dt)
        err = (wk["y_pred"] - wk["y_true"]).to_numpy()
        ci = bootstrap_ci(np.abs(err), err ** 2, 300, seed)
        perf = {"batch": name, "start": start, "end": end, "n": len(wk), "MAE_min": float(np.abs(err).mean()),
                "bias_min": float(err.mean()), "MAE_change_vs_val_pct": 100 * (np.abs(err).mean() / baseline["MAE_min"] - 1),
                **ci}
        perf_rows.append(perf)
        signals = {
            "dq_status": dq["status"], "dq_reasons": dq.get("reject_reasons", []), "dq_warnings": dq.get("warnings", []),
            "dq_investigate": dq.get("investigate_data_quality", False),
            "feature_psi": dict(zip(dt.loc[dt["variable"].isin(FEATURES), "variable"],
                                    dt.loc[dt["variable"].isin(FEATURES), "PSI"])),
            "prediction_psi": float(dt.loc[dt["variable"] == "prediction", "PSI"].iloc[0]),
            "labels_available": True, "mae": perf["MAE_min"], "bias": perf["bias_min"],
        }
        d = decide(signals, state, baseline, params)
        entry = {"timestamp_utc": now(), "batch": name, "window": f"{start} to {end}", "trips_scored": len(wk),
                 "invalid_rate_pct": round(100 * dq.get("invalid_rate", float("nan")), 3), "dq_status": dq["status"],
                 "prediction_psi": round(signals["prediction_psi"], 4),
                 "target_KS_D": round(float(dt.loc[dt["variable"].str.startswith("target"), "KS_D"].iloc[0]), 4),
                 "MAE_min": round(perf["MAE_min"], 3), "bias_min": round(perf["bias_min"], 3), **d}
        log.append(entry)
        print(f"{name} {start}..{end}: {d['level']:<20} MAE {perf['MAE_min']:.2f} bias {perf['bias_min']:+.2f} | "
              + " | ".join(d["reasons"] or d["notes"][:1]))
        if d["level"] == "RETRAIN_RECOMMENDED" and retrain_at is None:
            retrain_at = i

    perf_df = pd.DataFrame(perf_rows)
    perf_df.to_csv(out_path(params, "monitoring", "monitoring_weekly_performance.csv"), index=False, float_format="%.4f")
    pd.concat(drift_rows, ignore_index=True).to_csv(out_path(params, "monitoring", "drift_weekly.csv"), index=False, float_format="%.5f")
    del raw

    # 3. Challenger -> BLESSED gate (later batches only) -> approval request
    # This replay is a retrospective simulation of October against v1 (the original model, main.pkl).
    # Guard, checked BEFORE any retraining: if the registry already holds a newer champion, a new challenger
    # would be compared against the wrong model and could overwrite approved files, so the step is skipped.
    champ_entry = registry["versions"][registry["champion"]]
    replay_is_valid = champ_entry["model_file"] == "pipeline_output/models/main.pkl"
    eval_batches = evaluation_batches(batches, retrain_at, rejected)
    if retrain_at is not None and not replay_is_valid:
        msg = (f"Registered champion is {registry['champion']} ({champ_entry['estimator']}), not the v1 model replayed here. "
               "No challenger trained and no approval request written; the earlier decision stands.")
        print("\n" + msg)
        log.append({"timestamp_utc": now(), "batch": f"after W{retrain_at}", "level": "CHALLENGER_SKIPPED",
                    "action": "Retrospective v1 replay: champion already replaced", "reasons": [msg], "notes": []})
    elif retrain_at is not None and eval_batches:
        if not (args.reuse_challenger and out_path(params, "predictions", f"pred_challenger_{prod_m}.parquet").exists()):
            from retrain import train_challenger
            info = train_challenger(params, args.challenger_budget)
        else:
            info = read_json(specs / "best_config_challenger.json")
            print("Reusing existing challenger:", info["best_estimator"])
        lo, hi = eval_batches[0][0], eval_batches[-1][1]
        champ = add_segments(pd.concat([week_slice(prod, a, b, "pickup_datetime") for a, b in eval_batches]), params)
        chal_all = P(prod_m, "challenger")
        chal = add_segments(chal_all[chal_all["row_id"].isin(champ["row_id"])], params)
        champ = champ.sort_values("row_id").reset_index(drop=True)
        chal = chal.sort_values("row_id").reset_index(drop=True)
        assert (champ["row_id"].to_numpy() == chal["row_id"].to_numpy()).all()
        result = bless(champ, chal, params)
        excl = sorted(j for j in rejected if j > retrain_at)
        result["evaluation_window"] = (f"{lo} to {hi} ({len(champ):,} trips, after the trigger batch W{retrain_at}"
                                       + (f"; rejected batches excluded: {', '.join(f'W{j}' for j in excl)}" if excl else "") + ")")
        result["champion_bias_min"] = float((champ["y_pred"] - champ["y_true"]).mean())
        result["challenger_bias_min"] = float((chal["y_pred"] - chal["y_true"]).mean())
        write_json(result, out_path(params, "governance", "bless_result.json"))
        request = {
            "created_utc": now(), "status": "PENDING_HUMAN_APPROVAL",
            "trigger": log[retrain_at - 1], "challenger": info, "bless": {k: v for k, v in result.items() if k != "segment_checks"},
            "current_champion": registry["versions"][registry["champion"]],
            "questions_for_reviewer": [
                "Is the degradation a real change in taxi trips, or caused by a data problem in the new batches?",
                "Did the challenger train only on data that passed the data contract (no rejected batches)?",
                "Is the improvement large enough to justify replacing the current model?",
                "Does any important segment (borough, hour band) get worse?",
            ],
            "how_to_respond": "python code/approve.py --decision approve|reject --reviewer \"Name\" --reason \"...\"",
        }
        req_path = out_path(params, "governance", "approval_request.json")
        if req_path.exists():
            old = read_json(req_path)
            if old.get("status") != "PENDING_HUMAN_APPROVAL":  # keep decided requests as an audit trail
                stamp = old.get("decision", {}).get("timestamp_utc", now()).replace(":", "").replace("-", "")
                write_json(old, out_path(params, "governance", f"approval_request_{old['status'].lower()}_{stamp}.json"))
        write_json(request, req_path)
        log.append({"timestamp_utc": now(), "batch": f"after W{retrain_at}", "level": "CHALLENGER_EVALUATED",
                    "action": f"BLESSED gate: {result['decision']}; awaiting human approval",
                    "reasons": result["reasons"], "notes": [result["evaluation_window"]]})
        print(f"\nChallenger ({info['best_estimator']}) vs champion on {result['evaluation_window']}:")
        print(f"  MAE {result['challenger_MAE']:.3f} vs {result['champion_MAE']:.3f} "
              f"({result['improvement_pct']:+.1f}%), bias {result['challenger_bias_min']:+.2f} vs {result['champion_bias_min']:+.2f}")
        print(f"  Gate: {result['decision']} {result['reasons'] or ''}")
        print("  -> approval request written to pipeline_output/05_governance/approval_request.json")

    write_json(log, out_path(params, "monitoring", "decision_log.json"))
    figs = figures(perf_df, baseline, month_drift, out_path(params, "figures"), params)

    # Console summary of month-level drift
    pd.set_option("display.width", 220)
    cols = ["variable", "PSI", "KS_D", "Wasserstein", "JS", "chi2_p", "severity", "p_value_says_drift"]
    for comp in ("Aug vs Sep", "Aug vs Oct"):
        print(f"\nMonth-level drift, {comp}:")
        print(month_drift[month_drift["comparison"] == comp][cols].round(4).to_string(index=False))
    flagged_p = month_drift[month_drift["comparison"] == "Aug vs Oct"]["p_value_says_drift"].mean()
    flagged_psi = (month_drift[month_drift["comparison"] == "Aug vs Oct"]["PSI"] >= params["drift"]["psi_moderate"]).mean()
    print(f"\nVariables flagged Aug vs Oct: p-value < 0.05 -> {flagged_p:.0%}; PSI >= 0.10 -> {flagged_psi:.0%}")
    print(f"A/A noise floor (batch of {batch_size:,} trips, {params['drift']['aa_test_repeats']} repeats): "
          f"max PSI {aa['PSI_max'].max():.4f}, max KS D {aa['KS_D_max'].max():.4f}, max JS {aa['JS_max'].max():.4f}")
    print(f"Figures: {figs}. Decision log: pipeline_output/04_monitoring/decision_log.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
