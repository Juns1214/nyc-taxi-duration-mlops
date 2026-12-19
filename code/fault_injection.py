"""Fault-injection demo on REAL data: corrupt copies of the first October week and show that the
data contract and the trigger respond as designed (Part D evidence). Nothing on disk is modified.

  python code/fault_injection.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common import load_params, month_file, output_dir, read_json, specs_dir
from ingest import TARGET, file_schema, read_month
from monitor import week_slice
from trigger import TriggerState, decide
from validate import validate_batch


def corrupt_rows(df: pd.DataFrame, share: float, seed: int) -> pd.DataFrame:
    """Make a share of trips invalid: dropoff before pickup (negative duration)."""
    d = df.copy()
    idx = d.sample(frac=share, random_state=seed).index
    d.loc[idx, "tpep_dropoff_datetime"] = d.loc[idx, "tpep_pickup_datetime"] - pd.Timedelta(minutes=5)
    d[TARGET] = (d["tpep_dropoff_datetime"] - d["tpep_pickup_datetime"]).dt.total_seconds() / 60
    return d


def main() -> int:
    params = load_params()
    out, specs = output_dir(params), specs_dir(params)
    month = params["months"]["production"]
    start, end = params["monitoring"]["october_batches"][0]
    contract = read_json(specs / "schema.json")
    baseline = read_json(specs / "validation_baseline.json")
    schema = file_schema(month_file(params, month))
    week = week_slice(read_month(month_file(params, month)), start, end)
    ref_rate = contract["reference_invalid_rate"]

    def extra_share(target_ratio):  # extra corrupted share needed to reach target x reference invalid rate
        return max(target_ratio * ref_rate - ref_rate, 0) / (1 - ref_rate)

    scenarios = {
        "clean week (control)": (week, schema),
        "critical column missing (trip_distance)": (week.drop(columns=["trip_distance"]),
                                                    {k: v for k, v in schema.items() if k != "trip_distance"}),
        "critical column type changed (pickup as text)": (week, schema | {"tpep_pickup_datetime": "string"}),
        "new unexpected column (surcharge_2027)": (week.assign(surcharge_2027=1.0), schema | {"surcharge_2027": "double"}),
        "invalid rows rise to ~1.7x reference": (corrupt_rows(week, extra_share(1.7), 1), schema),
        "invalid rows rise to ~2.5x reference": (corrupt_rows(week, extra_share(2.5), 2), schema),
    }
    quiet = {"feature_psi": {}, "prediction_psi": 0.0, "labels_available": True, "mae": baseline["MAE_min"], "bias": 0.0}
    rows = []
    for name, (df, sch) in scenarios.items():
        r = validate_batch(df, sch, contract, month, params)
        r.pop("_valid_mask", None)
        d = decide({**quiet, "dq_status": r["status"], "dq_reasons": r.get("reject_reasons", []),
                    "dq_warnings": r.get("warnings", []), "dq_investigate": r.get("investigate_data_quality", False)},
                   TriggerState(), baseline, params)
        rows.append({"scenario": name, "invalid_rate_pct": round(100 * r.get("invalid_rate", np.nan), 2),
                     "contract_status": r["status"], "pipeline_decision": d["level"],
                     "reason": "; ".join(r.get("reject_reasons", []) or r.get("warnings", [])) or "-"})
    res = pd.DataFrame(rows)
    res.to_csv(out / "fault_injection_results.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print(f"Fault injection on real data: {month} {start}..{end} ({len(week):,} trips), "
              f"reference invalid rate {100 * ref_rate:.2f}%\n")
        print(res.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
