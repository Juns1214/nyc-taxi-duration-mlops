"""Step 2 runner: build the data contract from the reference month, validate every month,
and save a reproducible sample of valid trips for training and monitoring.

Usage:  python code/data_stage.py               (contract is built once, then reused)
        python code/data_stage.py --rebuild-contract
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from common import load_params, month_file, output_dir, specs_dir, read_json, write_json
from ingest import file_schema, read_month, sample_valid
from validate import INVALID_RULES, build_contract, validate_batch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-contract", action="store_true")
    args = ap.parse_args()

    params = load_params()
    out, specs = output_dir(params), specs_dir(params)
    (out / "samples").mkdir(exist_ok=True)
    contract_path = specs / "schema.json"
    months = params["months"]
    ref_month = months["reference"]

    if args.rebuild_contract or not contract_path.exists():
        print(f"Building data contract from reference month {ref_month} ...")
        ref_path = month_file(params, ref_month)
        write_json(build_contract(read_month(ref_path), file_schema(ref_path), ref_month, params), contract_path)
    contract = read_json(contract_path)

    rows = []
    for role in ("reference", "validation", "production"):
        month = months[role]
        path = month_file(params, month)
        print(f"Validating {role:<10} {month} ...")
        df = read_month(path)
        report = validate_batch(df, file_schema(path), contract, month, params)
        valid_mask = report.pop("_valid_mask", None)
        report["role"] = role
        write_json(report, out / f"data_quality_{month}.json")

        if report["status"] != "REJECT":
            sample = sample_valid(df, valid_mask, params["sampling"]["rows_per_month"], params["seed"])
            sample.to_parquet(out / "samples" / f"sample_{month}.parquet", index=False)
            report["sampled_rows"] = len(sample)

        rr = report.get("rule_rates", {})
        prof = report.get("flex_profile", {})
        rows.append({
            "month": month, "role": role, "status": report["status"], "rows": report["rows"],
            "valid_rows": report.get("valid_rows"), "invalid_rate_pct": 100 * report.get("invalid_rate", float("nan")),
            "ratio_vs_ref": report.get("invalid_rate_ratio_vs_reference"),
            **{f"{r}_pct": 100 * rr.get(r, float("nan")) for r in INVALID_RULES},
            **{f"{r}_unique_pct": 100 * report.get("rule_unique_rates", {}).get(r, float("nan"))
               for r in ("duration_below_min", "distance_below_min", "speed_out_of_range")},
            "negative_duration_pct": 100 * rr.get("negative_duration", float("nan")),
            "zero_duration_pct": 100 * rr.get("zero_duration", float("nan")),
            "zero_distance_pct": 100 * rr.get("zero_distance", float("nan")),
            "outlier_duration_pct": 100 * report.get("outlier_rates_valid", {}).get("trip_duration_min", float("nan")),
            "outlier_distance_pct": 100 * report.get("outlier_rates_valid", {}).get("trip_distance", float("nan")),
            "airport_share_of_distance_outliers_pct": 100 * report.get("outlier_rates_valid", {}).get(
                "distance_outliers_that_are_airport_trips", float("nan")),
            "flex_fare_pct":100 * prof.get("flex_fare_share", float("nan")),
            "app_dispatched_pct": 100 * prof.get("request_source_share", float("nan")),
            "passenger_null_not_flex_pct": 100 * prof.get("passenger_null_not_flex", float("nan")),
            "sampled_rows": report.get("sampled_rows", 0),
            "warnings": "; ".join(report.get("warnings", [])),
            "reject_reasons": "; ".join(report.get("reject_reasons", [])),
        })
        del df

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "data_quality_summary.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_columns", 50, "display.float_format", "{:.3f}".format):
        print(summary.drop(columns=["warnings", "reject_reasons"]).T.to_string())
    for _, r in summary.iterrows():
        if r["warnings"]:
            print(f"[{r['month']}] warnings: {r['warnings']}")
        if r["reject_reasons"]:
            print(f"[{r['month']}] REJECT: {r['reject_reasons']}")
    return 1 if (summary["status"] == "REJECT").any() else 0


if __name__ == "__main__":
    sys.exit(main())
