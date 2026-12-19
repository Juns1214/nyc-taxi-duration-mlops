"""Validation stage (equivalent of TFX StatisticsGen + SchemaGen + ExampleValidator).

build_contract(): infers the data contract once, from the reference month.
row_checks():     flags every trip against the validity rules in params.yaml.
validate_batch(): checks a new batch against the contract and returns PASS / WARN / REJECT.
A REJECT stops the pipeline and raises a data-quality alert; it never triggers retraining.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ingest import DROPOFF, PICKUP, TARGET

CRITICAL_COLUMNS = [PICKUP, DROPOFF, "trip_distance", "pulocationid", "dolocationid", "vendorid"]

# Allowed codes, from the TLC yellow-taxi data dictionary (5 Nov 2026).
DOMAINS = {
    "vendorid": [1, 2, 6, 7],
    "ratecodeid": [1, 2, 3, 4, 5, 6, 99],
    "payment_type": [0, 1, 2, 3, 4, 5, 6],
    "store_and_fwd_flag": ["Y", "N"],
}
LOCATION_RANGE = (1, 265)  # TLC taxi zones; 264 = Unknown, 265 = Outside of NYC
AIRPORT_ZONES = [1, 132, 138]  # Newark (EWR), JFK, LaGuardia
REQUEST_SOURCE_PATTERN = r"^(CC|A|HV\d{4}|EH\d{4})$"

# Rules that make a trip invalid (removed before training). Diagnostic flags are reported only.
INVALID_RULES = [
    "null_timestamp", "duration_below_min", "duration_above_max", "distance_below_min",
    "distance_above_max", "speed_out_of_range", "pickup_outside_month", "location_out_of_domain",
]
DIAGNOSTIC_FLAGS = ["negative_duration", "zero_duration", "zero_distance"]


def _type_family(arrow_type: str) -> str:
    t = arrow_type.lower()
    if t.startswith("timestamp") or t.startswith("date"):
        return "datetime"
    if "int" in t:
        return "integer"
    if "float" in t or "double" in t or "decimal" in t:
        return "float"
    if "string" in t or "utf8" in t:
        return "string"
    return t


def row_checks(df: pd.DataFrame, month: str, params: dict) -> pd.DataFrame:
    """One boolean column per rule; True means the trip breaks that rule."""
    v = params["validity"]
    dur = df[TARGET]
    dist = df["trip_distance"]
    hours = dur / 60.0
    speed = dist / hours.where(hours > 0)
    start = pd.Timestamp(f"{month}-01")
    end = start + pd.offsets.MonthBegin(1)
    loc_ok = lambda s: s.between(*LOCATION_RANGE)

    flags = pd.DataFrame(index=df.index)
    flags["null_timestamp"] = df[PICKUP].isna() | df[DROPOFF].isna()
    flags["duration_below_min"] = dur < v["min_duration_min"]
    flags["duration_above_max"] = dur > v["max_duration_min"]
    flags["distance_below_min"] = dist.isna() | (dist < v["min_distance_mi"])
    flags["distance_above_max"] = dist > v["max_distance_mi"]
    flags["speed_out_of_range"] = speed.notna() & ((speed < v["min_speed_mph"]) | (speed > v["max_speed_mph"]))
    flags["pickup_outside_month"] = (
        (df[PICKUP] < start) | (df[PICKUP] >= end) if v.get("pickup_within_month", True) else False
    )
    flags["location_out_of_domain"] = ~(loc_ok(df["pulocationid"]) & loc_ok(df["dolocationid"]))
    flags["negative_duration"] = dur < 0
    flags["zero_duration"] = dur == 0
    flags["zero_distance"] = dist == 0
    flags = flags.fillna(False).astype(bool)
    flags["invalid"] = flags[INVALID_RULES].any(axis=1)
    return flags


def _outlier_fences(valid_df: pd.DataFrame) -> dict:
    """Extreme-outlier fences (Q3 + 3*IQR) from VALID reference trips; used for reporting only."""
    fences = {}
    for col in (TARGET, "trip_distance"):
        q1, q3 = valid_df[col].quantile([0.25, 0.75])
        fences[col] = float(q3 + 3 * (q3 - q1))
    return fences


def build_contract(df_ref: pd.DataFrame, schema_ref: dict[str, str], month: str, params: dict) -> dict:
    """Infer the data contract from the reference month (run once; stored in specs/schema.json)."""
    flags = row_checks(df_ref, month, params)
    cols = [c for c in schema_ref]
    return {
        "created_from_month": month,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference_rows": int(len(df_ref)),
        "columns": {c: {"arrow_type": schema_ref[c], "family": _type_family(schema_ref[c])} for c in cols},
        "critical_columns": CRITICAL_COLUMNS,
        "domains": DOMAINS,
        "location_range": list(LOCATION_RANGE),
        "request_source_pattern": REQUEST_SOURCE_PATTERN,
        "reference_null_rate": {c: float(df_ref[c].isna().mean()) for c in cols if c in df_ref},
        "reference_invalid_rate": float(flags["invalid"].mean()),
        "reference_rule_rates": {r: float(flags[r].mean()) for r in INVALID_RULES + DIAGNOSTIC_FLAGS},
        "outlier_fences": _outlier_fences(df_ref.loc[~flags["invalid"]]),
    }


def validate_batch(df: pd.DataFrame, schema: dict[str, str], contract: dict, month: str, params: dict) -> dict:
    """Check one batch against the data contract. Returns a JSON-serialisable report with a status."""
    reject, warn = [], []
    expected = contract["columns"]

    # 1. Schema: missing / unexpected columns and type changes
    missing = [c for c in expected if c not in schema]
    unexpected = [c for c in schema if c not in expected]
    type_changes = {
        c: {"expected": expected[c]["family"], "found": _type_family(schema[c])}
        for c in expected if c in schema and _type_family(schema[c]) != expected[c]["family"]
    }
    for c in missing:
        (reject if c in contract["critical_columns"] else warn).append(f"missing column: {c}")
    for c, t in type_changes.items():
        (reject if c in contract["critical_columns"] else warn).append(f"type change: {c} {t['expected']}->{t['found']}")
    for c in unexpected:
        warn.append(f"unexpected new column: {c}")

    report = {
        "month": month, "rows": int(len(df)),
        "schema": {"missing": missing, "unexpected": unexpected, "type_changes": type_changes},
    }
    if any(c in contract["critical_columns"] for c in missing) or any(
        c in contract["critical_columns"] for c in type_changes
    ):
        report.update(status="REJECT", reject_reasons=reject, warnings=warn)
        return report  # rows cannot be checked reliably without the critical columns

    # 2. Missing values: critical columns may not exceed max(2 x reference rate, 0.1%)
    nulls = {c: float(df[c].isna().mean()) for c in df.columns if c in expected}
    for c in contract["critical_columns"]:
        limit = max(2 * contract["reference_null_rate"].get(c, 0.0), 0.001)
        if nulls.get(c, 0.0) > limit:
            reject.append(f"critical nulls: {c} {nulls[c]:.4%} > {limit:.4%}")

    # 3. Domain checks on coded columns (non-null values only)
    domain_viol = {}
    for c, allowed in contract["domains"].items():
        if c in df:
            s = df[c].dropna()
            domain_viol[c] = float((~s.isin(allowed)).mean()) if len(s) else 0.0
    if "request_source" in df:
        s = df["request_source"].dropna().astype(str)
        domain_viol["request_source"] = float((~s.str.match(contract["request_source_pattern"])).mean()) if len(s) else 0.0
    for c, rate in domain_viol.items():
        if rate > 0.001:
            warn.append(f"domain violations: {c} {rate:.3%}")

    # 4. Row-level validity rules
    flags = row_checks(df, month, params)
    rule_rates = {r: float(flags[r].mean()) for r in INVALID_RULES + DIAGNOSTIC_FLAGS}
    # Rules overlap (a 0-mile trip also fails the speed rule), so also report each rule's unique share.
    rule_unique = {
        r: float((flags[r] & ~flags[[o for o in INVALID_RULES if o != r]].any(axis=1)).mean())
        for r in INVALID_RULES
    }
    invalid_rate = float(flags["invalid"].mean())
    ratio = invalid_rate / contract["reference_invalid_rate"] if contract["reference_invalid_rate"] else np.inf
    dc = params["data_contract"]
    investigate = False
    if ratio > dc["max_invalid_rate_multiplier"]:
        reject.append(f"invalid-row rate {invalid_rate:.3%} is {ratio:.2f}x the reference")
    elif ratio > dc["investigate_invalid_rate_multiplier"]:
        investigate = True
        warn.append(f"invalid-row rate {invalid_rate:.3%} is {ratio:.2f}x the reference: investigate data quality")

    # 5. Extreme outliers among valid trips (reported, not removed)
    valid = df.loc[~flags["invalid"]]
    outliers = {c: float((valid[c] > f).mean()) for c, f in contract["outlier_fences"].items()}
    airport = valid["pulocationid"].isin(AIRPORT_ZONES) | valid["dolocationid"].isin(AIRPORT_ZONES)
    far = valid["trip_distance"] > contract["outlier_fences"]["trip_distance"]
    outliers["distance_outliers_that_are_airport_trips"] = float((far & airport).sum() / max(far.sum(), 1))

    # 6. App-dispatched / Flex Fare profile (explains structural missing values)
    flex = df["payment_type"] == 0 if "payment_type" in df else pd.Series(False, index=df.index)
    pc_null = df["passenger_count"].isna() if "passenger_count" in df else pd.Series(False, index=df.index)
    profile = {
        "flex_fare_share": float(flex.mean()),
        "request_source_share": float(df["request_source"].notna().mean()) if "request_source" in df else 0.0,
        "passenger_null_share": float(pc_null.mean()),
        "passenger_null_not_flex": float((pc_null & ~flex).mean()),
    }
    if "request_source" in df:
        top = df["request_source"].value_counts(normalize=True).head(6)
        profile["request_source_top"] = {str(k): float(v) for k, v in top.items()}

    report.update(
        status="REJECT" if reject else ("WARN" if warn else "PASS"),
        reject_reasons=reject, warnings=warn,
        null_rates=nulls, domain_violation_rates=domain_viol,
        rule_rates=rule_rates, rule_unique_rates=rule_unique, invalid_rate=invalid_rate, invalid_rate_ratio_vs_reference=float(ratio),
        investigate_data_quality=investigate,
        valid_rows=int((~flags["invalid"]).sum()),
        outlier_rates_valid=outliers, flex_profile=profile,
    )
    report["_valid_mask"] = ~flags["invalid"]  # removed before saving
    return report
