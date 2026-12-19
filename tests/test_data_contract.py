"""Data-contract tests: each test injects one known fault into a small synthetic batch and checks
that validation catches it (or, for harmless changes, that it does NOT over-react).
Run:  .venv\\Scripts\\python -m pytest -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from common import load_params  # noqa: E402
from ingest import TARGET, sample_valid  # noqa: E402
from validate import build_contract, row_checks, validate_batch  # noqa: E402

MONTH = "2026-08"
PARAMS = load_params()


def make_batch(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Synthetic August trips that satisfy every validity rule."""
    rng = np.random.default_rng(seed)
    pickup = pd.Timestamp("2026-08-01") + pd.to_timedelta(rng.integers(0, 30 * 24 * 3600, n), unit="s")
    minutes = rng.uniform(5, 40, n)
    distance = np.round(minutes * rng.uniform(0.15, 0.35, n), 2)  # 9-21 mph
    flex = rng.random(n) < 0.3
    df = pd.DataFrame({
        "row_id": np.arange(n),
        "vendorid": rng.choice([1, 2, 6, 7], n).astype("int32"),
        "tpep_pickup_datetime": pickup,
        "tpep_dropoff_datetime": pickup + pd.to_timedelta(minutes, unit="m"),
        "passenger_count": np.where(flex, np.nan, 1.0),
        "trip_distance": distance,
        "ratecodeid": np.where(flex, np.nan, 1.0),
        "store_and_fwd_flag": "N",
        "pulocationid": rng.integers(1, 264, n).astype("int32"),
        "dolocationid": rng.integers(1, 264, n).astype("int32"),
        "payment_type": np.where(flex, 0, 1).astype("int64"),
        "request_source": np.where(flex, "HV0003", None),
    })
    df[TARGET] = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    return df


def schema_of(df: pd.DataFrame) -> dict:
    mapping = {"int32": "int32", "int64": "int64", "float64": "double", "datetime64[ns]": "timestamp[ns]",
               "datetime64[us]": "timestamp[us]"}
    return {c: mapping.get(str(t), "string") for c, t in df.dtypes.items() if c not in ("row_id", TARGET)}


@pytest.fixture(scope="module")
def contract():
    ref = make_batch(seed=1)
    # give the reference a realistic 2% invalid rate so the 2x rule can be tested
    ref.loc[ref.index[:40], "trip_distance"] = 0.0
    return build_contract(ref, schema_of(ref), MONTH, PARAMS)


def run(df, contract, schema=None):
    return validate_batch(df, schema or schema_of(df), contract, MONTH, PARAMS)


def test_clean_batch_passes(contract):
    assert run(make_batch(seed=2), contract)["status"] == "PASS"


def test_missing_critical_column_rejects(contract):
    df = make_batch(seed=3).drop(columns=["trip_distance"])
    report = run(df, contract)
    assert report["status"] == "REJECT"
    assert any("trip_distance" in r for r in report["reject_reasons"])


def test_critical_type_change_rejects(contract):
    df = make_batch(seed=4)
    schema = schema_of(df) | {"tpep_pickup_datetime": "string"}
    assert run(df, contract, schema)["status"] == "REJECT"


def test_new_column_warns_but_does_not_reject(contract):
    df = make_batch(seed=5).assign(new_surcharge=1.0)
    report = run(df, contract)
    assert report["status"] == "WARN"
    assert any("new_surcharge" in w for w in report["warnings"])


def test_negative_and_zero_duration_are_invalid():
    df = make_batch(n=10, seed=6)
    df.loc[0, "tpep_dropoff_datetime"] = df.loc[0, "tpep_pickup_datetime"] - pd.Timedelta(minutes=5)
    df.loc[1, "tpep_dropoff_datetime"] = df.loc[1, "tpep_pickup_datetime"]
    df[TARGET] = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    flags = row_checks(df, MONTH, PARAMS)
    assert flags.loc[0, "negative_duration"] and flags.loc[0, "invalid"]
    assert flags.loc[1, "zero_duration"] and flags.loc[1, "invalid"]
    assert not flags.loc[2:, "invalid"].any()


def test_unrealistic_distance_and_speed_are_invalid():
    df = make_batch(n=10, seed=7)
    df.loc[0, "trip_distance"] = 250.0      # above 100-mile limit
    df.loc[1, "trip_distance"] = 0.0        # below 0.1-mile limit
    df.loc[2, ["trip_distance", TARGET]] = [60.0, 20.0]  # 180 mph
    flags = row_checks(df, MONTH, PARAMS)
    assert flags.loc[0, "distance_above_max"]
    assert flags.loc[1, "distance_below_min"]
    assert flags.loc[2, "speed_out_of_range"]
    assert flags.loc[[0, 1, 2], "invalid"].all()


def test_pickup_outside_month_and_bad_zone_are_invalid():
    df = make_batch(n=10, seed=8)
    df.loc[0, "tpep_pickup_datetime"] = pd.Timestamp("2009-01-01 14:39:49")  # seen in the real August file
    df.loc[0, "tpep_dropoff_datetime"] = df.loc[0, "tpep_pickup_datetime"] + pd.Timedelta(minutes=10)
    df.loc[1, "pulocationid"] = 999
    df[TARGET] = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    flags = row_checks(df, MONTH, PARAMS)
    assert flags.loc[0, "pickup_outside_month"]
    assert flags.loc[1, "location_out_of_domain"]


def test_invalid_rate_spike_rejects(contract):
    df = make_batch(seed=9)
    df.loc[df.index[:300], "trip_distance"] = 0.0  # 15% invalid vs 2% reference
    report = run(df, contract)
    assert report["status"] == "REJECT"
    assert report["invalid_rate_ratio_vs_reference"] > PARAMS["data_contract"]["max_invalid_rate_multiplier"]


def test_unknown_vendor_code_warns(contract):
    df = make_batch(seed=10)
    df.loc[df.index[:50], "vendorid"] = 9
    report = run(df, contract)
    assert report["domain_violation_rates"]["vendorid"] > 0
    assert report["status"] in ("WARN", "REJECT")


def test_flex_fare_explains_missing_passenger_count(contract):
    profile = run(make_batch(seed=11), contract)["flex_profile"]
    assert profile["passenger_null_not_flex"] == 0.0
    assert profile["flex_fare_share"] == pytest.approx(profile["passenger_null_share"])


def test_sampling_is_reproducible_and_only_valid():
    df = make_batch(seed=12)
    df.loc[df.index[:100], "trip_distance"] = 0.0
    valid = ~row_checks(df, MONTH, PARAMS)["invalid"]
    a = sample_valid(df, valid, 500, seed=42)
    b = sample_valid(df, valid, 500, seed=42)
    assert a["row_id"].tolist() == b["row_id"].tolist()
    assert valid.loc[a["row_id"]].all()


def test_moderate_invalid_rate_rise_asks_for_investigation_not_rejection(contract):
    df = make_batch(seed=13)
    df.loc[df.index[:70], "trip_distance"] = 0.0  # 3.5% invalid vs 2% reference = 1.75x
    report = run(df, contract)
    assert report["status"] == "WARN"
    assert report["investigate_data_quality"] is True
