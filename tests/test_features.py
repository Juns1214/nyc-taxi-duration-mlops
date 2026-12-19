"""Feature tests: availability at prediction time, route-lookup fallback, and stable encoding."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from common import load_params  # noqa: E402
from features import BASE_FEATURES, ZONE_IDS, apply_route_lookup, build_route_lookup, make_features  # noqa: E402

PARAMS = load_params()
ZONES = pd.Series({1: "EWR", 132: "Queens", 161: "Manhattan", 230: "Manhattan"})


def history():
    rows = [(161, 230, 1.0 + 0.01 * i) for i in range(40)]      # busy route: 40 trips
    rows += [(161, 132, 15.0)] * 5                              # rare route: 5 trips
    rows += [(132, 230, 16.0 + i) for i in range(35)]           # zone 132 has enough trips
    return pd.DataFrame(rows, columns=["pulocationid", "dolocationid", "trip_distance"])


def trips(pairs):
    t = pd.Timestamp("2026-09-07 08:30")  # Labor Day, a Monday
    return pd.DataFrame({
        "pulocationid": [p for p, _ in pairs], "dolocationid": [d for _, d in pairs],
        "tpep_pickup_datetime": [t] * len(pairs), "vendorid": [2] * len(pairs),
        "request_source": ["HV0005"] + [None] * (len(pairs) - 1), "trip_distance": [99.0] * len(pairs),
    })


def test_route_lookup_uses_threshold_and_falls_back():
    lk = build_route_lookup(history(), min_route=30, min_zone=30)
    value, level = apply_route_lookup(trips([(161, 230), (161, 132), (132, 1), (7, 8)]), lk)
    assert level.tolist() == ["route", "zone", "zone", "global"]
    assert value.iloc[0] == history().query("pulocationid==161 and dolocationid==230")["trip_distance"].median()
    assert value.iloc[1] != 15.0  # the 5-trip route is NOT trusted; zone 161 median is used instead


def test_no_post_trip_columns_in_main_features():
    lk = build_route_lookup(history(), 30, 30)
    X, _ = make_features(trips([(161, 230)]), lk, ZONES, PARAMS["features"]["holidays"])
    assert list(X.columns) == BASE_FEATURES
    assert not set(X.columns) & set(PARAMS["features"]["excluded_post_trip"])


def test_leakage_demo_is_the_only_variant_with_trip_distance():
    lk = build_route_lookup(history(), 30, 30)
    X, _ = make_features(trips([(161, 230)]), lk, ZONES, PARAMS["features"]["holidays"], include_actual_distance=True)
    assert "trip_distance" in X.columns


def test_calendar_and_flags():
    lk = build_route_lookup(history(), 30, 30)
    X, _ = make_features(trips([(161, 230), (132, 1)]), lk, ZONES, PARAMS["features"]["holidays"])
    assert X["is_holiday"].tolist() == [1, 1] and X["pickup_dow"].iloc[0] == 0 and X["pickup_hour"].iloc[0] == 8
    assert X["is_airport_trip"].tolist() == [0, 1]
    assert X["is_app_dispatched"].tolist() == [1, 0]
    assert X["pu_borough"].iloc[0] == "Manhattan"


def test_categories_are_fixed_across_batches():
    lk = build_route_lookup(history(), 30, 30)
    a, _ = make_features(trips([(161, 230)]), lk, ZONES, PARAMS["features"]["holidays"])
    b, _ = make_features(trips([(132, 1)]), lk, ZONES, PARAMS["features"]["holidays"])
    assert list(a["pulocationid"].cat.categories) == list(b["pulocationid"].cat.categories) == ZONE_IDS
