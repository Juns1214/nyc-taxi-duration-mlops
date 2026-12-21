"""Feature stage: pre-trip features only. Prediction point: once the pick-up and drop-off zones are known
(at request time for app/e-hail trips; at pick-up for street hails, once the rider states the destination).
Everything here is known at that point.

route_median_distance replaces the metered trip_distance, which is only known AFTER the trip.
It is the median metered distance of HISTORICAL trips on the same pickup->dropoff route, built from
valid trips that are NOT in the training sample, so no trip ever contributes to its own feature.
"""
from __future__ import annotations

import pandas as pd

from ingest import PICKUP
from validate import AIRPORT_ZONES

ZONE_IDS = list(range(1, 266))
BOROUGHS = ["Bronx", "Brooklyn", "EWR", "Manhattan", "Queens", "Staten Island", "Unknown"]
VENDORS = [1, 2, 6, 7]

BASE_FEATURES = [
    "route_median_distance", "pulocationid", "dolocationid", "pu_borough", "do_borough",
    "same_zone", "is_airport_trip", "pickup_hour", "pickup_dow", "is_weekend", "is_holiday",
    "vendorid", "is_app_dispatched",
]


def load_zones(path) -> pd.Series:
    """LocationID -> borough; IDs 264/265 ('Unknown' / 'Outside of NYC') map to 'Unknown'."""
    z = pd.read_csv(path)
    borough = z.set_index("LocationID")["Borough"].fillna("Unknown").replace({"N/A": "Unknown"})
    return borough.where(borough.isin(BOROUGHS), "Unknown")


def build_route_lookup(hist: pd.DataFrame, min_route: int, min_zone: int, value_col: str = "trip_distance") -> dict:
    """Median historical value per route (PU->DO), per pickup zone, and overall.
    value_col='trip_distance' gives the feature; value_col='trip_duration_min' gives the rule-based baseline."""
    g = hist.groupby(["pulocationid", "dolocationid"])[value_col].agg(["median", "size"])
    z = hist.groupby("pulocationid")[value_col].agg(["median", "size"])
    route = g.loc[g["size"] >= min_route, "median"]
    zone = z.loc[z["size"] >= min_zone, "median"]
    return {
        "route": route, "zone": zone, "global": float(hist[value_col].median()),
        "meta": {"history_trips": int(len(hist)), "routes_seen": int(len(g)),
                 "routes_kept": int(len(route)), "zones_kept": int(len(zone)),
                 "min_trips_route": min_route, "min_trips_zone": min_zone},
    }


def save_lookup(lookup: dict, path) -> None:
    r = lookup["route"].rename("median").reset_index().assign(level="route")
    z = lookup["zone"].rename("median").reset_index().assign(level="zone", dolocationid=-1)
    g = pd.DataFrame({"pulocationid": [-1], "dolocationid": [-1], "median": [lookup["global"]], "level": ["global"]})
    pd.concat([r, z, g], ignore_index=True).to_csv(path, index=False)


def apply_route_lookup(df: pd.DataFrame, lookup: dict) -> tuple[pd.Series, pd.Series]:
    """Route median if the route had enough history, else pickup-zone median, else global median."""
    keys = pd.MultiIndex.from_arrays([df["pulocationid"], df["dolocationid"]])
    by_route = pd.Series(lookup["route"].reindex(keys).to_numpy(), index=df.index)
    by_zone = df["pulocationid"].map(lookup["zone"])
    value = by_route.fillna(by_zone).fillna(lookup["global"])
    level = pd.Series("global", index=df.index)
    level[by_zone.notna()] = "zone"
    level[by_route.notna()] = "route"
    return value.astype(float), level


def make_features(df: pd.DataFrame, lookup: dict, zones: pd.Series, holidays: list[str],
                  include_actual_distance: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Return the model matrix (fixed category sets, so every month is encoded identically)
    and the route-lookup level used for each trip."""
    t = df[PICKUP]
    X = pd.DataFrame(index=df.index)
    X["route_median_distance"], level = apply_route_lookup(df, lookup)
    X["pulocationid"] = pd.Categorical(df["pulocationid"], categories=ZONE_IDS)
    X["dolocationid"] = pd.Categorical(df["dolocationid"], categories=ZONE_IDS)
    X["pu_borough"] = pd.Categorical(df["pulocationid"].map(zones).fillna("Unknown"), categories=BOROUGHS)
    X["do_borough"] = pd.Categorical(df["dolocationid"].map(zones).fillna("Unknown"), categories=BOROUGHS)
    X["same_zone"] = (df["pulocationid"] == df["dolocationid"]).astype(int)
    X["is_airport_trip"] = (df["pulocationid"].isin(AIRPORT_ZONES) | df["dolocationid"].isin(AIRPORT_ZONES)).astype(int)
    X["pickup_hour"] = t.dt.hour.astype(int)
    X["pickup_dow"] = t.dt.day_of_week.astype(int)  # Monday = 0
    X["is_weekend"] = (X["pickup_dow"] >= 5).astype(int)
    X["is_holiday"] = t.dt.normalize().isin(pd.to_datetime(holidays)).astype(int)
    X["vendorid"] = pd.Categorical(df["vendorid"], categories=VENDORS)
    X["is_app_dispatched"] = df["request_source"].notna().astype(int) if "request_source" in df else 0
    if include_actual_distance:
        X["trip_distance"] = df["trip_distance"].astype(float)  # LEAKAGE DEMO ONLY: known after the trip
    return X, level
