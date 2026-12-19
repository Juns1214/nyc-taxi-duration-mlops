"""Ingestion stage (equivalent of TFX ExampleGen): read one monthly batch and draw a reproducible sample."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

PICKUP, DROPOFF = "tpep_pickup_datetime", "tpep_dropoff_datetime"
TARGET = "trip_duration_min"


def file_schema(path: Path) -> dict[str, str]:
    """Column name -> Arrow type, read from parquet metadata only (no data loaded).
    Names are lower-cased because TLC files are inconsistent (e.g. Airport_fee vs airport_fee)."""
    schema = pq.read_schema(path)
    return {f.name.lower(): str(f.type) for f in schema}


def read_month(path: Path) -> pd.DataFrame:
    """Load a monthly parquet file, lower-case column names, keep the original row position as row_id
    and derive the target (trip duration in minutes) from the two meter timestamps."""
    df = pd.read_parquet(path)
    df.columns = [c.lower() for c in df.columns]
    df.insert(0, "row_id", range(len(df)))
    if PICKUP in df and DROPOFF in df:
        df[TARGET] = (df[DROPOFF] - df[PICKUP]).dt.total_seconds() / 60.0
    return df


def sample_valid(df: pd.DataFrame, valid: pd.Series, n: int, seed: int) -> pd.DataFrame:
    """Uniform random sample (without replacement) of VALID rows. Same seed -> same rows."""
    pool = df.loc[valid.to_numpy()]
    n = min(n, len(pool))
    return pool.sample(n=n, random_state=seed).sort_values("row_id").reset_index(drop=True)
