"""Tests for the automated BLESSED gate and the bootstrap confidence interval."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from common import load_params  # noqa: E402
from evaluate import bless, bootstrap_ci  # noqa: E402

PARAMS = load_params()


def frame(errors_by_borough: dict, n: int = 1000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for borough, err in errors_by_borough.items():
        y = rng.uniform(5, 40, n)
        parts.append(pd.DataFrame({"y_true": y, "y_pred": y + rng.choice([-err, err], n),
                                   "pu_borough": borough, "hour_band": rng.choice(["am_peak", "midday"], n)}))
    return pd.concat(parts, ignore_index=True)


def test_better_challenger_is_blessed():
    champion = frame({"Manhattan": 4.0, "Queens": 8.0})
    challenger = frame({"Manhattan": 3.5, "Queens": 7.5})
    assert bless(champion, challenger, PARAMS)["decision"] == "BLESSED"


def test_worse_challenger_is_not_blessed():
    champion = frame({"Manhattan": 4.0, "Queens": 8.0})
    challenger = frame({"Manhattan": 4.5, "Queens": 8.5})
    result = bless(champion, challenger, PARAMS)
    assert result["decision"] == "NOT_BLESSED"
    assert any("overall MAE" in r for r in result["reasons"])


def test_better_overall_but_one_segment_much_worse_is_not_blessed():
    champion = frame({"Manhattan": 4.0, "Queens": 6.0})
    challenger = frame({"Manhattan": 2.0, "Queens": 7.0})  # overall better, Queens +16.7%
    result = bless(champion, challenger, PARAMS)
    assert result["challenger_MAE"] < result["champion_MAE"]
    assert result["decision"] == "NOT_BLESSED"
    assert any("Queens" in r for r in result["reasons"])


def test_bootstrap_interval_contains_the_point_estimate():
    err = np.random.default_rng(1).normal(0, 5, 20000)
    ci = bootstrap_ci(np.abs(err), err ** 2, n_boot=300, seed=42)
    assert ci["MAE_ci_low"] < np.abs(err).mean() < ci["MAE_ci_high"]
    assert ci["MAE_ci_high"] - ci["MAE_ci_low"] < 0.2
