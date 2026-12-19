"""Trigger tests: each scenario from the brief's trigger table, plus the false-alarm controls."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from common import load_params  # noqa: E402
from trigger import TriggerState, decide  # noqa: E402

PARAMS = load_params()
BASE = {"MAE_min": 4.73, "MAE_ci_high": 4.77}
QUIET = {f: 0.01 for f in ["route_median_distance", "pulocationid", "dolocationid", "pu_borough", "do_borough",
                           "same_zone", "is_airport_trip", "pickup_hour", "pickup_dow", "is_weekend", "is_holiday",
                           "vendorid", "is_app_dispatched"]}


def sig(**kw):
    s = {"dq_status": "PASS", "feature_psi": dict(QUIET), "prediction_psi": 0.001,
         "labels_available": True, "mae": 4.70, "bias": -0.2}
    s.update(kw)
    return s


def test_schema_failure_rejects_and_never_retrains():
    st = TriggerState(mae_streak=1, bias_streak=1)
    d = decide(sig(dq_status="REJECT", dq_reasons=["missing column: trip_distance"], mae=9.0, bias=-5), st, BASE, PARAMS)
    assert d["level"] == "REJECT_BATCH"
    assert st.mae_streak == 1 and st.bias_streak == 1  # a bad batch neither counts nor resets


def test_quiet_batch_only_monitors():
    assert decide(sig(), TriggerState(), BASE, PARAMS)["level"] == "MONITOR"


def test_single_breach_is_not_enough():
    st = TriggerState()
    d = decide(sig(bias=-1.9), st, BASE, PARAMS)
    assert d["level"] == "MONITOR" and st.bias_streak == 1


def test_two_consecutive_bias_breaches_recommend_retraining():
    st = TriggerState()
    decide(sig(bias=-1.9), st, BASE, PARAMS)
    assert decide(sig(bias=-2.1), st, BASE, PARAMS)["level"] == "RETRAIN_RECOMMENDED"


def test_non_consecutive_breaches_reset():
    st = TriggerState()
    decide(sig(bias=-1.9), st, BASE, PARAMS)
    decide(sig(bias=-0.3), st, BASE, PARAMS)
    assert decide(sig(bias=-1.9), st, BASE, PARAMS)["level"] == "MONITOR"


def test_mae_rule_needs_size_and_ci_and_persistence():
    st = TriggerState()
    assert decide(sig(mae=5.0), st, BASE, PARAMS)["level"] == "MONITOR"      # +5.7%: below the 10% threshold
    st = TriggerState()
    decide(sig(mae=5.3), st, BASE, PARAMS)
    assert decide(sig(mae=5.4), st, BASE, PARAMS)["level"] == "RETRAIN_RECOMMENDED"


def test_input_drift_in_key_feature_investigates_not_retrains():
    psi = dict(QUIET, route_median_distance=0.4)
    d = decide(sig(feature_psi=psi), TriggerState(), BASE, PARAMS)
    assert d["level"] == "INVESTIGATE"


def test_prediction_drift_without_labels_investigates():
    d = decide(sig(prediction_psi=0.2, labels_available=False), TriggerState(), BASE, PARAMS)
    assert d["level"] == "INVESTIGATE"
    assert any("labels not yet available" in n for n in d["notes"])


def test_calendar_drift_is_explained_not_actioned():
    psi = dict(QUIET, is_holiday=0.74)
    d = decide(sig(feature_psi=psi), TriggerState(), BASE, PARAMS)
    assert d["level"] == "MONITOR"
    assert any("calendar-driven" in n for n in d["notes"])


def test_rising_invalid_rate_investigates_data_before_retraining():
    st = TriggerState(bias_streak=1)
    d = decide(sig(dq_status="WARN", dq_investigate=True, bias=-2.5,
                   dq_warnings=["invalid-row rate 9% is 1.7x the reference: investigate data quality"]), st, BASE, PARAMS)
    assert d["level"] == "INVESTIGATE"
    assert st.bias_streak == 1  # labels from a suspect batch do not push towards retraining


# --- Challenger evaluation window (monitor.evaluation_batches) ---------------------------------
from monitor import evaluation_batches  # noqa: E402

WEEKS = [("2026-10-01", "2026-10-07"), ("2026-10-08", "2026-10-14"),
         ("2026-10-15", "2026-10-21"), ("2026-10-22", "2026-10-31")]


def test_rejected_batch_after_trigger_is_left_out_of_challenger_evaluation():
    # trigger at W2, W3 rejected by the data contract -> the challenger is judged on W4 only
    assert evaluation_batches(WEEKS, retrain_at=2, rejected={3}) == [WEEKS[3]]
    # without a rejection, every batch after the trigger is used
    assert evaluation_batches(WEEKS, retrain_at=2, rejected=set()) == WEEKS[2:]


def test_no_challenger_comparison_when_no_usable_batch_remains():
    assert evaluation_batches(WEEKS, retrain_at=2, rejected={3, 4}) == []
    assert evaluation_batches(WEEKS, retrain_at=4, rejected=set()) == []    # trigger in the last week
    assert evaluation_batches(WEEKS, retrain_at=None, rejected=set()) == []  # no retraining recommended
