"""Retraining trigger: turns one batch's signals into a decision. Pure logic, no I/O, so it is unit-tested.

Levels (highest wins):
  REJECT_BATCH         data contract failed            -> stop processing this batch, data-quality alert, NEVER score or retrain on it
  INVESTIGATE (data)   invalid-row rate rising         -> check data quality first; batch labels not counted
  RETRAIN_RECOMMENDED  labelled performance degraded   -> train challenger -> BLESSED gate -> human approval
                       for N consecutive batches
  INVESTIGATE          inputs or predictions shifted   -> notify ML engineer; no automatic retraining
  MONITOR              nothing actionable              -> log only
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TriggerState:
    mae_streak: int = 0
    bias_streak: int = 0
    history: list = field(default_factory=list)


def decide(signals: dict, state: TriggerState, baseline: dict, params: dict) -> dict:
    tp, mon = params["trigger"], params["monitoring"]
    reasons, notes = [], []

    # Level 0: data contract
    if signals["dq_status"] == "REJECT":
        return {"level": "REJECT_BATCH", "action": "Stop processing this batch; raise data-quality alert; exclude it from scoring, weekly drift and evaluation",
                "reasons": signals.get("dq_reasons", []), "notes": ["streaks unchanged: batch not usable"],
                "mae_streak": state.mae_streak, "bias_streak": state.bias_streak}
    if signals.get("dq_investigate"):
        return {"level": "INVESTIGATE", "action": "Investigate data quality before any retraining decision",
                "reasons": [w for w in signals.get("dq_warnings", []) if "investigate" in w],
                "notes": ["batch labels not counted towards retraining until data quality is confirmed"],
                "mae_streak": state.mae_streak, "bias_streak": state.bias_streak}
    if signals["dq_status"] == "WARN":
        notes.append("data contract warnings: " + "; ".join(signals.get("dq_warnings", [])))

    # Level 2 signals: available at prediction time, before labels
    calendar = set(mon["expected_calendar_features"])
    psi = signals["feature_psi"]
    monitored = {f: v for f, v in psi.items() if f not in calendar}
    key_hits = [f for f in tp["key_features"] if monitored.get(f, 0) >= tp["investigate"]["key_feature_psi_ge"]]
    moderate = [f for f, v in monitored.items() if v >= params["drift"]["psi_moderate"]]
    share = len(moderate) / max(len(monitored), 1)
    investigate = []
    if key_hits:
        investigate.append(f"major drift in key feature(s) {key_hits}")
    if share >= tp["investigate"]["share_features_psi_ge_moderate"]:
        investigate.append(f"{share:.0%} of monitored features drifted (PSI >= {params['drift']['psi_moderate']})")
    if signals["prediction_psi"] >= tp["investigate"]["prediction_psi_ge"]:
        investigate.append(f"prediction drift PSI {signals['prediction_psi']:.3f}")
    explained = [f"{f} (PSI {v:.2f})" for f, v in psi.items() if f in calendar and v >= params["drift"]["psi_moderate"]]
    if explained:
        notes.append("calendar-driven drift, explainable, not counted: " + ", ".join(explained))

    # Level 3 signals: need labels
    rr = tp["retrain_recommended"]
    if signals.get("labels_available"):
        mae, bias = signals["mae"], signals["bias"]
        mae_breach = mae >= baseline["MAE_min"] * (1 + rr["mae_relative_increase_ge"]) and mae > baseline["MAE_ci_high"]
        bias_breach = abs(bias) > rr["max_abs_bias_min"]
        state.mae_streak = state.mae_streak + 1 if mae_breach else 0
        state.bias_streak = state.bias_streak + 1 if bias_breach else 0
        if mae_breach:
            notes.append(f"MAE {mae:.2f} is {100*(mae/baseline['MAE_min']-1):+.1f}% vs validation baseline "
                         f"(breach {state.mae_streak}/{rr['consecutive_batches']})")
        if bias_breach:
            notes.append(f"bias {bias:+.2f} min beyond +/-{rr['max_abs_bias_min']} "
                         f"(breach {state.bias_streak}/{rr['consecutive_batches']})")
        if state.mae_streak >= rr["consecutive_batches"]:
            reasons.append(f"MAE degraded for {state.mae_streak} consecutive labelled batches")
        if state.bias_streak >= rr["consecutive_batches"]:
            reasons.append(f"systematic bias for {state.bias_streak} consecutive labelled batches (concept drift)")
    else:
        notes.append("labels not yet available: performance cannot be judged")

    if reasons:
        level, action = "RETRAIN_RECOMMENDED", "Train challenger on expanding window -> BLESSED gate -> human approval"
    elif investigate:
        level, action, reasons = "INVESTIGATE", "Notify ML engineer: real change or data problem?", investigate
    else:
        level, action = "MONITOR", "Log only"
        if state.mae_streak or state.bias_streak:
            action = "Log only; watch: one breach so far"
    return {"level": level, "action": action, "reasons": reasons + (investigate if level == "RETRAIN_RECOMMENDED" else []),
            "notes": notes, "mae_streak": state.mae_streak, "bias_streak": state.bias_streak,
            "share_features_drifted": share}
