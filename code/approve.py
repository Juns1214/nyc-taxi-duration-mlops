"""Human-in-the-loop approval (equivalent of a reviewer clicking Approve / Reject).

  python code/approve.py --show
  python code/approve.py --decision approve --reviewer "Chong Jun Wei" --reason "Bias halved; no segment worse"
  python code/approve.py --decision reject  --reviewer "Chong Jun Wei" --reason "Wait for another week of labels"

Rules enforced in code: a NOT_BLESSED challenger cannot be approved, and every decision is recorded
(registry, approvals log and MLflow) with who decided, when and why.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from common import ROOT, load_params, output_dir, read_json, specs_dir, write_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--decision", choices=["approve", "reject"])
    ap.add_argument("--reviewer")
    ap.add_argument("--reason")
    args = ap.parse_args()

    params = load_params()
    out, specs = output_dir(params), specs_dir(params)
    req_path, reg_path = out / "approval_request.json", specs / "model_registry.json"
    if not req_path.exists():
        print("No approval request. The trigger has not recommended retraining.")
        return 1
    req, reg = read_json(req_path), read_json(reg_path)
    b = req["bless"]
    print(f"Request status : {req['status']}")
    print(f"Trigger        : {req['trigger']['batch']} {req['trigger']['level']} - {'; '.join(req['trigger']['reasons'])}")
    print(f"Challenger     : {req['challenger']['best_estimator']} trained on {req['challenger']['training_months']}")
    print(f"Evaluation     : {b['evaluation_window']}")
    print(f"MAE            : challenger {b['challenger_MAE']:.3f} vs champion {b['champion_MAE']:.3f} "
          f"({b['improvement_pct']:+.1f}%)")
    print(f"Bias           : challenger {b['challenger_bias_min']:+.2f} vs champion {b['champion_bias_min']:+.2f} min")
    print(f"Automated gate : {b['decision']} {b['reasons'] or ''}")
    print("Reviewer questions:\n  - " + "\n  - ".join(req["questions_for_reviewer"]))
    if args.show or not args.decision:
        return 0
    if req["status"] != "PENDING_HUMAN_APPROVAL":
        print(f"Already decided: {req['status']}")
        return 1
    if not (args.reviewer and args.reason):
        print("--reviewer and --reason are required: every decision must be attributable and justified.")
        return 1
    if args.decision == "approve" and not b["blessed"]:
        print("Refused: a NOT_BLESSED challenger cannot be promoted. Reject it or retrain.")
        return 1

    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record = {"timestamp_utc": ts, "decision": args.decision, "reviewer": args.reviewer, "reason": args.reason,
              "challenger": req["challenger"]["best_estimator"], "bless": b["decision"],
              "challenger_MAE": b["challenger_MAE"], "champion_MAE": b["champion_MAE"]}
    if args.decision == "approve":
        new_v = f"v{len(reg['versions']) + 1}"
        # challenger.pkl is a working file that the next retrain overwrites, so the approved model is copied
        # to its own versioned file and the registry points there.
        src = out / "models" / "challenger.pkl"
        if not src.exists():
            print("Refused: pipeline_output/models/challenger.pkl not found.")
            return 1
        dst = out / "models" / f"{new_v}_{req['challenger']['best_estimator']}.pkl"
        shutil.copy2(src, dst)
        reg["versions"][reg["champion"]]["status"] = "archived"
        reg["versions"][new_v] = {"model_file": f"pipeline_output/models/{dst.name}",
                                  "estimator": req["challenger"]["best_estimator"],
                                  "trained_on": req["challenger"]["training_months"],
                                  "cv_MAE_min": req["challenger"]["cv_MAE_min"], "status": "champion",
                                  "registered_utc": ts, "approved_by": args.reviewer, "approval_reason": args.reason}
        record["previous_champion"], record["new_champion"] = reg["champion"], new_v
        reg["champion"] = new_v
        write_json(reg, reg_path)
    req["status"] = "APPROVED" if args.decision == "approve" else "REJECTED"
    req["decision"] = record
    write_json(req, req_path)
    approvals_path = out / "approvals.json"
    approvals = read_json(approvals_path) if approvals_path.exists() else []
    write_json(approvals + [record], approvals_path)

    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("nyc-taxi-duration")
    with mlflow.start_run(run_name=f"human-{args.decision}"):
        mlflow.set_tags({"stage": "approval", "decision": args.decision, "reviewer": args.reviewer})
        mlflow.log_params({"reason": args.reason[:250], "challenger": record["challenger"], "bless": record["bless"]})
        mlflow.log_metrics({"challenger_MAE": b["challenger_MAE"], "champion_MAE": b["champion_MAE"]})
        mlflow.log_artifact(str(req_path))
    print(f"\nRecorded: {req['status']} by {args.reviewer}. Champion is now {reg['champion']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
