"""One-command pipeline (local equivalent of the practical's Cloud Build -> TFX DAG).

  CI tests -> ingest+validate -> train (AutoML) -> evaluate (+gates) -> monitor (drift, trigger, challenger)

Usage:
  python code/run_pipeline.py                     full run; reuses an existing champion if one exists
  python code/run_pipeline.py --retrain-champion  rerun the AutoML search for the champion (about 13 min)
  python code/run_pipeline.py --reuse-challenger  skip the challenger search if one already exists
  python code/run_pipeline.py --from evaluate     start from a later stage

Each stage is a separate script, so any stage can also be run on its own. The pipeline stops at the
first failing stage: a data-contract REJECT therefore never reaches training or retraining.
The human approval step is deliberately NOT part of this script (see code/approve.py).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone

from common import ROOT, load_params, out_path, output_dir, read_json, write_json

STAGES = ["tests", "data", "train", "evaluate", "monitor"]


def run(cmd: list[str]) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=STAGES, default="tests")
    ap.add_argument("--retrain-champion", action="store_true")
    ap.add_argument("--reuse-challenger", action="store_true")
    ap.add_argument("--challenger-budget", type=int)
    args = ap.parse_args()

    py = sys.executable
    params = load_params()
    out = output_dir(params)
    champion_exists = out_path(params, "models", "main.pkl").exists()
    commands = {
        "tests": [py, "-m", "pytest", "-q", "tests"],
        "data": [py, "code/data_stage.py"],
        "train": [py, "code/train.py"],
        "evaluate": [py, "code/evaluate.py"],
        "monitor": [py, "code/monitor.py"] + (["--reuse-challenger"] if args.reuse_challenger else [])
                   + (["--challenger-budget", str(args.challenger_budget)] if args.challenger_budget else []),
    }
    summary = {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "args": vars(args), "stages": []}
    for stage in STAGES[STAGES.index(args.start):]:
        print(f"\n{'=' * 70}\nSTAGE: {stage}\n{'=' * 70}", flush=True)
        if stage == "train" and champion_exists and not args.retrain_champion:
            print("Champion model already exists: skipped (use --retrain-champion to search again).")
            summary["stages"].append({"stage": stage, "status": "skipped"})
            continue
        t0 = time.time()
        code = run(commands[stage])
        secs = round(time.time() - t0, 1)
        summary["stages"].append({"stage": stage, "status": "ok" if code == 0 else "FAILED", "seconds": secs})
        print(f"--> {stage}: {'ok' if code == 0 else 'FAILED'} ({secs}s)")
        if code != 0:
            summary["result"] = f"stopped at stage '{stage}'"
            write_json(summary, out / "run_summary.json")
            print(f"\nPIPELINE STOPPED at '{stage}'. Later stages were not run.")
            return code

    log_path = out_path(params, "monitoring", "decision_log.json")
    req_path = out_path(params, "governance", "approval_request.json")
    if log_path.exists():
        levels = [f"{e['batch']}={e['level']}" for e in read_json(log_path)]
        summary["decisions"] = levels
        print("\nTrigger decisions: " + ", ".join(levels))
    if req_path.exists():
        req = read_json(req_path)
        summary["approval_status"] = req["status"]
        if req["status"] == "PENDING_HUMAN_APPROVAL":
            print("\nACTION NEEDED: a blessed challenger awaits human approval.")
            print("  Review:  python code/approve.py --show")
            print('  Decide:  python code/approve.py --decision approve|reject --reviewer "Name" --reason "..."')
    summary["result"] = "completed"
    write_json(summary, out / "run_summary.json")
    print("\nPIPELINE COMPLETED. Summary: pipeline_output/run_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
