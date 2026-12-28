"""Shared helpers: settings, paths and JSON files used by every pipeline stage."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]

# Hide MLflow's start-up hint in the console (set before MLflow or FLAML is imported).
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

# The three months and how each is reported.
ROLES = ("reference", "validation", "production")
SPLIT = {"reference": "train (in-sample)", "validation": "validation", "production": "future test"}


def load_params(path: Path | None = None) -> dict[str, Any]:
    path = path or ROOT / "configs" / "params.yaml"
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def month_file(params: dict, month: str) -> Path:
    raw_dir = (ROOT / params["paths"]["raw_dir"]).resolve()
    return raw_dir / params["paths"]["file_pattern"].format(month=month)


def zone_file(params: dict) -> Path:
    return (ROOT / params["paths"]["zone_lookup"]).resolve()


def output_dir(params: dict) -> Path:
    out = ROOT / params["paths"]["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    return out


# Sub-folders of pipeline_output/, one per stage.
OUTPUT_FOLDERS = {
    "data_quality": "01_data_quality",   # data contract reports
    "training": "02_training",           # FLAML logs, leaderboards, metrics, route-lookup stats
    "evaluation": "03_evaluation",       # metrics with CIs, model tests, segments, leakage, pace
    "monitoring": "04_monitoring",       # drift tables and the weekly decision log
    "governance": "05_governance",       # BLESS result, approval requests, approvals log
    "evidence": "evidence",              # fault injection, refit check, uncapped first search
    "figures": "figures",
    "models": "models",
    "predictions": "predictions",
    "samples": "samples",
}


def out_path(params: dict, folder: str, *names: str) -> Path:
    """Path inside a pipeline_output sub-folder (created if needed), e.g. out_path(p, "evaluation", "x.csv")."""
    d = output_dir(params) / OUTPUT_FOLDERS[folder]
    d.mkdir(parents=True, exist_ok=True)
    return d.joinpath(*names)


def setup_mlflow(params: dict, experiment: str = "nyc-taxi-duration"):
    """Connect MLflow to the tracking database in params.yaml and select (or create) the experiment."""
    import mlflow
    uri = params["paths"]["mlflow_uri"]
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not Path(uri[len(prefix):]).is_absolute():
        uri = prefix + (ROOT / uri[len(prefix):]).as_posix()
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(experiment)
    return mlflow


def specs_dir(params: dict) -> Path:
    out = ROOT / params["paths"]["specs_dir"]
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_json(obj: Any, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
