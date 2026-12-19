"""Shared helpers: configuration, paths and JSON output used by every pipeline stage."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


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


def specs_dir(params: dict) -> Path:
    out = ROOT / params["paths"]["specs_dir"]
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_json(obj: Any, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
