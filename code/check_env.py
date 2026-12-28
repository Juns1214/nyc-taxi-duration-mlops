"""Environment check: package versions, data files, a tiny FLAML run and MLflow logging."""
import os, sys, platform, tempfile
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main() -> int:
    print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.release()}")
    import numpy as np, pandas as pd, sklearn, scipy, yaml, pyarrow, pyarrow.parquet as pq
    import flaml, lightgbm, xgboost, catboost, mlflow
    for m in (np, pd, sklearn, scipy, pyarrow, flaml, lightgbm, xgboost, catboost, mlflow):
        print(f"  {m.__name__:<10} {m.__version__}")

    params = yaml.safe_load((ROOT / "configs" / "params.yaml").read_text(encoding="utf-8"))
    raw = (ROOT / params["paths"]["raw_dir"]).resolve()
    ok = True
    for key in ("reference", "validation", "production"):
        month = params["months"][key]
        f = raw / params["paths"]["file_pattern"].format(month=month)
        if f.exists():
            print(f"  [ok] {key:<10} {f.name}: {pq.ParquetFile(f).metadata.num_rows:,} rows")
        else:
            print(f"  [MISSING] {f}"); ok = False
    zl = (ROOT / params["paths"]["zone_lookup"]).resolve()
    print(f"  [{'ok' if zl.exists() else 'MISSING'}] zone lookup: {zl.name}"); ok &= zl.exists()

    from flaml import AutoML
    rng = np.random.default_rng(42); n = 2000
    X = pd.DataFrame({"dist": rng.gamma(2, 1.5, n), "hour": rng.integers(0, 24, n)})
    y = 4 + 3 * X["dist"] + 0.3 * X["hour"] + rng.normal(0, 2, n)
    a = AutoML()
    a.fit(X, y, task="regression", metric="mae", eval_method="cv", n_splits=5, time_budget=30,
          estimator_list=params["automl"]["estimator_list"], seed=42, verbose=0)
    print(f"  [ok] FLAML smoke test: best={a.best_estimator}, CV MAE={a.best_loss:.3f}")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        mlflow.set_tracking_uri(f"sqlite:///{Path(tmp, 'check.db').as_posix()}")
        mlflow.set_experiment("env-check")
        with mlflow.start_run():
            mlflow.log_metric("smoke_mae", float(a.best_loss))
        print(f"  [ok] MLflow logging: {len(mlflow.search_runs())} run")
    print("ENVIRONMENT READY" if ok else "FIX MISSING FILES ABOVE")
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
