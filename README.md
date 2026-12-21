# NYC Taxi Trip-Duration: AutoML-Assisted MLOps Pipeline

MAI5023 MLOps, Assignment 2. Predicts yellow-taxi trip duration (minutes) once the pick-up and
drop-off zones are known (at request for app/e-hail trips, at pick-up for street hails),
validates each new data batch, monitors drift and decides whether to monitor, investigate
or retrain, with a human approval step before any model is promoted.

## Folder structure
```
code/                  pipeline stages, one script each (see "Running the pipeline")
tests/                 pytest: data contract, features, evaluation, trigger (33 tests)
configs/params.yaml    every setting and threshold, in one place
specs/                 data contract, validation baseline, best AutoML configs, route lookups, model registry
pipeline_output/
  01_data_quality/     data-contract report per month + summary table
  02_training/         FLAML logs, AutoML leaderboards, metrics, route-lookup coverage
  03_evaluation/       metrics with bootstrap CIs, model tests, segment errors, leakage, pace tables
  04_monitoring/       month-level and weekly drift, A/A noise floor, weekly performance, decision log
  05_governance/       BLESS result, approval requests (current + archived), approvals log
  evidence/            fault injection, refit check, first (uncapped) AutoML search
  figures/             all PNG charts
  models/ predictions/ samples/   binary files, not on GitHub (rebuilt by the pipeline)
  run_summary.json     stages, options and decisions of the latest run
docs/                  pipeline diagram
notebooks/             results walkthrough (reads saved outputs only)
prompts/               AI-use log for the declaration
```
Raw data (parquet + zone lookup) stays one level up, in the assignment folder.
The folder names under `pipeline_output/` are defined once, in `code/common.py` (`OUTPUT_FOLDERS`).

![Pipeline](docs/pipeline_diagram.png)

## Data (not included; public TLC files)
Place these files in the folder ABOVE `nyc-taxi-mlops/`:
- https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2026-08.parquet
- https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2026-09.parquet
- https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2026-10.parquet
- https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv

Data dictionary: https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf

## Setup option A: Python virtual environment (Python 3.13)
Windows:
```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python code\check_env.py
```
macOS / Linux:
```
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python code/check_env.py
```

## Setup option B: Docker (no local Python needed)
Run from inside `nyc-taxi-mlops/`. The parent folder (with the data) is mounted at /work.
```
docker build -t nyc-taxi-mlops .
docker run --rm -v "<path to assignment folder>:/work" nyc-taxi-mlops
```
Example (Windows): `docker run --rm -v "C:\Users\<you>\Downloads\MLOps Assignment 2:/work" nyc-taxi-mlops`

## Running the pipeline
```
.venv\Scripts\python code\run_pipeline.py            # CI tests -> data -> train -> evaluate -> monitor
.venv\Scripts\python code\approve.py --show          # human reviewer reads the approval request
.venv\Scripts\python code\approve.py --decision approve --reviewer "Name" --reason "..."
.venv\Scripts\python code\fault_injection.py         # corrupts copies of a real week to show the contract reacting
```
Each stage can also be run on its own (`code/data_stage.py`, `train.py`, `evaluate.py`, `monitor.py`).
`notebooks/results_walkthrough.ipynb` reads the saved outputs and walks through the evidence for Parts A to E.

### How monitoring, retraining and approval behave
- **October replay is a retrospective simulation against v1** (the original model, `models/main.pkl`).
  Once the registry holds a newer champion, `monitor.py` still reports drift and performance but skips
  challenger training and writes no new approval request, so it never compares against the wrong model.
- **A rejected batch** (data contract REJECT) is logged and excluded from scoring, weekly drift and the
  challenger's evaluation window; later weeks are still processed. The month-level drift overview
  (`04_monitoring/drift_month_level.csv`, `figures/psi_aug_vs_oct.png`) is descriptive and covers the full October sample.
- **Approved models are kept in their own file** (`models/v{n}_{estimator}.pkl`, e.g. `v2_lgbm.pkl`);
  `challenger.pkl` is only a working file that the next retrain overwrites.
- `run_summary.json` records the options each run was started with.
- `train.py --refit` re-fits the saved best configuration and writes only its metrics to
  `evidence/refit_check/`, to show that training is reproducible (it matched the original exactly).

## Status
- [x] Step 1: environment and configuration
- [x] Step 2: data contract and validation (`python code\data_stage.py`, `python -m pytest`)
- [x] Step 3: features and FLAML training (`python code\train.py`, `--leakage-demo`, `--refit`)
- [x] Step 4: evaluation and error analysis (`python code\evaluate.py`)
- [x] Step 5: drift monitoring and retraining trigger (`python code\monitor.py`, then `python code\approve.py`)
- [x] Step 6: pipeline diagram (`docs/pipeline_diagram.png`)
- [ ] Step 7: report and AI-use declaration
