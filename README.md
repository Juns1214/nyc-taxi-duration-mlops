# NYC Taxi Trip-Duration: AutoML-Assisted MLOps Pipeline

MAI5023 MLOps, Assignment 2. Predicts yellow-taxi trip duration (minutes) at booking time,
validates each new data batch, monitors drift and decides whether to monitor, investigate
or retrain, with a human approval step before any model is promoted.

## Folder structure
```
code/              pipeline stages (ingest, validate, features, train, evaluate, drift, trigger)
tests/             pytest data-contract and feature tests
configs/params.yaml  every setting and threshold
specs/             data contract (schema.json) built from the reference month
pipeline_output/   tables, figures and decision_log.json produced by each run
notebooks/         results walkthrough
prompts/           AI-use log for the declaration
```
Raw data (parquet + zone lookup) stays one level up, in the assignment folder.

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
  (`drift_month_level.csv`, `psi_aug_vs_oct.png`) is descriptive and covers the full October sample.
- **Approved models are kept in their own file** (`models/v{n}_{estimator}.pkl`, e.g. `v2_lgbm.pkl`);
  `challenger.pkl` is only a working file that the next retrain overwrites.
- `run_summary.json` records the options each run was started with.

## Status
- [x] Step 1: environment and configuration
- [x] Step 2: data contract and validation (`python code\data_stage.py`, `python -m pytest`)
- [x] Step 3: features and FLAML training (`python code\train.py`, `--leakage-demo`, `--refit`)
- [x] Step 4: evaluation and error analysis (`python code\evaluate.py`)
- [x] Step 5: drift monitoring and retraining trigger (`python code\monitor.py`, then `python code\approve.py`)
- [ ] Step 6: report and diagram
