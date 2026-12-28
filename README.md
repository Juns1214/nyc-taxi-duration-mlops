# NYC Taxi Trip Duration: AutoML-Assisted MLOps Pipeline

MAI5023 Machine Learning Operations, Assignment 2 (Chong Jun Wei).

This project predicts the duration of a NYC yellow-taxi trip (in minutes) once the pick-up and drop-off
zones are known. It is a local, partly implemented MLOps pipeline that:

- validates every data batch against a data contract before it is used;
- trains the model with **FLAML AutoML** and tracks runs in **MLflow**;
- tests the data, the model and the pipeline (33 automated tests plus fault injection);
- replays October week by week to monitor drift and performance;
- decides whether to **monitor, investigate, reject the batch or retrain**;
- trains a challenger when retraining is recommended, checks it with an automated BLESS gate,
  and promotes it only after **human approval**.

![Pipeline](pipeline_diagram.png)

## Data

NYC TLC yellow-taxi trip records, three consecutive months:

| Month | Role |
|---|---|
| August 2026 | Reference and training data |
| September 2026 | Validation data |
| October 2026 | Production-like replay, split into four weekly batches |

Each month is checked in full, then 100,000 valid trips are sampled with seed 42.
The target is `trip_duration_min = dropoff time - pickup time`.

The data files are not on GitHub because of their size. Download them into the `data/` folder inside
`nyc-taxi-mlops/` (create it if needed; the paths are set in `configs/params.yaml`):

- https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2026-08.parquet
- https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2026-09.parquet
- https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2026-10.parquet
- https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv

Data dictionary: https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf

## Folder structure

```
nyc-taxi-mlops/
  code/                 one script per pipeline stage
    run_pipeline.py     runs every stage in order with one command
    data_stage.py       data contract, validation and sampling (uses ingest.py, validate.py)
    train.py            features + FLAML AutoML + MLflow logging (uses features.py)
    evaluate.py         metrics with confidence intervals, model tests, segment errors, BLESS gate
    monitor.py          weekly October replay: drift, performance, trigger, challenger
    drift.py            PSI, KS, Wasserstein, chi-square and Jensen-Shannon measures
    trigger.py          the four-level retraining trigger
    retrain.py          trains the challenger on August + September
    approve.py          human approval or rejection of the challenger
    fault_injection.py  corrupts copies of a real week to test the contract and trigger
    common.py           shared settings and paths
    check_env.py        checks the Python environment and data files
  configs/params.yaml   every setting and threshold in one place
  data/                 raw TLC files (downloaded, not on GitHub)
  specs/                data contract, validation baseline, best AutoML configs, route lookups, model registry
  tests/                pytest tests for the data contract, features, evaluation and trigger
  notebooks/            results_walkthrough.ipynb: reads the saved outputs and shows the evidence
  pipeline_output/
    01_data_quality/    data-contract report for each month and a summary table
    02_training/        FLAML logs, AutoML leaderboards and metrics
    03_evaluation/      metrics with CIs, model tests, segment errors, leakage check, pace tables
    04_monitoring/      month-level and weekly drift, A/A check, weekly performance, decision log
    05_governance/      BLESS result, approval requests and approvals log
    evidence/           fault injection, refit check and the first (uncapped) AutoML search
    figures/            all charts
    run_summary.json    stages and decisions of the latest run
  pipeline_diagram.png  pipeline design (Figure 1 in the report)
  requirements.txt      pinned package versions
  Dockerfile            optional container setup
```

Models, predictions and samples (`pipeline_output/models/`, `predictions/`, `samples/`) are not on GitHub
because of their size. The pipeline rebuilds them.

## Setup

**Option A: Python virtual environment (Python 3.13)**

Windows:
```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python code\check_env.py
```
macOS / Linux:
```
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python code/check_env.py
```

**Option B: Docker** (provided as an option, not tested end to end). Run from inside `nyc-taxi-mlops/`,
mounting the project folder (which holds `data/`) into the container:
```
docker build -t nyc-taxi-mlops .
docker run --rm -v "<path to nyc-taxi-mlops>:/work/nyc-taxi-mlops" nyc-taxi-mlops
```

## Running the pipeline

```
.venv\Scripts\python code\run_pipeline.py              tests -> data -> train -> evaluate -> monitor
.venv\Scripts\python code\approve.py --show            reviewer reads the approval request
.venv\Scripts\python code\approve.py --decision approve --reviewer "Name" --reason "..."
.venv\Scripts\python code\fault_injection.py           fault-injection test on a real October week
.venv\Scripts\python -m pytest -v                      run the 33 automated tests
```

Useful options for `run_pipeline.py`:

- `--retrain-champion` runs the champion AutoML search again (about 13 minutes); otherwise the saved model is reused
- `--reuse-challenger` skips the challenger search if one already exists
- `--from evaluate` starts from a later stage

Each stage can also be run on its own, for example `python code/evaluate.py`.
The pipeline stops at the first failing stage. Human approval is deliberately a separate step.

## Where each assignment part is covered

| Brief | What the code does | Main outputs |
|---|---|---|
| A. Problem and data | Data contract, 8 validity rules, invalid-row rates, sampling | `01_data_quality/` |
| B. Pipeline design | Stage scripts, one-command runner, params file, MLflow, registry | `pipeline_diagram.png`, `run_summary.json` |
| C. AutoML | FLAML search over 5 model families, 5-fold CV, MAE, 600 s budget; baselines; leakage check | `02_training/`, `03_evaluation/` |
| D. Testing | 33 pytest tests, fault injection, model tests, error analysis by distance, borough and hour | `tests/`, `evidence/`, `03_evaluation/` |
| E. Drift and trigger | PSI (decision measure), KS, Wasserstein, chi-square, JS; A/A check; four-level trigger; challenger, BLESS gate and approval | `04_monitoring/`, `05_governance/` |

## Retraining trigger

| Level | Condition | Action |
|---|---|---|
| REJECT_BATCH | Contract failure, or invalid-row rate above 2 times the reference | Reject and log the batch |
| INVESTIGATE | Invalid-row rate above 1.5 times the reference, key-feature PSI ≥ 0.25, ≥ 30% of features with PSI ≥ 0.10, or prediction PSI ≥ 0.10 | Investigate, no automatic retraining |
| RETRAIN_RECOMMENDED | For two labelled weeks in a row, MAE ≥ 10% above validation and above its 95% CI, or absolute bias > 1 minute | Train a challenger |
| MONITOR | None of the above | Log and continue |

A retrained challenger replaces the current model only if it passes the BLESS gate (lower overall MAE and
no large segment more than 10% worse) **and** a person approves it with `approve.py`.

## Reproducibility

- All settings, thresholds and the random seed (42) are in `configs/params.yaml`.
- Package versions are pinned in `requirements.txt`.
- Training runs and approval decisions are logged in MLflow (`mlflow.db`, kept locally).
- `train.py --refit` refits the saved best configuration and reproduces the original metrics.

## Limitations

- October is replayed from saved files; there is no live data feed, scheduler or CI service.
- The replay always starts from v1, so the approved v2 is not loaded automatically in later cycles.
- No serving API or dashboard (outside the assignment scope).

## AI use

AI assistance (Claude, Anthropic) was used and is declared, with sample prompts and outputs, in
Appendix A of the technical report.
