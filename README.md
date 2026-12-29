# Hotel cancellation MLOps platform

[![CI](https://github.com/GhaithSomrani/Ghostbookingrecon/actions/workflows/ci.yml/badge.svg)](https://github.com/GhaithSomrani/Ghostbookingrecon/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-1f6b66)
![Coverage 94%](https://img.shields.io/badge/coverage-94%25-1f6b66)

Predicts, at booking time, whether a hotel reservation will be cancelled, then serves that
prediction through an API, audits its own input data every night and retrains itself when the
data drifts too far.

Built for the *MLOps & Industrialisation de l'IA* end-of-module project (pair scope + extras):
DVC · MLflow Tracking & Registry · FastAPI · Docker · GitHub Actions + CML · Prefect 3 ·
KS / χ² / PSI drift detection · Prometheus · Grafana · Streamlit.

## Results

| | F1 | ROC-AUC | Recall | False positive rate |
|---|---|---|---|---|
| Logistic regression (test) | 0.721 | 0.890 | 0.633 | 6.9% |
| Random forest (test) | 0.820 | 0.947 | 0.756 | 5.0% |
| **XGBoost, champion (test)** | **0.837** | **0.952** | **0.799** | **6.2%** |
| XGBoost on 2017, never seen | 0.667 | 0.855 | 0.581 | 10.2% |

Single-booking inference: p50 9 ms, p95 13 ms (target < 150 ms).

The last row is why the monitoring exists: the model loses 0.17 F1 on the following year, down to
0.52 in July 2017. The drift alarm fires on the four worst months (Jan, Feb, Jul, Aug: F1
0.52–0.68) and stays quiet on the four best (Mar–Jun: 0.69–0.74). On the "May 2017 + crisis" demo
batch, automatic retraining lifts holdout F1 from **0.672 to 0.799** and the API switches to the new
model without a restart.

## Architecture

```mermaid
flowchart LR
  subgraph data [Data & pipeline]
    A[Public CSV<br/>SHA-256 checked] --> B[DVC: ingest → prepare<br/>→ train → evaluate → drift_baseline]
  end
  B -->|runs, metrics, figures| C[(MLflow tracking)]
  B -->|best model| D[(Model Registry<br/>champion · challenger · previous)]
  D --> E[FastAPI in Docker<br/>/predict · /health · /reload · /metrics]
  E --> F[Prometheus + alerts] --> G[Grafana]
  H[Simulator<br/>2017 batches + shifts] --> E
  H --> I[Prefect: drift-monitoring<br/>CRON 02:00]
  I -->|KS · χ² · PSI ≥ 30% drifted| J[Prefect: train-pipeline]
  J --> D
  J -->|POST /reload| E
  K[GitHub Actions] -->|lint · pytest · dvc repro · docker smoke test| B
  K -->|CML comment on PR| L[Pull Request]
```

## Reproduce in three commands

```bash
git clone https://github.com/GhaithSomrani/Ghostbookingrecon.git && cd Ghostbookingrecon
poetry install           # Python 3.12+, exact versions from poetry.lock, into a Poetry venv
eval $(poetry env activate)   # PowerShell: Invoke-Expression (poetry env activate)
dvc pull || dvc repro    # pull cached data/models from the remote, or rebuild them (~2 min)
pytest                   # 74 tests, 94% coverage
```

Dependencies live in `pyproject.toml` as Poetry groups, pinned by `poetry.lock`:

| Group | Contents | Installed by |
|---|---|---|
| main | numpy, pandas, scikit-learn, FastAPI, skops... (what serving needs) | everything |
| `train` | xgboost, mlflow, DVC, Prefect, Streamlit, matplotlib... | `poetry install` |
| `dev` | pytest, flake8, black, httpx | `poetry install` (skip with `--without dev`) |
| `serve` (optional) | `xgboost-cpu`, `mlflow-skinny` | the Dockerfile only |

Add a package with `poetry add <pkg>` (or `poetry add --group train <pkg>`), then commit
`pyproject.toml` and `poetry.lock` together.

`dvc repro` downloads the dataset itself and verifies its checksum, so it works on any machine and
in CI. `dvc pull` needs access to the DVC remote: the repo ships with a local remote
(`../dvc-storage`). To share one with your teammate, use a free [DagsHub](https://dagshub.com)
repo:

```bash
dvc remote add -d dagshub https://dagshub.com/<user>/hotel-cancel-mlops.dvc
dvc remote modify dagshub --local auth basic
dvc remote modify dagshub --local user <user>
dvc remote modify dagshub --local password <token>
dvc push
```

## Run the platform

| What | Command | Where |
|---|---|---|
| API | `make serve` or `uvicorn src.api.main:app --port 8000` | http://127.0.0.1:8000/docs |
| MLflow UI (local store) | `mlflow ui --backend-store-uri sqlite:///mlflow.db` | http://127.0.0.1:5000 |
| Full stack in Docker | `docker compose up -d --build` | MLflow :5000 · API :8000 · Prometheus :9090 · Grafana :3000 |
| Prefect | `prefect server start`, then `make prefect-deploy` and `make worker` | http://127.0.0.1:4200 |
| Streamlit demo | `streamlit run app/streamlit_app.py` | http://localhost:8501 |

Prefect needs to know where the project lives (the deployments `cd` into it):

```bash
export HOTEL_MLOPS_ROOT=$(pwd)                # PowerShell: $env:HOTEL_MLOPS_ROOT = (Get-Location)
export PREFECT_API_URL=http://127.0.0.1:4200/api
export API_URL=http://127.0.0.1:8000          # lets the retraining flow hot-reload the API
```

When training against the Docker MLflow server, also `export MLFLOW_TRACKING_URI=http://localhost:5000`.
Without it, everything uses a local `mlflow.db`.

## Live demo (5 minutes)

1. **API.** Open http://127.0.0.1:8000/docs, run `POST /predict` with the example, and show a
   `422` with `"lead_time": -1`.
2. **Prefect.** Show the two deployments, the nightly `0 2 * * *` schedule and the work pool.
3. **Calm month.** `make demo-calm`: 3 of 16 features drift (19%), no retraining.
4. **Crisis.** `make demo-drift`: replays May 2017 with prices +30%, earlier bookings, a shift to
   online agencies and stricter deposits, and sends the traffic to the API. 6 of 16 features drift
   (38%), so the flow starts `train-pipeline/hotel-retrain`.
5. **Outcome.** In Prefect, the *promotion-decision* artifact shows the new model beating the
   champion on recent data. In MLflow, the new version has the `champion` alias and the old one
   `previous`. `GET /health` shows the new version, with no restart.
6. **Observability.** Prometheus `/alerts` shows `DataDriftCritical` firing. Grafana shows PSI per
   feature. `reports/drift/drift_report.html` is the full audit.

## Project layout

```
src/
  config.py            feature lists, leakage list, params loader
  features/            engineering (booking fields -> features), pipeline (sklearn, shared by training and serving)
  data/                ingest (download + checksum), schema validation, prepare (clean + time split)
  models/              train (MLflow logging), evaluate, registry (aliases, gated promotion), metrics
  api/                 FastAPI app, Pydantic schemas, thread-safe model store (champion + shadow)
  monitoring/          drift (KS / χ² / PSI), HTML report, Prometheus exporter, simulator, check
  flows/               Prefect flows: training and monitoring
pipelines/             Prefect entrypoints (used by prefect.yaml)
tests/                 74 tests on synthetic data (no network, no real data needed)
app/                   Streamlit demo
monitoring/            Prometheus config, alert rules, Grafana provisioning + dashboard
scripts/cml_report.py  Markdown report posted by CML on each Pull Request
pyproject.toml  poetry.lock  dvc.yaml  configs/config.yaml  prefect.yaml  Dockerfile  docker-compose.yml  .github/workflows/ci.yml
```

## Design decisions worth defending

- **No target leakage.** `reservation_status(_date)`, `assigned_room_type`, `booking_changes` and
  `required_car_parking_spaces` are only known after cancellation or arrival, so they are dropped.
  `reservation_status` alone literally says "Canceled", so keeping it would make any score meaningless.
- **Split by time, not at random.** 2015–2016 is the reference period, and 2017 is replayed month
  by month as production traffic. A random split hides the 0.17 F1 drop the model suffers a year
  later.
- **One pipeline object.** Feature engineering lives inside the sklearn pipeline, so the API sends
  raw booking fields and runs exactly the code used in training.
- **Drift = test and effect size.** With thousands of rows, KS and χ² flag even negligible
  differences (p ≈ 0). A feature counts as drifted only if the test is significant **and**
  PSI ≥ 0.1, and the batch counts as drifted when at least 30% of features do.
- **Seasonal reference.** Each batch is compared with the same arrival months of the reference
  period, so summer prices are not reported as drift every July.
- **Zero-heavy columns.** `days_in_waiting_list` is 96% zeros. Its PSI uses two bins (0 / > 0),
  because sparse tail bins make PSI noisy.
- **Gated promotion.** A retrained model replaces the champion only if it scores at least as well
  on a holdout from the most recent batch. Otherwise it becomes `challenger` and runs in **shadow
  mode**: it scores live traffic and its disagreements are counted in Prometheus, but its answers
  are never returned.
- **Safe model files.** MLflow stores models with skops, which only loads allow-listed types (no
  arbitrary pickle code). The allow-list is computed from the fitted pipeline.
- **Small, safe container.** Multi-stage build, slim serve-only dependencies (`mlflow-skinny`,
  `xgboost-cpu`, exported from the lock file's `main` + `serve` groups with hashes; Poetry itself
  stays in the build stage), non-root user, `HEALTHCHECK`. CI checks the container does not run as root.

## How this maps to the grading grid

| Component | Where |
|---|---|
| Clean code, typing, flake8 / black | `src/`, `.flake8`, `pyproject.toml`, CI `quality` job |
| Reproducible DVC pipeline + remote | `dvc.yaml`, `dvc.lock`, `.dvc/config` |
| MLflow runs (params, metrics, artefacts, curves) | `models/train.py`: 3 candidates per run |
| Champion in the Model Registry | `models/registry.py`: aliases `champion` / `challenger` / `previous` |
| FastAPI `/predict` `/health` with Pydantic | `api/main.py`, `api/schemas.py` |
| Optimised Dockerfile | `Dockerfile` (multi-stage, slim, non-root) |
| Pytest > 75% (unit, schema, inference) | `tests/`, 94% |
| CI lint + tests + CML report on PR | `.github/workflows/ci.yml`, `scripts/cml_report.py` |
| Prefect DAG with retries | `flows/training.py`, `flows/monitoring.py` |
| CRON / Work Pool + deployment strategy | `prefect.yaml` (process pool, 02:00 Tunis), shadow deployment in the API |
| KS, χ², PSI | `monitoring/drift.py` |
| HTML report + Prometheus metrics | `monitoring/report.py`, `GET /metrics`, `monitoring/alerts.yml` |
| Automatic retraining on threshold | `flows/monitoring.py` → `train-pipeline/hotel-retrain` |
| Bonus: Streamlit + Grafana | `app/streamlit_app.py`, `monitoring/grafana/` |

## Team

| Member | Role | Owns |
|---|---|---|
| [Name 1] | Data / ML lead | EDA, DVC pipeline, features, MLflow, registry, drift engine |
| [Name 2] | Serving / Ops lead | FastAPI, Docker, CI + CML, Prefect deployments, simulator, Prometheus / Grafana |

Dataset: *Hotel Booking Demand*, Antonio, Almeida & Nunes (2019), *Data in Brief* 22, CC BY 4.0.
