# Shortcuts for Linux / macOS / WSL. Every command is also listed in the README.
.PHONY: setup repro test lint format serve ui docker up down prefect-server prefect-deploy worker demo-calm demo-drift clean

export HOTEL_MLOPS_ROOT := $(CURDIR)
export PREFECT_API_URL ?= http://127.0.0.1:4200/api
export API_URL ?= http://127.0.0.1:8000

setup:            ## install everything in the active virtualenv
	pip install -r requirements-dev.txt && pip install -e . --no-deps

repro:            ## run the DVC pipeline (download -> prepare -> train -> evaluate -> drift baseline)
	dvc repro && dvc metrics show

test:             ## tests with the 75% coverage gate used in CI
	pytest --cov --cov-report=term-missing --cov-fail-under=75

lint:
	flake8 src tests pipelines scripts app && black --check src tests pipelines scripts app

format:
	black src tests pipelines scripts app

serve:            ## API on http://127.0.0.1:8000/docs
	uvicorn hotel_mlops.api.main:app --port 8000 --reload

ui:               ## Streamlit demo on http://localhost:8501
	streamlit run app/streamlit_app.py

docker:
	docker build -t hotel-cancel-api:latest .

up:               ## MLflow + API + Prometheus + Grafana
	docker compose up -d --build

down:
	docker compose down

prefect-server:   ## Prefect UI on http://127.0.0.1:4200
	prefect server start

prefect-deploy:   ## work pool + both deployments (needs prefect-server running)
	-prefect work-pool create hotel-pool --type process
	prefect --no-prompt deploy --all

worker:
	prefect worker start --pool hotel-pool

demo-calm:        ## May 2017 as-is: drift below threshold, no retraining
	python -m hotel_mlops.monitoring.simulate --month 2017-05
	prefect deployment run 'drift-monitoring/hotel-monitoring' --watch

demo-drift:       ## May 2017 + injected crisis: drift above threshold -> automatic retraining
	python -m hotel_mlops.monitoring.simulate --month 2017-05 --scenario crisis --send-to-api $(API_URL)
	prefect deployment run 'drift-monitoring/hotel-monitoring' --watch

clean:
	rm -rf data/incoming reports/drift .pytest_cache .coverage htmlcov
