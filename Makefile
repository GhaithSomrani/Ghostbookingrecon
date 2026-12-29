# Shortcuts for Linux / macOS / WSL. Every command is also listed in the README.
.PHONY: setup repro test lint format serve ui docker up down prefect-server prefect-deploy worker demo-calm demo-drift clean

export HOTEL_MLOPS_ROOT := $(CURDIR)
export PREFECT_API_URL ?= http://127.0.0.1:4200/api
export API_URL ?= http://127.0.0.1:8000

# Tools come from the Poetry environment; `make RUN= ...` uses whatever is on PATH.
RUN ?= poetry run

setup:            ## install the full environment (main + train + dev groups) from poetry.lock
	poetry install

repro:            ## run the DVC pipeline (download -> prepare -> train -> evaluate -> drift baseline)
	$(RUN) dvc repro && $(RUN) dvc metrics show

test:             ## tests with the 75% coverage gate used in CI
	$(RUN) pytest --cov --cov-report=term-missing --cov-fail-under=75

lint:
	$(RUN) flake8 src tests pipelines scripts app && $(RUN) black --check src tests pipelines scripts app

format:
	$(RUN) black src tests pipelines scripts app

serve:            ## API on http://127.0.0.1:8000/docs
	$(RUN) uvicorn src.api.main:app --port 8000 --reload

ui:               ## Streamlit demo on http://localhost:8501
	$(RUN) streamlit run app/streamlit_app.py

docker:
	docker build -t hotel-cancel-api:latest .

up:               ## MLflow + API + Prometheus + Grafana
	docker compose up -d --build

down:
	docker compose down

prefect-server:   ## Prefect UI on http://127.0.0.1:4200
	$(RUN) prefect server start

prefect-deploy:   ## work pool + both deployments (needs prefect-server running)
	-$(RUN) prefect work-pool create hotel-pool --type process
	$(RUN) prefect --no-prompt deploy --all

worker:
	$(RUN) prefect worker start --pool hotel-pool

demo-calm:        ## May 2017 as-is: drift below threshold, no retraining
	$(RUN) python -m src.monitoring.simulate --month 2017-05
	$(RUN) prefect deployment run 'drift-monitoring/hotel-monitoring' --watch

demo-drift:       ## May 2017 + injected crisis: drift above threshold -> automatic retraining
	$(RUN) python -m src.monitoring.simulate --month 2017-05 --scenario crisis --send-to-api $(API_URL)
	$(RUN) prefect deployment run 'drift-monitoring/hotel-monitoring' --watch

clean:
	rm -rf data/incoming reports/drift .pytest_cache .coverage htmlcov
