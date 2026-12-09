# One place for every command. Targets are added phase by phase (see PLAN.md).
.PHONY: install lint format test data baseline train-transformer compare-labels analyze mlflow-ui

LABELS ?= clean
export MLFLOW_DISABLE_AGENT_HINT = 1

install:  ## Install / update dependencies from uv.lock
	uv sync

data:  ## Download MTSamples, clean, split -> data/processed/notes.parquet
	uv run python -m cna.data.download
	uv run python -m cna.data.prepare

baseline:  ## TF-IDF + logistic regression (LABELS=clean|all)
	uv run python -m cna.classify.baseline --labels $(LABELS)

train-transformer:  ## Fine-tune DistilBERT on MPS (LABELS=clean|all), ~10-20 min
	uv run python -m cna.classify.transformer --labels $(LABELS)

compare-labels:  ## Clean vs all-labels report (needs both label sets trained)
	uv run python -m cna.classify.compare

analyze:  ## Error analysis for the clean-label models
	uv run python -m cna.classify.analysis

mlflow-ui:  ## Browse experiment runs at http://127.0.0.1:5000
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

lint:  ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

format:  ## Auto-fix lint issues and format code
	uv run ruff check --fix .
	uv run ruff format .

test:  ## Run tests (no network)
	uv run pytest
