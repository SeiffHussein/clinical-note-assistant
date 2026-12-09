# One place for every command. Targets are added phase by phase (see PLAN.md).
.PHONY: install lint format test data

install:  ## Install / update dependencies from uv.lock
	uv sync

data:  ## Download MTSamples, clean, split -> data/processed/notes.parquet
	uv run python -m cna.data.download
	uv run python -m cna.data.prepare

lint:  ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

format:  ## Auto-fix lint issues and format code
	uv run ruff check --fix .
	uv run ruff format .

test:  ## Run tests (no network)
	uv run pytest
