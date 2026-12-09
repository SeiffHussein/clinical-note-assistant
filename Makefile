# One place for every command. Targets are added phase by phase (see PLAN.md).
.PHONY: install lint format test

install:  ## Install / update dependencies from uv.lock
	uv sync

lint:  ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

format:  ## Auto-fix lint issues and format code
	uv run ruff check --fix .
	uv run ruff format .

test:  ## Run tests (no network)
	uv run pytest
