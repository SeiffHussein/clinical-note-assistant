# One place for every command. Targets are added phase by phase (see PLAN.md).
.PHONY: install lint format test test-live data baseline train-transformer compare-labels \
	analyze mlflow-ui label-set validate-labels extract eval-extraction \
	index ask eval-retrieval api ui monitor

LABELS ?= clean
SPLIT ?= dev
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

label-set:  ## Pick 50 notes and create gold label templates (never overwrites labels)
	uv run python scripts/make_label_set.py

validate-labels:  ## Check gold label files and show labelling progress
	uv run python scripts/validate_labels.py

extract:  ## LLM extraction for one note: make extract NOTE_ID=69
	uv run python -m cna.extract.extractor --note-id $(NOTE_ID)

eval-extraction:  ## Score extraction vs gold labels (SPLIT=dev|test)
	uv run python -m cna.extract.evaluate --split $(SPLIT)

index:  ## Chunk all notes and build the BM25 + dense index in models/index/
	uv run python -m cna.retrieval.index

ask:  ## Question answering with note-ID citations: make ask Q="..."
	uv run python -m cna.retrieval.rag --q "$(Q)"

eval-retrieval:  ## BM25 vs dense vs hybrid on 30 questions (ANSWERS=1 also scores LLM answers)
	uv run python -m cna.retrieval.evaluate $(if $(ANSWERS),--answers)

api:  ## FastAPI on http://127.0.0.1:8000 (Swagger UI at /docs)
	uv run uvicorn cna.api.main:app --host 127.0.0.1 --port 8000

ui:  ## Streamlit demo on http://127.0.0.1:8501 (needs `make api` running)
	uv run streamlit run src/cna/ui/app.py --server.headless true --server.address 127.0.0.1 --server.port 8501

monitor:  ## Summarize logs/requests.jsonl: latency, errors, drift, grounding
	uv run python scripts/monitor_report.py

lint:  ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

format:  ## Auto-fix lint issues and format code
	uv run ruff check --fix .
	uv run ruff format .

test:  ## Run tests (no network)
	uv run pytest

test-live:  ## Run tests that call the real LLM API (needs GEMINI_API_KEY)
	uv run pytest -m live
