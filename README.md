# Clinical Note Assistant

Specialty classification, LLM-based structured extraction and retrieval Q&A over de-identified clinical notes (MTSamples), packaged as an API with a model card.

Work in progress. See [PLAN.md](PLAN.md) for the design and [PROGRESS.md](PROGRESS.md) for status.

## Quickstart

```bash
brew install uv          # if needed
uv sync
cp .env.example .env     # add your GEMINI_API_KEY (needed from Phase 3)
make test
```
