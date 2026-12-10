# Clinical Note Assistant: Plan

A portfolio project that runs a full clinical NLP workflow on public, de-identified medical transcriptions (MTSamples):
**specialty classification** (classic ML + a fine-tuned transformer), **LLM extraction of structured fields** checked against hand labels,
**retrieval-augmented Q&A with note-ID citations**, a **FastAPI + Docker + Streamlit** service with basic monitoring, and a **model card**
that covers bias, hallucination and privacy.

## Decisions already made

| Decision | Choice |
|---|---|
| LLM provider | Two real providers behind one `LLMClient` interface, selected with `LLM_PROVIDER`: **local Ollama `qwen3:8b`** (the default, used for evaluation) and Google Gemini (`gemini-3.6-flash`). A `FakeLLM` is used in tests. *(Updated in Phase 3: the Gemini free tier allows only 20 requests/day/model, which is too few for evaluation. Gemini remains available for a comparison on the 10 dev notes.)* |
| Hardware | Apple Silicon with 16 GB+ RAM, so we fine-tune DistilBERT on the Mac GPU (PyTorch MPS backend). |
| Classification target | Real specialties only. Drop document-type and setting labels (Surgery, Consult, Discharge Summary, SOAP/Progress Notes, Letters, Office Notes, ER Reports, IME-QME, Radiology). Keep classes with ≥ 40 notes, which gives 13 classes and 1,653 notes. *(Updated in Phase 1: deduplication left far fewer notes than expected, so ≥ 50 would have kept only 11 classes.)* This is the main task. Phase 2 also trains both models on **all ~40 labels** with class weights and measures the difference, so the decision is backed by evidence. |
| Demo UI | A small Streamlit app that calls the API |

---

## Tech choices (one-line reasons)

| Area | Tool | Why |
|---|---|---|
| Env / deps | **uv** + `pyproject.toml` + `uv.lock` | Fast, gives one lockfile for reproducible installs, and `uv run` means no manual venv activation. |
| Python | 3.12 | Fully supported by torch, transformers and the other libraries we use. |
| Data | pandas + parquet | Parquet keeps the column types and loads quickly. |
| Dataset download | `kagglehub` | One function call. Falls back to manual-download instructions if it fails. |
| Baseline | scikit-learn TF-IDF + LogisticRegression | Strong, fast and interpretable (we can show the top words per class). |
| Deep model | PyTorch + Hugging Face `transformers` (DistilBERT) | Small enough to fine-tune on MPS in under an hour. |
| Experiment tracking | MLflow (local `mlruns/` store) | Logs params, metrics and artifacts for every run, and `mlflow ui` lets you compare runs. |
| LLM SDKs | `ollama`, `google-genai` | Both can force the output to match a JSON schema (constrained decoding). Ollama keeps note text on this machine. |
| Schemas / config | Pydantic v2 + `pydantic-settings` | One library for request/response models, the extraction schema, and `.env` loading. |
| Fuzzy matching | `rapidfuzz` | Matches extracted strings to gold labels and checks that evidence quotes appear in the note. |
| Embeddings | `sentence-transformers` (`BAAI/bge-small-en-v1.5`, local) | Free, has no rate limits, and note text stays on the machine for retrieval. |
| Keyword search | `rank-bm25` | A lexical baseline to compare dense retrieval against, which is important for drug names and abbreviations. |
| Vector index | NumPy array + cosine similarity, saved to disk | ~30k chunks fit in memory, and you can explain it in one sentence. No vector database is needed at this size. |
| API | FastAPI + Uvicorn | Typed endpoints, generates `/docs` automatically, and has a test client. |
| UI | Streamlit | A demo page in about 100 lines of Python. |
| Containers | Docker + docker-compose | Runs the API and UI with one command. |
| Tests / lint | pytest, ruff (lint + format) | Standard choices that need almost no config. |
| Task runner | Makefile | Puts every command in one place you can show in an interview. |

---

## Repo structure

```
clinical-note-assistant/
├── README.md               # what it is, results table, quickstart, architecture diagram
├── PLAN.md  CLAUDE.md  PROGRESS.md
├── MODEL_CARD.md           # Phase 6
├── pyproject.toml  uv.lock  Makefile
├── .env.example            # GEMINI_API_KEY=, GEMINI_MODEL=, LLM_PROVIDER=gemini
├── .gitignore              # data/raw, data/processed, models/, mlruns/, .env, logs/
├── Dockerfile  docker-compose.yml
├── src/cna/                # "clinical note assistant"
│   ├── config.py           # Settings (pydantic-settings), paths
│   ├── data/
│   │   ├── download.py     # kagglehub fetch → data/raw/mtsamples.csv
│   │   ├── clean.py        # dedupe, drop empties, label mapping, text normalisation
│   │   └── split.py        # stratified train/val/test, saved as note-ID lists
│   ├── classify/
│   │   ├── baseline.py     # TF-IDF + LR, logs to MLflow
│   │   ├── transformer.py  # DistilBERT fine-tune (MPS), logs to MLflow
│   │   ├── metrics.py      # macro-F1, per-class report, confusion matrix plot
│   │   └── predict.py      # load a saved model, predict(text) → label + probs
│   ├── llm/
│   │   ├── base.py         # LLMClient Protocol: generate_text(), generate_json(schema)
│   │   ├── gemini.py       # GeminiClient
│   │   ├── fake.py         # FakeLLM for tests
│   │   └── factory.py      # get_llm() picks a client from LLM_PROVIDER
│   ├── extract/
│   │   ├── schema.py       # Pydantic: Diagnosis, Medication, Procedure, FollowUp, NoteExtraction
│   │   ├── prompts.py
│   │   ├── extractor.py    # note → NoteExtraction (+ evidence grounding check)
│   │   └── evaluate.py     # per-field P/R/F1 vs gold, grounding rate
│   ├── retrieval/
│   │   ├── chunk.py  index.py  rag.py  evaluate.py
│   ├── api/
│   │   ├── main.py         # /health /classify /extract /ask
│   │   ├── schemas.py
│   │   └── monitoring.py   # JSONL request log (no note text), latency
│   └── fhir/               # Phase 7 (stretch)
├── app/streamlit_app.py
├── scripts/
│   ├── make_label_set.py   # picks 50 notes, writes YAML templates
│   ├── validate_labels.py  # loads every gold file through the Pydantic schema
│   └── monitor_report.py   # latency p50/p95, prediction drift vs training distribution
├── data/
│   ├── raw/  processed/    # git-ignored
│   └── labels/
│       ├── GUIDELINES.md   # annotation rules (committed)
│       └── gold/*.yaml     # your hand labels: note_id + fields only, no note text (committed)
├── models/                 # git-ignored
├── reports/                # small committed outputs: metrics JSON, confusion matrices, error analysis
└── tests/
```

---

## Phases

Time estimates assume about 6 focused hours a day. Phases 0–6 come to about 7 days, plus about 3–4 hours of your own labelling in Phase 3.

### Phase 0: Setup (~1 h)
**Deliverables:** git repo, `pyproject.toml` with uv, ruff config, `.gitignore`, `.env.example`, Makefile skeleton, `src/cna/config.py`, one smoke test, PROGRESS.md.
**Verify:** `uv sync` → `make lint` passes → `make test` shows 1 passing test.

### Phase 1: Data (~0.5 day)
**Deliverables:**
- `make data` downloads MTSamples, cleans it and writes `data/processed/notes.parquet` and `splits.json`.
- Cleaning steps:
  - Drop empty transcriptions.
  - Normalise whitespace.
  - Assign a stable `note_id`.
  - Handle duplicates. In MTSamples the same note text often appears under two labels, e.g. "Surgery" and "Orthopedic". We keep one copy and use a fixed rule to pick its label: the more specific specialty wins over "Surgery" or a document type.
- **Two label sets on one split:**
  - `label_all` is the original label (~40 classes).
  - `label_clean` is the mapped specialty, or empty for notes we drop from the main task.
  - The split is made once, stratified on `label_all` (70/15/15, fixed seed). The clean set is just a filter of that split.
  - Because of this, every clean test note is also an all-labels test note, so Phase 2 can compare both models on exactly the same notes.
- **Leakage guards:**
  - Use only the `transcription` field. `keywords`, `description` and `sample_name` often contain the specialty name.
  - Dedupe *before* splitting.

**Verify:** the command prints row counts at each cleaning step and the class distribution for both label sets. pytest covers the cleaning functions (duplicates, empty rows, label mapping) and checks that no note text appears in more than one split.

### Phase 2: Classic ML (~2 days)
**Deliverables:**
- `make baseline LABELS=clean|all`: TF-IDF (1–2 grams) + LogisticRegression with class weights. Logs to MLflow and saves the model to `models/`.
- `make train-transformer LABELS=clean|all`: DistilBERT on MPS, 512-token truncation, early stopping on the val set, class-weighted loss. Logs to MLflow.
- That's 4 runs: 2 models × 2 label sets. The same imbalance fixes (class weights, stratified split) apply to all four, so the label set is the only thing that changes. Each run is tagged `label_set` in MLflow.
- Every run produces: macro-F1 (headline), weighted-F1, a per-class precision/recall/F1 table with support counts, and a confusion-matrix PNG in `reports/`.
- **`make compare-labels` → `reports/label_set_comparison.md`**, with one table for each model:
  - macro-F1 on each model's own test set, with a **bootstrap 95% confidence interval**. This shows how noisy the all-labels score is.
  - **macro-F1 on the shared test notes** (notes that have a clean label): the fair, like-for-like comparison. A prediction of a dropped class counts as wrong.
  - the number of classes with F1 = 0, and the number with fewer than 5 test examples
  - per-class F1 for the tiny classes, and where their notes end up in the confusion matrix
  - a short written conclusion on whether rebalancing the full label set worked, and why or why not
- `reports/error_analysis.md`:
  - which specialties get confused with each other and why (overlapping vocabulary, e.g. Neurology vs Neurosurgery)
  - the effect of the 512-token cut on long notes
  - small-class performance
  - top TF-IDF features per class
  - 5–10 misclassified examples per model
- An optional experiment if time allows: head+tail truncation for DistilBERT.

**Verify:** each command prints test macro-F1, all four runs show in `mlflow ui` (filter by `label_set`), `make compare-labels` prints the comparison table, and the PNGs and metrics JSON are in `reports/`. The test set is evaluated once per final model. Tests cover the shared-subset filter and the bootstrap function.

### Phase 3: LLM extraction + evaluation (~1.5 days + your labelling)
**Deliverables:**
- **Schema** (`extract/schema.py`): `Diagnosis{name, status}`, `Medication{name, dose, route, frequency}`, `Procedure{name}`, `FollowUp{instruction, timeframe}`. Every item also carries an `evidence` quote copied from the note.
- **Extractor:** Gemini with a JSON-schema response, validated by Pydantic, with one retry on a validation error.
- **Grounding check:** each item's `evidence` must fuzzy-match the note text. Items that fail are flagged `grounded=false`. This is our main defence against hallucination.
- **Labelling workflow:**
  - `scripts/make_label_set.py` picks 50 notes, stratified by specialty, preferring notes under ~800 words so labelling stays manageable.
  - It writes one YAML file per note, with empty fields and the note shown as a comment block. You fill these in following `GUIDELINES.md` (what counts as a diagnosis, whether to include past history, how to handle "rule out", and so on).
  - `scripts/validate_labels.py` checks every file against the schema.
  - We do **not** pre-fill the files with LLM output, because that would anchor your labels.
- **Split the gold set into 10 dev / 40 test notes.** Prompt iteration uses only the 10 dev notes, so the final score isn't inflated by tuning on the test notes.
- `make eval-extraction`:
  - per-field precision/recall/F1, with fuzzy string matching after normalisation
  - grounding rate (the share of extracted items whose evidence is found in the note)
  - schema-failure rate
  - an MLflow run per prompt version

**Verify:** `make extract NOTE_ID=…` prints validated JSON. `make eval-extraction` prints the metrics table. Tests run the extractor, grounding check and metrics against `FakeLLM` with no network.

### Phase 4: Retrieval Q&A (~1 day)
**Deliverables:**
- Indexing: chunk notes (~250 words with overlap; each chunk keeps its `note_id` and specialty), build a BM25 index and a dense index, and save both to `models/index/`.
- `rag.py`:
  - retrieve the top-k chunks (hybrid = BM25 + dense, combined with reciprocal rank fusion)
  - prompt Gemini with chunks tagged `[note:123]`
  - the answer must cite note IDs
  - **reject citations that weren't in the retrieved set**
  - say "not found in the notes" when the evidence is weak
- `make eval-retrieval` runs on 30 questions (15 using the clinical term, 15 plain-language paraphrases) plus 3 unanswerable ones, in `data/labels/retrieval_questions.yaml`. A note is relevant when its MTSamples title matches the question's pattern. It reports hit@5, recall@5, precision@5 and MRR@10 for BM25, dense and hybrid, overall and per question style. `ANSWERS=1` also scores the LLM answers: citation validity, answers citing a relevant note, and correct "not found" on the unanswerable questions.

**Verify:** `make ask Q="Which notes describe a laparoscopic cholecystectomy?"` prints an answer with note-ID citations, and the eval prints a comparison table. Tests cover chunking, RRF and citation validation.

### Phase 5: API, Streamlit, Docker, monitoring (~1.5 days)
**Deliverables:**
- FastAPI:
  - `GET /health`
  - `POST /classify` (`model=baseline|distilbert` → label + top-3 probabilities)
  - `POST /extract`
  - `POST /ask`
  - Models load once at startup.
- **Monitoring:**
  - Each request writes a JSONL log line with the timestamp, endpoint, model version, latency, input length, predicted label and grounding rate. **Note text is never logged.**
  - `scripts/monitor_report.py` reports latency p50/p95, error rate, and the predicted-class distribution compared with the training distribution (a simple drift signal).
- Streamlit app: paste a note to see the specialty, the extracted fields (ungrounded items highlighted) and a Q&A box.
- Dockerfile (CPU torch, model files mounted as a volume) and `docker-compose.yml` (api + ui).

**Verify:** `make test` passes, including API tests with `TestClient` + `FakeLLM`. `docker compose up` works, `curl localhost:8000/classify …` returns JSON, the UI loads on `:8501`, and `monitor_report.py` prints a summary.

### Phase 6: Model card + README (~0.5 day)
**Deliverables:**
- `MODEL_CARD.md`:
  - **Intended use:** a decision-support and documentation aid, not for diagnosis.
  - **Out of scope:** non-English text, real PHI on the free tier.
  - **Data:** the dataset's provenance and its limits. It consists of US transcription samples, not Gulf or UAE clinical data.
  - **Performance:** results per specialty, with the worst classes called out.
  - **Extraction:** error types.
  - **Hallucination:** how the evidence grounding and citation checks reduce it, and what they miss.
  - **Privacy:** de-identified data; Gemini's free tier may use prompts to improve products, so real patient data would need a paid or enterprise tier or a local model, which the `LLMClient` interface makes easy to swap in; logs contain no note text.
- README: overview, architecture diagram, results table, quickstart, and a "what I'd do next" section.

**Verify:** a fresh clone → `uv sync && make data && make baseline && make test` works by following only the README, and every number in the model card matches a file in `reports/`.

### Phase 7: Stretch, FHIR mapping (~0.5–1 day, only after 0–6 are done)
**Deliverables:**
- Map `NoteExtraction` to FHIR R4 `Condition` and `MedicationStatement` resources, collected in a `Bundle`. Use `fhir.resources` to validate them.
- Codes are left as text, or use a small lookup table. We won't claim SNOMED/RxNorm coding without a terminology service.
- Add `POST /extract?format=fhir`.

**Verify:** the generated Bundle passes `fhir.resources` validation in tests.

---

## Risks and how we handle them
- **Gemini rate limits or quota on the free tier:** cache LLM responses on disk, keyed by a hash of the prompt and model. Eval reruns then cost nothing and the results stay reproducible.
- **Gemini model names change:** the model name is set in `.env` (`GEMINI_MODEL`), and we confirm the current Flash model at setup.
- **DistilBERT too slow:** subsample the train set or use max length 256, and document the trade-off.
- **Small test classes give noisy per-class F1:** report support counts next to every metric.
