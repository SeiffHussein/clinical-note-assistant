# Progress

| Phase | Status | Key result |
|---|---|---|
| 0 Setup | done | lint clean, 4/4 tests pass |
| 1 Data | done | 2,327 unique notes; clean set 13 classes / 1,653 notes; 11 tests pass |
| 2 Classic ML | done | Clean macro-F1: TF-IDF 0.884, DistilBERT 0.858; all-labels 0.620 / 0.545 |
| 3 LLM extraction + eval | in progress | Ollama qwen3:8b + Gemini working (37 tests + live); waiting for gold labels |
| 4 Retrieval Q&A | done | MRR@10: dense 0.843, hybrid 0.836, BM25 0.632; 122/122 citations valid; 3/3 unanswerable → not found |
| 5 API + Docker + UI | done | API, monitoring, UI verified live and in Docker (76 tests); /classify p50 5 ms |
| 6 Model card + README | done | fresh clone reproduces test macro-F1 0.884 exactly; every card number traced to reports/ |
| 7 FHIR (stretch) | done | /extract?format=fhir returns a valid R4B Bundle; 86 tests |

## Phase 0: Setup (2026-12-10)
- **Built:**
  - uv project (Python 3.12, `uv.lock`) with the `src/cna` package layout.
  - `cna.config.Settings`: settings and paths from `.env`, with the API key stored as a `SecretStr`.
  - ruff and pytest config, where `live` tests are skipped by default.
  - Makefile (`install`, `lint`, `format`, `test`), `.gitignore`, `.env.example` and a README stub.
- **Verified:** `uv sync` → `make lint` (all checks passed) → `make test` (4 passed: defaults, paths, env overrides, secret not shown in repr).
- **Decisions:**
  - **Dependencies:** added only as each phase needs them, so the lockfile shows what is actually used.
  - **Build backend:** hatchling, a standard and simple choice.
  - **Empty `.env` values:** ignored (`env_ignore_empty`), so `GEMINI_MODEL=` keeps the default.
  - **Paths:** derived from `project_root`, so nothing is hard-coded and tests can point them elsewhere.
- **Known issues:**
  - Docker is not installed. It's needed in Phase 5 (Docker Desktop or `brew install colima docker`).
  - The default Gemini model name needs checking against Google's current model list in Phase 3.
- **Next:** Phase 1, which downloads, cleans and splits MTSamples.

## Phase 1: Data (2026-12-10)
- **Built:**
  - `cna.data.download`: kagglehub. Anonymous download works, with manual instructions printed if it fails.
  - `cna.data.clean`: normalising text, dropping empties, deduplicating, resolving labels.
  - `cna.data.split`: a hand-written stratified split.
  - `cna.data.prepare`: runs everything and writes `data/processed/notes.parquet` and `reports/data_summary.json`.
  - A `make data` target.
- **Verified:** `make data` prints:

  | Step | Rows |
  |---|---|
  | raw rows | 4,999 |
  | non-empty | 4,966 |
  | **unique texts** | **2,357** |
  | ≥ 20 words | 2,327 |
  | with a clean specialty label | 1,653 |

  - Clean set: 13 classes, from Cardiovascular/Pulmonary (325) down to Psychiatry (40). Every class has ≥ 8 test notes.
  - All-labels set: 40 classes. 23 of them have fewer than 5 test notes, and 1 has none.
  - `make lint` is clean and `make test` passes 11 tests.
- **Key finding: MTSamples is mostly duplicates.**
  - 2,148 of the 2,357 unique texts appear under 2 or more labels: a specialty plus a document-type label such as Surgery, Consult or Radiology.
  - A naive split would put the same text in train and test with different labels. This is the biggest leakage risk in the dataset.
- **Decisions:**
  - **Deduplicate on normalised text before splitting.** Each unique text keeps the set of all its original labels (`source_labels`).
  - **Document-type labels:** Surgery, Consult, SOAP, Discharge Summary, Office Notes, Letters, ER Reports, IME-QME and **Radiology**. An MRI report is also filed under its body-system specialty, which is what we predict. Treating Radiology this way kept 1,889 notes with a single specialty, against 1,705 the other way.
  - **Notes with 2+ specialties** (373, e.g. Neurosurgery + Orthopedic spine cases) have no single correct answer. They're excluded from the clean task and kept in the all-labels set.
  - **`label_all`:** the specialty if there is exactly one, otherwise the rarest label in the set (the most specific), with ties broken alphabetically.
  - **Class threshold lowered from 50 to 40 notes**, giving 13 classes instead of 11 (keeps Nephrology and Psychiatry).
  - **Notes under 20 words are dropped.** They're fragments.
  - **The split is written by hand**, because sklearn's stratified split fails on classes with 1–2 notes.
  - **One split, stratified on `label_all`**, with the clean set as a filter of it, so the Phase 2 comparison uses the same test notes.
- **Known issues:**
  - Near-duplicates (template notes with small edits) are not removed. Phase 2 error analysis should check whether TF-IDF-similar pairs cross the train/test split.
  - In the all-labels set, "Surgery" now only covers notes with no specialty label, so it isn't the original Surgery class. This needs explaining in the comparison report.
- **Next:** Phase 2, the TF-IDF baseline and DistilBERT on both label sets.

## Phase 2: Classic ML (2026-12-10)
- **Built** in `cna.classify`:
  - `metrics`: macro/weighted F1, a per-class table, bootstrap CI, confusion-matrix plot.
  - `common`: split loading, MLflow (SQLite), saving reports.
  - `baseline`: TF-IDF + logistic regression, with C chosen on val.
  - `transformer`: DistilBERT, plain PyTorch loop on MPS, early stopping.
  - `compare`: clean vs all-labels.
  - `analysis`: near-duplicates, truncation, confusions, features.
  - `predict`: wrappers used later by the API.
  - Make targets: `baseline`, `train-transformer`, `compare-labels`, `analyze`, `mlflow-ui`.
  - Write-up in `reports/error_analysis.md`.
- **Verified:** all 4 runs are in MLflow, one per model and label set. `make compare-labels` and `make analyze` print their reports. `make lint` is clean and 20 tests pass.

  | Model | Labels | Test macro-F1 [95% CI] | Macro-F1 on shared notes |
  |---|---|---|---|
  | TF-IDF + LR | clean (13) | **0.884** [0.823, 0.925] | 0.884 |
  | DistilBERT | clean (13) | 0.858 [0.802, 0.898] | 0.858 |
  | TF-IDF + LR | all (39 in test) | 0.620 [0.555, 0.699] | 0.769 |
  | DistilBERT | all (39 in test) | 0.545 [0.501, 0.639] | 0.834 |
- **Findings:**
  - TF-IDF is at least as good as DistilBERT (the confidence intervals overlap).
  - General Medicine is the catch-all class where most errors end up. Much of that is label ambiguity.
  - 60% of notes are longer than 512 tokens, and DistilBERT loses 7 points of accuracy on them (TF-IDF loses 4).
  - Near-duplicate leakage is negligible (1.2% of test notes).
  - DistilBERT is overconfident when it's wrong.
  - All-labels with class weights: tiny classes stay unlearnable (recall 0.48–0.63), the headline number is noisy, and the document-type classes pull real-specialty notes away. **Keep the clean target.**
- **Decisions:**
  - **Macro-F1 is averaged over classes present in the test set.** A first version counted classes with no test notes as F1 = 0, and its bootstrap interval barely contained its own estimate. Caught and fixed. The test set wasn't used to choose anything, because the fix was in the metric code, not in model selection.
  - **Plain PyTorch loop instead of HF `Trainer`**, so every training step can be explained.
  - **Class weights use the same "balanced" formula in both models.**
  - **Baseline C is chosen on val:** C = 100, at the edge of the grid, but val F1 is flat for C ≥ 10.
  - **`LogisticRegression(alpha=1/C)`**, because sklearn 1.10 deprecates `C`.
  - **MLflow uses a SQLite store** (`mlflow.db`), since the file store is deprecated in MLflow 3.
- **Known issues and possible follow-ups:**
  - Head+tail truncation for DistilBERT.
  - A TF-IDF + DistilBERT ensemble.
  - Confidence calibration (temperature scaling).
  - 3 seeds for DistilBERT.
  - Maybe Bio_ClinicalBERT.
- **Next:** Phase 3, LLM extraction with Gemini plus your hand labels. You'll need a Gemini API key in `.env`.

## Phase 3: LLM extraction + evaluation, part 1 (2026-12-10)
- **Built:**
  - `cna.llm`:
    - the `LLMClient` Protocol
    - `GeminiClient` (google-genai 3.x, temperature 0, JSON-schema output, backoff on 429/5xx)
    - `FakeLLM`
    - `CachedLLM` (a disk cache keyed on model, system prompt, prompt and schema)
    - `get_llm()` factory
  - `cna.extract`:
    - Pydantic schema: diagnoses, medications, procedures and follow-up, each with a verbatim `evidence` quote
    - prompt v1 (mirrors the guidelines; the note is delimited as data)
    - extractor: validate, then retry once with the error
    - grounding check: fuzzy match of each quote against the note
    - gold-label tools
    - evaluation: lenient and strict matching, attribute agreement, grounding, ungrounded false positives, schema failures, MLflow
  - Labelling kit:
    - `make label-set` picked 50 notes: ≥ 3 per specialty, 150–700 words, 10 dev and 40 test.
    - YAML templates in `data/labels/gold/`, with readable note text in `data/labels/to_label/` (git-ignored).
    - `data/labels/GUIDELINES.md` and `make validate-labels`.
- **Verified:** `make test` shows 34 passed (the live test is deselected), `make lint` is clean, and `make validate-labels` shows 0 of 10 dev and 0 of 40 test labelled.
- **Decisions:**
  - **The interface is one method: `generate(prompt, system, json_schema)`.** Pydantic validation happens in our code, not the provider's, so every provider is held to the same contract.
  - **Every item carries an evidence quote plus a code-side grounding check**, which measures hallucination without needing labels. `grounded` is hidden from the LLM's schema with `SkipJsonSchema`.
  - **The prompt and the guidelines contain the same rules.** Otherwise disagreements about definitions would count as model errors.
  - **Lenient and strict matching are both reported**, so the matching choice is visible. Lenient uses fuzzy token-set matching plus an abbreviation map.
  - **Raw LLM outputs (which contain quotes) go to git-ignored `data/processed/`. Only metrics go to `reports/`.**
  - **The cache makes evaluation reruns free and reproducible**, and keeps us under free-tier rate limits.
- **Remaining:**
  1. Label the 10 dev notes, then run `make eval-extraction SPLIT=dev` to get the v1 baseline. Iterate on the prompt using dev notes only.
  2. Label the 40 test notes, then run `make eval-extraction SPLIT=test` once with the final prompt.

## Phase 3: LLM providers, part 2 (2026-12-10)
- **Gemini findings:**
  - The key works.
  - `gemini-2.5-flash` returns 404 for new users.
  - `gemini-3.7-flash` and `gemini-3.8-flash` returned 503 (overloaded).
  - `gemini-3.6-flash` passes the live test and is now pinned as the Gemini default.
  - **But the free tier allows only 20 requests per day per model** (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`), and today's quota was used up by the probes. `GeminiClient` now raises `QuotaExhaustedError` immediately when the server's retry delay is over 2 minutes, instead of retrying pointlessly.
- **Added `OllamaClient`** (local `qwen3:8b`, already installed):
  - constrained JSON output through `format=<schema>`
  - `think=False`, temperature 0, seed 42
  - `num_ctx=16384`, because Ollama's small default context window would silently cut off long notes
  - `LLM_PROVIDER=ollama` is now the default in `.env` and `.env.example`.
- **Verified:** 37 tests pass. The live test passes on Ollama (24 s) and passed earlier on Gemini 3.6.
- **Sanity check on note 3003** (Nephrology follow-up, not in the gold set):
  - Valid JSON on the first attempt, about 57 s, 19 items, grounding rate 0.95.
  - **Errors seen, to tackle in prompt v2 after measuring v1 on the dev notes:**
    - Frequency was put in the `route` field for all 12 medications.
    - "Status post kidney transplant" was extracted as both a diagnosis and a procedure.
    - One garbled name ("Hyperlip").
    - "ESRD secondary to hypertension" was missed.
  - **Grounding caught a fabricated quote.** The model merged two real sentences into "Status post cadaveric kidney transplant in February 2006.", which doesn't appear in the note.
- **Decision:** use local Ollama for evaluation. It has no quota, note text stays on the machine (a good privacy story), and it demonstrates the provider swap with a real second backend. When the Gemini quota resets, the 10 dev notes (10 requests) fit within one day's free tier, so the two can be compared.
- **Cost:** about 1 minute per note locally, so the full 50-note evaluation takes roughly 45 minutes per prompt version. The cache makes reruns instant.

<!-- After each phase add a section:
## Phase 4: Retrieval Q&A (2026-12-10)
- **Built** (`src/cna/retrieval/`):
  - `chunk.py`: 250-word chunks with a 50-word overlap. Each chunk keeps its `note_id` and specialty. The title is left out of the chunk text because the eval's relevance labels come from titles, so including it would leak the answer.
  - `index.py`: BM25 (`rank-bm25`, stop words removed) plus dense embeddings (`BAAI/bge-small-en-v1.5`, local, unit-length vectors, bge query prefix), combined with reciprocal rank fusion (k=60). Search returns one chunk per note, so a long note can't fill every slot. Only `chunks.parquet` and `embeddings.npy` are saved; BM25 is rebuilt at load time, so nothing is pickled.
  - `rag.py`: the top 5 notes' chunks are tagged `[note:ID]`, and the citations in the reply are checked in code:
    - Citations to notes that weren't retrieved are removed and reported.
    - No valid citation means no answer.
    - A reply that starts or ends with `NOT_FOUND` becomes "Not found in the notes."
  - `evaluate.py` and `data/labels/retrieval_questions.yaml`:
    - 15 questions using the clinical term, 15 plain-language paraphrases and 3 unanswerable ones (no note mentions COVID, CAR-T or semaglutide).
    - A note is relevant when its MTSamples title matches the question's pattern.
    - The questions were written before the first run and not changed afterwards.
  - Make targets: `make index`, `make ask Q=...`, `make eval-retrieval [ANSWERS=1]`. Results are logged to the MLflow experiment `retrieval`.
- **Verified:**
  - 59 tests pass (22 new: chunking, RRF, search with a fake embedder, citation rules, metrics).
  - Index: 2,327 notes → 5,977 chunks, embedded in 86 s on MPS.
  - `make ask Q="Which notes describe a laparoscopic cholecystectomy?"` returns 5 cited notes.
  - Retrieval on 30 questions (top 5 notes):

    | Questions | Method | hit@5 | recall@5 | precision@5 | MRR@10 |
    |---|---|---|---|---|---|
    | all | BM25 | 0.867 | 0.520 | 0.507 | 0.632 |
    | all | dense | 0.967 | 0.751 | 0.733 | **0.843** |
    | all | hybrid | 0.967 | 0.724 | 0.707 | 0.836 |
    | term | BM25 / dense / hybrid | 1.0 / 1.0 / 1.0 | 0.653 / 0.907 / 0.853 | | 0.758 / 0.967 / 0.933 |
    | paraphrase | BM25 / dense / hybrid | 0.733 / 0.933 / 0.933 | 0.387 / 0.596 / 0.596 | | 0.506 / 0.719 / **0.739** |

  - Answers (hybrid retrieval, qwen3:8b, 33 questions):
    - 122/122 citations valid.
    - 28/30 answerable questions answered; 27/30 cite at least one title-relevant note.
    - 3/3 unanswerable questions → "Not found in the notes".
- **Findings:**
  - **Dense beat BM25 even on clinical-term questions,** which I didn't expect. There are two reasons:
    1. Question boilerplate pollutes BM25. "Which notes describe an esophagogastroduodenoscopy?" ranks psych consults highly because they contain the word "notes".
    2. BM25 finds notes that mention a procedure in passing, such as a discharge summary after a lap chole. These are often genuinely relevant, but they don't count because their titles don't name the procedure. So precision here is a lower bound.
  - **Hybrid and dense are tied on this set.** Dense is slightly better on term questions; hybrid is slightly better on paraphrases. With 30 questions the difference is noise.
  - **q19 ("surgical removal of the womb")** failed under all three methods: no hysterectomy note made the top 5. This is a real miss and an example of the vocabulary gap.
  - **The "not found" rule was set on the evaluation questions.** The first version only checked whether the reply started with `NOT_FOUND`, so q19 counted as answered when qwen3 explained first and then ended with `NOT_FOUND`. Checking for `NOT_FOUND` anywhere was too strict: qwen3 also writes "NOT_FOUND for note:958" inside good answers. I settled on checking the start or the end, after reading these replies, so the answer metrics above are slightly optimistic.
- **Decisions:**
  - **Hybrid stays the default.** It ties dense here, and keyword matching protects exact strings (drug names, doses), which this question set doesn't test. That's a known gap.
  - **All notes are indexed,** including the classifier's test split. Retrieval trains nothing, so there is no leakage.
  - **Model answers stay git-ignored** in `data/processed/`, because they can quote notes. Only metrics are committed.
- **Known issues / next:**
  - Strip question boilerplate ("which notes", "find", "patients") from BM25 queries, and add drug-name and abbreviation questions. These should be a new, separately reported question set, so the current one isn't tuned on.
  - A note that the model mentions as *not* matching ("NOT_FOUND for note:958") is still parsed as a citation.
  - Next step: Phase 5 (FastAPI, Streamlit, Docker, monitoring). Docker isn't installed yet. Phase 3 is still waiting on the 10 dev-note labels.

## Phase 5: API, monitoring, UI, Docker, part 1 (2026-12-11)
- **Built:**
  - **`src/cna/api/main.py` (FastAPI):**
    - Endpoints: `GET /health`, `POST /classify` (`baseline|distilbert` → label + top 3), `POST /extract`, `POST /ask`.
    - Models load once at startup. Anything missing shows up under `problems` in `/health`, and that endpoint returns 503 instead of the service crashing.
    - Pydantic request models validate input (note ≤ 30k characters, `k` from 1 to 10) and drive the `/docs` page.
    - `create_app(loader=...)` lets the tests inject fake models.
  - **`src/cna/api/monitoring.py`:**
    - Middleware writes one JSONL line per request: endpoint, status, latency, input length, model version, predicted label and probability, grounding rate, item count, retries, found, citation counts.
    - An **allow-list of fields** makes `log_request` refuse anything else, for example `text`.
    - `summarize()` reports latency p50/p95 and error rate per endpoint, the predicted-class distribution with its total variation distance from the training split, the low-confidence rate, the mean grounding rate, the retry rate and the not-found rate.
  - **`scripts/monitor_report.py`** (`make monitor`).
  - **`src/cna/ui/app.py` (Streamlit, `make ui`):** talks to the API over HTTP only. It has a note tab (specialty and extracted fields; ungrounded items highlighted red with "NOT IN NOTE") and a Q&A tab (answer plus sources, with the cited ones marked). It uses a synthetic example note, not one from the dataset, and shows a "not for clinical use" banner.
  - **Docker:**
    - `Dockerfile`: python:3.12-slim + uv, built from `uv.lock`, runs as a non-root user, and models are not baked into the image.
    - `docker-compose.yml`: api + ui; `models/` mounted read-only, `logs/` mounted, a volume for the Hugging Face cache, a healthcheck, and Ollama reached at `host.docker.internal`.
    - `.dockerignore` excludes `.env`, data, models and logs.
  - **`pyproject.toml`:** Linux installs **CPU-only torch** from the PyTorch CPU index (the default Linux wheels pull in about 3 GB of CUDA); macOS keeps MPS.
- **Verified:**
  - 76 tests pass (17 new). The API tests use fake models and FakeLLM and cover 503/502/422 errors and invalid citations. A privacy test sends a unique marker in a note and a question and checks it never appears in the log.
  - **Live** (`make api`, real models, qwen3:8b):
    - `/health` lists all 4 services; startup takes about 11 s.
    - 40 `/classify` calls on 20 validation notes: 15/20 correct for both models; p50 latency 5 ms, p95 31 ms.
    - Empty text → 422.
    - `/extract` on the synthetic note: 200 in 33 s, 7 items, grounding 1.0.
    - `/ask` "carpal tunnel release" → 5 cited notes in 19 s.
    - `/ask` "COVID-19" → "Not found in the notes".
    - `make monitor` printed the summary. A search of the 44-line log for note and question words found 0 matches.
  - The Streamlit UI was clicked through in a browser: classify, extract and ask all work. After the first look I fixed the layout, so the extracted names are visible and the evidence column comes last.
  - **Not verified:** `docker compose up --build`, because Docker isn't installed on this Mac.
- **Decisions:**
  - **No LLM disk cache in the API.** Model replies quote patient notes, so caching them on a server would store patient text. Offline evaluation still uses the cache.
  - **The UI calls the API instead of importing the models,** so the same image runs either service and the UI holds no data or models.
  - **Total variation distance for drift,** because it's easy to explain: the share of predictions that would have to change to match the training mix.
- **Findings:**
  - **Drift on small samples is noisy.** 40 in-distribution validation notes already gave a TVD of 0.26, close to the 0.3 "investigate" rule of thumb. A real threshold needs to account for sample size, for example a bootstrap of TVD on held-out data at the same n.
  - **Extraction on the synthetic note repeats the Phase 3 errors:** "daily" in `route`, the same osteoarthritis listed twice, and the past steroid injection missed. These are for prompt v2, measured on the dev notes.
- **Next:**
  - Install Docker Desktop, then run `docker compose up --build` with Ollama running on the host, and `curl localhost:8000/health`.
  - Then Phase 6: model card and README.

## Phase 5: Docker verification, part 2 (2026-12-11)
- **Built:** the compose project is now named `clinical-note-assistant`, and the API and UI share one image (`clinical-note-assistant:latest`) instead of building it twice.
- **Verified:** Docker Desktop 29.10.1 (Linux arm64 VM, 10 CPUs, 8.3 GB).
  - `docker compose build`: 137 s. It installed `torch==2.15.0+cpu`, a 163 MB wheel instead of the CUDA build.
  - `docker compose up -d`: the API was healthy after 35 s. This included downloading bge-small into the `hf-cache` volume; later starts reuse it. `/health` lists all 4 services with no problems.
  - `curl` against the container:

    | Call | Result |
    |---|---|
    | `/classify` baseline | Cardiovascular 0.90 in 0.03 s |
    | `/classify` DistilBERT | Cardiovascular 0.98 in 0.45 s (CPU in Docker, no MPS) |
    | empty text | 422 |
    | `/extract` (synthetic cath note) | 7 items, grounding 1.0, 43 s; Ollama on the host reached via `host.docker.internal` |
    | `/ask` "tonsillectomy and adenoidectomy" | 5 valid citations, 21 s |

  - The UI container reached the API by its service name (`http://api:8000`), and Classify worked in a browser.
  - The container wrote `logs/requests.jsonl` to the mounted folder, and `make monitor` read it on the host. The log had no note words in it.
- **Findings:**
  - The `.venv` is 2.0 GB, and torch alone is 690 MB. Docker Desktop reports the image as 4.98 GB because that figure counts compressed layers as well as unpacked ones. Training-only packages (MLflow, matplotlib) are still in the runtime image; a separate dependency group could remove them.
  - Extraction again put "daily" in `route`, left out the timeframe, and missed the LAD stenosis diagnosis. This adds to the evidence for prompt v2.
  - Docker Desktop doesn't add `docker` to the shell PATH until its CLI tools are installed (Settings → Advanced). Until then it lives at `/Applications/Docker.app/Contents/Resources/bin/docker`.
- **Next:** Phase 6, the model card and README. Phase 3 scoring is still waiting on the 10 dev-note labels.

## Phase 6: Model card + README (2026-12-11)
- **Built:**
  - **`MODEL_CARD.md`**, organised as:
    - intended use and out-of-scope uses (no diagnosis, no PHI on the free tier, English only, only the 13 specialties)
    - data provenance (US transcription samples, not Gulf/UAE EHR; no demographics, so **subgroup fairness can't be measured**)
    - per-specialty F1 for both models, with the weak spots called out (General Medicine as a catch-all, low TF-IDF recall for Nephrology and Pain Management, unstable small classes, truncation, overconfidence)
    - extraction, stated honestly as **not yet measured**, with the error types seen so far
    - retrieval and answer metrics
    - a table of what each hallucination safeguard catches and misses
    - privacy, monitoring, recommendations and ethics
  - **`README.md`:** overview, a Mermaid architecture diagram, results tables, quickstart, service and Docker usage, an endpoint table, Gemini notes, the labelling workflow, the project layout, key design decisions and "what I'd do next".
- **Verified:**
  - **Fresh clone** in a scratch folder, following only the README: `uv sync` → `make test` (75 passed, 1 skipped; the skipped test needs `make data`) → `make data` → `make baseline`. Total 1 min 23 s. Test macro-F1 and its CI came out **identical** to the committed `metrics.json`, and `data_summary.json` was identical too.
  - **Number check:** a script compared every number in the model card and README with the files in `reports/`, and all of them are there. I removed two numbers that weren't backed by `reports/`: a "15× faster" claim and the chunk count. A link check found no broken local links.
  - **Diagram:** rendered with Mermaid 11 in a browser. I switched it to a top-to-bottom layout and shortened the titles after the first render overlapped.
- **Decisions:**
  - **Only numbers from `reports/` in the card,** so every claim can be checked against a committed file. Numbers measured by hand (API latency, Docker timings) stay in PROGRESS.md.
  - **Extraction has no accuracy claim** until the gold labels exist. Qualitative error types are listed instead.
- **Next:**
  - Label the 10 dev notes, measure prompt v1, and iterate to v2 on dev only. Then label the 40 test notes and do the final test evaluation. Then update MODEL_CARD.md §5.2 and the README extraction line.
  - Phase 7 (FHIR) is optional.

## Phase 7: FHIR mapping (2026-12-11)
- **Built:**
  - **`src/cna/fhir/mapping.py`:** `NoteExtraction` → FHIR **R4B** `Bundle` (type `collection`), with a placeholder `Patient`, one `Condition` per diagnosis and one `MedicationStatement` per drug.
    - The Bundle is built as plain dicts and then validated with `fhir.resources` 8.4 (`fhir.resources.R4B`).
    - Codes are text only (no SNOMED or RxNorm).
    - Each resource has its evidence quote as a `note` and a `meta.tag` (`urn:cna:grounding` = grounded / ungrounded / unchecked).
    - The dose becomes a UCUM `doseQuantity` only for mg, g, mcg, mL and L; anything else stays text.
  - **`POST /extract?format=fhir`** (other values → 422). Monitoring is unchanged.
- **Verified:**
  - 86 tests pass (10 new). They cover:
    - R4B validation of the whole Bundle
    - **every emitted code checked against its value set from the spec**
    - the status mapping
    - subjects pointing to the Patient in the Bundle, with unique fullUrls
    - no invented codings
    - dosage and UCUM
    - grounding tags
    - the empty-extraction case
    - the validator rejecting a missing subject
    - the API returning FHIR
  - **Live** (`make api` + qwen3:8b, a synthetic cath note): 200 in 33 s; the Bundle of 6 entries validated independently.
- **Findings:**
  - **R5 vs R4.** fhir.resources 8.x defaults to R5, where `MedicationStatement` was redesigned. There is no separate R4 package, so I pinned R4B, which has the same structure as R4 for these two resources.
  - **fhir.resources doesn't check code bindings.** It accepted `MedicationStatement.status = "bogus"` and `Bundle.type = "nonsense"`. It does reject missing required fields, unknown fields and wrong types, including inside Bundle entries. That's why the tests check the codes against the spec.
  - **Errors become structured assertions.** The live Bundle stated **type 2 diabetes as `inactive`**: the model had labelled it *history*, and the mapping did what it was told. The grounding tag can't catch this because the quote is real. Also seen: "81 mg daily daily" (the frequency-in-route error) and missed diagnoses (chest pain, past appendicitis). Recorded in MODEL_CARD §5.4: FHIR output must be treated as unverified drafts.
- **Decisions:**
  - `history` maps to `inactive`, not `resolved`, because our guidelines define history as "past or resolved".
  - `MedicationStatement.status` is `unknown`, because the schema has no medication status.
  - I didn't remove the duplicate "daily daily" in the mapping, because that would hide an extraction error.
- **Not done:**
  - Mapping procedures and follow-up.
  - The official HL7 validator (it needs Java plus downloading the validator jar).
  - Adding a medication status field to the schema; it would need new labels.
- **Next:** extraction labelling (10 dev notes → prompt v2 → 40 test notes), then fill in MODEL_CARD §5.2.

## Phase N: <name> (YYYY-MM-DD)
- Built:
- Verified: (commands run + key output)
- Decisions:
- Known issues:
- Next:
-->
