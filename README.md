# Clinical Note Assistant

Classic ML and GenAI on de-identified clinical notes ([MTSamples](https://www.mtsamples.com/), 2,327 unique US transcription samples), packaged as an API with monitoring and a model card.

- **Specialty classification:** TF-IDF + logistic regression vs fine-tuned DistilBERT, with confidence intervals and error analysis.
- **Structured extraction:** an LLM returns diagnoses, medications, procedures and follow-up into a Pydantic schema. **Every item must quote its evidence**, and the code checks that the quote is really in the note.
- **Retrieval Q&A:** hybrid BM25 + embedding search. Answers cite `[note:ID]`, and **citations outside the retrieved set are removed in code**.
- **Engineering:** FastAPI, Streamlit, Docker, MLflow, privacy-safe request logs, 86 tests that never touch the network.
- **Interoperability:** `?format=fhir` exports the extraction as a FHIR R4B Bundle, validated with `fhir.resources`.
- **Responsible AI:** a [model card](MODEL_CARD.md) covering intended use, gaps by specialty, where hallucinations can still get through, and privacy.

> Research demo, **not for clinical use**. See [MODEL_CARD.md](MODEL_CARD.md).

## Architecture

```mermaid
flowchart TB
    subgraph Offline["Offline training"]
        K[("Kaggle MTSamples")] --> C["clean, dedupe, split"] --> P[("notes.parquet")]
        P --> T1["TF-IDF + LR"]
        P --> T2["DistilBERT"]
        P --> IX["chunks: BM25 + bge-small index"]
    end
    subgraph Service["Service (docker compose)"]
        UI["Streamlit UI :8501"] -->|HTTP| API["FastAPI :8000"]
        API --> CL["/classify"]
        API --> EX["/extract"] --> G{"evidence quote<br/>in note?"}
        API --> AS["/ask"] --> R["hybrid top-5 notes"] --> V{"cited IDs<br/>retrieved?"}
        EX --> LLM[["LLMClient<br/>Ollama qwen3:8b or Gemini"]]
        AS --> LLM
        API --> LOG[("requests.jsonl<br/>metadata only")] --> MON["make monitor"]
    end
    T1 --> CL
    T2 --> CL
    IX --> R
```

The `LLMClient` protocol ([src/cna/llm/base.py](src/cna/llm/base.py)) is the only abstraction: it has one `generate()` method, implemented by Ollama, Gemini and a `FakeLLM` for tests. Switching providers is one line in `.env`.

## Results

All numbers come from files in [`reports/`](reports/). The model card has the per-specialty breakdown and caveats.

**Specialty classification** (13 specialties, 251 test notes, evaluated once):

| Model | Macro-F1 [95% CI] | Accuracy |
|---|---|---|
| TF-IDF + logistic regression | **0.884** [0.823, 0.925] | 0.896 |
| DistilBERT (fine-tuned on Apple MPS) | 0.858 [0.802, 0.898] | 0.849 |

The simple baseline matches the transformer: the intervals overlap. 60% of notes are longer than DistilBERT's 512-token window, and many errors are label ambiguity around "General Medicine" ([error analysis](reports/error_analysis.md)). On all 40 original labels (many tiny classes), macro-F1 drops to 0.620 / 0.545 ([comparison](reports/classification/label_set_comparison.md)).

**Retrieval** (30 questions: 15 using the clinical term, 15 plain-language paraphrases):

| Method | hit@5 | MRR@10 | MRR@10, paraphrases only |
|---|---|---|---|
| BM25 | 0.867 | 0.632 | 0.506 |
| Dense (bge-small) | 0.967 | 0.843 | 0.719 |
| Hybrid (RRF) | 0.967 | 0.836 | 0.739 |

**Cited answers** (qwen3:8b): 122 of 122 citations valid, and 3 of 3 unanswerable questions answered "Not found in the notes".

**Extraction:** the evaluation harness and 50 notes for hand labelling are ready. Accuracy is **not reported yet**, because the gold labels are still in progress.

## Quickstart

Needs macOS or Linux, [uv](https://docs.astral.sh/uv/), and about 3 GB of disk space.

```bash
git clone <repo-url> && cd <repo-folder>
uv sync                       # Python 3.12 + dependencies from uv.lock
make test                     # 86 tests, no network (1 is skipped until `make data`)
make data                     # download MTSamples from Kaggle, clean, split
make baseline                 # TF-IDF + LR: prints test macro-F1 (~1 min)
```

For the LLM parts, install [Ollama](https://ollama.com) and pull the model, or use Gemini (see below):

```bash
ollama pull qwen3:8b
cp .env.example .env          # LLM_PROVIDER=ollama is the default
```

The rest of the pipeline:

```bash
make train-transformer        # DistilBERT, ~15 min on Apple Silicon (MPS)
make index                    # chunk + embed all notes (~1.5 min)
make ask Q="Which notes describe a carpal tunnel release?"
make extract NOTE_ID=3003     # extraction for one note, printed as JSON
make eval-retrieval           # BM25 vs dense vs hybrid table (ANSWERS=1 also scores answers)
make mlflow-ui                # browse all runs at http://127.0.0.1:5000
```

### Run the service

Locally, in two terminals:

```bash
make api                      # http://127.0.0.1:8000/docs
make ui                       # http://127.0.0.1:8501
```

Or with Docker (needs the trained `models/`; Ollama keeps running on the host):

```bash
docker compose up --build
```

Example request:

```bash
curl -s localhost:8000/classify -H 'Content-Type: application/json' \
  -d '{"text": "Left heart catheterization and coronary angiography for chest pain.", "model": "baseline"}'
```

| Endpoint | What it returns |
|---|---|
| `GET /health` | which models loaded, versions, and anything missing |
| `POST /classify` | specialty + top 3 probabilities (`baseline` or `distilbert`) |
| `POST /extract` | diagnoses, medications, procedures, follow-up; each with an evidence quote and `grounded` flag |
| `POST /extract?format=fhir` | the same extraction as a FHIR R4B `Bundle` of `Condition` + `MedicationStatement` resources (text only, no invented codes) |
| `POST /ask` | answer with `[note:ID]` citations, the sources, and any citations that were removed |

Then run `make monitor`. It summarises the request log: latency p50/p95, error rate, drift of predicted specialties vs training, grounding rate and not-found rate. The log never contains note text.

### Using Gemini instead of Ollama

Set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=...` in `.env`. The free tier allows about 20 requests per day per model, which is enough for the 10 dev notes but not for full evaluations. **Don't send real patient data to the free tier** ([model card §8](MODEL_CARD.md#8-privacy-and-security)).

## Labelling and evaluating extraction

```bash
make label-set                # (already done) picks 50 notes -> data/labels/gold/*.yaml
make validate-labels          # checks the YAML files and shows progress
make eval-extraction SPLIT=dev   # iterate on the prompt with the 10 dev notes only
make eval-extraction SPLIT=test  # once, with the final prompt
```

The labelling rules are in [data/labels/GUIDELINES.md](data/labels/GUIDELINES.md). Gold files store note IDs and fields only, never note text.

## Project layout

```
src/cna/
  config.py            settings and paths from .env (pydantic-settings)
  data/                download, clean, split
  classify/            TF-IDF baseline, DistilBERT, metrics, error analysis, predict
  llm/                 LLMClient protocol + Ollama, Gemini, Fake, disk cache
  extract/             schema, prompts, extractor + grounding, gold labels, evaluation
  retrieval/           chunking, BM25 + dense index + RRF, cited answers, evaluation
  api/                 FastAPI app + request monitoring
  fhir/                extraction -> FHIR R4B Bundle (Condition, MedicationStatement)
  ui/                  Streamlit app (talks to the API over HTTP)
scripts/               label set, label validation, monitoring report
reports/               metrics, per-class tables, confusion matrices, analyses (committed)
tests/                 pytest; FakeLLM and fake embedders, no network
```

The dataset, models, MLflow runs, logs and `.env` are git-ignored and can be recreated with the commands above.

## Design decisions worth knowing

- **Duplicates removed before splitting.** 4,999 rows hold only 2,357 unique texts. Without this, the same note would sit in both train and test.
- **Clean labels vs all labels, both measured.** Training on 13 well-supported specialties rather than 40 labels (which include document types such as "Surgery") was a measured choice: see the comparison report.
- **Evidence quotes over trusting the model.** The LLM must quote the note, and the code checks the quote. The UI highlights ungrounded items in red.
- **"No valid citation, no answer"** for Q&A. This is enforced in code, not just requested in the prompt.
- **Local LLM by default:** no quota, and note text stays on the machine.
- **A strict eval discipline.** The classifier test split was used once, for the final models. Prompt iteration uses only the 10 dev notes. The retrieval questions were written before the first run.

The full reasoning, including what went wrong and what I changed, is in [PROGRESS.md](PROGRESS.md).

## What I'd do next

1. **Finish extraction evaluation:** label the 50 notes, measure prompt v1, then fix the known errors (frequency put in `route`, duplicates, missed secondary diagnoses) in v2 using the dev notes only, and report test F1 once.
2. **Calibrate and abstain:** temperature-scale the classifier on the validation set, and add an "other / unsure" route for notes outside the 13 specialties and for low-confidence predictions.
3. **Check claims, not just IDs:** verify that each cited note actually supports its sentence, using an entailment check or a second LLM pass.
4. **Test on local data:** Gulf/UAE notes, Arabic and mixed-language text, local drug names. This is the biggest unknown for real use.
5. **Production hardening:** authentication, rate limiting, audit logs, a sample-size-aware drift threshold, and a smaller runtime image without the training dependencies.
6. **More FHIR:** map procedures (`Procedure` / `ServiceRequest`) and follow-up, add SNOMED CT / RxNorm codes through a terminology service, and run the official HL7 validator, which also checks code bindings.

## Data and licence

MTSamples transcriptions are public and de-identified, used here for research and education. The dataset is not redistributed: `make data` downloads it from Kaggle.
