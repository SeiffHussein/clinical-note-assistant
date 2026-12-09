# Progress

| Phase | Status | Key result |
|---|---|---|
| 0 Setup | done | lint clean, 4/4 tests pass |
| 1 Data | done | 2,327 unique notes; clean set 13 classes / 1,653 notes; 11 tests pass |
| 2 Classic ML | not started | |
| 3 LLM extraction + eval | not started | |
| 4 Retrieval Q&A | not started | |
| 5 API + Docker + UI | not started | |
| 6 Model card + README | not started | |
| 7 FHIR (stretch) | not started | |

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

<!-- After each phase add a section:
## Phase N: <name> (YYYY-MM-DD)
- Built:
- Verified: (commands run + key output)
- Decisions:
- Known issues:
- Next:
-->
