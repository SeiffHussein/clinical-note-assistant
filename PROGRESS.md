# Progress

| Phase | Status | Key result |
|---|---|---|
| 0 Setup | done | lint clean, 4/4 tests pass |
| 1 Data | not started | |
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

<!-- After each phase add a section:
## Phase N: <name> (YYYY-MM-DD)
- Built:
- Verified: (commands run + key output)
- Decisions:
- Known issues:
- Next:
-->
