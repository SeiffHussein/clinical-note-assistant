# Model Card: Clinical Note Assistant

A research and portfolio system with three parts: a **specialty classifier**, an **LLM extractor** (diagnoses, medications, procedures, follow-up) and **retrieval Q&A with note-ID citations**, all built on the public MTSamples transcription samples.

Every number in this card comes from a file in [`reports/`](reports/), which is named next to it. Commands that regenerate the numbers are in the [README](README.md).

| | |
|---|---|
| Version | 0.1.0 (2026-12-11) |
| Classifier | TF-IDF + logistic regression (`tfidf_lr_clean`, served by default) and fine-tuned DistilBERT (`distilbert_clean`) |
| Extractor | `qwen3:8b` via local Ollama (default) or `gemini-3.6-flash`, prompt `v1`, schema-constrained JSON |
| Retrieval | BM25 + `BAAI/bge-small-en-v1.5`, fused with reciprocal rank fusion; answers by the same LLM, prompt `v1` |
| Status | **Not validated for clinical use.** Extraction accuracy has not been measured yet (gold labels are pending). |

---

## 1. Intended use

- **For:**
  - Demonstrating and studying ML and GenAI methods for clinical documentation: routing notes to a specialty, drafting a structured summary that a clinician checks, and searching a note collection with sources shown.
  - Teaching and interviews: showing how to measure, monitor and document such a system.
- **Users:** ML engineers and researchers. In any future clinical pilot, every output would be **reviewed by a clinician before use**. The system drafts and retrieves; it does not decide.
- **Output form:** suggestions with evidence. Each extracted item comes with a verbatim quote and an in-note/not-in-note check, each answer with note-ID citations, and each classification with its top 3 specialties and probabilities.

## 2. Out of scope

- **Diagnosis, treatment decisions, triage or any unsupervised clinical action.**
- **Real patient data (PHI)** sent to a hosted LLM free tier (see §8). With real data, use only the local model or an enterprise agreement.
- **Non-English notes,** including Arabic and mixed Arabic/English documentation. None was in the training or evaluation data.
- **Specialties outside the 13 classes** (listed in §4). The classifier will still force one of the 13 labels onto them, often with high confidence.
- **Very long notes.** DistilBERT reads only the first 512 tokens (§5.3).
- **Medication reconciliation, dosing checks or drug-interaction checks.** Medication extraction has not been evaluated.

## 3. Data

- **Source:** [MTSamples](https://www.mtsamples.com/) via the Kaggle mirror `tboyle10/medicaltranscriptions`. These are de-identified **sample medical transcriptions from the US**, collected to help train transcriptionists.
- **What that means:**
  - **They are not EHR data and not Gulf/UAE data.** The writing style, drug brand names, abbreviations, note templates and case mix all differ from those in a Dubai hospital system.
  - **No demographics are recorded** beyond what a note mentions in passing. So **subgroup fairness (by sex, age, nationality or language) cannot be measured** on this data. This is a gap, not a finding of "no bias".
  - **The samples are curated.** Notes were chosen as good examples, so they're probably cleaner and more typical than real-world notes. Real performance is likely to be lower.
- **Cleaning** (from [`reports/data_summary.json`](reports/data_summary.json)):

  | Step | Rows |
  |---|---|
  | raw | 4,999 |
  | non-empty | 4,966 |
  | after removing identical texts | 2,357 |
  | ≥ 20 words | 2,327 |
  | with a clean specialty label | 1,653 |

  Many texts appeared 2+ times under a specialty plus a document-type label ("Surgery", "Consult", "Radiology"...). Removing duplicates *before* splitting prevents train/test leakage.
- **Label sets:**
  - **Clean:** 13 specialties with ≥ 40 notes, keeping only notes with a single specialty. This is the one deployed.
  - **All:** 40 labels, including document types. It's used only for comparison.
- **Split:** a stratified 70/15/15 train/val/test split of the 2,327 notes, shared by both label sets.

## 4. Classifier performance

**Test set:** 251 notes, 13 classes, evaluated once with the final models.

| Model | Macro-F1 [95% bootstrap CI] | Accuracy | Source |
|---|---|---|---|
| TF-IDF + LR (default) | **0.884** [0.823, 0.925] | 0.896 | `reports/classification/tfidf_lr_clean/metrics.json` |
| DistilBERT | 0.858 [0.802, 0.898] | 0.849 | `reports/classification/distilbert_clean/metrics.json` |

- **The confidence intervals overlap,** so on 251 notes neither model is clearly better.
- **The simpler model is served by default.** It's at least as accurate, much faster on CPU (no GPU needed), and its errors can be explained with feature weights.

### Per-specialty results (F1)
Sources: `reports/classification/*_clean/per_class.csv`

| Specialty | Test notes | TF-IDF F1 | DistilBERT F1 | Note |
|---|---|---|---|---|
| Cardiovascular / Pulmonary | 49 | 0.939 | 0.904 | |
| Orthopedic | 33 | 0.954 | 0.836 | |
| **General Medicine** | 30 | **0.789** | **0.571** | catch-all class, see below |
| Gastroenterology | 27 | 0.902 | 0.902 | |
| Neurology | 20 | 0.900 | 0.769 | |
| Obstetrics / Gynecology | 20 | 0.974 | 0.976 | |
| Urology | 18 | 0.833 | 0.889 | |
| ENT - Otolaryngology | 11 | 0.952 | 0.917 | |
| Ophthalmology | 10 | 1.000 | 0.900 | |
| **Nephrology** | 9 | **0.615** (recall 0.444) | 0.941 | TF-IDF misses most kidney notes |
| Hematology - Oncology | 8 | 0.857 | 0.875 | |
| **Pain Management** | 8 | **0.769** (recall 0.625) | 0.800 | |
| Psychiatry / Psychology | 8 | 1.000 | 0.875 | |

### Known gaps (from [`reports/error_analysis.md`](reports/error_analysis.md))
- **General Medicine is where most errors end up.**
  - TF-IDF sends uncertain notes *into* it (recall 1.0, precision 0.652). DistilBERT does the reverse, labelling general consults as the specialty of the chief complaint.
  - Much of this is **label ambiguity**: a general-medicine consult about a sore throat can reasonably be called ENT.
  - Treat General Medicine predictions as "needs routing by a person".
- **Nephrology and Pain Management have low recall** with TF-IDF: kidney notes are often predicted as Urology or General Medicine.
- **Small classes give unstable estimates.** With 8–11 test notes, one error moves F1 by about 0.05–0.1, so the per-class numbers above are rough.
- **Specialties outside the 13 classes** (e.g. Neurosurgery, Pediatrics, Podiatry, Dermatology, Endocrinology) have no class. Their notes get one of the 13 labels anyway.
- **More classes → much worse performance.** On the 40-label set, macro-F1 drops to 0.620 (TF-IDF) and 0.545 (DistilBERT). 23 classes have fewer than 5 test notes, and 6 to 11 classes score F1 = 0. Sources: `reports/classification/*_all/metrics.json` and `label_set_comparison.md`.
- **Overconfident errors.** DistilBERT's worst mistakes come with 0.94–0.98 probability, so **raw probabilities are not calibrated**. The UI's "low confidence" flag (top probability < 0.5) is a heuristic, not a calibrated threshold.
- **Truncation.** 60.2% of test notes are longer than DistilBERT's 512-token limit. Its accuracy is 0.821 on truncated notes vs 0.890 on the rest; TF-IDF gets 0.881 vs 0.920 (`reports/classification/analysis.json`).

## 5. Extraction (LLM)

### 5.1 How it works
- The LLM gets the note and a JSON schema. For every item it must return a **verbatim evidence quote**.
- The code then checks each quote against the note text (fuzzy match ≥ 90 after normalisation) and marks the item `grounded: true/false`.
- If the output fails schema validation, the request is retried once with the error message.

### 5.2 Measured accuracy
**Not yet measured.**
- The evaluation code is in place: lenient and strict matching per field, attribute agreement, grounding rate and schema-failure rate (`make eval-extraction`).
- 50 notes are selected for hand labelling (10 dev, 40 test), with guidelines in [`data/labels/GUIDELINES.md`](data/labels/GUIDELINES.md).
- This section will report precision, recall and F1 per field on the 40 test notes once labelling is done. Until then, **no accuracy claim is made for extraction.**

### 5.3 Error types seen so far (qualitative)
These come from manual checks on one non-gold MTSamples note and two synthetic notes (details in [PROGRESS.md](PROGRESS.md)):
- **Wrong field:** a frequency ("daily") is placed in `route`. This was seen on every note checked.
- **Duplicates:** the same diagnosis is listed twice with different wording, or a past procedure is listed as both a diagnosis and a procedure.
- **Omissions:** some secondary diagnoses (e.g. "ESRD", a coronary stenosis), past procedures and follow-up timeframes are missed.
- **Wording:** a garbled name ("Hyperlip" for hyperlipidemia).
- **Stitched quotes:** two real sentences are merged into one "quote". The grounding check flagged it as not in the note.

### 5.4 FHIR export (`/extract?format=fhir`)
- **What it produces:** diagnoses become `Condition` resources and medications become `MedicationStatement` resources, collected in an R4B `collection` Bundle with a placeholder Patient.
- **No terminology codes.** Diagnoses and drugs are text only; SNOMED CT and RxNorm codes would need a terminology service. Each resource carries its evidence quote as a note and a `grounded` / `ungrounded` tag.
- **Status mapping:**

  | Extracted status | FHIR `Condition` |
  |---|---|
  | current | `active` / `confirmed` |
  | suspected | `active` / `provisional` |
  | history | `inactive` / `confirmed` |

  `MedicationStatement.status` is always `unknown`, because the schema doesn't record whether a drug is being taken, started or stopped.
- **Main risk: extraction errors become official-looking structured data.** In a live check, the model labelled "type 2 diabetes" as *history*, so the Bundle asserted it was `inactive`. The quote was real, so the grounding tag said `grounded`. Wrong statuses and missed items pass through unflagged.
- **Rule:** exported resources should be treated as **unverified drafts**, for example written with `verificationStatus` reviewed by a clinician, and never written straight into a patient record.
- **Validation limits:** `fhir.resources` checks structure, types and required fields, but **not code bindings**. It accepted an invalid status. The emitted codes are constants checked against the spec's value sets in tests. The official HL7 validator was not run.

## 6. Retrieval Q&A performance

**Corpus:** all 2,327 notes, split into 250-word chunks with a 50-word overlap.

**Questions:** 30 questions plus 3 unanswerable ones ([`data/labels/retrieval_questions.yaml`](data/labels/retrieval_questions.yaml)), written before the first run.
- 15 use the clinical term; 15 are plain-language paraphrases.
- A note counts as relevant if its MTSamples title matches the topic.
- Titles don't list every note that discusses a topic, so **precision is a lower bound**.

Source: [`reports/retrieval/retrieval_metrics.md`](reports/retrieval/retrieval_metrics.md)

| Method | hit@5 | recall@5 | precision@5 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.867 | 0.520 | 0.507 | 0.632 |
| Dense (bge-small) | 0.967 | 0.751 | 0.733 | 0.843 |
| Hybrid (served) | 0.967 | 0.724 | 0.707 | 0.836 |

- **By question style:**
  - Paraphrases are harder for every method. MRR@10 for hybrid is 0.739 on paraphrases vs 0.933 on clinical terms.
  - BM25 suffers most from paraphrases (0.506).
- **Answers** (hybrid, qwen3:8b, [`reports/retrieval/answer_metrics_v1.json`](reports/retrieval/answer_metrics_v1.json)):
  - Citation validity 1.0 (122 of 122 cited IDs were in the retrieved set).
  - 93% of answerable questions answered; 90% cite at least one title-relevant note.
  - All 3 unanswerable questions answered "Not found in the notes".
  - **Caveat:** the rule for detecting "not found" was adjusted after reading answers to these same questions, so the answer metrics are slightly optimistic.

## 7. Hallucination: what the safeguards catch, and what they miss

| Safeguard | Catches | Misses |
|---|---|---|
| Evidence quote + grounding check (extraction) | Items whose quote is not in the note: invented findings, stitched sentences. Shown as "NOT IN NOTE". | **A real quote with a wrong interpretation:** the quote exists but the status, dose or attribute is wrong (e.g. "history" vs "current", frequency in `route`). Omissions are invisible too, since nothing is quoted for a missing item. |
| Schema-constrained JSON + validation + one retry | Malformed output, invalid status values | Valid JSON with the wrong content |
| Citation check (Q&A) | Citations to notes that weren't retrieved (removed and reported); uncited answers (replaced with "Not found") | **A cited note that doesn't support the sentence** (the ID is valid but the claim isn't checked), or a summary that overstates what the note says |
| "NOT_FOUND" instruction + uncited-answer rule | Questions the corpus can't answer (3/3 in the eval) | Partly answerable questions, where the model may answer from one weak note |
| Temperature 0 + fixed seed | Run-to-run variation, for reproducible evaluation | Systematic errors repeat every time |

**Net effect:** the checks make hallucinations *visible*, but they don't guarantee correctness. A clinician still has to read the quote and the source note.

## 8. Privacy and security

- **Data:** MTSamples is public and de-identified. The project commits no note text: gold labels store only note IDs and fields, and model outputs and raw data are git-ignored.
- **LLM choice:**
  - The default is **local Ollama**, so note text never leaves the machine.
  - Gemini is optional. Google's terms for the *free tier* of the Gemini API allow prompts and responses to be used to improve its products (check the current terms), so **real patient data must never go to the free tier**. Use a paid or enterprise agreement with suitable data-processing terms, or stay local.
  - The `LLMClient` interface makes this a configuration change (`LLM_PROVIDER`), not a code change.
- **API logs:**
  - Each request logs only metadata: endpoint, status, latency, input length, model version, predicted label and probability, grounding rate, item and citation counts.
  - An allow-list in code refuses any other field. A test sends a unique marker in a note and a question and checks it never appears in the log.
- **No server-side LLM cache:** the API calls the LLM without the disk cache, so model replies quoting notes are not stored.
- **Secrets:** API keys live only in a git-ignored `.env`, are loaded as `SecretStr` and are never printed.
- **Not done (a production deployment would need these):**
  - authentication and authorisation
  - TLS
  - rate limiting
  - audit logging of who looked at what
  - data-residency review (e.g. UAE health-data rules)
  - a formal security assessment

## 9. Monitoring

`make monitor` summarises the request log:
- latency p50/p95 and error rate per endpoint
- predicted specialty mix vs the training mix (total variation distance)
- low-confidence rate
- extraction grounding rate and retry rate
- Q&A not-found rate and invalid-citation count

**Known weakness:** the drift score is noisy on small samples. A few dozen ordinary requests can score as high as a real shift, so any alert threshold has to account for sample size. Today's 0.3 is a rule of thumb.

## 10. Recommendations before any real use

1. **Measure extraction** on the hand-labelled test notes. Then add clinician review of a sample of production outputs, with error rates per field.
2. **Evaluate on local data:** Dubai Health notes, including Arabic and mixed-language documentation, local drug names and local note templates. Expect lower performance until then.
3. **Calibrate probabilities** (temperature scaling on validation data) before showing confidence, and send low-confidence cases to a person.
4. **Add an "other / unsure" output** for notes outside the 13 specialties.
5. **Collect demographics where it's lawful** and report performance by subgroup.
6. **Check claims, not just citations:** verify that each cited note actually supports its sentence.

## 11. Ethical considerations

- **Automation bias:** fluent, cited answers invite trust. The UI shows a "not for clinical use" banner, the evidence and the grounding flags so that checking is easy, but it can't force anyone to check.
- **Unequal error rates:** errors are not spread evenly across specialties (§4), and smaller specialties (Nephrology, Pain Management) are served worse. If this routed work to departments, some patients' notes would be misrouted more often than others.
- **Unknown error rates for subgroups:** with no demographic data, performance differences between patient groups can't be ruled out (§3).
