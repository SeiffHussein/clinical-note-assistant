# Specialty classifier: results and error analysis

The numbers come from `reports/classification/*/metrics.json`, `analysis.json` and `label_set_comparison.md`. Rerun them with `make baseline`, `make train-transformer`, `make compare-labels` and `make analyze`.

- **Test set:** 251 notes in 13 clean specialties.
- **95% confidence intervals:** from 1,000 bootstrap resamples of the test notes.

## 1. Headline results (clean label set)

| Model | Macro-F1 [95% CI] | Weighted-F1 | Accuracy | Train time (M4, MPS) |
|---|---|---|---|---|
| TF-IDF + logistic regression | **0.884** [0.823, 0.925] | 0.897 | 0.896 | ~10 s |
| DistilBERT (fine-tuned, 512 tokens) | 0.858 [0.802, 0.898] | 0.845 | 0.849 | 13.6 min (best epoch 5) |

**The TF-IDF baseline is at least as good as DistilBERT.** The confidence intervals overlap, so on this test set we can't say either one is better. Four reasons explain why the simple model holds up:

1. **The task is mostly about keywords.** The top TF-IDF features are the vocabulary of each specialty:
   - Ophthalmology: *eye, lens, anterior chamber*
   - Urology: *bladder, prostate, cystoscopy*
   - Pain Management: *needle, epidural, steroid*

   A bag-of-words model captures this directly.
2. **There's little training data.** 1,156 training notes is small for fine-tuning a 66M-parameter model.
3. **Truncation (see §3):** 60% of notes are longer than DistilBERT's 512-token window, so it never sees the rest of the note. TF-IDF reads every word.
4. **Domain mismatch.** DistilBERT was pretrained on general English, not clinical text.

**The two models make different mistakes:**

| | Count |
|---|---|
| Both right | 198 |
| Only TF-IDF right | 27 |
| Only DistilBERT right | 15 |
| Both wrong | 11 |

So an ensemble of the two could beat either one.

**Per-class differences** (`per_class.csv`):
- DistilBERT is much better on **Nephrology** (F1 0.94 vs 0.62). TF-IDF misreads kidney-procedure notes (fistulas, catheters, stones) as Urology or Cardiovascular.
- TF-IDF is much better on **General Medicine** (0.79 vs 0.57).

## 2. General Medicine is where most errors end up

Most errors from both models go into or come out of General Medicine:
- In the TF-IDF confusion matrix, *every* off-diagonal column except General Medicine is nearly empty.
- General Medicine has recall 1.00 but precision 0.65. It works as a catch-all.

**Why:**
- **Its top features are generic:** *negative, clear, temperature, nausea, pain, emergency, she*. These are the words of a history-and-physical *format*, not of a specialty.
- **The misclassified notes are mostly documents filed under a format label as well as a specialty.** Examples:
  - "Gastrointestinal Bleed – ER Visit"
  - "Discharge Summary – Cholelithiasis"
  - "Prostatitis – Recheck" (a SOAP note)
  - "Atrial Flutter – Progress Note"

  Their true labels are specialties, but they read like general-medicine consults.
- **DistilBERT makes the same mistake in reverse.** It labels "Gen Med Consult" notes as ENT, Orthopedic, Ophthalmology or Cardiovascular. In those notes, the chief complaint belongs to one specialty while the label says General Medicine.

**What this means:** much of the remaining error is **label ambiguity, not model failure**. A general-medicine consult about a sore throat can reasonably be called ENT. A real deployment should either merge General Medicine into a "general/undifferentiated" route, or present predictions as a ranked list rather than a single answer.

## 3. Truncation: DistilBERT loses accuracy on long notes

| | Notes ≤ 512 tokens (n = 100) | Notes > 512 tokens (n = 151) | Drop |
|---|---|---|---|
| TF-IDF accuracy | 0.920 | 0.881 | −3.9 points |
| DistilBERT accuracy | 0.890 | 0.821 | −6.9 points |

- The median test note is 628 tokens.
- Long notes are harder for both models (they're usually multi-problem consults and discharge summaries). DistilBERT loses about 3 points *more*, which is consistent with it never seeing the end of the note.
- **Next experiment:** head+tail truncation (the first 128 + last 382 tokens), or classifying 512-token chunks and averaging. Both are cheap to try.

## 4. Leakage check: near-duplicates

- Phase 1 removed exact duplicates, but MTSamples also contains template notes with small edits.
- **The check:** for each test note, the maximum TF-IDF cosine similarity to any training note.
  - Only **3 of 251 test notes (1.2%)** have a training note with similarity ≥ 0.9.
  - The median of that maximum similarity is 0.33.
- **Verdict:** leakage is negligible, and the scores are not inflated by memorised templates.

## 5. Spurious and fragile features

- **Ophthalmology:** *"your"* is a top feature, because several ophthalmology samples are letters addressed to the patient. The model learned document style, not clinical content. It would fail on ophthalmology notes written in a different style.
- **Psychiatry:** *"axis"* (DSM-IV multi-axial diagnosis) is a top feature. That format was dropped in DSM-5 (2013), so the feature would weaken on modern notes.
- **Both point to the same risk.** MTSamples is a collection of samples from one US transcription service. On notes from another hospital or country (e.g. UAE practice, different templates), style-based features would shift, and performance must be re-measured before any real use.

## 6. Overconfident errors

DistilBERT's worst errors come with **0.94–0.98 confidence**, e.g. "Urinary Retention – Followup" predicted as OB/GYN at 0.97. Raw softmax confidence is not a reliable "how sure am I" signal.

If the API shows confidence, it should be **calibrated first** (temperature scaling on the val set), and low-confidence predictions should be marked for review. Both are planned for the model card.

## 7. Clean vs all ~40 labels: does rebalancing make the full label set workable?

Both models were also trained on all 40 original labels with the same class weighting. Full tables are in `classification/label_set_comparison.md`.

| Model | Macro-F1, own test set: clean → all | **Macro-F1 on the same 251 notes: clean → all** | Classes with F1 = 0 (all) |
|---|---|---|---|
| TF-IDF | 0.884 → 0.620 [0.555, 0.699] | **0.884 → 0.769** | 6 of 39 |
| DistilBERT | 0.858 → 0.545 [0.501, 0.639] | **0.858 → 0.834** | 11 of 39 |

**Conclusions:**

1. **Class weighting does not rescue the tiny classes.**
   - 22 classes have fewer than 5 test notes (46 notes in total).
   - Recall on them is 0.63 (TF-IDF) and 0.48 (DistilBERT).
   - Their misclassified notes mostly go to General Medicine.
   - Weighting gives a 6-note class a bigger say in the loss, but it can't add the examples the model needs to learn that class.
2. **The full-label headline number is mostly noise.**
   - The confidence intervals are about 40% wider (0.144 vs 0.102 for TF-IDF).
   - A single test note can move a class's F1 from 0 to 1.
   - Even the bootstrap interval is skewed (DistilBERT: 0.545 sits near the low end of [0.501, 0.639]), because which rare classes appear in a resample changes what the average covers.
3. **Document-type labels pull real-specialty notes away.** On the same notes, the all-labels TF-IDF sent 36 of 251 notes to classes outside the clean set: Surgery (12), Emergency Room Reports (6), Podiatry (4), and others. This is the main reason its macro-F1 falls from 0.884 to 0.769, and its confidence interval no longer overlaps the clean model's.
4. **DistilBERT copes better with label noise** (only −0.024 on the shared notes, and the confidence intervals overlap). It sent only 18 notes outside the clean set. Its full-label macro-F1 is still the worst number in the table (0.545), because it gets 11 rare classes entirely wrong.

**Decision:** keep the clean 13-specialty target. The evidence shows that rebalancing can't make the full label set learnable or measurable with this data, and that the document-type labels actively hurt predictions for real specialties.

## Limitations of this analysis

- The test set has 251 notes, and the smallest classes have 8 test notes, so per-class F1 for those classes moves by about ±0.1 if a single note flips.
- Each model was trained once (seed 42). Seed variance for DistilBERT hasn't been measured; 3 seeds would be the next step.
- For the baseline, the regularisation search picked C = 100, the edge of the grid. Validation macro-F1 is flat (0.84–0.85) for C ≥ 10, so this barely matters.
