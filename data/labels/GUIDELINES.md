# Labelling guidelines: gold extraction labels

These rules match the LLM prompt (`src/cna/extract/prompts.py`). If you change a rule, change it in both places, so the model and the labeller follow the same definitions. **Disagreements about the definitions show up as model "errors" that aren't really the model's fault.**

## Workflow

1. Open `data/labels/to_label/<id>.txt` (the note) next to `data/labels/gold/<id>.yaml` (your labels).
2. **Label the 10 dev notes first**, so prompt iteration can start: `make validate-labels` lists them.
3. Fill in the four lists, set `status: done` and save.
4. Run `make validate-labels` to catch typos and invalid values.
5. Budget about 4–5 minutes per note. Use `comments:` for anything ambiguous, so you can come back to it.

**Do not look at the LLM's output before labelling a note.** Seeing it first anchors your judgement and inflates the score.

## General rules

- **Label only what the note explicitly states.** Don't infer a diagnosis from a medication (metformin does not imply diabetes unless diabetes is written).
- **Write names as they appear in the note**, lightly cleaned: drop numbering, the dose and trailing punctuation. Abbreviations are fine as written (`HTN`, `CAD`); the evaluation expands common ones.
- **One item per distinct thing.** If the same diagnosis appears in several sections (pre- and postoperative diagnosis, assessment), list it **once**, with the most relevant status.
- **Left/right and anatomical detail:** keep them if the note gives them (`left knee medial meniscus tear`).

## Diagnoses

Conditions in diagnosis, assessment, impression, pre/postoperative diagnosis or past medical history sections, or clearly stated in the narrative as a diagnosis.

| status | Use when | Example |
|---|---|---|
| `current` | an active problem in this encounter (diagnosed, treated or assessed) | "Assessment: community-acquired pneumonia" |
| `history` | past or resolved, from the past medical history | "PMH: appendicitis s/p appendectomy 2001" |
| `suspected` | possible, probable, differential, or "rule out X" while still being investigated | "rule out MI", "possible early cellulitis" |

**Don't label:**
- negated findings ("denies chest pain", "no evidence of fracture")
- conditions already excluded ("MI was ruled out")
- family history
- symptoms that are only in the history or review of systems and not given as a diagnosis or assessment

**"Status post X":** label X as a **procedure** with status `history`, not as a diagnosis.

## Medications

Drugs the patient takes, receives or is prescribed, including local anaesthetics injected during a procedure (`lidocaine`, `Marcaine`).

- `dose`, `route` and `frequency`: copy them if stated, otherwise `null`. Examples: `dose: 500 mg`, `route: oral`, `frequency: twice daily`.
- **Don't label:**
  - drug allergies ("allergic to penicillin")
  - the anaesthesia *type* ("general endotracheal anesthesia")
  - IV fluids given only as maintenance
  - antiseptic preps (Betadine, chlorhexidine)
- **Drug classes:** a class without a drug name ("antibiotics") counts only if it is the only way the note names a medication the patient gets.

## Procedures

Surgeries, procedures, endoscopies and imaging (MRI, CT, X-ray, ultrasound, echocardiogram, EKG).

| status | Use when |
|---|---|
| `performed` | done in this encounter (including this note's operation, and imaging reported in this note) |
| `planned` | recommended, scheduled or ordered for the future |
| `history` | done in the past (past surgical history, "status post") |

**Don't label:** routine lab tests (CBC, BMP), vital signs, or physical exam manoeuvres.

**Steps within an operation:** label the operation itself and any separately named procedures (e.g. "laparoscopic cholecystectomy" plus "intraoperative cholangiogram"). Don't label every surgical step ("the incision was closed").

## Follow-up

Explicit instructions about future care: return visits, referrals, tests to schedule, and instructions to call or come back.

- `instruction`: short, in the note's words ("follow up with cardiology", "return to clinic").
- `timeframe`: "2 weeks", "in 3 months", "p.r.n." or `null`.
- A test ordered for the future appears both as a follow-up and as a `planned` procedure. That's fine; they are scored separately.
- **Don't label** general advice with no follow-up action ("advised to eat a healthy diet"), unless it's phrased as a follow-up instruction.

## Example

The note excerpt:

> ASSESSMENT: 1. Hypertension, poorly controlled. 2. Possible sleep apnea. PMH: s/p appendectomy. PLAN: Increase lisinopril to 20 mg p.o. daily. Sleep study. Return in 4 weeks.

The labels:

```yaml
diagnoses:
  - name: hypertension
    status: current
  - name: sleep apnea
    status: suspected
medications:
  - name: lisinopril
    dose: 20 mg
    route: oral
    frequency: daily
procedures:
  - name: appendectomy
    status: history
  - name: sleep study
    status: planned
follow_up:
  - instruction: sleep study
    timeframe: null
  - instruction: return visit
    timeframe: 4 weeks
```
