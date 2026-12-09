"""Evaluate LLM extraction against the hand-labelled gold notes.

Usage: uv run python -m cna.extract.evaluate --split dev|test

Matching: for each note and field, predicted items are paired one-to-one with gold items
by name similarity (greedy, best pairs first). Two matching modes are reported:
- lenient: fuzzy token-set similarity >= threshold after normalising and expanding
  common abbreviations ("HTN" -> "hypertension"); "appendicitis" matches "acute appendicitis"
- strict: identical after normalisation
The truth is usually in between; reporting both makes the matching choice visible.

Also reported: status / medication-attribute agreement on matched items, grounding rate,
how many false positives were ungrounded (likely hallucinated), and schema failures.
"""

import argparse
import json
import re

import mlflow
import pandas as pd
from rapidfuzz import fuzz

from cna.config import get_settings
from cna.extract.extractor import GROUNDING_THRESHOLD, extract
from cna.extract.gold import load_gold
from cna.extract.prompts import PROMPT_VERSION
from cna.extract.schema import FIELDS

LENIENT_THRESHOLD = {"diagnoses": 90, "medications": 90, "procedures": 85, "follow_up": 70}
EXPERIMENT = "extraction"

ABBREVIATIONS = {
    "htn": "hypertension",
    "dm": "diabetes mellitus",
    "cad": "coronary artery disease",
    "chf": "congestive heart failure",
    "copd": "chronic obstructive pulmonary disease",
    "gerd": "gastroesophageal reflux disease",
    "mi": "myocardial infarction",
    "cva": "cerebrovascular accident",
    "uti": "urinary tract infection",
    "afib": "atrial fibrillation",
    "dvt": "deep vein thrombosis",
    "pe": "pulmonary embolism",
    "ckd": "chronic kidney disease",
    "bph": "benign prostatic hyperplasia",
    "ekg": "electrocardiogram",
    "ecg": "electrocardiogram",
    "ct": "computed tomography",
    "mri": "magnetic resonance imaging",
    "po": "oral",
    "p o": "oral",
    "iv": "intravenous",
    "prn": "as needed",
    "p r n": "as needed",
    "bid": "twice daily",
    "b i d": "twice daily",
    "tid": "three times daily",
    "t i d": "three times daily",
    "qd": "daily",
    "q d": "daily",
    "once a day": "daily",
}


def normalize(text: str | None) -> str:
    if not text:
        return ""
    text = " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())
    for short, long in ABBREVIATIONS.items():
        text = re.sub(rf"\b{short}\b", long, text)
    return text


def _key(item, field: str) -> str:
    return normalize(item.instruction if field == "follow_up" else item.name)


def match_items(pred: list, gold: list, field: str, strict: bool) -> list[tuple[int, int]]:
    """Greedy one-to-one matching; returns (pred_index, gold_index) pairs."""
    scores = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            a, b = _key(p, field), _key(g, field)
            score = 100.0 if a == b else (0.0 if strict else fuzz.token_set_ratio(a, b))
            if score >= (100 if strict else LENIENT_THRESHOLD[field]):
                scores.append((score, i, j))
    used_p, used_g, pairs = set(), set(), []
    for _, i, j in sorted(scores, reverse=True):
        if i not in used_p and j not in used_g:
            pairs.append((i, j))
            used_p.add(i)
            used_g.add(j)
    return pairs


def attribute_agreement(pred, gold, field: str) -> dict[str, bool]:
    """For a matched pair: do the secondary attributes agree?"""
    if field in ("diagnoses", "procedures"):
        return {"status": pred.status == gold.status}
    if field == "medications":
        return {
            a: normalize(getattr(pred, a)) == normalize(getattr(gold, a))
            for a in ("dose", "route", "frequency")
        }
    return {"timeframe": normalize(pred.timeframe) == normalize(gold.timeframe)}


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}


def score(results: dict, gold_notes: list) -> dict:
    """results: note_id -> ExtractionResult. Returns metrics per field and mode."""
    out = {}
    for mode in ("lenient", "strict"):
        out[mode] = {}
        for field in FIELDS:
            tp = fp = fn = 0
            for g in gold_notes:
                r = results[g.note_id]
                pred = getattr(r.extraction, field) if r.extraction else []
                gold = getattr(g, field)
                n_match = len(match_items(pred, gold, field, strict=mode == "strict"))
                tp, fp, fn = tp + n_match, fp + len(pred) - n_match, fn + len(gold) - n_match
            out[mode][field] = prf(tp, fp, fn)
        totals = [sum(out[mode][f][k] for f in FIELDS) for k in ("tp", "fp", "fn")]
        out[mode]["overall"] = prf(*totals)

    # Attributes, grounding and hallucination signals use the lenient matching.
    attrs, grounded, fp_ungrounded, fp_total = {}, [], 0, 0
    for g in gold_notes:
        r = results[g.note_id]
        if not r.extraction:
            continue
        for field in FIELDS:
            pred, gold = getattr(r.extraction, field), getattr(g, field)
            pairs = match_items(pred, gold, field, strict=False)
            for i, j in pairs:
                for name, ok in attribute_agreement(pred[i], gold[j], field).items():
                    attrs.setdefault(f"{field}.{name}", []).append(ok)
            matched = {i for i, _ in pairs}
            for i, item in enumerate(pred):
                grounded.append(item.grounded)
                if i not in matched:
                    fp_total += 1
                    fp_ungrounded += not item.grounded
    out["attribute_agreement"] = {k: round(sum(v) / len(v), 3) for k, v in attrs.items() if v}
    out["grounding_rate"] = sum(grounded) / len(grounded) if grounded else None
    out["false_positives_ungrounded"] = f"{fp_ungrounded}/{fp_total}"
    out["schema_failures"] = sum(r.extraction is None for r in results.values())
    out["retries"] = sum(r.attempts > 1 for r in results.values())
    out["n_notes"] = len(gold_notes)
    return out


def main(split: str) -> None:
    from cna.llm.factory import get_llm

    settings = get_settings()
    gold_notes, errors = load_gold(settings.labels_dir, split=split)
    if errors:
        raise SystemExit(f"Fix invalid gold files first (make validate-labels): {list(errors)}")
    if not gold_notes:
        raise SystemExit(f"No gold notes with status: done in split {split!r} yet.")

    llm = get_llm()
    notes = pd.read_parquet(settings.processed_dir / "notes.parquet").set_index("note_id")
    results = {}
    for k, g in enumerate(gold_notes, 1):
        print(f"  extracting note {g.note_id} ({k}/{len(gold_notes)})", flush=True)
        results[g.note_id] = extract(notes.loc[g.note_id, "text"], llm, note_id=g.note_id)

    metrics = score(results, gold_notes)

    # Raw outputs contain quotes from notes -> git-ignored folder; metrics -> reports/.
    raw = settings.processed_dir / f"extractions_{split}_{PROMPT_VERSION}.jsonl"
    raw.write_text("\n".join(r.model_dump_json() for r in results.values()) + "\n")
    out_dir = settings.reports_dir / "extraction"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"metrics_{split}_{PROMPT_VERSION}.json").write_text(json.dumps(metrics, indent=2))

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=settings.mlflow_artifacts_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"{PROMPT_VERSION}_{split}"):
        mlflow.log_params(
            {
                "model": llm.model_name,
                "prompt_version": PROMPT_VERSION,
                "split": split,
                "n_notes": len(gold_notes),
                "grounding_threshold": GROUNDING_THRESHOLD,
                "lenient_thresholds": json.dumps(LENIENT_THRESHOLD),
            }
        )
        for mode in ("lenient", "strict"):
            for field in (*FIELDS, "overall"):
                mlflow.log_metric(f"{mode}_{field}_f1", metrics[mode][field]["f1"])
        if metrics["grounding_rate"] is not None:
            mlflow.log_metric("grounding_rate", metrics["grounding_rate"])
        mlflow.log_metric("schema_failures", metrics["schema_failures"])

    rows = []
    for field in (*FIELDS, "overall"):
        len_m, str_m = metrics["lenient"][field], metrics["strict"][field]
        rows.append(
            {
                "field": field,
                "P": round(len_m["precision"], 3),
                "R": round(len_m["recall"], 3),
                "F1 (lenient)": round(len_m["f1"], 3),
                "F1 (strict)": round(str_m["f1"], 3),
                "gold items": len_m["tp"] + len_m["fn"],
            }
        )
    print(f"\nExtraction on {len(gold_notes)} {split} notes, {llm.model_name}, {PROMPT_VERSION}")
    print(pd.DataFrame(rows).to_string(index=False))
    for key in (
        "attribute_agreement",
        "grounding_rate",
        "false_positives_ungrounded",
        "schema_failures",
        "retries",
    ):
        print(f"{key}: {metrics[key]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    main(parser.parse_args().split)
