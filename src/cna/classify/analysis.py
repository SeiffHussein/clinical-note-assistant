"""Error analysis for the clean-label models.

Usage: uv run python -m cna.classify.analysis   (after training both models on clean labels)

Answers four questions, printed and saved to reports/classification/analysis.json:
1. Near-duplicates: do test notes have near-identical training notes (template text)?
2. Truncation: does DistilBERT do worse on notes longer than its 512-token limit?
3. Confusions: which specialty pairs get mixed up, by each model?
4. What the baseline relies on: top TF-IDF features per class.
Plus a sample of misclassified notes (IDs + titles only) for manual reading.
"""

import json
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer

from cna.classify.common import load_splits
from cna.classify.transformer import MAX_LENGTH
from cna.config import get_settings

NEAR_DUP_THRESHOLD = 0.9


def near_duplicates(train_text: pd.Series, test_text: pd.Series) -> np.ndarray:
    """Highest TF-IDF cosine similarity between each test note and any training note."""
    vec = TfidfVectorizer(sublinear_tf=True).fit(pd.concat([train_text, test_text]))
    sims = cosine_similarity(vec.transform(test_text), vec.transform(train_text))
    return sims.max(axis=1)


def accuracy_by(mask: np.ndarray, correct: np.ndarray) -> dict:
    return {
        "n_yes": int(mask.sum()),
        "acc_yes": round(float(correct[mask].mean()), 3) if mask.any() else None,
        "n_no": int((~mask).sum()),
        "acc_no": round(float(correct[~mask].mean()), 3) if (~mask).any() else None,
    }


def top_confusions(preds: pd.DataFrame, n: int = 8) -> list[tuple[str, str, int]]:
    wrong = preds[preds["y_true"] != preds["y_pred"]]
    pairs = Counter(zip(wrong["y_true"], wrong["y_pred"], strict=True))
    return [(t, p, c) for (t, p), c in pairs.most_common(n)]


def top_features(model_path, n: int = 8) -> dict[str, list[str]]:
    pipe = joblib.load(model_path)
    vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    clf = pipe.named_steps["clf"]
    features = {}
    for i, label in enumerate(clf.classes_):
        top = np.argsort(clf.coef_[i])[::-1][:n]  # largest weights push towards this class
        features[label] = vocab[top].tolist()
    return features


def main() -> None:
    settings = get_settings()
    reports = settings.reports_dir / "classification"
    splits = load_splits("clean")
    train, test = splits["train"], splits["test"].sort_values("note_id").reset_index(drop=True)
    notes = pd.read_parquet(settings.processed_dir / "notes.parquet").set_index("note_id")

    preds = {
        m: pd.read_csv(reports / f"{m}_clean" / "predictions.csv").sort_values("note_id")
        for m in ("tfidf_lr", "distilbert")
    }
    correct = {m: (p["y_true"] == p["y_pred"]).to_numpy() for m, p in preds.items()}
    result: dict = {}

    # 1. Near-duplicates across the train/test boundary
    max_sim = near_duplicates(train["text"], test["text"])
    is_dup = max_sim >= NEAR_DUP_THRESHOLD
    result["near_duplicates"] = {
        "threshold": NEAR_DUP_THRESHOLD,
        "test_notes_with_near_dup_in_train": int(is_dup.sum()),
        "share": round(float(is_dup.mean()), 3),
        "max_sim_quartiles": np.percentile(max_sim, [25, 50, 75]).round(3).tolist(),
        **{f"{m}_accuracy": accuracy_by(is_dup, c) for m, c in correct.items()},
    }

    # 2. Truncation: notes longer than DistilBERT's window
    tokenizer = AutoTokenizer.from_pretrained(settings.models_dir / "distilbert_clean")
    n_tokens = np.array([len(ids) for ids in tokenizer(list(test["text"]))["input_ids"]])
    is_long = n_tokens > MAX_LENGTH
    result["truncation"] = {
        "max_length": MAX_LENGTH,
        "test_share_truncated": round(float(is_long.mean()), 3),
        "median_tokens": int(np.median(n_tokens)),
        **{f"{m}_accuracy": accuracy_by(is_long, c) for m, c in correct.items()},
    }

    # 3. Confusions and model agreement
    result["top_confusions"] = {m: top_confusions(p) for m, p in preds.items()}
    both_wrong = ~correct["tfidf_lr"] & ~correct["distilbert"]
    result["agreement"] = {
        "both_right": int((correct["tfidf_lr"] & correct["distilbert"]).sum()),
        "only_tfidf_right": int((correct["tfidf_lr"] & ~correct["distilbert"]).sum()),
        "only_distilbert_right": int((~correct["tfidf_lr"] & correct["distilbert"]).sum()),
        "both_wrong": int(both_wrong.sum()),
    }

    # 4. What the baseline relies on
    result["top_tfidf_features"] = top_features(settings.models_dir / "tfidf_lr_clean.joblib")

    # Misclassified examples: IDs and MTSamples titles only, to read in the parquet by hand
    examples = {}
    for m, p in preds.items():
        wrong = p[p["y_true"] != p["y_pred"]].sort_values("confidence", ascending=False).head(8)
        examples[m] = [
            {
                "note_id": int(r.note_id),
                "title": notes.loc[r.note_id, "sample_name"].strip(),
                "true": r.y_true,
                "pred": r.y_pred,
                "confidence": r.confidence,
                "source_labels": notes.loc[r.note_id, "source_labels"],
            }
            for r in wrong.itertuples()
        ]
    result["misclassified_examples"] = examples

    (reports / "analysis.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
