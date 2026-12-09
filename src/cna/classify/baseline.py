"""TF-IDF + logistic regression baseline.

Usage: uv run python -m cna.classify.baseline --labels clean|all

1. Fit on train, pick the regularisation strength C by validation macro-F1.
2. Evaluate the chosen model once on test, save reports, log everything to MLflow.
"""

import argparse

import joblib
import mlflow
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from cna.classify.common import LABEL_SETS, evaluate_and_save, load_splits, start_mlflow_run
from cna.config import get_settings

C_GRID = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]  # smaller C = stronger regularisation

TFIDF_PARAMS = {
    "ngram_range": (1, 2),  # single words and word pairs ("chest pain")
    "min_df": 2,  # ignore terms seen in only one note
    "max_df": 0.9,  # ignore terms in >90% of notes (boilerplate)
    "sublinear_tf": True,  # log-scale term counts so long notes don't dominate
}


def build_pipeline(c: float, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            (
                "clf",
                LogisticRegression(
                    alpha=1.0 / c,  # sklearn >= 1.10 name; alpha = 1/C, same model
                    class_weight="balanced",  # weight each class by 1/frequency
                    max_iter=3000,
                    random_state=seed,
                ),
            ),
        ]
    )


def main(label_set: str) -> None:
    settings = get_settings()
    splits = load_splits(label_set)
    train, val, test = splits["train"], splits["val"], splits["test"]
    print(f"{label_set}: train {len(train)}, val {len(val)}, test {len(test)} notes")

    with start_mlflow_run(f"tfidf_lr_{label_set}", {"model": "tfidf_lr", "label_set": label_set}):
        mlflow.log_params({**TFIDF_PARAMS, "class_weight": "balanced", "c_grid": C_GRID})

        best_c, best_f1, best_model = None, -1.0, None
        for c in C_GRID:
            model = build_pipeline(c, settings.seed).fit(train["text"], train["y"])
            val_f1 = f1_score(val["y"], model.predict(val["text"]), average="macro")
            mlflow.log_metric("val_macro_f1", val_f1, step=C_GRID.index(c))
            print(f"  C={c:<5} val macro-F1 {val_f1:.3f}")
            if val_f1 > best_f1:
                best_c, best_f1, best_model = c, val_f1, model
        mlflow.log_params({"best_C": best_c})
        mlflow.log_metric("best_val_macro_f1", best_f1)

        # Test set: used once, for the chosen model only.
        y_pred = best_model.predict(test["text"])
        proba = best_model.predict_proba(test["text"])
        classes = list(best_model.classes_)
        evaluate_and_save("tfidf_lr", label_set, test, y_pred, proba, classes)

        settings.models_dir.mkdir(exist_ok=True)
        path = settings.models_dir / f"tfidf_lr_{label_set}.joblib"
        joblib.dump(best_model, path)
        print(f"Best C={best_c}. Model saved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", choices=LABEL_SETS, default="clean")
    main(parser.parse_args().labels)
