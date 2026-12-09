"""Shared helpers for both classifiers: loading splits, MLflow setup, saving results."""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from cna.classify.metrics import (
    bootstrap_macro_f1,
    compute_metrics,
    per_class_table,
    plot_confusion_matrix,
)
from cna.config import get_settings

LABEL_SETS = ("clean", "all")
EXPERIMENT = "specialty-classifier"


def label_column(label_set: str) -> str:
    if label_set not in LABEL_SETS:
        raise ValueError(f"label_set must be one of {LABEL_SETS}, got {label_set!r}")
    return f"label_{label_set}"


def load_splits(label_set: str) -> dict[str, pd.DataFrame]:
    """Return {'train','val','test'} -> DataFrame with note_id, text, y, label_clean.

    For 'clean', notes without a clean label are dropped. Only `text` is a model input.
    """
    df = pd.read_parquet(get_settings().processed_dir / "notes.parquet")
    col = label_column(label_set)
    df = df[df[col].notna()].rename(columns={col: "y"})
    if label_set == "clean":
        df["label_clean"] = df["y"]
    columns = ["note_id", "text", "y", "label_clean", "n_words"]
    return {name: part[columns].reset_index(drop=True) for name, part in df.groupby("split")}


def output_dir(model_name: str, label_set: str) -> Path:
    path = get_settings().reports_dir / "classification" / f"{model_name}_{label_set}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def start_mlflow_run(run_name: str, tags: dict):
    """Point MLflow at the local SQLite store and open a run in our experiment."""
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=settings.mlflow_artifacts_uri)
    mlflow.set_experiment(EXPERIMENT)
    return mlflow.start_run(run_name=run_name, tags=tags)


def evaluate_and_save(
    model_name: str,
    label_set: str,
    test: pd.DataFrame,
    y_pred: np.ndarray,
    proba: np.ndarray,
    classes: list[str],
) -> dict:
    """Compute test metrics, write report files, log them to the active MLflow run.

    Files in reports/classification/<model>_<label_set>/:
      metrics.json, per_class.csv, confusion_matrix.png, predictions.csv
    predictions.csv holds note IDs and labels only (no note text).
    """
    out = output_dir(model_name, label_set)
    y_true = test["y"].to_numpy()
    # Macro averages cover classes present in the test set. The per-class table and
    # confusion matrix also list classes with no test notes, so nothing is hidden.
    metrics = compute_metrics(y_true, y_pred)
    metrics["macro_f1_ci95"] = bootstrap_macro_f1(y_true, y_pred)
    labels = sorted(set(classes) | set(y_true))
    table = per_class_table(y_true, y_pred, labels)
    tested = table[table["support"] > 0]
    metrics["n_classes"] = len(labels)
    metrics["n_classes_in_test"] = len(tested)
    metrics["classes_f1_zero"] = int((tested["f1"] == 0).sum())
    metrics["classes_under_5_test"] = int((table["support"] < 5).sum())

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    table.to_csv(out / "per_class.csv")
    title = f"{model_name} ({label_set} labels) - macro-F1 {metrics['macro_f1']:.3f}"
    plot_confusion_matrix(y_true, y_pred, labels, title, out / "confusion_matrix.png")
    pd.DataFrame(
        {
            "note_id": test["note_id"],
            "y_true": y_true,
            "y_pred": y_pred,
            "confidence": proba.max(axis=1).round(4),
            "label_clean": test["label_clean"],
            "n_words": test["n_words"],
        }
    ).to_csv(out / "predictions.csv", index=False)

    low, high = metrics["macro_f1_ci95"]
    mlflow.log_metrics(
        {
            "test_macro_f1": metrics["macro_f1"],
            "test_macro_f1_ci_low": low,
            "test_macro_f1_ci_high": high,
            "test_weighted_f1": metrics["weighted_f1"],
            "test_accuracy": metrics["accuracy"],
        }
    )
    mlflow.log_artifacts(str(out), artifact_path="report")

    print(f"\n{model_name} / {label_set}: test macro-F1 {metrics['macro_f1']:.3f} ")
    print(f"  95% CI [{low:.3f}, {high:.3f}]  weighted-F1 {metrics['weighted_f1']:.3f}")
    print(f"  accuracy {metrics['accuracy']:.3f}  classes with F1=0: {metrics['classes_f1_zero']}")
    print(table.to_string())
    print(f"Saved reports to {out}")
    return metrics
