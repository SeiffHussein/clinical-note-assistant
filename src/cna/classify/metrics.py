"""Pure metric functions (no file I/O), so they are easy to test."""

import matplotlib

matplotlib.use("Agg")  # render to files, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support


def compute_metrics(y_true, y_pred, labels: list[str] | None = None) -> dict:
    """Headline numbers.

    `labels` fixes which classes count in the macro average. By default that is the
    classes present in y_true: a class with no test notes has no defined F1, and
    counting it as 0 would unfairly drag the average down.
    """
    if labels is None:
        labels = sorted(set(y_true))
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "n_test": len(y_true),
    }


def per_class_table(y_true, y_pred, labels: list[str]) -> pd.DataFrame:
    """Precision/recall/F1 per class, with support so small classes are obvious."""
    p, r, f, s = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,  # None = one row per class
        zero_division=0,
    )
    table = pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s}, index=labels)
    return table.sort_values("support", ascending=False).round(3)


def bootstrap_macro_f1(
    y_true, y_pred, labels: list[str] | None = None, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float]:
    """95% confidence interval for macro-F1 by resampling test notes with replacement.

    A wide interval means the headline number would move a lot with a different test
    sample, which is what we expect when many classes have only 1-4 test notes.
    With labels=None each resample averages over the classes present in *that*
    resample (a rare class can drop out); with fixed labels, missing classes score 0.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        resample_labels = labels if labels is not None else sorted(set(y_true[idx]))
        scores.append(
            f1_score(
                y_true[idx], y_pred[idx], labels=resample_labels, average="macro", zero_division=0
            )
        )
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def plot_confusion_matrix(y_true, y_pred, labels: list[str], title: str, path) -> None:
    """Row-normalised confusion matrix (each row = where that true class's notes went)."""
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    size = max(6, 0.45 * len(labels))
    fig, ax = plt.subplots(figsize=(size + 2, size))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    if len(labels) <= 15:  # numbers are unreadable on the 40-class matrix
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j] >= 0.01:
                    color = "white" if cm[i, j] > 0.5 else "black"
                    text = f"{cm[i, j]:.2f}"
                    ax.text(j, i, text, ha="center", va="center", fontsize=7, color=color)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
