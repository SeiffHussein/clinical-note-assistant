"""Tests for metrics, data loading, the baseline pipeline and the comparison helpers.

All run on tiny synthetic data: no trained models or downloads needed.
"""

import numpy as np
import pandas as pd
import pytest

from cna.classify import common
from cna.classify.baseline import build_pipeline
from cna.classify.compare import shared_subset, tiny_class_summary
from cna.classify.metrics import bootstrap_macro_f1, compute_metrics, per_class_table
from cna.classify.predict import BaselineClassifier
from cna.config import Settings


def test_macro_f1_ignores_classes_absent_from_test():
    y_true = ["a", "a", "b", "b"]
    y_pred = ["a", "a", "b", "b"]
    assert compute_metrics(y_true, y_pred)["macro_f1"] == 1.0
    # Forcing an absent class "c" into the average would wrongly lower the score.
    assert compute_metrics(y_true, y_pred, labels=["a", "b", "c"])["macro_f1"] < 1.0


def test_bootstrap_ci_is_deterministic_and_brackets_the_estimate():
    rng = np.random.default_rng(0)
    y_true = rng.choice(["a", "b", "c"], 200)
    y_pred = np.where(rng.random(200) < 0.8, y_true, "a")
    low, high = bootstrap_macro_f1(y_true, y_pred, n_boot=200)
    assert (low, high) == bootstrap_macro_f1(y_true, y_pred, n_boot=200)
    assert low <= compute_metrics(y_true, y_pred)["macro_f1"] <= high
    assert bootstrap_macro_f1(y_true, y_true, n_boot=50) == (1.0, 1.0)


def test_per_class_table_reports_support():
    table = per_class_table(["a", "a", "b"], ["a", "b", "b"], ["a", "b"])
    assert table.loc["a", "support"] == 2
    assert table.loc["a", "recall"] == 0.5


def test_class_weights_are_inverse_frequency():
    pytest.importorskip("torch")
    from cna.classify.transformer import class_weights

    w = class_weights(np.array([0, 0, 0, 1]), n_classes=2)
    # balanced formula: 4 / (2 * count) -> class 0: 0.667, class 1: 2.0
    assert w.tolist() == pytest.approx([4 / 6, 2.0])


@pytest.fixture
def tiny_processed(tmp_path, monkeypatch):
    """A fake notes.parquet in a temp project, with settings pointed at it."""
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    pd.DataFrame(
        {
            "note_id": [1, 2, 3, 4],
            "text": ["knee pain", "kidney stone", "rare thing", "knee scope"],
            "n_words": [2, 2, 2, 2],
            "label_all": ["Orthopedic", "Urology", "Allergy", "Orthopedic"],
            "label_clean": ["Orthopedic", "Urology", None, "Orthopedic"],
            "source_labels": ["x"] * 4,
            "sample_name": ["x"] * 4,
            "split": ["train", "train", "train", "test"],
        }
    ).to_parquet(processed / "notes.parquet")
    monkeypatch.setattr(common, "get_settings", lambda: Settings(project_root=tmp_path))


def test_load_splits_clean_drops_unlabelled_notes(tiny_processed):
    splits = common.load_splits("clean")
    assert len(splits["train"]) == 2
    assert set(splits["train"]["y"]) == {"Orthopedic", "Urology"}
    assert splits["test"]["note_id"].tolist() == [4]


def test_load_splits_all_keeps_every_note(tiny_processed):
    splits = common.load_splits("all")
    assert len(splits["train"]) == 3
    assert splits["train"]["label_clean"].isna().sum() == 1


def test_load_splits_rejects_unknown_label_set():
    with pytest.raises(ValueError):
        common.label_column("everything")


def test_baseline_pipeline_learns_and_predict_wrapper_works(tmp_path):
    import joblib

    texts = ["knee fracture orthopedic"] * 5 + ["kidney stone ureter urology"] * 5
    labels = ["Orthopedic"] * 5 + ["Urology"] * 5
    model = build_pipeline(c=10.0, seed=0).fit(texts, labels)
    joblib.dump(model, tmp_path / "m.joblib")
    top = BaselineClassifier(tmp_path / "m.joblib").predict("knee fracture", top_k=2)
    assert top[0][0] == "Orthopedic"
    assert top[0][1] > top[1][1]


def test_shared_subset_and_tiny_class_summary():
    preds = pd.DataFrame(
        {
            "note_id": [3, 1, 2],
            "y_true": ["Allergy", "Orthopedic", "Urology"],
            "y_pred": ["Orthopedic", "Orthopedic", "Urology"],
            "label_clean": [None, "Orthopedic", "Urology"],
        }
    )
    assert shared_subset(preds)["note_id"].tolist() == [1, 2]
    summary = tiny_class_summary(preds)
    assert summary["n_tiny_classes"] == 3  # every class here has < 5 test notes
    assert summary["top_wrong_destinations"] == {"Orthopedic": 1}
