"""Tests for cleaning, label resolution and splitting, on a tiny synthetic raw table."""

from collections import Counter

import pandas as pd
import pytest

from cna.config import get_settings
from cna.data import clean as clean_mod
from cna.data.clean import clean, normalize_text, resolve_labels
from cna.data.split import stratified_split

LONG = " ".join(["word"] * 30)  # passes the MIN_WORDS filter
PROCESSED = get_settings().processed_dir / "notes.parquet"


def make_raw(rows: list[tuple[str, str]]) -> pd.DataFrame:
    """rows = [(label, text), ...] in the same shape as the Kaggle CSV."""
    return pd.DataFrame(
        {
            "Unnamed: 0": range(len(rows)),
            "description": "d",
            "medical_specialty": [f" {label}" for label, _ in rows],  # raw labels have spaces
            "sample_name": "s",
            "transcription": [text for _, text in rows],
            "keywords": "k",
        }
    )


def test_normalize_text_collapses_whitespace_and_header_commas():
    assert normalize_text("HPI:,  Pain   in\n knee.") == "HPI: Pain in knee."


def test_resolve_single_specialty_ignores_doc_types():
    freq = Counter({"Surgery": 1000, "Orthopedic": 300})
    result = resolve_labels(frozenset({"Surgery", "Orthopedic"}), freq)
    assert result == ("Orthopedic", "Orthopedic")


def test_resolve_ambiguous_or_doc_type_only_has_no_specialty():
    freq = Counter({"Neurosurgery": 90, "Orthopedic": 300, "Surgery": 1000, "Letters": 20})
    # two specialties -> excluded from the clean task, label_all = rarest label
    assert resolve_labels(frozenset({"Neurosurgery", "Orthopedic"}), freq) == ("Neurosurgery", None)
    # only document types -> excluded, label_all = rarest doc type
    assert resolve_labels(frozenset({"Surgery", "Letters"}), freq) == ("Letters", None)


def test_clean_dedupes_drops_empty_and_short(monkeypatch):
    monkeypatch.setattr(clean_mod, "MIN_NOTES_PER_CLASS", 1)
    raw = make_raw(
        [
            ("Orthopedic", LONG + " knee"),
            ("Surgery", LONG + " knee"),  # same text, doc-type label -> merged
            ("Urology", LONG + " kidney"),
            ("Urology", None),  # empty -> dropped
            ("Urology", "too short"),  # < MIN_WORDS -> dropped
        ]
    )
    df, stats = clean(raw)
    assert len(df) == 2
    assert df["text"].is_unique
    knee = df[df["text"].str.endswith("knee")].iloc[0]
    assert knee["label_clean"] == "Orthopedic"
    assert knee["source_labels"] == "Orthopedic|Surgery"
    assert knee["note_id"] == 0
    assert dict(stats)["raw rows"] == 5


def test_small_classes_are_excluded_from_clean_but_kept_in_all(monkeypatch):
    monkeypatch.setattr(clean_mod, "MIN_NOTES_PER_CLASS", 2)
    raw = make_raw(
        [("Urology", f"{LONG} u{i}") for i in range(2)] + [("Allergy / Immunology", f"{LONG} a")]
    )
    df, _ = clean(raw)
    allergy = df[df["label_all"] == "Allergy / Immunology"]
    assert len(allergy) == 1
    assert allergy["label_clean"].isna().all()
    assert df.loc[df["label_all"] == "Urology", "label_clean"].eq("Urology").all()


def test_split_is_stratified_deterministic_and_disjoint():
    labels = pd.Series(["a"] * 100 + ["b"] * 20 + ["c"] * 1)
    split = stratified_split(labels, seed=42)
    assert split.equals(stratified_split(labels, seed=42))
    assert set(split) == {"train", "val", "test"}
    assert (split[labels == "a"] == "test").sum() == 15
    assert (split[labels == "b"] == "test").sum() == 3
    assert split[labels == "c"].tolist() == ["train"]  # 1 note: nothing to hold out


@pytest.mark.skipif(not PROCESSED.exists(), reason="run `make data` first")
def test_processed_data_has_no_text_in_two_splits():
    df = pd.read_parquet(PROCESSED)
    assert df["text"].is_unique  # so no note can be in two splits
    assert df["note_id"].is_unique
    assert set(df["split"]) == {"train", "val", "test"}
