"""Clean MTSamples and assign the two label sets.

Key facts about the raw data (found while exploring it):
- 4,999 rows, but only ~2,357 unique note texts. MTSamples files most notes twice:
  once under a clinical specialty and once under a document-type category
  (e.g. the same text under both "Orthopedic" and "Surgery").
- So we must deduplicate on the text, otherwise the same note can land in both
  train and test with different labels (leakage).

After deduplication each unique text has a *set* of original labels. We resolve it to:
- label_all:   one label per note from the original ~40 (used for the all-labels experiment)
- label_clean: one clinical specialty, or None when the note is excluded from the main task
"""

from collections import Counter

import pandas as pd

# Labels that describe the document type or care setting, not a clinical specialty.
# Radiology is included: an MRI report is filed under the body-system specialty too,
# and that specialty is what we want to predict.
DOC_TYPE_LABELS = frozenset(
    {
        "Surgery",
        "Consult - History and Phy.",
        "SOAP / Chart / Progress Notes",
        "Discharge Summary",
        "Office Notes",
        "Letters",
        "Emergency Room Reports",
        "IME-QME-Work Comp etc.",
        "Radiology",
    }
)

MIN_WORDS = 20  # shorter "notes" are fragments (headers, one-liners), not usable text
MIN_NOTES_PER_CLASS = 40  # gives ~6+ test notes per class with a 15% test split


def normalize_text(text: str) -> str:
    """Collapse whitespace and fix the 'HEADER:,' artefact found throughout MTSamples."""
    text = " ".join(str(text).split())
    return text.replace(":,", ":")


def resolve_labels(labels: frozenset[str], label_freq: Counter) -> tuple[str, str | None]:
    """Turn a note's set of original labels into (label_all, specialty).

    specialty: the single clinical specialty left after removing document-type labels,
               or None if there are zero (only doc types) or several (ambiguous).
    label_all: that specialty if there is one; otherwise the rarest label in the set
               (rarer labels are more specific). Ties break alphabetically so the
               result is deterministic.
    """
    specialties = labels - DOC_TYPE_LABELS
    if len(specialties) == 1:
        only = next(iter(specialties))
        return only, only
    label_all = min(labels, key=lambda lab: (label_freq[lab], lab))
    return label_all, None


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Return one row per unique note text, plus (step, row count) stats for printing."""
    stats = [("raw rows", len(raw))]

    df = raw.rename(columns={"Unnamed: 0": "source_row"}).copy()
    df["label"] = df["medical_specialty"].str.strip()
    df["text"] = df["transcription"].fillna("").map(normalize_text)

    df = df[df["text"] != ""]
    stats.append(("after dropping empty transcriptions", len(df)))

    label_freq = Counter(df["label"])  # counted before dedup: how often MTSamples uses a label

    # One row per unique text. Keep the first occurrence's id/metadata, collect all labels.
    grouped = df.groupby("text", sort=False).agg(
        note_id=("source_row", "min"),
        sample_name=("sample_name", "first"),
        source_labels=("label", lambda s: frozenset(s)),
    )
    df = grouped.reset_index()
    stats.append(("after deduplicating identical texts", len(df)))

    df["n_words"] = df["text"].str.split().str.len()
    df = df[df["n_words"] >= MIN_WORDS]
    stats.append((f"after dropping notes under {MIN_WORDS} words", len(df)))

    resolved = df["source_labels"].map(lambda labels: resolve_labels(labels, label_freq))
    df["label_all"] = resolved.str[0]
    specialty = resolved.str[1]

    counts = specialty.value_counts()
    kept = set(counts[counts >= MIN_NOTES_PER_CLASS].index)
    df["label_clean"] = specialty.where(specialty.isin(kept))  # None/NaN = not in main task
    stats.append(("notes with a clean specialty label", int(df["label_clean"].notna().sum())))

    # Store labels as a sorted "|"-joined string so the parquet file stays simple.
    df["source_labels"] = df["source_labels"].map(lambda s: "|".join(sorted(s)))
    columns = ["note_id", "text", "n_words", "label_all", "label_clean"]
    df = df[columns + ["source_labels", "sample_name"]].sort_values("note_id")
    return df.reset_index(drop=True), stats
