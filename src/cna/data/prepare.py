"""Clean + split MTSamples and save data/processed/notes.parquet.

Usage: uv run python -m cna.data.prepare   (or `make data`, which downloads first)

Output columns: note_id, text, n_words, label_all, label_clean, source_labels,
sample_name, split. Only `text` is a model input; sample_name/source_labels are kept
for inspection and often contain the specialty name, so they must never be features.
"""

import json

import pandas as pd

from cna.config import get_settings
from cna.data.clean import clean
from cna.data.download import CSV_NAME
from cna.data.split import stratified_split


def main() -> None:
    settings = get_settings()
    raw = pd.read_csv(settings.raw_dir / CSV_NAME)

    df, stats = clean(raw)
    # One split, stratified on label_all. The clean task is a filter of it, so every
    # clean test note is also an all-labels test note (like-for-like comparison).
    df["split"] = stratified_split(df["label_all"], seed=settings.seed)

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    out = settings.processed_dir / "notes.parquet"
    df.to_parquet(out, index=False)

    print("Cleaning steps:")
    for step, n in stats:
        print(f"  {step:<42} {n:>5}")

    clean_df = df[df["label_clean"].notna()]
    table = pd.crosstab(clean_df["label_clean"], clean_df["split"])[["train", "val", "test"]]
    table["total"] = table.sum(axis=1)
    print(f"\nClean label set: {len(table)} classes, {len(clean_df)} notes")
    print(table.sort_values("total", ascending=False).to_string())

    all_counts = df.groupby("label_all")["split"].value_counts().unstack(fill_value=0)
    print(f"\nAll-labels set: {len(all_counts)} classes, {len(df)} notes")
    print(f"  classes with 0 test notes: {(all_counts.get('test', 0) == 0).sum()}")
    print(f"  classes with <5 test notes: {(all_counts.get('test', 0) < 5).sum()}")

    summary = {
        "cleaning_steps": dict(stats),
        "clean": {"n_classes": len(table), "counts": table["total"].to_dict()},
        "all": {"n_classes": len(all_counts), "counts": df["label_all"].value_counts().to_dict()},
        "split_sizes": df["split"].value_counts().to_dict(),
    }
    settings.reports_dir.mkdir(exist_ok=True)
    (settings.reports_dir / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out} and reports/data_summary.json")


if __name__ == "__main__":
    main()
