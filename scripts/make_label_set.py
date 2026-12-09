"""Pick 50 notes to hand-label and create the label templates.

Usage: uv run python scripts/make_label_set.py   (or `make label-set`)
Safe to re-run: existing gold files are never overwritten.
"""

import pandas as pd

from cna.config import get_settings
from cna.extract.gold import choose_notes, write_label_files

settings = get_settings()
notes = pd.read_parquet(settings.processed_dir / "notes.parquet")
picked = choose_notes(notes, seed=settings.seed)
created = write_label_files(picked, settings.labels_dir)

print(f"{len(picked)} notes selected, {created} new templates in data/labels/gold/")
print(picked.groupby(["gold_split", "label_clean"]).size().unstack(0, fill_value=0).to_string())
print("\nDev notes (label these first):", sorted(picked.loc[picked.gold_split == "dev", "note_id"]))
