"""Gold-label files: choose notes to label, write templates, load and validate labels.

Layout:
  data/labels/gold/<note_id>.yaml      your labels (committed; IDs + fields, no note text)
  data/labels/to_label/<note_id>.txt   readable note text to label from (git-ignored)
"""

import re
from pathlib import Path

import pandas as pd
import yaml
from pydantic import ValidationError

from cna.extract.schema import GoldNote

N_NOTES = 50
N_DEV = 10  # used for prompt iteration; the other 40 are the untouched test set
MIN_WORDS, MAX_WORDS = 150, 700  # long enough to have content, short enough to label

TEMPLATE = """\
# Note {note_id}: read data/labels/to_label/{note_id}.txt
# Rules: data/labels/GUIDELINES.md. Set status: done when finished.
# Leave a list as [] if the note has none. Delete the example comments if you like.
note_id: {note_id}
split: {split}
status: todo
diagnoses: []
#  - name: hypertension
#    status: current        # current | history | suspected
medications: []
#  - name: lisinopril
#    dose: 10 mg            # or null
#    route: oral            # or null
#    frequency: daily       # or null
procedures: []
#  - name: colonoscopy
#    status: performed      # performed | planned | history
follow_up: []
#  - instruction: return to clinic
#    timeframe: 2 weeks     # or null
comments: null
"""


def choose_notes(notes: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Pick N_NOTES notes spread across specialties; mark N_DEV of them as dev."""
    pool = notes[notes["label_clean"].notna() & notes["n_words"].between(MIN_WORDS, MAX_WORDS)]
    per_class = -(-N_NOTES // pool["label_clean"].nunique())  # ceiling division
    picked = pool.groupby("label_clean").sample(n=per_class, random_state=seed)
    picked = picked.sample(n=N_NOTES, random_state=seed).reset_index(drop=True)  # shuffle, trim
    picked["gold_split"] = ["dev"] * N_DEV + ["test"] * (N_NOTES - N_DEV)
    return picked


def readable(text: str) -> str:
    """Display-only formatting for labelling (the stored note text is unchanged).

    MTSamples writes line breaks as '.,' and leaves ': ,' after headers.
    Each 'SECTION HEADER:' (a run of capitalised words) starts a new paragraph.
    """
    text = text.replace(".,", ".\n").replace(": ,", ":")
    text = re.sub(r"\s*((?:[A-Z][A-Z&/()-]+ ?)+:)", r"\n\n\1", text)
    text = re.sub(r":\s*(1\.)", r":\n\1", text)  # numbered list starts on its own line
    return text.strip()


def write_label_files(picked: pd.DataFrame, labels_dir: Path) -> int:
    """Write templates and note texts. Never overwrites an existing gold file."""
    gold_dir, text_dir = labels_dir / "gold", labels_dir / "to_label"
    gold_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    created = 0
    for row in picked.itertuples():
        header = f"Note {row.note_id} | {row.sample_name.strip()} | {row.label_clean}\n\n"
        (text_dir / f"{row.note_id}.txt").write_text(header + readable(row.text) + "\n")
        gold_path = gold_dir / f"{row.note_id}.yaml"
        if not gold_path.exists():
            gold_path.write_text(TEMPLATE.format(note_id=row.note_id, split=row.gold_split))
            created += 1
    return created


def load_gold(labels_dir: Path, split: str | None = None, done_only: bool = True):
    """Return (valid GoldNotes, {filename: error}) for the requested split."""
    notes, errors = [], {}
    for path in sorted((labels_dir / "gold").glob("*.yaml")):
        try:
            gold = GoldNote.model_validate(yaml.safe_load(path.read_text()))
        except (ValidationError, yaml.YAMLError) as exc:
            errors[path.name] = str(exc)
            continue
        if gold.note_id != int(path.stem):
            errors[path.name] = f"note_id {gold.note_id} does not match file name"
            continue
        if (split is None or gold.split == split) and (gold.status == "done" or not done_only):
            notes.append(gold)
    return notes, errors
