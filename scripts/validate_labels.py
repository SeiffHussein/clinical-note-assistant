"""Check every gold label file against the schema and show labelling progress.

Usage: uv run python scripts/validate_labels.py   (or `make validate-labels`)
Exits with code 1 if any file is invalid.
"""

import sys
from collections import Counter

from cna.config import get_settings
from cna.extract.gold import load_gold
from cna.extract.schema import FIELDS

notes, errors = load_gold(get_settings().labels_dir, done_only=False)

for name, error in errors.items():
    print(f"INVALID {name}:\n  {error}\n")

progress = Counter((n.split, n.status) for n in notes)
for split in ("dev", "test"):
    done, todo = progress[(split, "done")], progress[(split, "todo")]
    print(f"{split:<4}: {done} done, {todo} to do")

done_notes = [n for n in notes if n.status == "done"]
if done_notes:
    totals = {f: sum(len(getattr(n, f)) for n in done_notes) for f in FIELDS}
    print("Items labelled in done notes:", totals)

sys.exit(1 if errors else 0)
