"""Download MTSamples from Kaggle into data/raw/mtsamples.csv.

Usage: uv run python -m cna.data.download
The dataset is never committed to git; this script recreates it.
"""

import shutil
import sys
from pathlib import Path

from cna.config import get_settings

KAGGLE_DATASET = "tboyle10/medicaltranscriptions"
CSV_NAME = "mtsamples.csv"

MANUAL_INSTRUCTIONS = f"""
Automatic download failed. Either:
  1. Create a Kaggle API token (kaggle.com -> Settings -> API -> Create New Token),
     save it to ~/.kaggle/kaggle.json, and re-run `make data`; or
  2. Download {CSV_NAME} manually from https://www.kaggle.com/datasets/{KAGGLE_DATASET}
     and place it at data/raw/{CSV_NAME}.
"""


def download(raw_dir: Path) -> Path:
    """Return the path to the raw CSV, downloading it if it isn't there yet."""
    target = raw_dir / CSV_NAME
    if target.exists():
        print(f"Already downloaded: {target}")
        return target

    import kagglehub  # imported here so tests and other modules don't need network libs

    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        cache_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    except Exception as exc:  # network, auth or API errors all end the same way
        print(f"Download error: {exc}", file=sys.stderr)
        print(MANUAL_INSTRUCTIONS, file=sys.stderr)
        raise SystemExit(1) from exc

    shutil.copy(cache_dir / CSV_NAME, target)
    print(f"Saved {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


if __name__ == "__main__":
    download(get_settings().raw_dir)
