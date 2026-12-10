"""Summarize the API request log: latency, errors, drift and quality signals.

Usage: uv run python scripts/monitor_report.py   (or: make monitor)
"""

import json

import pandas as pd

from cna.api.monitoring import read_log, summarize
from cna.config import get_settings


def train_distribution(settings) -> pd.Series | None:
    """Specialty shares in the classifier's training split (clean labels)."""
    path = settings.processed_dir / "notes.parquet"
    if not path.exists():
        return None
    notes = pd.read_parquet(path, columns=["label_clean", "split"])
    train = notes[(notes["split"] == "train") & notes["label_clean"].notna()]
    return train["label_clean"].value_counts(normalize=True)


def main() -> None:
    settings = get_settings()
    log_path = settings.logs_dir / "requests.jsonl"
    summary = summarize(read_log(log_path), train_distribution(settings))
    print(f"Log: {log_path.relative_to(settings.project_root)}")
    print(json.dumps(summary, indent=2))
    drift = summary.get("classify", {}).get("drift_tvd_vs_train")
    if drift is not None:
        # Rule of thumb for this demo, not a calibrated threshold: small samples drift a lot.
        verdict = "investigate" if drift > 0.3 else "ok"
        n = summary["endpoints"]["/classify"]["requests"]
        print(f"\nDrift (total variation vs training, n={n}): {drift:.2f} -> {verdict}")


if __name__ == "__main__":
    main()
