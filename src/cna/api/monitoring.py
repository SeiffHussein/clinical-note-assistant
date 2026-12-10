"""Request logging and a monitoring summary.

Every API request appends one JSON line to logs/requests.jsonl with timing, sizes and
model outputs (labels, probabilities, grounding rate). It never contains note text,
questions or answers: only numbers, labels and note IDs.

`summarize` turns the log into what an on-call engineer would check first:
- latency p50 / p95 and error rate per endpoint
- predicted specialty distribution vs the training distribution (a simple drift signal)
- extraction grounding rate and Q&A "not found" rate (quality signals with no labels)
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Only these keys may be written. A guard against someone later adding "text" to a log.
ALLOWED_FIELDS = {
    "timestamp",
    "endpoint",
    "status_code",
    "latency_ms",
    "input_chars",
    "model",
    "model_version",
    "predicted_label",
    "top_probability",
    "grounding_rate",
    "n_items",
    "attempts",
    "found",
    "n_citations",
    "n_invalid_citations",
}


def log_request(path: Path, record: dict) -> None:
    unknown = set(record) - ALLOWED_FIELDS
    if unknown:
        raise ValueError(f"Refusing to log unexpected fields: {sorted(unknown)}")
    record = {"timestamp": datetime.now(UTC).isoformat(timespec="milliseconds")} | record
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def read_log(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_json(path, lines=True)


def total_variation(p: pd.Series, q: pd.Series) -> float:
    """Half the summed absolute difference of two distributions: 0 = same, 1 = disjoint."""
    labels = p.index.union(q.index)
    return float(
        0.5 * np.abs(p.reindex(labels, fill_value=0) - q.reindex(labels, fill_value=0)).sum()
    )


def summarize(log: pd.DataFrame, train_distribution: pd.Series | None = None) -> dict:
    if log.empty:
        return {"requests": 0}

    summary: dict = {"requests": len(log), "endpoints": {}}
    for endpoint, rows in log.groupby("endpoint"):
        summary["endpoints"][endpoint] = {
            "requests": len(rows),
            "error_rate": round(float((rows["status_code"] >= 400).mean()), 3),
            "latency_p50_ms": round(float(rows["latency_ms"].quantile(0.5)), 1),
            "latency_p95_ms": round(float(rows["latency_ms"].quantile(0.95)), 1),
        }

    ok = log[log["status_code"] < 400]
    classify = ok[ok["endpoint"] == "/classify"]
    if not classify.empty:
        live = classify["predicted_label"].value_counts(normalize=True)
        block = {
            "predicted_distribution": live.round(3).to_dict(),
            "mean_top_probability": round(float(classify["top_probability"].mean()), 3),
            "low_confidence_rate": round(float((classify["top_probability"] < 0.5).mean()), 3),
        }
        if train_distribution is not None:
            block["drift_tvd_vs_train"] = round(total_variation(live, train_distribution), 3)
            block["unseen_in_train"] = sorted(set(live.index) - set(train_distribution.index))
        summary["classify"] = block

    extract = ok[ok["endpoint"] == "/extract"]
    if not extract.empty:
        summary["extract"] = {
            "mean_grounding_rate": round(float(extract["grounding_rate"].mean()), 3),
            "mean_items": round(float(extract["n_items"].mean()), 1),
            "retry_rate": round(float((extract["attempts"] > 1).mean()), 3),
        }

    ask = ok[ok["endpoint"] == "/ask"]
    if not ask.empty:
        summary["ask"] = {
            "not_found_rate": round(float((~ask["found"].astype(bool)).mean()), 3),
            "invalid_citations": int(ask["n_invalid_citations"].sum()),
        }
    return summary
