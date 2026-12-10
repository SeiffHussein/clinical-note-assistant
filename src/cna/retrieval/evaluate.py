"""Evaluate retrieval (BM25 vs dense vs hybrid) and, optionally, the cited answers.

Retrieval metrics, per question, on the top-ranked notes:
- hit@5: is at least one relevant note in the top 5?
- recall@5: relevant notes found in the top 5 / min(#relevant, 5), so 1.0 is reachable
  even for topics with 30 relevant notes.
- precision@5: share of the top 5 that are relevant (a lower bound, see the questions file).
- MRR@10: 1 / rank of the first relevant note (0 if none in the top 10).

Answer metrics (--answers, hybrid retrieval, one LLM call per question):
- citation validity: cited IDs that were in the retrieved set / all cited IDs.
- supported: answerable questions whose answer cites at least one relevant note.
- correct abstention: unanswerable questions answered "Not found in the notes".

Usage: uv run python -m cna.retrieval.evaluate [--answers]
"""

import argparse
import json

import mlflow
import pandas as pd
import yaml

from cna.config import get_settings
from cna.retrieval.index import METHODS, Retriever
from cna.retrieval.rag import PROMPT_VERSION, answer_question, parse_citations

EXPERIMENT = "retrieval"
K = 5
MRR_DEPTH = 10


def load_questions(settings) -> list[dict]:
    path = settings.labels_dir / "retrieval_questions.yaml"
    return yaml.safe_load(path.read_text())["questions"]


def relevant_notes(notes: pd.DataFrame, pattern: str | None) -> set[int]:
    if pattern is None:
        return set()
    match = notes["sample_name"].str.lower().str.contains(pattern, regex=True)
    return set(notes.loc[match, "note_id"].astype(int))


def retrieval_metrics(ranked: list[int], relevant: set[int], k: int = K) -> dict:
    top = ranked[:k]
    found = sum(note in relevant for note in top)
    first = next((i for i, note in enumerate(ranked[:MRR_DEPTH], 1) if note in relevant), None)
    return {
        "hit@5": float(found > 0),
        "recall@5": found / min(len(relevant), k),
        "precision@5": found / k,
        "mrr@10": 1.0 / first if first else 0.0,
    }


def summarize(rows: list[dict]) -> pd.DataFrame:
    """Mean of each metric per method, overall and per question style."""
    df = pd.DataFrame(rows)
    metrics = ["hit@5", "recall@5", "precision@5", "mrr@10"]
    overall = df.groupby("method")[metrics].mean().assign(style="all")
    by_style = df.groupby(["style", "method"])[metrics].mean().reset_index("style")
    table = pd.concat([overall, by_style]).reset_index()
    return table[["style", "method", *metrics]].round(3)


def markdown_table(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def evaluate_answers(questions, notes, retriever, llm) -> tuple[dict, list[dict]]:
    records, n_cited, n_valid = [], 0, 0
    for q in questions:
        result = answer_question(q["question"], retriever, llm, k=K, method="hybrid")
        all_cited = parse_citations(result.raw_answer)
        n_cited += len(all_cited)
        n_valid += len(all_cited) - len(result.invalid_citations)
        relevant = relevant_notes(notes, q["relevant"])
        records.append(
            {
                "id": q["id"],
                "style": q["style"],
                "found": result.found,
                "cited": result.cited,
                "invalid_citations": result.invalid_citations,
                "cites_relevant": bool(set(result.cited) & relevant),
                "answer": result.answer,
            }
        )
        print(f"  {q['id']} found={result.found!s:<5} cited={result.cited}")

    answerable = [r for r in records if r["style"] != "unanswerable"]
    unanswerable = [r for r in records if r["style"] == "unanswerable"]
    metrics = {
        "citation_validity": n_valid / n_cited if n_cited else 1.0,
        "total_citations": n_cited,
        "answered_rate": sum(r["found"] for r in answerable) / len(answerable),
        "supported_rate": sum(r["cites_relevant"] for r in answerable) / len(answerable),
        "correct_abstention": sum(not r["found"] for r in unanswerable) / len(unanswerable),
    }
    return metrics, records


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and cited answers.")
    parser.add_argument("--answers", action="store_true", help="also score LLM answers")
    args = parser.parse_args()

    settings = get_settings()
    notes = pd.read_parquet(settings.processed_dir / "notes.parquet")
    questions = load_questions(settings)
    retriever = Retriever.load(settings)

    rows = []
    for q in questions:
        if q["style"] == "unanswerable":
            continue
        relevant = relevant_notes(notes, q["relevant"])
        for method in METHODS:
            ranked = [h["note_id"] for h in retriever.search(q["question"], method, MRR_DEPTH)]
            rows.append(
                {"id": q["id"], "style": q["style"], "method": method, "n_relevant": len(relevant)}
                | retrieval_metrics(ranked, relevant)
            )
    table = summarize(rows)

    out_dir = settings.reports_dir / "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "per_question.csv", index=False)
    (out_dir / "retrieval_metrics.md").write_text(markdown_table(table))
    print(table.to_string(index=False))

    answer_metrics = None
    if args.answers:
        from cna.llm.factory import get_llm

        llm = get_llm()
        print(f"\nAnswering {len(questions)} questions with {llm.model_name} ...")
        answer_metrics, records = evaluate_answers(questions, notes, retriever, llm)
        answer_metrics["model"] = llm.model_name
        # Answers can quote notes, so they go with the (git-ignored) processed data.
        path = settings.processed_dir / f"rag_answers_{PROMPT_VERSION}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        (out_dir / f"answer_metrics_{PROMPT_VERSION}.json").write_text(
            json.dumps(answer_metrics, indent=2)
        )
        print(json.dumps(answer_metrics, indent=2))

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=settings.mlflow_artifacts_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"retrieval_{PROMPT_VERSION}"):
        mlflow.log_params({"embedding_model": settings.embedding_model, "k": K})
        for row in table.to_dict("records"):
            for metric in ("hit@5", "recall@5", "precision@5", "mrr@10"):
                name = f"{row['style']}_{row['method']}_{metric.replace('@', '_at_')}"
                mlflow.log_metric(name, row[metric])
        if answer_metrics:
            mlflow.log_params({"llm": answer_metrics["model"], "prompt_version": PROMPT_VERSION})
            for name, value in answer_metrics.items():
                if isinstance(value, float | int):
                    mlflow.log_metric(name, value)


if __name__ == "__main__":
    main()
