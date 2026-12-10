"""Answer questions from the notes, citing note IDs, and check every citation.

Flow: retrieve the top k notes -> show the LLM their best chunks tagged [note:ID] ->
parse the [note:ID] tags in the reply -> keep only IDs that were actually retrieved.

Safety rules (each one is enforced in code, not just asked for in the prompt):
- A citation to a note that wasn't in the context is invalid: it is removed and reported.
- No valid citation, no answer: an uncited reply is replaced by "Not found in the notes."
- The model is told to reply NOT_FOUND when the excerpts don't answer the question.

Usage: uv run python -m cna.retrieval.rag --q "Which notes describe a carpal tunnel release?"
"""

import argparse
import re

from pydantic import BaseModel

from cna.llm.base import LLMClient
from cna.retrieval.index import Retriever

PROMPT_VERSION = "v1"
NOT_FOUND = "NOT_FOUND"
NOT_FOUND_MESSAGE = "Not found in the notes."
CITATION = re.compile(r"note:\s*(\d+)", re.IGNORECASE)

SYSTEM_PROMPT = f"""You answer questions about de-identified clinical notes.
Use ONLY the note excerpts provided. Each excerpt starts with a tag like [note:123].

Rules:
- Support every statement with the tag of the excerpt it comes from, e.g. [note:123].
- Only use tags that appear in the excerpts. Never invent a note ID.
- If the excerpts do not answer the question, reply with exactly: {NOT_FOUND}
- Be concise: at most 5 sentences, or a short list with one line per note.
- Report what the notes say. Do not give medical advice."""

USER_TEMPLATE = """Question: {question}

Note excerpts:
{context}"""


class AnswerResult(BaseModel):
    question: str
    answer: str
    found: bool
    cited: list[int]  # valid citations, in order of first mention
    invalid_citations: list[int]  # IDs the model cited that were not retrieved
    retrieved: list[int]  # note IDs shown to the model, best first
    sources: list[dict] = []  # note_id, specialty, score for each retrieved note
    raw_answer: str  # the model's reply before any checks, for debugging


def format_context(hits: list[dict]) -> str:
    return "\n\n".join(f"[note:{h['note_id']}] ({h['specialty']})\n{h['text']}" for h in hits)


def parse_citations(text: str) -> list[int]:
    """Unique note IDs in order of first mention. Accepts [note:1], [note: 1], [note:1, note:2]."""
    return list(dict.fromkeys(int(m) for m in CITATION.findall(text)))


def check_answer(question: str, reply: str, retrieved: list[int]) -> AnswerResult:
    """Apply the citation rules to a raw model reply."""
    reply = reply.strip()
    cited = parse_citations(reply)
    valid = [c for c in cited if c in retrieved]
    invalid = [c for c in cited if c not in retrieved]

    answer = reply
    for note_id in invalid:
        answer = re.sub(rf"\[note:\s*{note_id}\]", "", answer, flags=re.IGNORECASE)

    # A reply that starts or ends with NOT_FOUND is a refusal (qwen3 sometimes explains first,
    # then concludes NOT_FOUND). Mid-reply mentions refer to one note ("NOT_FOUND for note:9")
    # and don't cancel the rest of the answer.
    upper = reply.upper().rstrip(" .")
    refused = upper.startswith(NOT_FOUND) or upper.endswith(NOT_FOUND)
    found = not refused and bool(valid)
    return AnswerResult(
        question=question,
        answer=answer.strip() if found else NOT_FOUND_MESSAGE,
        found=found,
        cited=valid if found else [],
        invalid_citations=invalid,
        retrieved=retrieved,
        raw_answer=reply,
    )


def answer_question(
    question: str, retriever: Retriever, llm: LLMClient, k: int = 5, method: str = "hybrid"
) -> AnswerResult:
    hits = retriever.search(question, method=method, k=k)
    prompt = USER_TEMPLATE.format(question=question, context=format_context(hits))
    reply = llm.generate(prompt, SYSTEM_PROMPT)
    result = check_answer(question, reply, [h["note_id"] for h in hits])
    result.sources = [
        {"note_id": h["note_id"], "specialty": h["specialty"], "score": h["score"]} for h in hits
    ]
    return result


def main() -> None:
    from cna.llm.factory import get_llm

    parser = argparse.ArgumentParser(description="Ask a question about the notes.")
    parser.add_argument("--q", required=True, help="the question")
    parser.add_argument("--k", type=int, default=5, help="number of notes to retrieve")
    parser.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid"])
    args = parser.parse_args()

    llm = get_llm()
    result = answer_question(args.q, Retriever.load(), llm, k=args.k, method=args.method)

    print(f"Q: {args.q}\n\n{result.answer}\n")
    if result.invalid_citations:
        print(f"Removed citations to notes that were not retrieved: {result.invalid_citations}")
    print(f"Retrieved ({args.method}, model {llm.model_name}):")
    for s in result.sources:
        mark = "cited" if s["note_id"] in result.cited else ""
        print(f"  note:{s['note_id']:<5} {s['specialty']:<35} score={s['score']:.3f}  {mark}")


if __name__ == "__main__":
    main()
