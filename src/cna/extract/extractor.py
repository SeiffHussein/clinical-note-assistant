"""Note text -> validated NoteExtraction, with an evidence grounding check.

Usage: uv run python -m cna.extract.extractor --note-id 1234

Steps:
1. Ask the LLM for JSON matching NoteExtraction's schema.
2. Validate with Pydantic; on failure retry once, telling the model what was wrong.
3. Grounding: check every item's `evidence` quote really appears in the note (fuzzy match,
   to allow for small whitespace/punctuation differences). Items that fail are kept but
   flagged grounded=False: the main hallucination signal we can measure without labels.
"""

import argparse
import re

from pydantic import BaseModel, ValidationError
from rapidfuzz import fuzz

from cna.extract.prompts import PROMPT_VERSION, RETRY_TEMPLATE, SYSTEM_PROMPT, USER_TEMPLATE
from cna.extract.schema import FIELDS, NoteExtraction
from cna.llm.base import LLMClient

GROUNDING_THRESHOLD = 90  # partial_ratio score 0-100; 90 allows minor copy differences
MAX_ATTEMPTS = 2


class ExtractionResult(BaseModel):
    note_id: int | None = None
    model: str
    prompt_version: str
    extraction: NoteExtraction | None  # None if the LLM never produced valid output
    error: str | None = None
    attempts: int
    grounding_rate: float | None = None  # share of items whose evidence was found


def _normalize(text: str) -> str:
    """Lowercase, keep letters/digits only, single spaces."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def is_grounded(evidence: str, note: str) -> bool:
    """True if the evidence quote appears (almost) verbatim somewhere in the note."""
    quote = _normalize(evidence)
    if len(quote) < 3:
        return False
    return fuzz.partial_ratio(quote, _normalize(note)) >= GROUNDING_THRESHOLD


def apply_grounding(extraction: NoteExtraction, note: str) -> float | None:
    """Set `grounded` on every item; return the share of grounded items."""
    items = [item for field in FIELDS for item in getattr(extraction, field)]
    for item in items:
        item.grounded = is_grounded(item.evidence, note)
    return sum(item.grounded for item in items) / len(items) if items else None


def extract(note: str, llm: LLMClient, note_id: int | None = None) -> ExtractionResult:
    schema = NoteExtraction.model_json_schema()
    prompt = USER_TEMPLATE.format(note=note)
    error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        reply = llm.generate(prompt, SYSTEM_PROMPT, json_schema=schema)
        try:
            extraction = NoteExtraction.model_validate_json(reply)
        except ValidationError as exc:
            error = str(exc)[:1000]
            prompt = RETRY_TEMPLATE.format(original=USER_TEMPLATE.format(note=note), error=error)
            continue
        return ExtractionResult(
            note_id=note_id,
            model=llm.model_name,
            prompt_version=PROMPT_VERSION,
            extraction=extraction,
            attempts=attempt,
            grounding_rate=apply_grounding(extraction, note),
        )
    return ExtractionResult(
        note_id=note_id,
        model=llm.model_name,
        prompt_version=PROMPT_VERSION,
        extraction=None,
        error=error,
        attempts=MAX_ATTEMPTS,
    )


if __name__ == "__main__":
    import pandas as pd

    from cna.config import get_settings
    from cna.llm.factory import get_llm

    parser = argparse.ArgumentParser()
    parser.add_argument("--note-id", type=int, required=True)
    args = parser.parse_args()

    notes = pd.read_parquet(get_settings().processed_dir / "notes.parquet").set_index("note_id")
    result = extract(notes.loc[args.note_id, "text"], get_llm(), note_id=args.note_id)
    print(result.model_dump_json(indent=2))
