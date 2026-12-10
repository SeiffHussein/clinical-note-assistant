"""Split notes into overlapping word windows for retrieval.

Why chunk at all: a 1,500-word note has one embedding that averages many topics, and
bge-small reads only the first 512 tokens. 250-word chunks fit the model and keep one
topic per vector. The 50-word overlap stops a sentence that falls on a boundary from
being cut in half in both chunks.

The note's title (`sample_name`) is deliberately NOT added to the chunk text: the
retrieval questions' relevant notes are defined by title, so that would leak the answer.
"""

import pandas as pd

CHUNK_WORDS = 250
OVERLAP_WORDS = 50


def chunk_words(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """Windows of `size` words, each starting `size - overlap` words after the last."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def chunk_notes(notes: pd.DataFrame) -> pd.DataFrame:
    """One row per chunk; each chunk keeps its note_id and specialty."""
    rows = []
    for note in notes.itertuples():
        for i, text in enumerate(chunk_words(note.text)):
            rows.append(
                {
                    "note_id": note.note_id,
                    "chunk_no": i,
                    "specialty": note.label_all,
                    "text": text,
                }
            )
    return pd.DataFrame(rows)
