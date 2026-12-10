"""Build and search the note index: BM25 (keywords) + dense (embeddings), fused with RRF.

Why two retrievers:
- BM25 matches exact words, which matters for drug names, abbreviations and
  procedure names ("phacoemulsification") that an embedding model may blur.
- Dense embeddings match meaning, so "gallbladder removal" can find
  "cholecystectomy" even with no shared words.
Reciprocal rank fusion (RRF) combines the two rankings using only rank positions, so
we never have to put BM25 scores and cosine similarities on the same scale.

Saved to models/index/: chunks.parquet (chunk text + note_id) and embeddings.npy.
BM25 is rebuilt from the chunks at load time (under a second), so nothing is pickled.

Usage: uv run python -m cna.retrieval.index
"""

import json
import re
import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from cna.config import Settings, get_settings
from cna.retrieval.chunk import CHUNK_WORDS, OVERLAP_WORDS, chunk_notes

METHODS = ("bm25", "dense", "hybrid")
RRF_K = 60  # standard constant from the RRF paper; damps the weight of the very top ranks
POOL = 100  # chunks taken from each retriever before fusing
# bge models expect this instruction in front of queries (not in front of passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without English stop words, for BM25."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in ENGLISH_STOP_WORDS]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Fuse ranked lists of ids: score(id) = sum over lists of 1 / (k + rank), rank from 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def load_embedder(settings: Settings):
    from sentence_transformers import SentenceTransformer  # heavy import, only when needed

    return SentenceTransformer(settings.embedding_model)


class Retriever:
    """Holds the loaded index. `embed_query` is injected so tests can use a fake embedder."""

    def __init__(
        self,
        chunks: pd.DataFrame,
        embeddings: np.ndarray,
        embed_query: Callable[[str], np.ndarray],
    ):
        self.chunks = chunks.reset_index(drop=True)
        self.embeddings = embeddings
        self.embed_query = embed_query
        self.bm25 = BM25Okapi([tokenize(t) for t in self.chunks["text"]])

    @classmethod
    def load(cls, settings: Settings | None = None) -> "Retriever":
        settings = settings or get_settings()
        index_dir = settings.models_dir / "index"
        if not (index_dir / "embeddings.npy").exists():
            raise FileNotFoundError("No index found. Run `make index` first.")
        model = load_embedder(settings)

        def embed_query(query: str) -> np.ndarray:
            return model.encode(QUERY_PREFIX + query, normalize_embeddings=True)

        chunks = pd.read_parquet(index_dir / "chunks.parquet")
        return cls(chunks, np.load(index_dir / "embeddings.npy"), embed_query)

    def rank_chunks(self, query: str, method: str = "hybrid") -> list[tuple[int, float]]:
        """(chunk row, score) pairs, best first."""
        if method == "bm25":
            scores = self.bm25.get_scores(tokenize(query))
        elif method == "dense":
            scores = self.embeddings @ self.embed_query(query)  # cosine: vectors are unit length
        elif method == "hybrid":
            bm25 = [row for row, _ in self.rank_chunks(query, "bm25")]
            dense = [row for row, _ in self.rank_chunks(query, "dense")]
            return reciprocal_rank_fusion([bm25, dense])
        else:
            raise ValueError(f"Unknown method {method!r}. Use one of {METHODS}")
        top = np.argsort(-scores)[:POOL]
        return [(int(row), float(scores[row])) for row in top]

    def search(self, query: str, method: str = "hybrid", k: int = 5) -> list[dict]:
        """Top k notes, each represented by its best-matching chunk.

        One chunk per note so a single long note can't fill every slot.
        """
        hits, seen = [], set()
        for row, score in self.rank_chunks(query, method):
            chunk = self.chunks.iloc[row]
            if chunk["note_id"] in seen:
                continue
            seen.add(chunk["note_id"])
            hits.append(
                {
                    "note_id": int(chunk["note_id"]),
                    "chunk_no": int(chunk["chunk_no"]),
                    "specialty": chunk["specialty"],
                    "text": chunk["text"],
                    "score": score,
                }
            )
            if len(hits) == k:
                break
        return hits


def build_index(settings: Settings | None = None) -> dict:
    settings = settings or get_settings()
    notes = pd.read_parquet(settings.processed_dir / "notes.parquet")
    chunks = chunk_notes(notes)

    start = time.time()
    model = load_embedder(settings)
    embeddings = model.encode(
        chunks["text"].tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=True
    )
    seconds = time.time() - start

    index_dir = settings.models_dir / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    chunks.to_parquet(index_dir / "chunks.parquet", index=False)
    np.save(index_dir / "embeddings.npy", embeddings.astype(np.float32))
    info = {
        "embedding_model": settings.embedding_model,
        "notes": int(notes["note_id"].nunique()),
        "chunks": len(chunks),
        "chunk_words": CHUNK_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "dim": int(embeddings.shape[1]),
        "embed_seconds": round(seconds, 1),
    }
    (index_dir / "index_info.json").write_text(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    print(json.dumps(build_index(), indent=2))
