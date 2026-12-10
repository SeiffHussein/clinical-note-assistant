"""Retrieval tests: chunking, RRF, search and citation checks. No network, no real model."""

import numpy as np
import pandas as pd
import pytest

from cna.llm.fake import FakeLLM
from cna.retrieval.chunk import chunk_notes, chunk_words
from cna.retrieval.evaluate import relevant_notes, retrieval_metrics
from cna.retrieval.index import Retriever, reciprocal_rank_fusion, tokenize
from cna.retrieval.rag import NOT_FOUND_MESSAGE, answer_question, check_answer, parse_citations

# --- chunking ---


def test_short_text_is_one_chunk():
    assert chunk_words("one two three", size=10, overlap=2) == ["one two three"]


def test_chunks_overlap_and_cover_every_word():
    words = [f"w{i}" for i in range(23)]
    chunks = chunk_words(" ".join(words), size=10, overlap=3)
    assert [c.split()[0] for c in chunks] == ["w0", "w7", "w14"]
    assert chunks[0].split()[-3:] == chunks[1].split()[:3]  # 3-word overlap
    assert chunks[-1].split()[-1] == "w22"  # nothing dropped at the end
    covered = {w for c in chunks for w in c.split()}
    assert covered == set(words)


def test_chunk_notes_keeps_note_id_and_specialty():
    notes = pd.DataFrame(
        {"note_id": [7], "text": [" ".join(["x"] * 600)], "label_all": ["Urology"]}
    )
    chunks = chunk_notes(notes)
    assert len(chunks) == 3
    assert set(chunks["note_id"]) == {7}
    assert set(chunks["specialty"]) == {"Urology"}
    assert list(chunks["chunk_no"]) == [0, 1, 2]


# --- BM25 tokens and RRF ---


def test_tokenize_lowercases_and_drops_stop_words():
    assert tokenize("The patient had a Colonoscopy, with 2 polyps.") == [
        "patient",
        "colonoscopy",
        "2",
        "polyps",
    ]


def test_rrf_rewards_items_ranked_well_by_both_lists():
    fused = reciprocal_rank_fusion([[1, 2, 3], [4, 2, 5]], k=60)
    ids = [item for item, _ in fused]
    assert ids[0] == 2  # 2nd in both lists beats 1st in only one
    assert set(ids) == {1, 2, 3, 4, 5}
    assert fused[0][1] == pytest.approx(2 / 62)


# --- search with a fake embedder ---

VOCAB = ["heart", "knee", "eye"]


def fake_embed(text: str) -> np.ndarray:
    vec = np.array([text.lower().count(w) for w in VOCAB], dtype=float) + 1e-6
    return vec / np.linalg.norm(vec)


@pytest.fixture
def retriever():
    chunks = pd.DataFrame(
        {
            "note_id": [1, 1, 2, 3],
            "chunk_no": [0, 1, 0, 0],
            "specialty": ["Cardio", "Cardio", "Ortho", "Ophthalmology"],
            "text": [
                "heart failure heart murmur",
                "heart valve echo",
                "knee replacement arthroplasty",
                "eye cataract phacoemulsification",
            ],
        }
    )
    embeddings = np.stack([fake_embed(t) for t in chunks["text"]])
    return Retriever(chunks, embeddings, fake_embed)


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid"])
def test_search_finds_the_right_note(retriever, method):
    hits = retriever.search("knee arthroplasty", method=method, k=2)
    assert hits[0]["note_id"] == 2


def test_search_returns_one_chunk_per_note(retriever):
    hits = retriever.search("heart", method="bm25", k=3)
    ids = [h["note_id"] for h in hits]
    assert ids[0] == 1
    assert len(ids) == len(set(ids))


def test_unknown_method_raises(retriever):
    with pytest.raises(ValueError):
        retriever.search("heart", method="magic")


# --- citations ---


def test_parse_citations_handles_formats():
    text = "A [note:12]. B [note: 7, note:12]. C [Note:3]"
    assert parse_citations(text) == [12, 7, 3]


def test_valid_answer_is_kept():
    result = check_answer("q", "Knee replaced [note:2].", retrieved=[2, 1])
    assert result.found and result.cited == [2] and result.invalid_citations == []
    assert result.answer == "Knee replaced [note:2]."


def test_invented_citation_is_removed_and_reported():
    result = check_answer("q", "Knee [note:2]. Hip [note:999].", retrieved=[2, 1])
    assert result.found
    assert result.cited == [2]
    assert result.invalid_citations == [999]
    assert "999" not in result.answer


def test_answer_with_only_invalid_citations_becomes_not_found():
    result = check_answer("q", "Something [note:999].", retrieved=[2, 1])
    assert not result.found
    assert result.answer == NOT_FOUND_MESSAGE
    assert result.invalid_citations == [999]


def test_uncited_answer_becomes_not_found():
    result = check_answer("q", "The patient is fine.", retrieved=[2])
    assert not result.found and result.answer == NOT_FOUND_MESSAGE


def test_not_found_about_one_note_keeps_the_answer():
    reply = "Craniotomy in [note:2]. NOT_FOUND for note:1 as it does not mention it. [note:3] too."
    result = check_answer("q", reply, retrieved=[1, 2, 3])
    assert result.found and {2, 3} <= set(result.cited)


def test_model_not_found_reply():
    result = check_answer("q", "NOT_FOUND", retrieved=[2])
    assert not result.found and result.cited == []


def test_not_found_after_an_explanation_still_counts():
    # Real qwen3 reply pattern: it explains why [note:2] doesn't match, then says NOT_FOUND.
    result = check_answer("q", "[note:2] is about fibroids, not this. NOT_FOUND", retrieved=[2])
    assert not result.found and result.answer == NOT_FOUND_MESSAGE


def test_answer_question_sends_tagged_context(retriever):
    llm = FakeLLM("Knee arthroplasty was done [note:2].")
    result = answer_question("knee arthroplasty", retriever, llm, k=2, method="bm25")
    prompt = llm.calls[0]["prompt"]
    assert "[note:2] (Ortho)" in prompt
    assert "knee arthroplasty" in prompt
    assert result.found and result.cited == [2]
    assert result.sources[0]["note_id"] == 2


# --- evaluation metrics ---


def test_retrieval_metrics():
    m = retrieval_metrics([5, 1, 6, 7, 8, 2], relevant={1, 2})
    assert m["hit@5"] == 1.0
    assert m["recall@5"] == 0.5  # 1 of min(2, 5) relevant notes in the top 5
    assert m["precision@5"] == pytest.approx(0.2)
    assert m["mrr@10"] == 0.5  # first relevant at rank 2


def test_retrieval_metrics_no_hit():
    m = retrieval_metrics([5, 6], relevant={1})
    assert m == {"hit@5": 0.0, "recall@5": 0.0, "precision@5": 0.0, "mrr@10": 0.0}


def test_relevant_notes_uses_title_regex():
    notes = pd.DataFrame(
        {"note_id": [1, 2, 3], "sample_name": [" Carpal Tunnel Release ", " Knee ", " CTR "]}
    )
    assert relevant_notes(notes, "carpal tunnel") == {1}
    assert relevant_notes(notes, None) == set()
