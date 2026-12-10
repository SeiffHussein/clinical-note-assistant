"""Tests for the LLM layer, extraction, grounding, gold labels and scoring.

Everything uses FakeLLM except the one test marked `live` (skipped unless `make test-live`).
"""

import json

import pandas as pd
import pytest

from cna.config import Settings
from cna.extract.evaluate import match_items, normalize, score
from cna.extract.extractor import ExtractionResult, extract, is_grounded
from cna.extract.gold import TEMPLATE, choose_notes, load_gold
from cna.extract.schema import Diagnosis, GoldNote, Medication, NoteExtraction
from cna.llm.cache import CachedLLM
from cna.llm.factory import get_llm
from cna.llm.fake import FakeLLM

NOTE = (
    "ASSESSMENT: 1. Hypertension, poorly controlled. 2. Possible sleep apnea. "
    "PLAN: Increase lisinopril to 20 mg p.o. daily. Return in 4 weeks."
)

GOOD_REPLY = json.dumps(
    {
        "diagnoses": [
            {
                "name": "Hypertension",
                "status": "current",
                "evidence": "Hypertension, poorly controlled",
            },
            {"name": "diabetes", "status": "history", "evidence": "long history of diabetes"},
        ],
        "medications": [
            {
                "name": "lisinopril",
                "dose": "20 mg",
                "route": "p.o.",
                "frequency": "daily",
                "evidence": "Increase lisinopril to 20 mg p.o. daily",
            }
        ],
        "procedures": [],
        "follow_up": [
            {"instruction": "Return", "timeframe": "4 weeks", "evidence": "Return in 4 weeks"}
        ],
    }
)


# --- LLM layer -------------------------------------------------------------------------


def test_cache_returns_stored_reply_without_calling_the_model(tmp_path):
    fake = FakeLLM(["first", "second"])
    llm = CachedLLM(fake, tmp_path)
    assert llm.generate("p", "s") == "first"
    assert llm.generate("p", "s") == "first"  # from disk
    assert len(fake.calls) == 1
    assert llm.generate("other prompt", "s") == "second"  # new key -> real call


def test_factory_requires_key_and_known_provider(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        get_llm(Settings(_env_file=None, llm_provider="gemini"))
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        get_llm(Settings(_env_file=None, llm_provider="nope"))


# --- Extraction and grounding ----------------------------------------------------------


def test_schema_sent_to_llm_hides_grounded_flag():
    assert "grounded" not in json.dumps(NoteExtraction.model_json_schema())


def test_extract_validates_and_flags_ungrounded_evidence():
    llm = FakeLLM(GOOD_REPLY)
    result = extract(NOTE, llm, note_id=1)
    dx = result.extraction.diagnoses
    assert result.attempts == 1
    assert dx[0].grounded is True
    assert dx[1].grounded is False  # "long history of diabetes" is not in the note
    assert result.grounding_rate == pytest.approx(3 / 4)
    assert "<note>" in llm.calls[0]["prompt"]  # note is delimited as data
    assert llm.calls[0]["json_schema"] is not None


def test_extract_retries_once_with_the_validation_error():
    bad = json.dumps({"diagnoses": [{"name": "x", "status": "maybe", "evidence": "x"}]})
    llm = FakeLLM([bad, GOOD_REPLY])
    result = extract(NOTE, llm)
    assert result.attempts == 2
    assert "could not be parsed" in llm.calls[1]["prompt"]
    assert result.extraction is not None


def test_extract_gives_up_after_two_invalid_replies():
    result = extract(NOTE, FakeLLM("not json"))
    assert result.extraction is None
    assert result.error


def test_grounding_tolerates_punctuation_and_case_but_not_invention():
    assert is_grounded("hypertension poorly controlled", NOTE)
    assert is_grounded("Increase Lisinopril to 20mg p.o.", NOTE)  # "20mg" vs "20 mg" is fine
    assert not is_grounded("metformin 500 mg twice daily", NOTE)
    assert not is_grounded("", NOTE)


# --- Gold labels -----------------------------------------------------------------------


def write_gold(folder, note_id, **fields):
    (folder / "gold").mkdir(parents=True, exist_ok=True)
    data = {"note_id": note_id, "split": "dev", "status": "done", **fields}
    (folder / "gold" / f"{note_id}.yaml").write_text(json.dumps(data))  # JSON is valid YAML


def test_template_is_valid_yaml_for_the_schema(tmp_path):
    (tmp_path / "gold").mkdir()
    (tmp_path / "gold" / "7.yaml").write_text(TEMPLATE.format(note_id=7, split="test"))
    notes, errors = load_gold(tmp_path, done_only=False)
    assert not errors
    assert notes[0].status == "todo"


def test_load_gold_reports_invalid_files_and_skips_todo(tmp_path):
    write_gold(tmp_path, 1, diagnoses=[{"name": "x", "status": "current"}])
    write_gold(tmp_path, 2, diagnoses=[{"name": "x", "status": "sort of"}])  # invalid status
    write_gold(tmp_path, 3, status="todo")
    notes, errors = load_gold(tmp_path)
    assert [n.note_id for n in notes] == [1]
    assert list(errors) == ["2.yaml"]


def test_choose_notes_gives_50_with_10_dev():
    rows = [
        {"note_id": i, "label_clean": f"c{i % 13}", "n_words": 300, "text": "t", "sample_name": "s"}
        for i in range(13 * 6)
    ]
    picked = choose_notes(pd.DataFrame(rows), seed=0)
    assert len(picked) == 50
    assert (picked["gold_split"] == "dev").sum() == 10
    assert picked["note_id"].is_unique


# --- Scoring ---------------------------------------------------------------------------


def test_normalize_expands_abbreviations():
    assert normalize("HTN") == "hypertension"
    assert normalize("p.o.") == "oral"


def test_matching_lenient_vs_strict_and_one_to_one():
    pred = [
        Diagnosis(name="acute appendicitis", status="current"),
        Diagnosis(name="HTN", status="history"),
    ]
    gold = [
        Diagnosis(name="appendicitis", status="current"),
        Diagnosis(name="hypertension", status="current"),
    ]
    assert sorted(match_items(pred, gold, "diagnoses", strict=False)) == [(0, 0), (1, 1)]
    assert match_items(pred, gold, "diagnoses", strict=True) == [(1, 1)]  # via HTN expansion
    # one prediction cannot match two gold items
    dup_gold = [Diagnosis(name="appendicitis", status="current")] * 2
    assert len(match_items(pred[:1], dup_gold, "diagnoses", strict=False)) == 1


def test_score_counts_tp_fp_fn_and_attributes():
    result = extract(NOTE, FakeLLM(GOOD_REPLY), note_id=1)
    gold = GoldNote(
        note_id=1,
        split="dev",
        status="done",
        diagnoses=[
            Diagnosis(name="hypertension", status="current"),
            Diagnosis(name="sleep apnea", status="suspected"),
        ],
        medications=[Medication(name="lisinopril", dose="20 mg", route="oral", frequency="daily")],
    )
    m = score({1: result}, [gold])
    dx = m["lenient"]["diagnoses"]
    assert (dx["tp"], dx["fp"], dx["fn"]) == (1, 1, 1)  # diabetes = FP, sleep apnea = FN
    assert m["lenient"]["follow_up"]["fp"] == 1  # gold has no follow-up
    assert m["attribute_agreement"]["medications.route"] == 1.0  # p.o. == oral
    assert m["false_positives_ungrounded"] == "1/2"  # diabetes was ungrounded
    assert m["schema_failures"] == 0


def test_schema_failure_counts_as_all_missed():
    failed = ExtractionResult(
        note_id=1, model="fake", prompt_version="v1", extraction=None, error="bad", attempts=2
    )
    gold = GoldNote(
        note_id=1, split="dev", status="done", diagnoses=[Diagnosis(name="x", status="current")]
    )
    m = score({1: failed}, [gold])
    assert m["lenient"]["diagnoses"]["fn"] == 1
    assert m["schema_failures"] == 1


# --- Live (real API) -------------------------------------------------------------------


@pytest.mark.live
def test_gemini_extracts_a_short_note():
    result = extract(NOTE, get_llm(use_cache=False))
    assert result.extraction is not None
    names = [d.name.lower() for d in result.extraction.diagnoses]
    assert any("hypertension" in n for n in names)
    assert result.grounding_rate is not None and result.grounding_rate >= 0.75


def test_gemini_client_fails_fast_when_daily_quota_is_exhausted(monkeypatch):
    from google.genai import errors

    from cna.llm.gemini import GeminiClient, QuotaExhaustedError

    calls = []

    def fake_generate_content(**kwargs):
        calls.append(kwargs)
        body = {"error": {"code": 429, "message": "quota", "details": [{"retryDelay": "70319s"}]}}
        raise errors.ClientError(429, body)

    client = GeminiClient(api_key="test-not-a-real-key", model_name="gemini-test")
    monkeypatch.setattr(client.client.models, "generate_content", fake_generate_content)
    with pytest.raises(QuotaExhaustedError, match="retry in ~19.5 h"):
        client.generate("p", "s")
    assert len(calls) == 1  # no pointless retries


def test_factory_builds_ollama_client_without_network():
    from cna.llm.ollama_client import OllamaClient

    llm = get_llm(Settings(_env_file=None, llm_provider="ollama"), use_cache=False)
    assert isinstance(llm, OllamaClient)
    assert llm.model_name == "ollama/qwen3:8b"


def test_ollama_client_sends_schema_and_returns_content(monkeypatch):
    from types import SimpleNamespace

    from cna.llm.ollama_client import OllamaClient

    sent = {}

    def fake_chat(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))

    llm = OllamaClient("http://localhost:1", "test-model")
    monkeypatch.setattr(llm.client, "chat", fake_chat)
    assert llm.generate("prompt", "system", json_schema={"type": "object"}) == '{"ok": true}'
    assert sent["format"] == {"type": "object"}
    assert sent["messages"][0] == {"role": "system", "content": "system"}
    assert sent["options"]["num_ctx"] >= 8192  # long notes must not be truncated
