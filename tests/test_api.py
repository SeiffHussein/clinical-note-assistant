"""API and monitoring tests: fake models + FakeLLM, no network, no trained files needed."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from cna.api.main import Services, create_app
from cna.api.monitoring import log_request, read_log, summarize, total_variation
from cna.llm.fake import FakeLLM
from cna.retrieval.index import Retriever

# A marker that must never show up in the request log.
SECRET = "ZEBRA-7731"
NOTE = f"Patient {SECRET} has hypertension. Lisinopril 10 mg daily. Return in 2 weeks."

GOOD_EXTRACTION = json.dumps(
    {
        "diagnoses": [
            {"name": "hypertension", "status": "current", "evidence": "has hypertension"}
        ],
        "medications": [
            {
                "name": "lisinopril",
                "dose": "10 mg",
                "route": None,
                "frequency": "daily",
                "evidence": "Lisinopril 10 mg daily",
            }
        ],
        "procedures": [],
        "follow_up": [
            {"instruction": "return visit", "timeframe": "2 weeks", "evidence": "invented quote"}
        ],
    }
)


class FakeClassifier:
    def predict(self, text: str, top_k: int = 3):
        return [("Cardiovascular / Pulmonary", 0.7), ("Neurology", 0.2), ("Urology", 0.1)][:top_k]


def fake_embed(text: str) -> np.ndarray:
    vec = np.array([text.lower().count(w) for w in ["knee", "heart"]], dtype=float) + 1e-6
    return vec / np.linalg.norm(vec)


def fake_retriever() -> Retriever:
    chunks = pd.DataFrame(
        {
            "note_id": [10, 20],
            "chunk_no": [0, 0],
            "specialty": ["Orthopedic", "Cardiovascular / Pulmonary"],
            "text": ["total knee arthroplasty", "heart catheterization"],
        }
    )
    return Retriever(chunks, np.stack([fake_embed(t) for t in chunks["text"]]), fake_embed)


def make_client(tmp_path, llm=None, retriever=None, classifiers=None):
    services = Services(
        classifiers={"baseline": FakeClassifier()} if classifiers is None else classifiers,
        retriever=retriever,
        llm=llm,
        versions={"baseline": "tfidf_lr_clean"} | ({"llm": llm.model_name} if llm else {}),
        problems={"distilbert": "run `make train-transformer`"},
    )
    app = create_app(loader=lambda settings: services, log_path=tmp_path / "requests.jsonl")
    return TestClient(app)


def log_lines(tmp_path) -> list[dict]:
    path = tmp_path / "requests.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_health_reports_what_is_loaded(tmp_path):
    with make_client(tmp_path) as client:
        body = client.get("/health").json()
    assert body["classifiers"] == ["baseline"]
    assert body["retriever"] is False
    assert "distilbert" in body["problems"]
    assert log_lines(tmp_path) == []  # /health is not logged


def test_classify_returns_top3_and_logs_metadata_only(tmp_path):
    with make_client(tmp_path) as client:
        response = client.post("/classify", json={"text": NOTE})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "Cardiovascular / Pulmonary"
    assert [p["label"] for p in body["top_k"]] == [
        "Cardiovascular / Pulmonary",
        "Neurology",
        "Urology",
    ]
    (line,) = log_lines(tmp_path)
    assert line["endpoint"] == "/classify" and line["status_code"] == 200
    assert line["predicted_label"] == "Cardiovascular / Pulmonary"
    assert line["input_chars"] == len(NOTE)
    assert line["latency_ms"] >= 0


def test_missing_model_is_503_and_still_logged(tmp_path):
    with make_client(tmp_path) as client:
        response = client.post("/classify", json={"text": NOTE, "model": "distilbert"})
    assert response.status_code == 503
    assert "make train-transformer" in response.json()["detail"]
    assert log_lines(tmp_path)[0]["status_code"] == 503


@pytest.mark.parametrize(
    "payload", [{"text": ""}, {"text": "x", "model": "gpt"}, {"text": "x" * 30_001}, {}]
)
def test_bad_input_is_rejected(tmp_path, payload):
    with make_client(tmp_path) as client:
        assert client.post("/classify", json=payload).status_code == 422


def test_extract_marks_ungrounded_items(tmp_path):
    with make_client(tmp_path, llm=FakeLLM(GOOD_EXTRACTION)) as client:
        response = client.post("/extract", json={"text": NOTE})
    assert response.status_code == 200
    body = response.json()
    assert body["extraction"]["medications"][0]["grounded"] is True
    assert body["extraction"]["follow_up"][0]["grounded"] is False  # "invented quote"
    line = log_lines(tmp_path)[0]
    assert line["n_items"] == 3
    assert line["grounding_rate"] == pytest.approx(2 / 3)


def test_extract_invalid_llm_output_is_502(tmp_path):
    with make_client(tmp_path, llm=FakeLLM("not json")) as client:
        response = client.post("/extract", json={"text": NOTE})
    assert response.status_code == 502
    assert log_lines(tmp_path)[0]["attempts"] == 2


def test_extract_without_llm_is_503(tmp_path):
    with make_client(tmp_path) as client:
        assert client.post("/extract", json={"text": NOTE}).status_code == 503


def test_ask_returns_valid_citations_only(tmp_path):
    llm = FakeLLM("Knee replaced [note:10]. Also [note:999].")
    with make_client(tmp_path, llm=llm, retriever=fake_retriever()) as client:
        response = client.post("/ask", json={"question": "knee arthroplasty", "k": 2})
    body = response.json()
    assert response.status_code == 200
    assert body["found"] and body["cited"] == [10]
    assert body["invalid_citations"] == [999]
    assert "999" not in body["answer"]
    assert {s["note_id"] for s in body["sources"]} == {10, 20}
    line = log_lines(tmp_path)[0]
    assert line["n_citations"] == 1 and line["n_invalid_citations"] == 1


def test_ask_without_index_is_503(tmp_path):
    with make_client(tmp_path, llm=FakeLLM("x")) as client:
        assert client.post("/ask", json={"question": "anything?"}).status_code == 503


def test_note_text_never_reaches_the_log(tmp_path):
    llm = FakeLLM(GOOD_EXTRACTION)
    with make_client(tmp_path, llm=llm, retriever=fake_retriever()) as client:
        client.post("/classify", json={"text": NOTE})
        client.post("/extract", json={"text": NOTE})
        client.post("/ask", json={"question": f"knee {SECRET}?"})
    raw = (tmp_path / "requests.jsonl").read_text()
    assert len(raw.splitlines()) == 3
    assert SECRET not in raw
    assert "hypertension" not in raw and "Lisinopril" not in raw


# --- monitoring ---


def test_log_request_refuses_unexpected_fields(tmp_path):
    with pytest.raises(ValueError, match="text"):
        log_request(tmp_path / "log.jsonl", {"endpoint": "/classify", "text": "a note"})


def test_total_variation():
    p = pd.Series({"a": 0.5, "b": 0.5})
    assert total_variation(p, p) == 0
    assert total_variation(p, pd.Series({"c": 1.0})) == 1
    assert total_variation(p, pd.Series({"a": 1.0})) == pytest.approx(0.5)


def test_summarize(tmp_path):
    path = tmp_path / "log.jsonl"
    for i, label in enumerate(["Urology", "Urology", "Neurology", "Urology"]):
        log_request(
            path,
            {
                "endpoint": "/classify",
                "status_code": 200,
                "latency_ms": 10.0 * (i + 1),
                "predicted_label": label,
                "top_probability": 0.4 if i == 0 else 0.9,
            },
        )
    log_request(path, {"endpoint": "/classify", "status_code": 503, "latency_ms": 1.0})
    train = pd.Series({"Urology": 0.5, "Neurology": 0.5})
    summary = summarize(read_log(path), train)
    assert summary["requests"] == 5
    assert summary["endpoints"]["/classify"]["error_rate"] == 0.2
    assert summary["classify"]["predicted_distribution"] == {"Urology": 0.75, "Neurology": 0.25}
    assert summary["classify"]["drift_tvd_vs_train"] == 0.25
    assert summary["classify"]["low_confidence_rate"] == 0.25


def test_summarize_empty_log(tmp_path):
    assert summarize(read_log(tmp_path / "missing.jsonl")) == {"requests": 0}


def test_extract_as_fhir_bundle(tmp_path):
    from cna.fhir.mapping import validate

    with make_client(tmp_path, llm=FakeLLM(GOOD_EXTRACTION)) as client:
        response = client.post("/extract?format=fhir", json={"text": NOTE})
        bad = client.post("/extract?format=hl7", json={"text": NOTE})
    assert response.status_code == 200
    bundle = response.json()
    validate(bundle)
    kinds = [e["resource"]["resourceType"] for e in bundle["entry"]]
    assert kinds == ["Patient", "Condition", "MedicationStatement"]
    assert bad.status_code == 422
    assert log_lines(tmp_path)[0]["grounding_rate"] == pytest.approx(2 / 3)  # still monitored
