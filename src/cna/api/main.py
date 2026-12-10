"""FastAPI service: classify, extract and ask.

Models load once at startup (in `lifespan`), not per request. Anything that is missing
(e.g. no index built yet, or no LLM configured) is reported by /health and its endpoint
returns 503, instead of the whole service failing to start.

`create_app(loader=...)` lets tests swap in fake models and a FakeLLM, so API tests run
in a second with no network.

Privacy: request bodies are never logged. The JSONL log gets numbers, labels and IDs only
(see monitoring.py). The LLM is used without the disk cache here, so model replies that
quote a patient's note are not written to the server's disk.

Run: make api  ->  http://127.0.0.1:8000/docs
"""

import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from cna.api.monitoring import log_request
from cna.config import Settings, get_settings
from cna.extract.extractor import ExtractionResult, extract
from cna.extract.prompts import PROMPT_VERSION as EXTRACT_PROMPT_VERSION
from cna.fhir.mapping import to_bundle
from cna.retrieval.rag import PROMPT_VERSION as RAG_PROMPT_VERSION
from cna.retrieval.rag import answer_question

MAX_NOTE_CHARS = 30_000  # the longest MTSamples note is ~20k characters
LOGGED_ENDPOINTS = {"/classify", "/extract", "/ask"}


@dataclass
class Services:
    """Everything loaded at startup. None/empty means 'not available'."""

    classifiers: dict = field(default_factory=dict)  # "baseline"/"distilbert" -> .predict()
    retriever: object | None = None
    llm: object | None = None
    versions: dict = field(default_factory=dict)  # name -> version string, for /health + logs
    problems: dict = field(default_factory=dict)  # name -> why it could not load


def load_services(settings: Settings) -> Services:
    from cna.classify.predict import BaselineClassifier, DistilBertClassifier

    services = Services()
    baseline = settings.models_dir / "tfidf_lr_clean.joblib"
    distilbert = settings.models_dir / "distilbert_clean"
    if baseline.exists():
        services.classifiers["baseline"] = BaselineClassifier(baseline)
        services.versions["baseline"] = "tfidf_lr_clean"
    else:
        services.problems["baseline"] = "run `make baseline`"
    if distilbert.exists():
        services.classifiers["distilbert"] = DistilBertClassifier(distilbert)
        services.versions["distilbert"] = "distilbert_clean"
    else:
        services.problems["distilbert"] = "run `make train-transformer`"

    try:
        from cna.retrieval.index import Retriever

        services.retriever = Retriever.load(settings)
        services.versions["retriever"] = f"hybrid+{settings.embedding_model}"
    except FileNotFoundError as exc:
        services.problems["retriever"] = str(exc)

    try:
        from cna.llm.factory import get_llm

        services.llm = get_llm(settings, use_cache=False)
        services.versions["llm"] = services.llm.model_name
    except (RuntimeError, ValueError) as exc:
        services.problems["llm"] = str(exc)
    return services


# --- request / response models (these also drive the /docs page) ---


class ClassifyRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_NOTE_CHARS)
    model: Literal["baseline", "distilbert"] = "baseline"


class LabelProbability(BaseModel):
    label: str
    probability: float


class ClassifyResponse(BaseModel):
    label: str
    top_k: list[LabelProbability]
    model: str


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_NOTE_CHARS)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=5, ge=1, le=10)
    method: Literal["bm25", "dense", "hybrid"] = "hybrid"


class AskResponse(BaseModel):
    answer: str
    found: bool
    cited: list[int]
    invalid_citations: list[int]
    sources: list[dict]


def create_app(
    loader: Callable[[Settings], Services] = load_services,
    log_path: Path | None = None,
) -> FastAPI:
    settings = get_settings()
    log_file = log_path or settings.logs_dir / "requests.jsonl"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = loader(settings)
        yield

    app = FastAPI(
        title="Clinical Note Assistant",
        description="Research demo on de-identified MTSamples notes. Not for clinical use.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        """Time every request and log metadata only (never the body)."""
        request.state.log = {}
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            if request.url.path in LOGGED_ENDPOINTS:
                log_request(
                    log_file,
                    {
                        "endpoint": request.url.path,
                        "status_code": status_code,
                        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                    }
                    | request.state.log,
                )

    def services(request: Request) -> Services:
        return request.app.state.services

    @app.get("/health")
    def health(request: Request) -> dict:
        s = services(request)
        return {
            "status": "ok",
            "classifiers": sorted(s.classifiers),
            "retriever": s.retriever is not None,
            "llm": s.versions.get("llm"),
            "versions": s.versions,
            "problems": s.problems,
        }

    @app.post("/classify")
    def classify(body: ClassifyRequest, request: Request) -> ClassifyResponse:
        s = services(request)
        if body.model not in s.classifiers:
            raise HTTPException(
                503, f"Model {body.model!r} not loaded: {s.problems.get(body.model)}"
            )
        top = s.classifiers[body.model].predict(body.text, top_k=3)
        request.state.log |= {
            "input_chars": len(body.text),
            "model": body.model,
            "model_version": s.versions[body.model],
            "predicted_label": top[0][0],
            "top_probability": top[0][1],
        }
        return ClassifyResponse(
            label=top[0][0],
            top_k=[LabelProbability(label=label, probability=p) for label, p in top],
            model=s.versions[body.model],
        )

    @app.post("/extract", response_model=None)
    def extract_fields(
        body: ExtractRequest, request: Request, format: Literal["json", "fhir"] = "json"
    ) -> ExtractionResult | dict:
        """`?format=fhir` returns a FHIR R4B Bundle (Condition + MedicationStatement)."""
        s = services(request)
        if s.llm is None:
            raise HTTPException(503, f"No LLM configured: {s.problems.get('llm')}")
        result = extract(body.text, s.llm)
        items = (
            0
            if result.extraction is None
            else sum(
                len(getattr(result.extraction, f)) for f in type(result.extraction).model_fields
            )
        )
        request.state.log |= {
            "input_chars": len(body.text),
            "model": s.llm.model_name,
            "model_version": f"extract-{EXTRACT_PROMPT_VERSION}",
            "grounding_rate": result.grounding_rate,
            "n_items": items,
            "attempts": result.attempts,
        }
        if result.extraction is None:
            raise HTTPException(502, "The LLM did not return valid structured output.")
        if format == "fhir":
            return to_bundle(result.extraction)
        return result

    @app.post("/ask")
    def ask(body: AskRequest, request: Request) -> AskResponse:
        s = services(request)
        if s.retriever is None or s.llm is None:
            missing = "retriever" if s.retriever is None else "llm"
            raise HTTPException(503, f"Q&A unavailable: {s.problems.get(missing)}")
        result = answer_question(body.question, s.retriever, s.llm, k=body.k, method=body.method)
        request.state.log |= {
            "input_chars": len(body.question),
            "model": s.llm.model_name,
            "model_version": f"rag-{RAG_PROMPT_VERSION}-{body.method}",
            "found": result.found,
            "n_citations": len(result.cited),
            "n_invalid_citations": len(result.invalid_citations),
        }
        return AskResponse(**result.model_dump(include=set(AskResponse.model_fields)))

    return app


app = create_app()
