"""
api.py - the RAG pipeline as a web service (FastAPI).

Run:
    uv run uvicorn api:app --reload --port 8000
Then open http://localhost:8000/docs to try every endpoint in the browser.

Endpoints:
    GET  /health        is the service up, and is the index loaded?
    POST /ask           question in -> full answer with citations out (JSON)
    POST /ask/stream    same, but the answer arrives word by word (Server-Sent Events)
    POST /ingest        rebuild the index from data/docs (needs the X-Admin-Key header)
"""

import json
import logging
import secrets
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from pipeline import RAGPipeline, configure_logging, run_ingest
from settings import get_settings

logger = logging.getLogger("api")


# ================================================================ 1. request and response shapes

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000,
                          examples=["How many sick days do I get?"])

    @field_validator("question")
    @classmethod
    def not_blank(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class SourceOut(BaseModel):
    number: int
    source: str
    page: int
    title: str
    section: str
    status: str
    text: str


class UsageOut(BaseModel):
    input_tokens: int
    output_tokens: int
    cost_usd: float


class TimingOut(BaseModel):
    retrieval_ms: float
    generation_ms: float


class AskResponse(BaseModel):
    answer: str
    is_refusal: bool
    citations: list[SourceOut]          # sources the answer actually cites
    sources: list[SourceOut]            # every source the model was given
    invalid_citations: list[int]
    model: str
    usage: UsageOut
    timing: TimingOut


def to_response(answer):
    """Turn the pipeline's Answer into the JSON shape above."""
    def source_out(s):
        c = s.chunk
        return SourceOut(number=s.number, source=c.source, page=c.page, title=c.title,
                         section=c.section, status=c.status, text=c.text)

    return AskResponse(
        answer=answer.text,
        is_refusal=answer.is_refusal,
        citations=[source_out(s) for s in answer.citations],
        sources=[source_out(s) for s in answer.sources],
        invalid_citations=answer.invalid_citations,
        model=answer.model,
        usage=UsageOut(input_tokens=answer.input_tokens, output_tokens=answer.output_tokens,
                       cost_usd=round(answer.cost_usd, 6)),
        timing=TimingOut(retrieval_ms=round(answer.retrieval_ms, 1),
                         generation_ms=round(answer.latency_ms, 1)),
    )


# ================================================================ 2. startup: load the pipeline once

state = {"pipeline": None, "load_error": None}
ingest_lock = threading.Lock()          # only one /ingest at a time


@asynccontextmanager
async def lifespan(app):
    """Runs once when the server starts (before `yield`) and once when it stops (after)."""
    configure_logging()
    try:
        state["pipeline"] = RAGPipeline()
    except FileNotFoundError as error:
        # Start anyway, so /health can explain the problem and /ingest can fix it
        state["load_error"] = str(error)
        logger.warning("Started without an index: %s", error)
    yield
    logger.info("Shutting down")


app = FastAPI(title="Ask the Docs", version="1.0.0", lifespan=lifespan,
              description="Question answering over NimbusCloud's internal documents, with citations.")


def get_ready_pipeline():
    """A dependency: endpoints that need the pipeline get it here, or a clear 503 error."""
    if state["pipeline"] is None:
        raise HTTPException(status_code=503,
                            detail="No index loaded. Run ingest first (POST /ingest or `python ingest.py`).")
    return state["pipeline"]


# ================================================================ 3. a log line + request id for every call

@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    logger.info("%s %s -> %d (%.0f ms) id=%s", request.method, request.url.path,
                response.status_code, (time.perf_counter() - started) * 1000, request_id)
    return response


# ================================================================ 4. the endpoints

@app.get("/health")
def health():
    pipeline = state["pipeline"]
    if pipeline is None:
        raise HTTPException(status_code=503, detail=state["load_error"] or "Index not loaded")
    settings = get_settings()
    return {
        "status": "ok",
        "chunks": len(pipeline.store),
        "index_type": pipeline.store.index_type,
        "embedding_model": settings.embedding_model,
        "llm_model": settings.llm_model,
    }


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, pipeline: RAGPipeline = Depends(get_ready_pipeline)):
    try:
        answer = pipeline.ask(body.question)
    except Exception:
        logger.exception("Failed to answer")
        raise HTTPException(status_code=502, detail="The answer service failed. Please try again.")
    return to_response(answer)


def sse(event, data):
    """Format one Server-Sent Event: an event name line, a data line, then a blank line."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/ask/stream")
def ask_stream(body: AskRequest, pipeline: RAGPipeline = Depends(get_ready_pipeline)):
    """
    Streams events:
        event: token   data: {"text": "You get"}          (many)
        event: done    data: { ...same JSON as /ask... }  (one, at the end)
        event: error   data: {"detail": "..."}            (only if something fails)
    """
    def events():
        try:
            for event in pipeline.stream(body.question):
                if event["type"] == "token":
                    yield sse("token", {"text": event["text"]})
                else:
                    yield sse("done", to_response(event["answer"]).model_dump())
        except Exception:
            # The response has already started (status 200 was sent), so we can't
            # change the status code any more - we send an error event instead.
            logger.exception("Failed while streaming an answer")
            yield sse("error", {"detail": "The answer service failed. Please try again."})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def require_admin(x_admin_key: str | None = Header(default=None)):
    """A dependency: checks the X-Admin-Key header against ADMIN_API_KEY."""
    expected = get_settings().admin_api_key
    if expected is None:
        raise HTTPException(status_code=403, detail="Ingest via the API is disabled (ADMIN_API_KEY not set).")
    # compare_digest takes the same time whether the first or last character is wrong,
    # so an attacker can't guess the key one character at a time by measuring response times
    if not x_admin_key or not secrets.compare_digest(x_admin_key, expected.get_secret_value()):
        raise HTTPException(status_code=401, detail="Missing or wrong X-Admin-Key header.")


@app.post("/ingest", dependencies=[Depends(require_admin)])
def ingest():
    if not ingest_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="An ingest is already running.")
    try:
        summary = run_ingest()
        if state["pipeline"] is None:
            state["pipeline"] = RAGPipeline()      # first index ever: create the pipeline
            state["load_error"] = None
        else:
            state["pipeline"].reload()             # swap in the new index without restarting
        return {"status": "ok", **summary}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    finally:
        ingest_lock.release()                      # always release, even after an error