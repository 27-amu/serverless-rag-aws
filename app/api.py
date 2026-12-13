"""HTTP API (FastAPI). Runs behind API Gateway on Lambda via Mangum, or with uvicorn locally."""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query
from mangum import Mangum
from pydantic import BaseModel, Field

from app.analytics import get_sink, summarize, window_start
from app.config import get_settings
from app.llm import get_provider
from app.rag import answer_question
from app.storage import get_storage
from app.vector_index import CachedIndexLoader

app = FastAPI(title="Serverless RAG on AWS", version="1.0.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=10)


# Built once per Lambda container and reused across warm invocations.
@lru_cache
def deps():
    settings = get_settings()
    storage = get_storage(settings)
    return settings, CachedIndexLoader(storage, settings.index_prefix), get_provider(settings), get_sink(settings)


@app.get("/health")
def health():
    settings, loader, _, _ = deps()
    return {"status": "ok", "chunks_indexed": len(loader.get()), "provider": settings.llm_provider}


@app.post("/ask")
def ask(req: AskRequest):
    settings, loader, provider, sink = deps()
    index = loader.get()
    if len(index) == 0:
        raise HTTPException(status_code=409, detail="No documents indexed yet. Upload files first.")
    result = answer_question(req.question, index, provider, sink, settings, req.top_k)
    return result.__dict__


@app.get("/documents")
def documents():
    _, loader, _, _ = deps()
    docs = loader.get().documents()
    return {"documents": [{"document": d, "chunks": n} for d, n in sorted(docs.items())]}


@app.get("/analytics/summary")
def analytics_summary(hours: int = Query(default=24, ge=1, le=24 * 30)):
    settings, _, _, sink = deps()
    return {"window_hours": hours, **summarize(sink.since(window_start(hours)), settings.min_score)}


@app.get("/analytics/unanswered")
def unanswered(hours: int = Query(default=168, ge=1, le=24 * 30), limit: int = Query(default=20, le=100)):
    """Recent questions the knowledge base could not answer: a to-do list for content owners."""
    _, _, _, sink = deps()
    events = [e for e in sink.since(window_start(hours)) if not e.get("answered", True)]
    events.sort(key=lambda e: e["ts"], reverse=True)
    rows = [{"ts": e["ts"], "question": e["question"], "top_score": e["top_score"]} for e in events[:limit]]
    return {"questions": rows}


handler = Mangum(app, lifespan="off")
