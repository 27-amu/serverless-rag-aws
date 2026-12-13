"""Retrieval-augmented answering: retrieve -> filter -> prompt -> generate -> log."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.analytics import AnalyticsSink, build_event
from app.config import Settings
from app.llm import Provider
from app.vector_index import SearchHit, VectorIndex

SYSTEM_PROMPT = (
    "You are a precise assistant answering questions about a company's documents. "
    "Use ONLY the numbered context passages. Cite passages like [1] or [2]. "
    "If the answer is not in the context, say you could not find it in the documents."
)

NO_ANSWER = "I could not find this in the indexed documents."


@dataclass
class Answer:
    answer: str
    sources: list[dict] = field(default_factory=list)
    latency_ms: float = 0.0
    answered: bool = True


def build_prompt(question: str, hits: list[SearchHit]) -> str:
    context = "\n\n".join(f"[{i}] (source: {h.doc_id})\n{h.text}" for i, h in enumerate(hits, start=1))
    return f"Question: {question}\n\nContext:\n{context}"


def answer_question(
    question: str,
    index: VectorIndex,
    provider: Provider,
    sink: AnalyticsSink,
    settings: Settings,
    top_k: int | None = None,
) -> Answer:
    t0 = time.perf_counter()
    q_vec = provider.embed([question])[0]
    hits = index.search(q_vec, k=top_k or settings.top_k)
    t_retrieval = time.perf_counter()

    relevant = [h for h in hits if h.score >= settings.min_score]
    if relevant:
        text = provider.generate(SYSTEM_PROMPT, build_prompt(question, relevant))
        answered = True
    else:
        text, answered = NO_ANSWER, False  # skip the LLM call entirely: cheaper and no hallucination
    t_end = time.perf_counter()

    result = Answer(
        answer=text,
        sources=[
            {"ref": i, "document": h.doc_id, "chunk": h.chunk_id, "score": round(h.score, 3)}
            for i, h in enumerate(relevant, start=1)
        ],
        latency_ms=round((t_end - t0) * 1000, 1),
        answered=answered,
    )
    sink.record(
        build_event(
            question,
            latency_ms=result.latency_ms,
            retrieval_ms=round((t_retrieval - t0) * 1000, 1),
            generation_ms=round((t_end - t_retrieval) * 1000, 1),
            top_score=round(hits[0].score, 4) if hits else 0.0,
            n_sources=len(relevant),
            answered=answered,
            sources=sorted({h.doc_id for h in relevant}),
        )
    )
    return result
