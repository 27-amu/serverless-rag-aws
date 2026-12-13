import numpy as np
import pytest

from app.analytics import summarize
from app.chunking import chunk_text
from app.llm import FakeProvider
from app.storage import LocalStorage
from app.vector_index import VectorIndex


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} talks about cloud costs." for i in range(200))
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)
    # consecutive chunks overlap
    assert chunks[0][-20:].split()[-1] in chunks[1]


def test_chunk_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, overlap=100)


def test_empty_text_gives_no_chunks():
    assert chunk_text("   \n\n  ") == []


def test_index_search_upsert_and_persist(tmp_path):
    p = FakeProvider()
    idx = VectorIndex()
    idx.upsert_document("leave.md", ["annual leave is 24 days", "sick leave needs a certificate"],
                        p.embed(["annual leave is 24 days", "sick leave needs a certificate"]))
    idx.upsert_document("aws.md", ["tag every aws resource with cost center"],
                        p.embed(["tag every aws resource with cost center"]))
    hit = idx.search(p.embed(["how many days of annual leave"])[0], k=1)[0]
    assert hit.doc_id == "leave.md" and hit.chunk_id == 0

    # re-ingesting a document replaces its chunks instead of duplicating them
    idx.upsert_document("leave.md", ["leave was updated"], p.embed(["leave was updated"]))
    assert idx.documents() == {"leave.md": 1, "aws.md": 1}

    storage = LocalStorage(str(tmp_path))
    idx.save(storage, "index/")
    loaded = VectorIndex.load(storage, "index/")
    assert loaded.documents() == idx.documents()
    assert np.allclose(loaded.vectors, idx.vectors)


def test_remove_last_document_empties_index():
    p = FakeProvider()
    idx = VectorIndex()
    idx.upsert_document("a", ["x"], p.embed(["x"]))
    assert idx.remove_document("a") == 1
    assert len(idx) == 0 and idx.search(p.embed(["x"])[0]) == []


def test_summary_metrics():
    events = [
        {"question": "Leave days?", "latency_ms": 100, "top_score": 0.8, "answered": True, "sources": ["leave.md"]},
        {"question": "leave days", "latency_ms": 300, "top_score": 0.7, "answered": True, "sources": ["leave.md"]},
        {"question": "Office wifi password?", "latency_ms": 50, "top_score": 0.1, "answered": False, "sources": []},
    ]
    s = summarize(events, min_score=0.25)
    assert s["total_queries"] == 3
    assert s["top_questions"][0] == ("leave days", 2)
    assert s["content_gaps"] == [("office wifi password", 1)]
    assert s["retrieval"]["unanswered_rate"] == round(1 / 3, 3)
