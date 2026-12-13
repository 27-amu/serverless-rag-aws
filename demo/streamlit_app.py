"""Free hosted demo of the Serverless RAG pipeline (Streamlit Community Cloud).

The same code that runs in AWS Lambda (chunking, vector index, retrieval, threshold,
analytics) runs here with local storage, a local embedding model and Groq for answers.
Set GROQ_API_KEY in the app's secrets. Without it the app runs in an offline mode.
"""
from __future__ import annotations

import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ---- configuration: Streamlit secrets -> environment, local backends ----
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:  # no secrets file when running locally
    pass
os.environ.setdefault("LLM_PROVIDER", "groq" if os.environ.get("GROQ_API_KEY") else "fake")
os.environ.setdefault("STORAGE_BACKEND", "local")
os.environ.setdefault("ANALYTICS_BACKEND", "local")
os.environ.setdefault("LOCAL_DATA_DIR", "/tmp/serverless-rag-demo")

from app.analytics import get_sink, summarize, window_start  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.ingest import ingest_all  # noqa: E402
from app.llm import get_provider  # noqa: E402
from app.rag import answer_question  # noqa: E402
from app.storage import get_storage  # noqa: E402
from app.vector_index import VectorIndex  # noqa: E402

st.set_page_config(page_title="Serverless RAG demo", page_icon="📄", layout="wide")
settings = get_settings()
DOCS_DIR = Path(settings.local_data_dir) / settings.docs_prefix


@st.cache_resource(show_spinner="Loading the embedding model and indexing the sample documents...")
def boot():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "sample_docs").glob("*.md"):
        if not (DOCS_DIR / f.name).exists():
            shutil.copy(f, DOCS_DIR / f.name)
    provider = get_provider(settings)
    rebuild(provider)
    return provider


def rebuild(provider):
    ingest_all(settings, provider)  # reuse the loaded embedding model


provider = boot()
embed_kind = getattr(getattr(provider, "embedder", None), "kind", "hashing (offline)")
default_min = 0.55 if embed_kind == "fastembed" else 0.2

with st.sidebar:
    st.header("📄 Serverless RAG")
    st.caption("Same pipeline as the AWS version: S3 → Lambda ingest → vector index → Bedrock. "
               "Here: local storage, local embeddings, Groq LLM.")
    st.write(f"**LLM:** {settings.llm_provider} · **Embeddings:** {embed_kind}")
    if settings.llm_provider != "groq":
        st.warning("Offline mode: add `GROQ_API_KEY` in the app secrets for real AI answers.")
    min_score = st.slider("Relevance threshold", 0.0, 1.0, default_min, 0.05,
                          help="Chunks below this similarity are ignored. If none pass, the LLM is not called.")
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 8, 4)
    st.markdown("[Source code on GitHub](https://github.com/27-amu/serverless-rag-aws)")

storage = get_storage(settings)
index = VectorIndex.load(storage, settings.index_prefix)
sink = get_sink(settings)
run_settings = replace(settings, min_score=min_score)

tab_ask, tab_docs, tab_stats = st.tabs(["💬 Ask", "📚 Documents", "📈 Query analytics"])

with tab_ask:
    st.subheader("Ask a question about the documents")
    st.caption("Try: *How many days of annual leave can I carry over?* · *Who approves production AWS access?* · "
               "*What is the hotel limit in metro cities?* · or something the docs don't cover.")
    question = st.text_input("Question", placeholder="Type a question and press Enter")
    if question:
        with st.spinner("Retrieving and answering..."):
            try:
                res = answer_question(question, index, provider, sink, run_settings, top_k)
            except Exception as e:
                st.error(f"LLM call failed: {e}")
                st.stop()
        (st.success if res.answered else st.warning)(res.answer)
        st.caption(f"Latency {res.latency_ms:.0f} ms · {len(res.sources)} source chunk(s) used")
        if res.sources:
            st.dataframe(pd.DataFrame(res.sources), hide_index=True, width="stretch")

with tab_docs:
    docs = index.documents()
    st.dataframe(pd.DataFrame([{"document": d, "chunks": n} for d, n in sorted(docs.items())]),
                 hide_index=True, width="stretch")
    uploaded = st.file_uploader("Add your own document (PDF, Markdown or text)", type=["pdf", "md", "txt"])
    if uploaded and st.button("Index it"):
        (DOCS_DIR / uploaded.name).write_bytes(uploaded.getvalue())
        with st.spinner("Chunking and embedding..."):
            rebuild(provider)
        st.success(f"Indexed {uploaded.name}")
        st.rerun()
    st.caption("Uploads live only in this demo session's temporary storage.")

with tab_stats:
    s = summarize(sink.since(window_start(24 * 7)), min_score)
    if not s.get("total_queries"):
        st.info("No questions yet. Ask a few in the first tab.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Questions", s["total_queries"])
        c2.metric("p95 latency", f"{s['latency_ms']['p95']:.0f} ms")
        c3.metric("Avg top similarity", f"{s['retrieval']['avg_top_score']:.2f}")
        c4.metric("Unanswered", f"{100 * s['retrieval']['unanswered_rate']:.0f}%")
        left, right = st.columns(2)
        left.write("**Top questions**")
        left.dataframe(pd.DataFrame(s["top_questions"], columns=["question", "count"]), hide_index=True)
        right.write("**Content gaps** (questions the documents couldn't answer)")
        right.dataframe(pd.DataFrame(s["content_gaps"], columns=["question", "count"]), hide_index=True)
