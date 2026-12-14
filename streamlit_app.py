"""Streamlit UI for Gemini hybrid agentic RAG."""

import asyncio
import os

import streamlit as st

from rag.baseline import run_baseline
from rag.config import Settings
from rag.llm import Gemini
from rag.models import Embedder, Reranker
from rag.pipeline import run_ask
from rag.retrieval import Retriever
from rag.store import Index

st.set_page_config(page_title="Gemini Agentic RAG", page_icon="🔎", layout="wide")
st.title("Gemini Hybrid Agentic RAG")
st.caption("Evidence-verified Q&A over local Markdown notes")


@st.cache_resource(show_spinner="Loading embedding & reranker models and building index...")
def load_retriever(notes_dir: str | None = None):
    settings = Settings.from_env()
    if notes_dir:
        settings.notes_dir = settings.notes_dir.__class__(notes_dir).resolve()
    settings.__post_init__()
    embedder = Embedder(settings.embedding_model, settings.device)
    index = Index(settings, embedder)
    if not (settings.index_dir / "manifest.json").exists():
        index.ingest(rebuild=False)
    index.load()
    reranker = Reranker(settings.reranker_model, settings.device)
    return settings, Retriever(index, reranker)


with st.sidebar:
    st.header("Configuration")
    default_key = os.environ.get("GEMINI_API_KEY", "")
    try:
        if not default_key:
            default_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        pass
    api_key = st.text_input("Gemini API Key", value=default_key, type="password")
    mode = st.selectbox(
        "Retrieval Mode",
        options=["full", "rerank", "hybrid", "dense", "bm25", "grep"],
        index=0,
    )

question = st.text_input(
    "Ask a question about the notes",
    placeholder="Why does our nightly deploy job run at 03:47 UTC specifically?",
)

if st.button("Ask", type="primary", disabled=not question.strip()):
    if api_key:
        os.environ["GEMINI_API_KEY"] = api_key

    settings, retriever = load_retriever()
    if not settings.api_key:
        st.error("Please provide a `GEMINI_API_KEY` in the sidebar or Streamlit secrets.")
        st.stop()

    brain = Gemini(settings)
    with st.spinner("Retrieving evidence and verifying claims..."):
        if mode == "grep":
            answer = asyncio.run(run_baseline(question, settings, brain))
        else:
            answer = asyncio.run(run_ask(question, settings, retriever, brain, mode=mode))

    st.subheader(f"Status: `{answer.status}`")
    by_id = {p.id: p for p in answer.evidence}

    if answer.claims:
        for claim in answer.claims:
            st.markdown(f"- {claim.text}")
            for c in claim.citations:
                p = by_id[c.evidence_id]
                st.caption(f"Source: `{p.file}:{c.start_line}-{c.end_line}`")
                st.info(f"> {c.quote}")

    if answer.missing:
        st.warning("Unresolved:\n" + "\n".join(f"- {m}" for m in answer.missing))

    if answer.error:
        st.error(answer.error)

    with st.expander("Usage"):
        st.json(answer.usage)
