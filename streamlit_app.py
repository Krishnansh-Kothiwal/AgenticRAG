
"""Streamlit UI for Gemini hybrid agentic RAG."""

import asyncio
import os

import streamlit as st

st.set_page_config(
    page_title="Gemini Agentic RAG",
    page_icon="🔎",
    layout="wide",
)

from rag.baseline import run_baseline
from rag.config import Settings
from rag.llm import Gemini
from rag.models import Embedder, Reranker
from rag.pipeline import Pipeline
from rag.retrieval import Retriever
from rag.store import Index


st.title("Gemini Hybrid Agentic RAG")
st.caption("Evidence-verified Q&A over local Markdown notes")


@st.cache_resource(show_spinner="Loading embedding and reranker models...")
def load_retriever(notes_dir=None):
    settings = Settings.from_env()

    if notes_dir:
        settings.notes_dir = settings.notes_dir.__class__(
            notes_dir
        ).resolve()

    settings.__post_init__()

    embedder = Embedder(
        settings.embedding_model,
        settings.device,
    )

    index = Index(settings, embedder)

    if not (settings.index_dir / "manifest.json").exists():
        index.ingest(rebuild=False)

    index.load()

    reranker = Reranker(
        settings.reranker_model,
        settings.device,
    )

    return settings, Retriever(index, reranker)


# Read the API key without requiring secrets.toml to exist.
default_key = os.environ.get("GEMINI_API_KEY", "")

if not default_key:
    try:
        default_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        default_key = ""

with st.sidebar:
    st.header("Configuration")

    api_key = st.text_input(
        "Gemini API Key",
        value=default_key,
        type="password",
    )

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
    if not api_key:
        st.error("Please provide your Gemini API key in the sidebar.")
        st.stop()

    os.environ["GEMINI_API_KEY"] = api_key

    try:
        with st.spinner("Loading retrieval system..."):
            settings, retriever = load_retriever()

        brain = Gemini(settings)

        with st.spinner("Retrieving evidence and verifying claims..."):
            if mode == "grep":
                answer = asyncio.run(
                    run_baseline(question, settings, brain)
                )
            else:
                answer = asyncio.run(
                    Pipeline(
                        settings,
                        retriever,
                        brain,
                    ).run(
                        question,
                        mode=mode,
                    )
                )

        st.subheader(f"Status: `{answer.status}`")

        by_id = {p.id: p for p in answer.evidence}

        if answer.claims:
            for claim in answer.claims:
                st.markdown(f"- {claim.text}")

                for citation in claim.citations:
                    passage = by_id[citation.evidence_id]

                    st.caption(
                        f"Source: `{passage.file}:"
                        f"{citation.start_line}-{citation.end_line}`"
                    )

                    st.info(f"> {citation.quote}")

        if answer.missing:
            st.warning(
                "Unresolved:\n"
                + "\n".join(f"- {item}" for item in answer.missing)
            )

        if answer.error:
            st.error(answer.error)

        with st.expander("Usage"):
            st.json(answer.usage)

    except Exception as exc:
        st.exception(exc)
