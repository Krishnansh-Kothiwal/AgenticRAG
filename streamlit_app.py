"""Streamlit UI for Agentic RAG v2 — credential-safe with full execution observability."""

from __future__ import annotations

import asyncio
import re
from dataclasses import replace
from pathlib import Path

import streamlit as st

from rag.baseline import run_baseline
from rag.config import Settings
from rag.credentials import CredentialError, redact_secrets, resolve_credentials
from rag.llm import MultiModelBrain
from rag.mcp import ExternalEvidenceStore, MCPManager, is_mcp_sdk_available
from rag.models import Embedder, Reranker
from rag.pipeline import Pipeline
from rag.providers.prism import PrismClient
from rag.retrieval import Retriever
from rag.routing import PolicyRouter
from rag.store import Index
from rag.tools import SourceFiles

st.set_page_config(
    page_title="Agentic RAG v2",
    page_icon="🔎",
    layout="wide",
)

_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,80}\.md$")

SOURCE_TYPE_BADGES = {
    "local": "Local Note",
    "mcp_fetch": "MCP Fetch (External)",
    "git_committed": "Git MCP (Committed)",
    "repo_working_tree": "Repo (Working Tree)",
    "calculation": "Python Calculation",
}


@st.cache_resource(show_spinner="Loading embedding and reranker models...")
def load_retriever(notes_dir: str | None = None, index_dir: str | None = None) -> Retriever:
    """Cache only secret-free local retrieval models and index. Never cache credentials."""
    base_settings = Settings.from_env(include_secrets=False)
    if notes_dir:
        base_settings.notes_dir = Path(notes_dir).resolve()
    if index_dir:
        base_settings.index_dir = Path(index_dir).resolve()
    base_settings.__post_init__()

    embedder = Embedder(base_settings.embedding_model, base_settings.device)
    index = Index(base_settings, embedder)
    if not (base_settings.index_dir / "manifest.json").exists():
        index.ingest(rebuild=False)
    index.load()
    reranker = Reranker(base_settings.reranker_model, base_settings.device)
    return Retriever(index, reranker)


def _read_streamlit_secrets() -> dict[str, object]:
    try:
        return dict(st.secrets)
    except Exception:
        return {}


def _scrub_for_display(obj, secrets: tuple[str, ...]):
    if isinstance(obj, str):
        return redact_secrets(obj, secrets)
    if isinstance(obj, dict):
        return {k: _scrub_for_display(v, secrets) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_for_display(v, secrets) for v in obj]
    return obj


def _parse_csv(text: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in text.split(",") if item.strip())


def _render_answer(answer, session_settings: Settings, secret_values: tuple[str, ...]) -> None:
    status_messages = {
        "answered": ("success", "Answered — all planned requirements verified against evidence."),
        "partial": ("warning", "Partial — some verified claims returned; gaps or conflicts remain."),
        "insufficient_evidence": (
            "warning",
            "Insufficient evidence — no claims passed verification.",
        ),
        "direct": (
            "info",
            "Direct answer (general knowledge) — NOT grounded in retrieved documents.",
        ),
        "error": ("error", "Execution error — provider, credential, index, or budget failure."),
    }
    level, headline = status_messages.get(answer.status, ("info", f"Status: {answer.status}"))
    getattr(st, level)(f"**{answer.status.upper()}**: {headline}")

    # Top-level metrics bar
    usage = answer.usage or {}
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Credential Mode", session_settings.credential_mode.upper())
    c2.metric("Strategy", (answer.strategy or "n/a").upper())
    c3.metric("Model Calls", usage.get("model_calls", usage.get("requests", 0)))
    c4.metric("Latency (s)", usage.get("elapsed_seconds", 0.0))
    c5.metric("Est. Cost (USD)", f"${usage.get('estimated_cost_usd', 0.0):.5f}")

    # Fallback indicator banner
    policy = answer.policy_decision or {}
    if policy.get("fallback_used"):
        st.warning(
            f"Fallback routing executed: primary router unavailable/low-confidence "
            f"(`{policy.get('fallback_reason')}`). Routed by `{policy.get('source')}`."
        )

    # Main answer content
    if answer.status == "direct" and answer.direct_answer:
        st.subheader("Direct Answer (Ungrounded)")
        st.markdown(_scrub_for_display(answer.direct_answer, secret_values))
    elif answer.claims:
        st.subheader("Verified Claims & Citations")
        by_id = {p.id: p for p in answer.evidence}
        for claim in answer.claims:
            st.markdown(f"- {_scrub_for_display(claim.text, secret_values)}")
            for citation in claim.citations:
                passage = by_id.get(citation.evidence_id)
                if passage is None:
                    continue
                badge = SOURCE_TYPE_BADGES.get(passage.source_type, passage.source_type)
                loc = passage.uri or passage.file
                st.caption(
                    f"[{badge}] `{loc}:{citation.start_line}-{citation.end_line}`"
                    + (f" via `{passage.server_name}/{passage.tool_name}`" if passage.tool_name else "")
                )
                st.info(f"> {_scrub_for_display(citation.quote, secret_values)}")
                if passage.kind == "calculation" and passage.derived_from:
                    inputs = [by_id[i].file for i in passage.derived_from if i in by_id]
                    st.caption("Calculation inputs: " + ", ".join(f"`{x}`" for x in inputs))

    if answer.missing:
        st.warning("Unresolved / Missing:\n" + "\n".join(f"- {item}" for item in answer.missing))

    if answer.error:
        st.error(_scrub_for_display(answer.error, secret_values))

    # Detailed collapsible observability traces
    st.divider()
    st.subheader("Execution Observability")

    with st.expander("1. Credential Mode, Active Models & Retrieval Policy", expanded=False):
        st.json(
            _scrub_for_display(
                {
                    "public_config": session_settings.public_summary(),
                    "model_routing": answer.model_info,
                    "policy_decision": answer.policy_decision,
                },
                secret_values,
            )
        )

    with st.expander("2. Planner Decisions & Subqueries", expanded=False):
        if answer.plan:
            for step in answer.plan.steps:
                deps = ", ".join(step.depends_on) if step.depends_on else "none"
                st.markdown(f"**{step.id}** (depends on: `{deps}`): {step.question}")
                st.caption("Required facts: " + "; ".join(step.required_facts))
        else:
            st.caption("No planning step executed (direct or single-step mode).")

    with st.expander("3. Retrieval Operations & Evidence", expanded=False):
        retrieval_events = [e for e in answer.trace if e.get("event") == "retrieval"]
        if retrieval_events:
            for ev in retrieval_events:
                st.markdown(
                    f"- Step `{ev.get('step')}` Round `{ev.get('round')}` | "
                    f"Mode `{ev.get('mode')}` | Hits: `{ev.get('hit_count')}` | "
                    f"Query: `{ev.get('query')}`"
                )
        else:
            st.caption("No vector/BM25 retrieval events recorded.")
        if answer.evidence:
            st.markdown("**Cited Evidence Passages**")
            for p in answer.evidence:
                badge = SOURCE_TYPE_BADGES.get(p.source_type, p.source_type)
                st.caption(
                    f"`{p.id[:12]}` | {badge} | `{p.file}:{p.start_line}-{p.end_line}` | "
                    f"hash `{p.document_hash[:12]}` | untrusted=`{p.untrusted}`"
                )

    with st.expander("4. Evidence Sufficiency & Corrective Retrieval", expanded=False):
        assess_events = [e for e in answer.trace if e.get("event") in {"assessment", "read", "grep", "stop", "blocked"}]
        if assess_events:
            for ev in assess_events:
                kind = ev.get("event")
                if kind == "assessment":
                    status = ev.get("status")
                    icon = "OK" if status == "sufficient" else "GAP" if status == "missing" else "CONFLICT"
                    st.markdown(
                        f"- [{icon}] Step `{ev.get('step')}` Round `{ev.get('round')}`: `{status}` "
                        f"| missing={ev.get('missing')} | conflicts={ev.get('conflicts')}"
                    )
                    if ev.get("proposed_queries"):
                        st.caption("Proposed corrective queries: " + "; ".join(ev["proposed_queries"]))
                else:
                    st.json(_scrub_for_display(ev, secret_values))
        else:
            st.caption("No assessment or corrective events recorded.")

    with st.expander("5. MCP Tool Calls", expanded=False):
        if answer.mcp_calls:
            for call in answer.mcp_calls:
                marker = "OK" if call.get("ok") else "FAILED"
                st.markdown(f"- [{marker}] `{call.get('server')}/{call.get('tool')}` — `{call.get('uri', '')}`")
                if not call.get("ok"):
                    st.caption(f"Error: {call.get('error_type')} — {call.get('reason', '')}")
        else:
            st.caption("No MCP tool calls executed.")

    with st.expander("6. Claim Verification & Rejected Claims", expanded=False):
        ver_events = [e for e in answer.trace if e.get("event") == "verification"]
        if ver_events:
            for ev in ver_events:
                rejected = ev.get("rejected") or {}
                label = "ALL ACCEPTED" if not rejected else f"{len(rejected)} REJECTED"
                st.markdown(
                    f"- Attempt `{ev.get('attempt')}`: accepted=`{ev.get('accepted')}` | **{label}**"
                )
                if rejected:
                    st.json(_scrub_for_display(rejected, secret_values))
        else:
            st.caption("No claim verification events recorded.")

    with st.expander("7. Latency, Token Usage & Cost Breakdown", expanded=False):
        if usage.get("by_provider"):
            st.json(_scrub_for_display(usage["by_provider"], secret_values))
        st.json(_scrub_for_display(usage, secret_values))

    with st.expander("8. Full Event Trace (Secret-Free)", expanded=False):
        st.json(_scrub_for_display(answer.trace, secret_values))


st.title("Agentic RAG v2")
st.caption("Multi-model (Gemma 4 31B + DeepSeek V4.1 Flash + optional Sarvam Prism) evidence-verified RAG")

base_cfg = Settings.from_env(include_secrets=False)

with st.sidebar:
    st.header("Credentials")
    credential_mode = st.radio(
        "Credential Mode",
        options=["default", "byok"],
        format_func=lambda m: "Default (Server-managed)" if m == "default" else "BYOK (Your own keys)",
        index=0,
    )

    user_gemini_key = ""
    user_deepseek_key = ""
    user_sarvam_key = ""

    if credential_mode == "default":
        st.info("Active: **Default** (server-side keys only; never displayed in frontend).")
    else:
        st.warning("Active: **BYOK** — platform credentials are NEVER used as fallback.")
        user_gemini_key = st.text_input(
            "Gemini API Key (required)",
            value="",
            type="password",
            key="byok_gemini_key",
        )
        user_deepseek_key = st.text_input(
            "DeepSeek API Key (required)",
            value="",
            type="password",
            key="byok_deepseek_key",
        )
        user_sarvam_key = st.text_input(
            "Sarvam API Key (optional)",
            value="",
            type="password",
            key="byok_sarvam_key",
            help="If omitted while Prism is enabled, routing falls back to your DeepSeek key.",
        )

    st.divider()
    st.header("Execution Policy")
    mode = st.selectbox(
        "Pipeline Mode",
        options=["adaptive", "full", "rerank", "hybrid", "dense", "bm25", "grep"],
        index=0,
    )
    allow_direct = st.checkbox(
        "Allow DIRECT answers (no retrieval)",
        value=base_cfg.allow_direct_answers,
        help="When off, strict RAG always retrieves documents before answering.",
    )
    enable_prism = st.checkbox(
        "Enable Sarvam Prism router (optional)",
        value=base_cfg.enable_prism,
    )
    prism_threshold = st.slider(
        "Prism confidence threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(base_cfg.prism_confidence_threshold),
        step=0.05,
    )

    with st.expander("MCP Settings (Optional, Fail-Closed)", expanded=False):
        st.caption(f"Optional `mcp` SDK installed: `{is_mcp_sdk_available()}`")
        mcp_enabled = st.checkbox("Enable MCP Fetch / Git", value=base_cfg.mcp_enabled)
        fetch_domains_input = st.text_input(
            "Allowed Fetch Domains (CSV)",
            value=",".join(base_cfg.mcp_fetch_allowed_domains),
            help="Empty = external fetches blocked (fail-closed).",
        )
        repo_roots_input = st.text_input(
            "Allowed Repo Roots (CSV)",
            value=",".join(base_cfg.mcp_repo_roots),
            help="Empty = local repo access blocked (fail-closed).",
        )

    with st.expander("Models (Public Summary)", expanded=False):
        st.markdown(f"- **Generation:** `{base_cfg.model}` (fallback: `{base_cfg.fallback_model}`)")
        st.markdown(f"- **Reasoning:** `{base_cfg.deepseek_model}`")
        st.markdown(f"- **Router:** `{base_cfg.prism_model if enable_prism else base_cfg.deepseek_model}`")

    with st.expander("Documents & Indexing", expanded=False):
        try:
            doc_files = SourceFiles(base_cfg.notes_dir, base_cfg.max_file_bytes).list_files()
            st.caption(f"{len(doc_files)} Markdown files in `{base_cfg.notes_dir.name}`")
            st.write(doc_files[:30])
        except (OSError, ValueError) as exc:
            st.warning(f"Cannot list documents: {type(exc).__name__}")

        uploaded = st.file_uploader("Upload Markdown note (.md)", type=["md"])
        if uploaded is not None and st.button("Save & Re-index"):
            if not _SAFE_FILENAME_RE.match(uploaded.name):
                st.error("Filename must be alphanumeric with `.md` extension (no paths).")
            elif uploaded.size > base_cfg.max_file_bytes:
                st.error("Uploaded file exceeds maximum allowed size.")
            else:
                target = (base_cfg.notes_dir / uploaded.name).resolve()
                if not target.is_relative_to(base_cfg.notes_dir):
                    st.error("Invalid upload destination.")
                else:
                    target.write_bytes(uploaded.getvalue())
                    embedder = Embedder(base_cfg.embedding_model, base_cfg.device)
                    idx = Index(base_cfg, embedder)
                    stats = idx.ingest(rebuild=False)
                    idx.close()
                    load_retriever.clear()
                    st.success(f"Saved `{uploaded.name}` and indexed {stats['chunks']} chunks.")

        if st.button("Rebuild Index"):
            embedder = Embedder(base_cfg.embedding_model, base_cfg.device)
            idx = Index(base_cfg, embedder)
            stats = idx.ingest(rebuild=True)
            idx.close()
            load_retriever.clear()
            st.success(f"Rebuilt index: {stats['documents']} docs, {stats['chunks']} chunks.")

question = st.text_input(
    "Ask a question",
    placeholder="Why does our nightly deploy job run at 03:47 UTC specifically?",
)

if st.button("Ask", type="primary", disabled=not question.strip()):
    try:
        creds = resolve_credentials(
            credential_mode,
            platform_secrets=_read_streamlit_secrets(),
            user_gemini_key=user_gemini_key,
            user_deepseek_key=user_deepseek_key,
            user_sarvam_key=user_sarvam_key,
            require_gemini=True,
            require_deepseek=True,
        )
    except CredentialError as exc:
        st.error(str(exc))
        st.stop()

    session_settings = replace(
        base_cfg,
        allow_direct_answers=allow_direct,
        enable_prism=enable_prism,
        prism_confidence_threshold=prism_threshold,
        mcp_enabled=mcp_enabled,
        mcp_fetch_allowed_domains=_parse_csv(fetch_domains_input),
        mcp_repo_roots=_parse_csv(repo_roots_input),
    ).with_credentials(creds)

    secret_values = creds.secret_values()

    try:
        with st.spinner("Loading local retrieval index..."):
            retriever = load_retriever(
                notes_dir=str(session_settings.notes_dir),
                index_dir=str(session_settings.index_dir),
            )

        brain = MultiModelBrain(session_settings)
        prism_client = (
            PrismClient(session_settings)
            if (session_settings.enable_prism and session_settings.prism_api_key)
            else None
        )
        router = PolicyRouter(session_settings, brain, prism_client=prism_client)
        external_store = ExternalEvidenceStore()
        mcp_manager = MCPManager(session_settings, external_store) if session_settings.mcp_enabled else None

        with st.spinner("Executing adaptive RAG pipeline..."):
            if mode == "grep":
                answer = asyncio.run(run_baseline(question, session_settings, brain))
            else:
                answer = asyncio.run(
                    Pipeline(
                        session_settings,
                        retriever,
                        brain,
                        router=router,
                        external_store=external_store,
                        mcp_manager=mcp_manager,
                    ).run(question, mode=mode)
                )

        _render_answer(answer, session_settings, secret_values)

    except Exception as exc:
        st.error(
            f"Request failed ({type(exc).__name__}). "
            "Check server logs, provider credentials, and configuration."
        )
