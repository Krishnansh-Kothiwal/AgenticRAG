# AgenticRAG v2

A production-oriented, multi-model, adaptive Agentic RAG application combining **Gemma 4 31B** (Google Gemini API) for final generation/synthesis with **DeepSeek V4.1 Flash** (Sarvam Token Factory V2) for reasoning, planning, assessment, and semantic verification, plus optional **Sarvam Prism** for initial retrieval-policy selection.

MCP, LangChain, and LangGraph are intentionally excluded from this release. A minimal evidence-source abstraction ([`rag/evidence.py`](rag/evidence.py)) and provenance fields on `Passage` keep the architecture ready for future external sources without rewriting the controller.

## Architecture

```mermaid
flowchart TD
    U[User Question] --> POL["Policy Router\n(Optional Sarvam Prism -> DeepSeek fallback)"]
    POL -->|DIRECT & allow_direct_answers=true| GEN_D["Gemma 4 31B\nDirect Answer (no fake citations)"]
    POL -->|SINGLE_HOP| RET["Hybrid Retrieval\n(Dense Qdrant + BM25 + RRF + Cross-Encoder)"]
    POL -->|MULTI_HOP| PLAN["DeepSeek V4.1 Flash (Sarvam V2)\nDependency DAG Planner"]
    PLAN --> RET
    RET --> ASSESS["DeepSeek V4.1 Flash (Sarvam V2)\nEvidence Sufficiency Assessment"]
    ASSESS -->|Missing / Conflicting in MULTI_HOP| CORR["Targeted Queries, Literal Grep, Bounded Reads"]
    CORR -->|Within correction_rounds| RET
    ASSESS -->|Verified Findings| SYN["Gemma 4 31B (Gemini)\nAnswer Synthesis + Python Calculator"]
    SYN --> VER["Deterministic Quote/Hash/Line Check\n+ DeepSeek Semantic Claim Verification"]
    VER -->|Repair once| SYN
    VER --> COV["DeepSeek Coverage Check & Final Answer"]
```

## Model & Provider Routing

| Provider | Model ID | Credential | Responsibilities |
| --- | --- | --- | --- |
| Google Gemini API | `gemma-4-31b-it` (fallback: `gemma-4-26b-a4b-it`) | `GEMINI_API_KEY` | `synthesize`, optional `direct` answer generation |
| Sarvam Token Factory V2 | `deepseekv4.1-flash-1017` (`https://api.sarvam.ai/v2`) | `SARVAM_API_KEY` | `plan`, `assess`, `verify`, `coverage`, `baseline`, `route` (fallback), optional `judge` |
| Sarvam Decisions API (optional, HTTPX) | `sarvam-prism` (`https://api.sarvam.ai/v2/systemone`) | `SARVAM_API_KEY` | Specialist retrieval-policy router (`DIRECT` / `SINGLE_HOP` / `MULTI_HOP`) |
| Local CPU (zero API cost) | `all-MiniLM-L6-v2` + `ms-marco-MiniLM-L6-v2` | None | Dense embeddings & cross-encoder reranking |

`DEEPSEEK_REASONING_EFFORT` defaults to `low` (configurable: `none`, `low`, `high`, `max`) with `DEEPSEEK_MAX_TOKENS=4096`. Truncated responses (`finish_reason == "length"`) raise an explicit `ProviderError` instead of silently accepting partial structured output. Providers never silently cross-fallback to a different vendor.

## Why LangChain, LangGraph & MCP Were Excluded

- **LangChain / LangGraph:** `rag/ingest.py`, `rag/tools.py`, `rag/pipeline.py`, and `pydantic-ai-slim[google,openai]` already provide heading-aware provenance-preserving chunking, bounded DAG orchestration, structured outputs, tool calling, retries, and shared `RunUsage` budgets. Adding LangChain/LangGraph would increase complexity without improving determinism or reliability.
- **MCP:** Deferred for this release so core multi-model adaptive RAG and benchmark readiness stay simple and auditable. `rag/evidence.py` keeps the controller extensible for future external evidence sources.

## Credential Security (Default vs BYOK)

- **Default mode:** Uses server-side `GEMINI_API_KEY` and `SARVAM_API_KEY` (`SARVAM_API_KEY` authenticates both DeepSeek Token Factory and optional Prism). Secrets are never displayed in frontend inputs, logs, exception traces, URLs, or execution traces.
- **BYOK mode:** Users enter their own Gemini API key and Sarvam API key (both required). The user's Sarvam key authenticates both DeepSeek and optional Prism.
  - Missing credentials raise an explicit `CredentialError`.
  - **Never** falls back from BYOK to platform credentials.
  - `os.environ` is **never mutated**.
  - `@st.cache_resource` caches **only** secret-free local retrieval models/index (`Settings.from_env(include_secrets=False)`).
  - `rag/credentials.py` (`redact_secrets`) strips API keys, `AIza...`, `sk-...`/`sk_...`, bearer tokens, and auth headers from diagnostics and UI traces.

## Setup & Exact Commands

```powershell
# Inside gemini-agentic-rag/
uv sync

# Copy template only if you do not already have a .env file
Copy-Item .env.example .env

# Check configuration (no API calls or model downloads)
uv run rag doctor

# Build or rebuild the local Markdown index
uv run rag ingest

# Launch the Streamlit UI (Default or BYOK mode with full execution traces)
uv run streamlit run streamlit_app.py

# Ask via CLI
uv run rag ask "Why does our nightly deploy job run at 03:47 UTC specifically?" --mode adaptive
uv run rag ask "What is the time complexity of binary search?" --mode adaptive --allow-direct
uv run rag ask "Why does our nightly deploy run at 03:47 UTC?" --mode adaptive --enable-prism --reasoning-effort low
```

## Testing & Benchmark Readiness

Three separate datasets are supported cleanly:
- `evals/questions.jsonl` — original 21-question baseline (preserved untouched, along with `evals/results/retrieval-evaluation.json`).
- `evals/v2_questions.jsonl` — 13-question development/regression dataset (`DIRECT`, `SINGLE_HOP`, `MULTI_HOP`, conflict, missing, verification failure, abstention).
- **Future 100-question benchmark:** supply via `--dataset path/to/benchmark.jsonl --notes path/to/corpus --index path/to/index` (optional `expected_answer` unlocks deterministic `exact_match` and `token_f1`).

```powershell
# Deterministic mocked test suite (no API keys required)
uv run --group dev pytest -q
uv run --group dev ruff check rag tests scripts streamlit_app.py

# Retrieval-only evaluation (no API calls)
uv run rag evaluate --modes dense bm25 hybrid rerank --output runs/retrieval-evaluation.json

# Live provider smoke checks (uses keys in .env; never prints keys)
uv run rag eval-provider --provider gemini --output runs/live-gemini.json
uv run rag eval-provider --provider deepseek --output runs/live-deepseek.json
uv run rag eval-provider --provider prism --output runs/live-prism.json

# Live Prism vs DeepSeek-only routing comparison
uv run rag eval-routing --dataset evals/v2_questions.jsonl --output runs/routing-comparison.json

# Live end-to-end ablation (+ optional separate LLM judge scores)
uv run rag evaluate --dataset evals/v2_questions.jsonl --answers --modes dense hybrid rerank full adaptive --output runs/v2-eval.json
uv run rag evaluate --dataset evals/v2_questions.jsonl --answers --judge --modes adaptive --output runs/v2-eval-judged.json
```

Deterministic metrics (`exact_match`, `token_f1`, `answer_keyword_coverage`, retrieval precision/recall/MRR/nDCG, citation integrity, `faithfulness_proxy`, policy/planner/sufficiency/corrective/abstention accuracy, latency, calls, tokens, estimated cost) are always stored separately from optional `--judge` scores (`judge_scores` / `judge_summary`).

Original project attribution: Dave Ebbelaar's `ai-cookbook/knowledge/agentic-rag` (MIT license retained in `LICENSE`).
