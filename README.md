# AgenticRAG v2

A production-oriented, multi-model, adaptive Agentic RAG application evolving the original `gemini-agentic-rag` baseline while preserving every working retrieval, DAG-planning, corrective-retrieval, and deterministic citation-verification guarantee.

## Architecture

```mermaid
flowchart TD
    U[User Question] --> POL["Policy Router\n(Optional Sarvam Prism -> DeepSeek fallback)"]
    POL -->|DIRECT & allow_direct_answers=true| GEN_D["Gemma 4 31B\nDirect Answer (no fake citations)"]
    POL -->|SINGLE_HOP| RET["Hybrid Retrieval\n(Dense Qdrant + BM25 + RRF + Cross-Encoder)"]
    POL -->|MULTI_HOP| PLAN["DeepSeek V4.1 Flash\nDependency DAG Planner"]
    PLAN --> RET
    POL -->|needs_external_evidence & MCP enabled| MCP["Optional Read-Only MCP\n(Fetch + Git + Bounded Repo Tools)"]
    MCP --> EXT["External Evidence Store\n(URI, tool, timestamp, SHA-256, untrusted=true)"]
    RET --> ASSESS["DeepSeek V4.1 Flash\nEvidence Sufficiency Assessment"]
    EXT --> ASSESS
    ASSESS -->|Missing / Conflicting in MULTI_HOP| CORR["Targeted Queries, Literal Grep, Bounded Reads"]
    CORR -->|Within correction_rounds| RET
    ASSESS -->|Verified Findings| SYN["Gemma 4 31B\nAnswer Synthesis + Python Calculator"]
    SYN --> VER["Deterministic Quote/Hash/Line Check\n+ DeepSeek Semantic Claim Verification"]
    VER -->|Repair once| SYN
    VER --> COV["DeepSeek Coverage Check & Final Answer"]
```

## Model Routing

| Provider | Model ID | Responsibilities |
| --- | --- | --- |
| Google Gemini API | `gemma-4-31b-it` (same-provider fallback: `gemma-4-26b-a4b-it`) | `synthesize`, optional `direct` answer generation |
| DeepSeek API | `deepseek-flash` (DeepSeek V4.1 Flash) | `plan`, `assess`, `verify`, `coverage`, `baseline`, `route` (fallback) |
| Sarvam AI (optional, direct HTTPX) | `sarvam-prism` (`POST /v2/systemone`) | Specialist retrieval-policy router (`DIRECT` / `SINGLE_HOP` / `MULTI_HOP`) |
| Local CPU (zero API cost) | `all-MiniLM-L6-v2` + `ms-marco-MiniLM-L6-v2` | Embeddings, cross-encoder reranking |

`GEMINI_VERIFY_MODEL` is retained temporarily in `Settings` as a deprecated compatibility option and is **not** used by the default multi-model routing (`verify` runs on DeepSeek V4.1 Flash alongside deterministic Python checks). Providers never silently cross-fall back to a different vendor.

## Why LangChain & LangGraph Were Rejected

After auditing the existing repository:

- **Document loading & splitting:** `rag/ingest.py` and `rag/tools.py` already implement heading-aware, token-bounded chunking preserving exact character/line offsets, SHA-256 hashes, and symlink/traversal safety. LangChain splitters do not offer stronger provenance invariants here.
- **Orchestration:** `rag/pipeline.py` is a ~350-line typed, bounded DAG controller with shared usage budgets and zero hidden loops. Replacing it with LangGraph would add complexity without improving determinism or reliability.
- **LLM providers:** `pydantic-ai-slim[google,openai]` already handles typed structured outputs, tool calling, retries, and unified `RunUsage` tracking across both Gemini and DeepSeek.
- **Decision routing & MCP:** Direct `httpx` for Sarvam Prism (zero SDK bloat) and the official `mcp` Python SDK (optional extra) are cleaner and easier to audit.

Accordingly, **zero LangChain or LangGraph dependencies were added**.

## Credential Security (Default vs BYOK)

- **Default mode:** Uses server-side `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, and optional `SARVAM_API_KEY` from environment or Streamlit Secrets. Secrets are **never** placed in frontend inputs, logs, exception bodies, or traces.
- **BYOK mode:** Users enter their own Gemini (required), DeepSeek (required), and optional Sarvam keys in Streamlit password inputs.
  - Missing Gemini or DeepSeek keys raise an explicit `CredentialError`.
  - **Never** falls back from BYOK to platform credentials (including Sarvam Prism: if omitted in BYOK, routing falls back to the user's DeepSeek key).
  - `os.environ` is **never mutated** with session credentials.
  - `@st.cache_resource` caches **only** secret-free local retrieval models and index (`Settings.from_env(include_secrets=False)`).
  - `rag/credentials.py` (`redact_secrets`) strips API keys, `AIza...`, `sk-...`, bearer tokens, and auth headers from diagnostics and UI traces.

## Optional MCP Integration (Read-Only, Fail-Closed)

Install optional MCP dependencies when needed:

```bash
uv sync --extra mcp
```

- **Fetch MCP (`mcp-server-fetch`):** Disabled (fail-closed) unless `MCP_FETCH_ALLOWED_DOMAINS` (or the Streamlit session allowlist) is explicitly set. Enforces HTTP/HTTPS only, rejects embedded URL credentials, blocks private/loopback/link-local/metadata IPs (IPv4/IPv6 + DNS resolution check), revalidates redirects, enforces timeouts and response-size limits.
- **Git MCP (`mcp-server-git`):** Strictly allowlisted to read-only tools only: `git_status`, `git_log`, `git_diff`, `git_diff_staged`, `git_diff_unstaged`, `git_show`. Write tools (`git_commit`, `git_add`, `git_reset`, `git_checkout`, `git_branch`) are blocked.
- **Bounded Local Repo Tools (`rag/mcp/repo.py`):** Paired with Git MCP for working-tree file reading and literal substring search (root-allowlisted, rejects symlinks/traversal/`.git`/`.env`/`*.pem`/`*.key`, size & result caps, no shell).
- **Provenance:** External evidence is tagged `mcp_fetch`, `git_committed`, or `repo_working_tree` with URI, server/tool identity, UTC retrieval timestamp, SHA-256 content hash, and `untrusted=True`. `rag/verification.py` deterministically verifies quotes and hashes against the captured snapshot in `ExternalEvidenceStore`.

## Setup & Exact Commands

```powershell
# Install core dependencies (includes pydantic-ai-slim[google,openai] and httpx)
uv sync

# Optional: include MCP SDK and reference Fetch/Git servers
uv sync --extra mcp

# Configure server-side secrets (never commit .env)
Copy-Item .env.example .env

# Check configuration (no API calls or model downloads)
uv run rag doctor

# Build local Markdown index
uv run rag ingest

# Run the Streamlit UI (Default or BYOK mode with full execution traces)
uv run streamlit run streamlit_app.py

# Ask via CLI
uv run rag ask "Why does our nightly deploy job run at 03:47 UTC specifically?" --mode adaptive
uv run rag ask "What is the time complexity of binary search?" --mode adaptive --allow-direct
uv run rag ask "Why does our nightly deploy run at 03:47 UTC?" --mode adaptive --enable-prism
```

## Evaluation & Live Provider Checks

The original `evals/questions.jsonl` and `evals/results/retrieval-evaluation.json` are preserved unchanged. A separate v2 dataset (`evals/v2_questions.jsonl`) covers `DIRECT`, `SINGLE_HOP`, `MULTI_HOP`, conflicting evidence, missing evidence, MCP failure/Git inspection, verification failures, and abstention.

```powershell
# Local test suite (uses mocked HTTP/SDK transports; no API keys required)
uv run --group dev pytest -q
uv run --group dev ruff check rag tests scripts streamlit_app.py

# Retrieval-only evaluation (no API calls)
uv run rag evaluate --modes dense bm25 hybrid rerank --output runs/retrieval-evaluation.json

# Live provider smoke checks (require real API keys in .env)
uv run rag eval-provider --provider gemini --output runs/live-gemini.json
uv run rag eval-provider --provider deepseek --output runs/live-deepseek.json
uv run rag eval-provider --provider prism --output runs/live-prism.json

# Live Prism vs DeepSeek-only routing comparison (require real API keys in .env)
uv run rag eval-routing --dataset evals/v2_questions.jsonl --output runs/routing-comparison.json

# Live end-to-end ablation (paid API calls)
uv run rag evaluate --dataset evals/v2_questions.jsonl --answers --modes dense hybrid rerank full adaptive --output runs/v2-answer-evaluation.json
```

> **Note on mocked vs. live results:** All provider, MCP, Prism, and adaptive pipeline tests in `tests/` execute against **mocked transports/models** because no live API keys are stored in this workspace. No live Gemini/Gemma, DeepSeek, or Sarvam Prism benchmark scores are claimed until you run the live CLI commands above with your own keys.

Original project attribution: Dave Ebbelaar's `ai-cookbook/knowledge/agentic-rag` (MIT license retained in `LICENSE`).
