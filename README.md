# AgenticRAG v2

An evidence-verified, multi-model, adaptive Agentic RAG system built for reliable multi-hop question answering over local document corpora. It combines **hybrid retrieval** (dense Qdrant + BM25 + RRF + cross-encoder reranking), **adaptive routing** (`DIRECT` / `SINGLE_HOP` / `MULTI_HOP`), **DAG-based planning with bounded corrective retrieval**, an explicit **verified evidence ledger**, **deterministic quote/hash/line citation verification**, and **strict Default/BYOK credential isolation**.

Evaluated end-to-end on a 100-question HotpotQA Dev Distractor benchmark (991 deduplicated Wikipedia documents, 1,183 indexed chunks, per-question 10-document candidate allowlist) with **100% citation integrity**, **0.945 MRR@6**, **0.858 required-span recall@6**, and **76.9% normalized answer containment** among answered/partial claims (`$0.7315` total estimated API cost).

---

## 1. Architecture

```mermaid
flowchart TD
    U[User Question] --> POL["Policy Router\n(Optional Sarvam Prism -> DeepSeek fallback)"]
    POL -->|DIRECT & allow_direct_answers=true| GEN_D["Gemini 3.5 Flash-Lite\nDirect Answer (no fake citations)"]
    POL -->|SINGLE_HOP| RET["Hybrid Retrieval\n(Dense Qdrant + BM25 + RRF + Cross-Encoder)"]
    POL -->|MULTI_HOP| PLAN["DeepSeek V4.1 Flash (Sarvam V2)\nDependency DAG Planner"]
    PLAN --> RET
    RET --> ASSESS["DeepSeek V4.1 Flash (Sarvam V2)\nEvidence Sufficiency Assessment"]
    ASSESS -->|Missing / Conflicting in MULTI_HOP| CORR["Targeted Queries, Literal Grep, Bounded Reads"]
    CORR -->|Within correction_rounds| RET
    ASSESS -->|Verified Step Findings| LEDGER["Verified Evidence Ledger\n(step_id + verbatim citations, no distractors)"]
    LEDGER --> SYN["Gemini 3.5 Flash-Lite (PromptedOutput)\nConcise Answer Synthesis + Python Calculator"]
    SYN --> VER["Deterministic Quote/Hash/Line Check\n+ DeepSeek Semantic Claim Verification"]
    VER -->|Repair once| SYN
    VER --> COV["DeepSeek Coverage Check & Final Answer"]
```

## 2. Technology Stack

| Layer | Choice | Why |
| --- | --- | --- |
| Orchestration | Custom bounded async DAG controller (`rag/pipeline.py`) | Explicit state, shared usage budgets, zero hidden loops (no LangChain/LangGraph) |
| Structured Outputs & Tools | `pydantic-ai-slim[google,openai]` + `pydantic` v2 | Typed schemas, unified `RunUsage`, retries, and `WrapperModel` rate-limit gating |
| Generation Provider | Google Gemini API (`gemini-3.5-flash-lite`, fallback `gemma-4-26b-a4b-it`) | Fast synthesis with `PromptedOutput` avoiding server-side schema-state limits |
| Reasoning Provider | Sarvam Token Factory V2 (`deepseekv4.1-flash-1017` at `https://api.sarvam.ai/v2`) | Planning, assessment, semantic verification, coverage, routing fallback, optional judge |
| Routing Model (optional) | Sarvam Decisions API (`sarvam-prism` via direct `httpx`) | Sub-500ms calibrated typed strategy selection (`POST /v2/systemone`) |
| Dense Vectors | Local Qdrant + `sentence-transformers/all-MiniLM-L6-v2` (CPU) | Persistent, versioned manifest with atomic updates and staleness detection |
| Sparse Retrieval | `rank-bm25` (`BM25Okapi`) | Identifier-preserving tokenization with tiny-corpus IDF floor |
| Reranking | `cross-encoder/ms-marco-MiniLM-L6-v2` (CPU) | Query/passage pair scoring with explicit context bounds |
| UI & CLI | Streamlit (`streamlit_app.py`) + `rag` CLI (`rag/cli.py`) | Collapsible execution traces, Default/BYOK isolation, document upload/rebuild |

## 3. Retrieval Pipeline

1. **Heading-aware ingestion (`rag/ingest.py`, `rag/store.py`):** Token-bounded overlapping chunks preserving exact `char_start:char_end`, 1-indexed `start_line:end_line`, and SHA-256 `document_hash`. Incremental updates remove obsolete vectors; interrupted writes force an explicit rebuild.
2. **Per-question allowlist (`allowed_files`):** Optional filter applied to **both** dense and BM25 candidates before RRF and reranking, and enforced across corrective `search()`, `read_file()`, and `grep()`. Used in HotpotQA distractor benchmarks to restrict retrieval strictly to each question's 10 candidate documents.
3. **Reciprocal Rank Fusion & reranking (`rag/retrieval.py`):** `sum(1 / (60 + rank))` fuses dense + BM25 rankings (`k=30` each), then the cross-encoder reranks down to top `6`.

## 4. Agent Orchestration & State Management

- **Adaptive Policy Router (`rag/routing.py`):** Separates strategy selection (`DIRECT` / `SINGLE_HOP` / `MULTI_HOP`) from query planning. `allow_direct_answers` defaults to `False`, deterministically upgrading `DIRECT` → `SINGLE_HOP` in strict RAG mode.
- **Dependency-Aware DAG (`rag/pipeline.py`):** `Plan` validates acyclic step IDs and dependencies. Only verified findings from resolved prerequisite steps are substituted into `{{step_id}}` placeholders; unresolved prerequisites block downstream steps.
- **Bounded Corrective Loop:** In `MULTI_HOP`, `assess` proposes targeted queries, literal `grep` patterns, or bounded `read_file` calls (up to `correction_rounds=2`), halting immediately when no new evidence is found.
- **Usage Budgets (`rag/providers/base.py`):** One shared `Budget` tracks requests, tool calls, input/output tokens, elapsed deadline, and estimated USD/INR cost across all stages and retries.
- **Process-Wide Gemini Rate Limiter (`rag/providers/gemini.py`):** `GeminiRateLimiter` + `RateLimitedGeminiModel` (`WrapperModel`) enforces **max concurrency 1** and **`GEMINI_MIN_REQUEST_INTERVAL_SECONDS=4.0`** across all Gemini operations, retries, fallback requests, and concurrent Streamlit sessions (thread-safe across multiple `asyncio` event loops), with HTTP 429 `retry-after` and jittered exponential backoff cooldowns. DeepSeek and Prism are never delayed by Gemini's limiter.

## 5. Model Routing & Credential Security

| Provider | Model | Credential | Stages |
| --- | --- | --- | --- |
| Google Gemini API | `gemini-3.5-flash-lite` (fallback: `gemma-4-26b-a4b-it`) | `GEMINI_API_KEY` | `synthesize`, optional `direct` |
| Sarvam Token Factory V2 | `deepseekv4.1-flash-1017` | `SARVAM_API_KEY` | `plan`, `assess`, `verify`, `coverage`, `baseline`, `route` (fallback), optional `judge` |
| Sarvam Prism (optional) | `sarvam-prism` | `SARVAM_API_KEY` | Initial retrieval-policy routing (`ENABLE_PRISM`) |

- **Default mode:** Server-side `GEMINI_API_KEY` + `SARVAM_API_KEY` only; never shown in frontend inputs.
- **BYOK mode:** Requires both user Gemini and user Sarvam keys (the single Sarvam key authenticates both DeepSeek and optional Prism). Missing keys raise an explicit `CredentialError` with **zero fallback to platform keys**.
- **Isolation:** Zero `os.environ` mutation; `@st.cache_resource` caches only secret-free local retrieval models (`Settings.from_env(include_secrets=False)`); `redact_secrets()` strips API keys, `AIza...`, `sk-...`/`sk_...`, bearer tokens, and auth headers from logs, errors, and UI traces.
- **No LangChain, LangGraph, or MCP** dependencies. `rag/evidence.py` preserves a minimal `EvidenceSource` protocol and `EvidenceSnapshotStore` for future extensibility.

## 6. Evidence Ledger & Citation Verification

- **Verified Evidence Ledger (`rag/pipeline.py`):** `finish()` assembles an explicit `verified_evidence_ledger` containing `verified_evidence_ids` and `verified_findings` (tagged with `step_id` and original verbatim citations) drawn **exclusively** from already-verified step findings. Unverified/distractor passages are never promoted.
- **Deterministic Citation Integrity (`rag/verification.py`):** Checks `evidence_id`, SHA-256 `document_hash`, exact line bounds, verbatim quote containment inside both the passage and declared line range, and AST-bounded Python calculation provenance. Source hashes are re-verified after model calls.
- **Semantic Verification:** Separate DeepSeek pass evaluates whether each entire claim is entailed by cited evidence. Missing or duplicate verdicts fail closed.
- **`Answer` Schema Consistency (`rag/schemas.py`):** Pydantic `@model_validator` enforces strict separation between `status="direct"` (`strategy="direct"`, `direct_answer` set, `claims=[]`, `evidence=[]`) and grounded answers (`direct_answer=None`).

## 7. Installation & Setup

```powershell
# Inside gemini-agentic-rag/
uv sync --locked

# Create local environment file (never commit .env)
Copy-Item .env.example .env
```

Add your keys in `.env`:
```dotenv
GEMINI_API_KEY=your_gemini_key
SARVAM_API_KEY=your_sarvam_key
```

Key configuration defaults (`.env.example`):
- `GEMINI_MODEL=gemini-3.5-flash-lite`, `GEMINI_FALLBACK_MODEL=gemma-4-26b-a4b-it`, `GEMINI_MAX_CONCURRENCY=1`, `GEMINI_MIN_REQUEST_INTERVAL_SECONDS=4`
- `DEEPSEEK_MODEL=deepseekv4.1-flash-1017`, `DEEPSEEK_BASE_URL=https://api.sarvam.ai/v2`, `DEEPSEEK_REASONING_EFFORT=low`, `DEEPSEEK_MAX_TOKENS=8192`
- `ENABLE_PRISM=false`, `PRISM_MODEL=sarvam-prism`, `PRISM_ENDPOINT=https://api.sarvam.ai/v2/systemone`, `PRISM_CONFIDENCE_THRESHOLD=0.65`
- `ALLOW_DIRECT_ANSWERS=false`

## 8. Running the Application

```powershell
# Check config and local dependencies (no API calls)
uv run rag doctor

# Ingest default local Markdown notes
uv run rag ingest

# Launch Streamlit UI (Default or BYOK mode with 7 collapsible trace sections)
uv run streamlit run streamlit_app.py

# Ask via CLI
uv run rag ask "Why does our nightly deploy job run at 03:47 UTC specifically?" --mode adaptive
uv run rag ask "What is the time complexity of binary search?" --mode adaptive --allow-direct

# Optional live provider smoke checks (requires keys in .env)
uv run rag eval-provider --provider gemini
uv run rag eval-provider --provider deepseek
uv run rag eval-provider --provider prism
```

## 9. Evaluation Methodology & Datasets

- `evals/questions.jsonl` — original 21-question synthetic corpus baseline (preserved unchanged with `evals/results/retrieval-evaluation.json`).
- `evals/v2_questions.jsonl` — 13-question development/regression dataset (`DIRECT`, `SINGLE_HOP`, `MULTI_HOP`, conflict, missing, verification failure, abstention).
- `evals/hotpotqa_100.jsonl` — 100-question HotpotQA Dev Distractor subset generated by [`scripts/prepare_hotpotqa_100.py`](scripts/prepare_hotpotqa_100.py) from `hotpot_dev_distractor_v1.json` (HuggingFace mirror: `https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/main/hotpot_dev_distractor_v1.json`). Expected answers and supporting facts remain completely isolated from retrieval and generation.
- `evals/hotpotqa_50_paired.jsonl`, `evals/hotpotqa_20_handoff.jsonl`, `evals/hotpotqa_12_unsuccessful.jsonl` — targeted paired experiment subsets.
- `rag/evaluation.py` computes deterministic metrics (`exact_match`, `token_f1`, `answer_keyword_coverage`, `required_span_recall@6`, `retrieval_precision@6`, `context_relevance@6`, `mrr@6`, `novel_document_ndcg@6`, `citation_integrity_rate`, `faithfulness_proxy`, `policy_accuracy`, `planner_accuracy`, `sufficiency_accuracy`, `corrective_effectiveness`, latency, calls, tokens, estimated cost) and supports an optional `--judge` mode stored strictly separately from deterministic metrics.

## 10. Experimental Results

All live benchmark numbers below were executed sequentially against `datasets/hotpotqa/corpus_100/` (991 documents, 1,183 chunks) with `allowed_files` restricting each question to its 10 candidate documents.

### A. Original 100-Question HotpotQA Adaptive Benchmark (`runs/benchmarks/hotpotqa_100_adaptive.json`)

| Metric | Value |
| --- | ---: |
| Statuses | `answered`: 50 \| `partial`: 41 \| `insufficient_evidence`: 5 \| `error`: 4 |
| `required_span_recall@6` | **0.8575** |
| `mrr@6` | **0.9450** |
| `novel_document_ndcg@6` | **0.8372** |
| `retrieval_precision@6` / `context_relevance@6` | 0.2900 |
| `citation_integrity_rate` / `faithfulness_proxy` | **1.0000** |
| Normalized `expected_answer` contained in claims | **70 / 91 (76.9%)** *(12 of 21 misses were yes/no claims lacking literal `"yes"`/`"no"`)* |
| `exact_match` / `token_f1` | 0.0000 / 0.1312 *(full-sentence verified claims vs. short entity spans)* |
| `policy_accuracy` / `planner_accuracy` | 0.6600 / 0.6531 *(Prism routed 58, fell back to DeepSeek on 42)* |
| `sufficiency_accuracy` / `corrective_effectiveness` | 0.7216 / 0.2857 |
| Mean latency / model calls | 30.78s / 8.32 (total run: 56m 5s) |
| Mean / Total estimated cost (USD) | $0.00731 / **$0.7315** |

Cost breakdown: Gemini `synthesize` ($0.2254, 104 calls), Sarvam `verify` ($0.2177, 260 calls), Sarvam `assess` ($0.2088, 168 calls), Sarvam `coverage`/`plan`/`route` ($0.0792, 200 calls), Prism `route` ($0.0005, 100 calls). Errors: 3 × `OutputTokenLimitExceeded` (at `DEEPSEEK_MAX_TOKENS=4096`), 1 × `UsageLimitExceeded`.

### B. Targeted 20-Question Verified Evidence Ledger Experiment (`evals/hotpotqa_20_handoff.jsonl`)

On the 20 questions where `required_span_recall@6 == 1.0` yet at least one gold document was unused in `answer.evidence`:

| Metric | Before | After (`verified_evidence_ledger`) | Delta |
| --- | ---: | ---: | ---: |
| All gold docs used | 0 / 20 (16/40 docs) | **6 / 20 (23/40 docs)** | **+6 questions (+7 docs)** |
| `answered` / `partial` / `insufficient_evidence` / `error` | 8 / 8 / 1 / 3 | **10 / 7 / 0 / 3** | **+2 answered** |
| Expected answer contained in claims | 13 / 20 | **14 / 20** | **+1** |
| `citation_integrity_rate` / `recall@6` | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0 |
| Mean latency / total cost | 23.92s / $0.0960 | 31.28s / $0.1353 | +7.36s / +$0.0393 |

### C. Targeted 12-Question Concise-Synthesis & Token-Budget Experiment (`evals/hotpotqa_12_unsuccessful.jsonl`)

After updating `PROMPTS["synthesize"]` to lead with concise direct answers and running with `DEEPSEEK_MAX_TOKENS=8192`:

| Metric | Original 12 | After Fix | Delta |
| --- | ---: | ---: | ---: |
| Factually correct (expected answer contained) | 7 / 12 | **9 / 12** | **+2** |
| Fully `answered` | 0 / 12 | **3 / 12** | **+3** |
| Errors (`OutputTokenLimitExceeded` in `plan`) | 3 / 12 | **2 / 12** | **-1** |
| Total cost (USD) | — | $0.0998 | — |

Notable recoveries: `5a760ab65542994ccc918697` (`error` → `"Nelson Rockefeller"`), `5a8361b65542992ef85e22a0` (`insufficient_evidence` → `answered`, `"International Boxing Hall of Fame"`).

## 11. Known Limitations

- **`plan`-stage token truncation:** 2 of the 12 hardest questions (`5a8a43eb5542996c9b8d5e82`, `5a835478554299123d8c20ed`) still hit `OutputTokenLimitExceeded` in `plan` even at `DEEPSEEK_MAX_TOKENS=8192` with `reasoning_effort=low`.
- **Short-span benchmark scoring:** `Draft` returns full-sentence cited claims rather than a separate short-span field, depressing lexical `exact_match`/`token_f1` relative to actual factual containment.
- **Prism fallback rate:** At `PRISM_CONFIDENCE_THRESHOLD=0.65`, Prism fell back to DeepSeek on 42/100 HotpotQA questions and classified 34/100 as `SINGLE_HOP`.
- **Repeated `verify` / `assess` prompts:** Intermediate verification plus final verification accounted for 58.3% of total 100-question benchmark cost.
- **Local-mode Qdrant & CPU inference:** Intended for single-process use; multi-worker deployment requires a Qdrant server and coordinated ingestion.

## 12. Future Improvements

1. Set `DEEPSEEK_REASONING_EFFORT=none` specifically for the `plan` stage (or per-stage effort overrides) to eliminate remaining `OutputTokenLimitExceeded` failures.
2. Add an optional cited `short_answer` field for short-span/yes-no benchmarks without weakening claim-level verification.
3. Tune or evaluate `PRISM_CONFIDENCE_THRESHOLD` and `choice` criteria using `rag eval-routing` on a separate held-out validation split.
4. Skip intermediate `verify` calls when `assess` returns `sufficient` and rely on final deterministic + semantic verification at `finish()` (expected ~30% Sarvam cost reduction).
5. Re-introduce read-only external evidence adapters (e.g., Fetch/Git) behind `rag/evidence.py` once core benchmark accuracy stabilizes.

## License

MIT License retained in [`LICENSE`](LICENSE). Original tutorial foundation: Dave Ebbelaar's `ai-cookbook/knowledge/agentic-rag`.
