# Gemini Agentic RAG

An extension of Dave Ebbelaar's `ai-cookbook/knowledge/agentic-rag` tutorial, implementing dense + BM25 retrieval, RRF, cross-encoder reranking, dependency-aware query planning, corrective retrieval, and claim-level citation verification.

**Only Gemini needs an API key.** Embeddings, BM25, the vector index, and reranking run locally. The eight supplied Markdown notes are synthetic sample data, including intentional ambiguities and inconsistent timings. Replace them with your own Markdown knowledge base for practical use.

## Run it

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). Open a terminal **inside this extracted project folder**.

```bash
uv sync --locked
```

Copy `.env.example` to `.env`:

```bash
# Linux/macOS/WSL
cp .env.example .env
```

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```

Edit `.env` locally:

```dotenv
GEMINI_API_KEY=your_actual_key
GEMINI_MODEL=gemini-3.6-flash
```

Get a key from [Google AI Studio](https://aistudio.google.com/apikey). Model availability depends on your account; `GEMINI_MODEL` accepts another available Gemini text model. `GOOGLE_API_KEY` is accepted as a fallback, but `GEMINI_API_KEY` takes precedence in this project. No OpenAI key is used. Never put a real key in committed files or chat logs.

```bash
uv run rag doctor
uv run rag ingest
uv run rag ask "Why does our nightly deploy job run at 03:47 UTC specifically?"
```

The first ingestion downloads the local embedding model. The first reranked search downloads the cross-encoder. Downloads require internet; the downloaded models then use CPU by default. The lockfile selects **CPU PyTorch on Linux and Windows**, avoiding CUDA downloads on AMD machines. macOS uses the PyPI wheel. No GPU is necessary for these sample documents.

More examples:

```bash
uv run rag ask "Which service has the largest connection allocation, and what share of the total ceiling does it consume?" --trace runs/connection-trace.jsonl --output runs/connection-answer.json
uv run rag ask "What was Nimbus Labs' revenue in 2025?"
uv run rag ask "Are the European ETL runtimes consistent across the incident report and pipeline documentation?"
uv run rag ask "Who may authorize a refund of exactly $50?"
uv run rag search "database connection allocation" --mode rerank
```

Quote questions appropriately for your shell. In PowerShell, use single quotes when a question contains `$50` so `$` is not expanded as a variable.

`search`, `ingest`, and retrieval-only evaluation make **no Gemini calls**. `ask` requires a working Gemini key and can incur API charges. A trace contains retrieved source text; it does not include the API key.

## What happens for a question

```mermaid
flowchart TD
    Q[Question] --> P[Dependency plan]
    P --> H[Dense and BM25 retrieval]
    H --> R[RRF and cross-encoder]
    R --> E[Evidence assessment]
    E -->|Missing or conflicting| C[Targeted queries and file reads]
    C -->|Within retry budget| H
    E -->|Supported findings| S[Answer synthesis]
    S --> V[Quote and claim verification]
    V -->|Repair once| S
    V --> O[Coverage check and result]
```

- **Ingestion:** Heading-based sections become overlapping, token-bounded passages. Each preserves exact source text, character offsets, original line numbers, and a document hash. Dense search and BM25 share the same chunk IDs. Changed files replace their old chunks; deleted files are removed. An interrupted index write forces an explicit rebuild.
- **Hybrid retrieval:** Up to 30 results per leg. BM25 preserves identifiers and their component words; dense search handles changes in wording. Reciprocal Rank Fusion uses one-based ranks and `sum(1 / (60 + rank))`. Duplicate IDs cannot vote twice in a ranking. BM25 IDF is floored for tiny-corpus common-term queries.
- **Reranking:** A cross-encoder evaluates query/passage pairs, retaining six passages by default. Relevance scores are not evidence-sufficiency probabilities. Query input to the reranker is explicitly bounded; oversized passages raise an error rather than silently losing their tail.
- **Planning:** A validated DAG specifies subquestions, required facts, and dependencies. Only verified findings from fully resolved prerequisites are substituted into dependent queries. Unresolved prerequisites block their dependents. Independent retrieval tasks can overlap; Gemini calls are serialized to protect the shared usage counters.
- **Correction:** The assessor names gaps and proposes focused queries, literal grep patterns, or bounded reads of referenced files. The controller permits two corrective rounds per unresolved step and stops when a round yields no new evidence. The model does not get an unbounded loop.
- **Verification:** Code checks evidence IDs, document versions, exact quotes and original line ranges. A separate Gemini call evaluates whether each entire claim is supported, including qualifications and conflicting passages. Missing or duplicate verdicts reject the claim. Final claims get one repair attempt, followed by a completeness check against the original question. Source hashes are checked again after model calls.
- **Arithmetic:** Synthesis can call a bounded Python arithmetic tool. Calculated evidence records its expression, result, and source inputs. Semantic verification must also confirm the operands and operation are appropriate; executing arithmetic alone does not establish that.

## Results and failure behavior

The structured result is in `rag/schemas.py`. Terminal output includes supported claims, quotes, source lines, unresolved requirements, and usage. Use `--json` for the full object.

| Status | Meaning |
| --- | --- |
| `answered` | Supported claims passed the coverage check and all planned requirements resolved |
| `partial` | Some supported claims are available; requirements or conflicts remain |
| `insufficient_evidence` | No final claim survived verification |
| `error` | A provider, indexing, budget, or execution failure prevented completion |

Provider failures are not disguised as knowledge abstentions. The CLI exits with code 2 for errors. Unknown information should not be supplied from model memory. Model-based support and coverage assessment remain fallible; these checks are not a formal guarantee of truth.

The question budget defaults to 40 Gemini requests, 150,000 input tokens, 30,000 output tokens, and 180 seconds. Counters are shared across stages and model retries. A token limit can be detected after the response that crosses it; it is not a guaranteed dollar-spend cap. The deadline covers question processing after local models load. Cancelling an async run cannot forcibly terminate a CPU inference already running in a worker thread. Configure limits in `.env` or `Settings`.

## Your own documents

Put UTF-8 Markdown files in a folder, then:

```bash
uv run rag --notes /path/to/markdown --index /path/to/index ingest
uv run rag --notes /path/to/markdown --index /path/to/index ask "Your question"
```

Or set `RAG_NOTES_DIR` and `RAG_INDEX_DIR` in `.env`. Paths are relative to your current working directory. Run `ingest` after source edits. A query fails when source hashes differ from the manifest; this prevents silently citing a stale index. For an interrupted update or a changed embedding/chunking configuration:

```bash
uv run rag ingest --rebuild
```

The source folder is read-only to the application. Source access rejects paths and symlinks escaping that folder, restricts reads to Markdown, limits document size and tool outputs, and uses literal grep without shell execution. The source directory cannot contain the index directory. Qdrant local mode supports this single-process use; do not run simultaneous CLI commands against the same index. Use a Qdrant server and coordinated ingestion if expanding to multiple workers.

PDF/DOCX extraction, OCR, a web UI, authentication, tenant isolation, and hosted deployment are outside this implementation. The corpus is sent to Gemini only as selected evidence during reasoning, not during local ingestion. This is a runnable local system with reliability checks, not a claim of tested high-scale service behavior.

## Evaluation

```bash
uv run --group dev pytest -q
uv run --group dev ruff check rag tests scripts
uv run rag evaluate --modes dense bm25 hybrid rerank --output runs/retrieval-evaluation.json
```

The included 21-question dataset covers paraphrases, exact identifiers, multiple documents, numerical inputs, contradictory timings, an unspecified refund boundary, and unanswerable questions. Source hashes bind labels to the supplied notes. Regenerate labels only after intentionally reviewing source changes:

```bash
uv run python scripts/build_eval_dataset.py
```

For the answer-level comparison, **this command makes paid Gemini calls for every question and mode**:

```bash
uv run rag evaluate --answers --modes grep dense hybrid rerank full --output runs/answer-evaluation.json
```

| Mode | Behavior |
| --- | --- |
| `grep` | Original exploratory list/grep/read strategy, using Gemini and shared final verification |
| `dense` | Dense retrieval; one question, no corrective loop |
| `bm25` | BM25 retrieval; one question, no corrective loop |
| `hybrid` | Dense + BM25 + RRF; one question, no corrective loop |
| `rerank` | Hybrid + cross-encoder; one question, no corrective loop |
| `full` | Reranked hybrid retrieval + dependency planning + correction |

Non-grep modes share assessment, synthesis, final verification and coverage checks. The grep baseline shares final verification and coverage, so it is a controlled adaptation of the original agent rather than a verbatim replay.

Retrieval metrics: required-source-span recall@6, MRR@6, and novelty-discounted document nDCG@6 (repeat chunks from the same document earn no additional gain). Unanswerable questions are excluded from retrieval recall averages. The `full` and `rerank` one-shot retrieval metrics are identical; only answer-level evaluation exercises planning and correction. Answer evaluation records expected-status match, lexical keyword coverage, citation integrity, abstention on negative cases, errors, elapsed time, and token/request usage. Keyword coverage is **not factual accuracy**. Use the saved full answers for manual factual review.

See `VALIDATION.md` for what was actually executed. No Gemini benchmark results are claimed without an API-backed run. These synthetic notes are too small to establish general retrieval quality.

## Files to read

| File | Responsibility |
| --- | --- |
| `rag/config.py` | Models, source/index paths, retrieval settings and budgets |
| `rag/ingest.py`, `rag/store.py` | Chunking, persistent vectors, versioned source manifest |
| `rag/retrieval.py`, `rag/models.py` | BM25, RRF, embedding model and cross-encoder |
| `rag/schemas.py` | Typed plans, dependency validation, passages, claims, citations and results |
| `rag/pipeline.py` | Dependencies, correction, synthesis and final outcome |
| `rag/verification.py` | Deterministic citation validation and semantic verification |
| `rag/tools.py` | Bounded file tools and arithmetic |
| `rag/llm.py` | Gemini-only provider, stage prompts, shared usage and timeout |
| `rag/baseline.py` | Exploratory file-search baseline |
| `rag/cli.py`, `rag/evaluation.py` | Commands, output and ablation runner |
| `tests/`, `evals/` | Behavioral tests, source-anchored questions, recorded local results |

The original `1-build-tools.py` through `5-structured-output.py` remain as tutorial examples; scripts 3–5 now construct the Gemini model. Their simpler citation schemas are educational, not the verified pipeline. `6-production.py` forwards to the new CLI. `docs/ORIGINAL_README.md` and the other original background notes are retained for attribution and historical context; use this README for current setup and behavior.

Original source: [Dave Ebbelaar's ai-cookbook](https://github.com/daveebbelaar/ai-cookbook/tree/main/knowledge/agentic-rag). The original MIT license is retained in `LICENSE`.
