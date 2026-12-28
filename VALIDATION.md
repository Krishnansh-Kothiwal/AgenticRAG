# Validation record

## Historical Baseline (v1, 2026-12-07)

Executed on 2026-12-07 using Python 3.12.16 on Linux, CPU inference.

## Executed checks

- Dependency installation succeeded with the committed uv.lock; PyTorch was the CPU wheel.
- 48 behavioral and integration tests passed (`pytest -q`, 1.39 seconds in this run).
- Ruff checks passed for rag/, tests/, and scripts/.
- Real Sentence Transformers all-MiniLM-L6-v2 weights loaded and produced 384-dimensional vectors.
- Real cross-encoder/ms-marco-MiniLM-L6-v2 weights loaded and scored query/passage pairs.
- Ingested all eight supplied Markdown documents into 73 chunks in local Qdrant.
- Real dense, BM25, RRF and cross-encoder retrieval ran over the 21-question dataset.
- The actual Google SDK request/response path was tested with a mocked HTTP transport; no Gemini server was called.

## Retrieval-only results

| Mode | Required-span recall@6 | MRR@6 | Novel document nDCG@6 | Mean retrieval seconds |
| --- | ---: | ---: | ---: | ---: |
| dense | 0.8611 | 0.7102 | 0.6247 | 0.0087 |
| bm25 | 0.8611 | 0.6759 | 0.6145 | 0.0004 |
| hybrid | 0.9167 | 0.7639 | 0.7080 | 0.0089 |
| rerank | 0.9444 | 0.8704 | 0.7903 | 0.4362 |

The 18 questions with source labels contribute to retrieval metrics; three unanswerable cases are excluded from recall/ranking averages. Timings include per-query retrieval and optional reranking after local models have loaded. The dataset is small, synthetic, source-anchored, and created for this implementation. These numbers do not establish generalization or production performance.

Raw records are in evals/results/retrieval-evaluation.json. Tests use scripted reasoning outputs to exercise failure handling, plus Pydantic AI FunctionModel and actual Google SDK HTTP mocks. Such mocks verify software behavior, not Gemini reasoning quality.

## Not executed (v1 baseline)

**No live Gemini API answer run or paid answer-level benchmark was performed in the 2026-12-07 v1 baseline because no Gemini API key was configured at that time.**

---

## Subsequent Live Experiments (v2, 2026-12-27)

Executed on 2026-12-27 on Windows (Python 3.12.16, CPU inference) with live `gemini-3.5-flash-lite` (Google Gemini API), `deepseekv4.1-flash-1017` (Sarvam Token Factory V2), and `sarvam-prism` (Sarvam Decisions API) against the 991-document HotpotQA Dev Distractor subset (`datasets/hotpotqa/corpus_100/`), with per-question `allowed_files` filtering:

- **100-question adaptive benchmark (`runs/benchmarks/hotpotqa_100_adaptive.json`):** `answered`: 50, `partial`: 41, `insufficient_evidence`: 5, `error`: 4; `required_span_recall@6`: `0.8575`; `mrr@6`: `0.9450`; `citation_integrity_rate`: `1.0000`; normalized `expected_answer` contained in `70/91` answered/partial outputs; total estimated cost `$0.7315`.
- **20-question verified evidence ledger experiment (`runs/benchmarks/hotpotqa_20_handoff_after.json`):** on the 20 `recall@6=1.0` unused-gold cases, all-gold-docs-used improved from `0/20` (`16/40` docs) to `6/20` (`23/40` docs), `answered` improved from `8` to `10`.
- **12-question concise-synthesis & token-budget experiment (`runs/benchmarks/hotpotqa_12_after_fix.json`):** on the 12 non-`answered` questions from the 20-question subset, with `DEEPSEEK_MAX_TOKENS=8192` and direct-answer synthesis prompting, factually correct answers improved from `7/12` to `9/12` and `answered` improved from `0/12` to `3/12` (`$0.0998` total cost).

The application deliberately returns an operational error on provider or budget failures, and rejects unverified final claims. Semantic verification and coverage checks are model judgments, not formal proofs. Source/hash/quote checks and arithmetic execution are deterministic.
