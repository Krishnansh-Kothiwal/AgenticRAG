# Validation record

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

## Not executed

**No live Gemini API answer run or paid answer-level benchmark was performed because no Gemini API key was configured in this workspace.** Planner quality, semantic support checking, real quota behavior, and end-to-end answer quality therefore remain to be evaluated with your key. The runnable command is:

```bash
uv run rag evaluate --answers --modes grep dense hybrid rerank full --output runs/answer-evaluation.json
```

The application deliberately returns an operational error on provider or budget failures, and rejects unverified final claims. Semantic verification and coverage checks are model judgments, not formal proofs. Source/hash/quote checks and arithmetic execution are deterministic.
