"""Transparent evaluation harness for v1, v2, and 100-question RAG benchmarks.

Clearly separates:
  - ``execution_mode``: ``retrieval_only``, ``mocked``, or ``live``.
  - Deterministic metrics (exact_match, token_f1, keyword_coverage, retrieval
    precision/recall, MRR, nDCG, citation integrity, faithfulness_proxy,
    policy/planner/sufficiency/corrective/abstention metrics, latency, calls,
    tokens, estimated cost).
  - Optional LLM judge metrics (``judge_scores``), stored COMPLETELY SEPARATELY
    from deterministic metrics alongside judge model identity and configuration.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import statistics
import string
import time
from collections import Counter
from dataclasses import replace
from typing import Any, Literal

from pydantic import BaseModel, Field

from .baseline import run_baseline
from .pipeline import Pipeline
from .providers.base import Budget
from .routing import PolicyRouter
from .tools import SourceFiles, digest
from .verification import integrity_errors


class JudgeVerdict(BaseModel):
    answer_correctness: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    correctness_rationale: str = Field(default="", max_length=600)
    faithfulness_rationale: str = Field(default="", max_length=600)


def _normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def exact_match(prediction: str, reference: str | None) -> float | None:
    """Return 1.0 if normalized prediction equals normalized reference, else 0.0."""
    if not reference:
        return None
    return 1.0 if _normalize_text(prediction) == _normalize_text(reference) else 0.0


def token_f1(prediction: str, reference: str | None) -> float | None:
    """Return SQuAD-style token-level F1 score when reference text is supplied."""
    if not reference:
        return None
    pred_tokens = _normalize_text(prediction).split()
    ref_tokens = _normalize_text(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return (2 * precision * recall) / (precision + recall)


def ranking_metrics(hits, gold, k=6):
    if not gold:
        return None
    covered, gains, seen_files = set(), [], set()
    relevant_hits = 0
    first = 0
    for rank, hit in enumerate(hits[:k], 1):
        p = hit.passage
        matches = {
            i
            for i, g in enumerate(gold)
            if p.file == g["file"]
            and p.start_line <= g["end_line"]
            and p.end_line >= g["start_line"]
        }
        if matches:
            relevant_hits += 1
        gains.append(1 if matches and p.file not in seen_files else 0)
        seen_files.add(p.file)
        if matches and first == 0:
            first = rank
        covered |= matches
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len({g["file"] for g in gold}), k)))
    denom = max(len(hits[:k]), 1)
    return {
        f"required_span_recall@{k}": len(covered) / len(gold),
        f"retrieval_precision@{k}": relevant_hits / denom,
        f"context_relevance@{k}": relevant_hits / denom,
        f"mrr@{k}": 1 / first if first else 0.0,
        f"novel_document_ndcg@{k}": min(dcg / ideal, 1.0) if ideal > 0 else 0.0,
    }


def keyword_coverage(text, groups):
    if not groups:
        return None
    text = text.casefold()
    return sum(any(option.casefold() in text for option in group) for group in groups) / len(groups)


async def compare_routing_policies(
    dataset,
    settings,
    brain,
    prism_client=None,
    *,
    execution_mode: Literal["mocked", "live"] = "live",
) -> dict[str, Any]:
    """Compare Sarvam Prism vs DeepSeek-only routing on labeled questions."""
    rows = [
        json.loads(line)
        for line in dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labeled = [r for r in rows if r.get("expected_strategy")]
    if not labeled:
        raise ValueError("Dataset contains no 'expected_strategy' labels for routing comparison.")

    configs: list[tuple[str, Any | None]] = [("deepseek_only", None)]
    if prism_client is not None:
        configs.append(("prism_with_deepseek_fallback", prism_client))

    summary: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []

    for label, client in configs:
        cfg = replace(settings, enable_prism=(label != "deepseek_only"))
        router = PolicyRouter(cfg, brain, prism_client=client)
        correct = 0
        fallbacks = 0
        latencies: list[float] = []
        costs: list[float] = []
        for row in labeled:
            budget = Budget(cfg)
            t0 = time.monotonic()
            decision = await router.decide(row["question"], budget)
            elapsed_ms = (time.monotonic() - t0) * 1000
            matched = decision.strategy == row["expected_strategy"]
            if matched:
                correct += 1
            if decision.fallback_used:
                fallbacks += 1
            latencies.append(elapsed_ms)
            report = budget.report()
            costs.append(report.get("estimated_cost_usd", 0.0))
            records.append(
                {
                    "router": label,
                    "id": row["id"],
                    "expected_strategy": row["expected_strategy"],
                    "predicted_strategy": decision.strategy,
                    "correct": matched,
                    "source": decision.source,
                    "confidence": decision.confidence,
                    "fallback_used": decision.fallback_used,
                    "fallback_reason": decision.fallback_reason,
                    "latency_ms": round(elapsed_ms, 2),
                    "estimated_cost_usd": report.get("estimated_cost_usd", 0.0),
                }
            )
        summary[label] = {
            "execution_mode": execution_mode,
            "questions": len(labeled),
            "policy_accuracy": correct / len(labeled),
            "fallback_rate": fallbacks / len(labeled),
            "mean_latency_ms": round(statistics.mean(latencies), 2),
            "total_estimated_cost_usd": round(sum(costs), 8),
        }

    return {
        "dataset": str(dataset),
        "execution_mode": execution_mode,
        "summary": summary,
        "records": records,
    }


async def evaluate(
    dataset,
    retriever,
    settings,
    brain=None,
    modes=None,
    *,
    router: PolicyRouter | None = None,
    judge: bool = False,
    judge_brain=None,
    execution_mode: Literal["retrieval_only", "mocked", "live"] | None = None,
):
    modes = modes or ["dense", "hybrid", "rerank", "full"]
    allowed = {"dense", "bm25", "hybrid", "rerank", "full", "grep", "adaptive"}
    if set(modes) - allowed:
        raise ValueError("Unknown evaluation modes")
    if "grep" in modes and brain is None:
        raise ValueError("The exploratory grep baseline needs --answers and configured API keys")
    if execution_mode is None:
        execution_mode = "retrieval_only" if brain is None else "live"

    active_judge = judge_brain or brain
    if judge and active_judge is None:
        raise ValueError("--judge requires --answers and a configured judge model.")

    rows = [
        json.loads(line)
        for line in dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("Empty evaluation dataset")
    sources = SourceFiles(settings.notes_dir, settings.max_file_bytes)
    for row in rows:
        for file, expected in row.get("source_hashes", {}).items():
            if digest(sources.text(file)) != expected:
                raise ValueError(f"Evaluation labels are stale for {file}; regenerate labels")

    records = []
    judge_config: dict[str, Any] | None = None
    if judge:
        judge_config = {
            "enabled": True,
            "model": settings.deepseek_model,
            "provider": "sarvam",
            "reasoning_effort": settings.deepseek_reasoning_effort,
            "note": "Judge scores are stored separately and never overwrite deterministic metrics.",
        }

    for mode in modes:
        for row in rows:
            started = time.monotonic()
            result: dict[str, Any] = {
                "id": row["id"],
                "mode": mode,
                "question": row["question"],
                "execution_mode": execution_mode,
            }
            allowed_files = (
                set(row["candidate_files"]) if row.get("candidate_files") else None
            )
            if mode != "grep":
                search_mode = "rerank" if mode in {"full", "adaptive"} else mode
                hits = (
                    await asyncio.to_thread(
                        retriever.search,
                        row["question"],
                        search_mode,
                        allowed_files=allowed_files,
                    )
                    if allowed_files is not None
                    else await asyncio.to_thread(retriever.search, row["question"], search_mode)
                )
                result["retrieval"] = ranking_metrics(hits, row.get("gold", []))
                result["retrieved_ids"] = [h.passage.id for h in hits]
                result["retrieval_seconds"] = time.monotonic() - started
            if brain:
                if mode == "grep":
                    answer = await run_baseline(row["question"], settings, brain)
                else:
                    pipe = Pipeline(settings, retriever, brain, router=router)
                    answer = (
                        await pipe.run(row["question"], mode, allowed_files=allowed_files)
                        if allowed_files is not None
                        else await pipe.run(row["question"], mode)
                    )
                result["answer"] = answer.model_dump()
                text = (
                    answer.direct_answer
                    if answer.status == "direct" and answer.direct_answer
                    else " ".join(c.text for c in answer.claims)
                )
                ref = row.get("expected_answer")
                result["exact_match"] = exact_match(text, ref)
                result["token_f1"] = token_f1(text, ref)
                result["answer_keyword_coverage"] = keyword_coverage(text, row.get("keywords", []))
                expected_statuses = row.get("expected_statuses", [])
                if expected_statuses:
                    result["expected_status_match"] = answer.status in expected_statuses
                cited = {p.id: p for p in answer.evidence}
                checks = [not integrity_errors(c, cited, sources) for c in answer.claims]
                result["citation_integrity_rate"] = sum(checks) / len(checks) if checks else None
                result["faithfulness_proxy"] = (
                    1.0 if answer.claims and all(checks) else 0.0 if answer.claims else None
                )
                if row.get("unanswerable"):
                    result["correct_abstention"] = answer.status == "insufficient_evidence"
                if row.get("expected_strategy") and answer.policy_decision:
                    result["policy_accuracy"] = (
                        answer.policy_decision.get("strategy") == row["expected_strategy"]
                    )
                if answer.plan is not None and row.get("expected_strategy") in {
                    "SINGLE_HOP",
                    "MULTI_HOP",
                }:
                    expected_multi = row["expected_strategy"] == "MULTI_HOP"
                    actual_multi = len(answer.plan.steps) > 1 or answer.strategy == "multi_hop"
                    result["planner_accuracy"] = actual_multi == expected_multi
                if answer.steps:
                    if row.get("unanswerable"):
                        result["sufficiency_accuracy"] = all(
                            s.status != "resolved" for s in answer.steps
                        )
                    elif row.get("has_conflict"):
                        result["sufficiency_accuracy"] = any(
                            s.status == "conflicting" for s in answer.steps
                        )
                    elif row.get("gold"):
                        result["sufficiency_accuracy"] = any(
                            s.status == "resolved" for s in answer.steps
                        )
                    corrected = any(s.rounds > 1 for s in answer.steps)
                    if corrected:
                        result["corrective_effectiveness"] = any(
                            s.status == "resolved" and s.rounds > 1 for s in answer.steps
                        )
                if judge and active_judge is not None and answer.status != "error":
                    judge_budget = Budget(settings)
                    verdict: JudgeVerdict = await active_judge.complete(
                        "judge",
                        JudgeVerdict,
                        {
                            "question": row["question"],
                            "candidate_answer": text,
                            "reference_answer": ref,
                            "retrieved_evidence": [p.model_dump() for p in answer.evidence[:8]],
                        },
                        judge_budget,
                    )
                    # Stored strictly separate from deterministic metrics.
                    result["judge_scores"] = {
                        "model": settings.deepseek_model,
                        "answer_correctness": verdict.answer_correctness,
                        "faithfulness": verdict.faithfulness,
                        "correctness_rationale": verdict.correctness_rationale,
                        "faithfulness_rationale": verdict.faithfulness_rationale,
                        "usage": judge_budget.report(),
                    }
                result["error"] = answer.status == "error"
            records.append(result)

    summary = {}
    judge_summary: dict[str, dict[str, Any]] = {}
    for mode in modes:
        subset = [r for r in records if r["mode"] == mode]
        values: dict[str, Any] = {"execution_mode": execution_mode}
        keys = {key for r in subset for key in (r.get("retrieval") or {})}
        for key in sorted(keys):
            values[key] = statistics.mean(r["retrieval"][key] for r in subset if r.get("retrieval"))
        for key in [
            "retrieval_seconds",
            "exact_match",
            "token_f1",
            "answer_keyword_coverage",
            "expected_status_match",
            "citation_integrity_rate",
            "faithfulness_proxy",
            "correct_abstention",
            "policy_accuracy",
            "planner_accuracy",
            "sufficiency_accuracy",
            "corrective_effectiveness",
            "error",
        ]:
            samples = [r[key] for r in subset if r.get(key) is not None]
            if samples:
                values[key] = statistics.mean(samples)
        if brain:
            for key in [
                "requests",
                "model_calls",
                "input_tokens",
                "output_tokens",
                "estimated_cost_usd",
                "elapsed_seconds",
            ]:
                values[f"mean_{key}"] = statistics.mean(
                    r["answer"]["usage"].get(key, 0) for r in subset
                )
        summary[mode] = values

        if judge:
            judged = [r["judge_scores"] for r in subset if r.get("judge_scores")]
            if judged:
                judge_summary[mode] = {
                    "count": len(judged),
                    "mean_answer_correctness": statistics.mean(
                        j["answer_correctness"] for j in judged
                    ),
                    "mean_faithfulness": statistics.mean(j["faithfulness"] for j in judged),
                }

    report: dict[str, Any] = {
        "dataset": str(dataset),
        "execution_mode": execution_mode,
        "questions": len(rows),
        "notes": [
            f"Execution mode: {execution_mode}. Never conflate mocked tests with live benchmarks.",
            "Keyword coverage and faithfulness_proxy are deterministic proxies, not formal proofs.",
            "exact_match and token_f1 are computed only when rows supply expected_answer.",
            "Judge scores (when --judge is enabled) are kept separate from deterministic metrics.",
        ],
        "summary": summary,
        "records": records,
    }
    if judge:
        report["judge_config"] = judge_config
        report["judge_summary"] = judge_summary
    return report
