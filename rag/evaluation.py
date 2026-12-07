"""Small transparent ablations; keyword coverage is NOT a factual-accuracy score."""

import asyncio
import json
import math
import statistics
import time

from .baseline import run_baseline
from .pipeline import Pipeline
from .tools import SourceFiles, digest
from .verification import integrity_errors


def ranking_metrics(hits, gold, k=6):
    if not gold:
        return None
    covered, gains, seen_files = set(), [], set()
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
        gains.append(1 if matches and p.file not in seen_files else 0)
        seen_files.add(p.file)
        if matches and first == 0:
            first = rank
        covered |= matches
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    # First relevant chunk of each document earns gain; duplicate chunks earn none.
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len({g["file"] for g in gold}), k)))
    return {
        f"required_span_recall@{k}": len(covered) / len(gold),
        f"mrr@{k}": 1 / first if first else 0,
        f"novel_document_ndcg@{k}": min(dcg / ideal, 1.0),
    }


def keyword_coverage(text, groups):
    if not groups:
        return None
    text = text.casefold()
    return sum(any(option.casefold() in text for option in group) for group in groups) / len(groups)


async def evaluate(dataset, retriever, settings, brain=None, modes=None):
    modes = modes or ["dense", "hybrid", "rerank", "full"]
    allowed = {"dense", "bm25", "hybrid", "rerank", "full", "grep"}
    if set(modes) - allowed:
        raise ValueError("Unknown evaluation modes")
    if "grep" in modes and brain is None:
        raise ValueError("The exploratory grep baseline needs --answers and a Gemini key")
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
    for mode in modes:
        for row in rows:
            started = time.monotonic()
            result = {"id": row["id"], "mode": mode, "question": row["question"]}
            if mode != "grep":
                search_mode = "rerank" if mode == "full" else mode
                hits = await asyncio.to_thread(retriever.search, row["question"], search_mode)
                result["retrieval"] = ranking_metrics(hits, row["gold"])
                result["retrieved_ids"] = [h.passage.id for h in hits]
                result["retrieval_seconds"] = time.monotonic() - started
            if brain:
                if mode == "grep":
                    answer = await run_baseline(row["question"], settings, brain)
                else:
                    answer = await Pipeline(settings, retriever, brain).run(row["question"], mode)
                result["answer"] = answer.model_dump()
                text = " ".join(c.text for c in answer.claims)
                result["answer_keyword_coverage"] = keyword_coverage(text, row.get("keywords", []))
                result["expected_status_match"] = answer.status in row.get("expected_statuses", [])
                cited = {p.id: p for p in answer.evidence}
                checks = [not integrity_errors(c, cited, sources) for c in answer.claims]
                result["citation_integrity_rate"] = sum(checks) / len(checks) if checks else None
                if row.get("unanswerable"):
                    result["correct_abstention"] = answer.status == "insufficient_evidence"
                result["error"] = answer.status == "error"
            records.append(result)
    summary = {}
    for mode in modes:
        subset = [r for r in records if r["mode"] == mode]
        values = {}
        keys = {key for r in subset for key in (r.get("retrieval") or {})}
        for key in sorted(keys):
            values[key] = statistics.mean(r["retrieval"][key] for r in subset if r.get("retrieval"))
        for key in [
            "retrieval_seconds",
            "answer_keyword_coverage",
            "expected_status_match",
            "citation_integrity_rate",
            "correct_abstention",
            "error",
        ]:
            samples = [r[key] for r in subset if r.get(key) is not None]
            if samples:
                values[key] = statistics.mean(samples)
        if brain:
            for key in ["requests", "input_tokens", "output_tokens", "elapsed_seconds"]:
                values[f"mean_{key}"] = statistics.mean(
                    r["answer"]["usage"].get(key, 0) for r in subset
                )
        summary[mode] = values
    return {
        "dataset": str(dataset),
        "questions": len(rows),
        "notes": [
            "Tiny synthetic corpus; results do not establish production quality.",
            "Keyword coverage is lexical matching, not factual correctness.",
            "Full and rerank have identical one-shot retrieval metrics; only --answers measures planning/correction.",
            "The grep baseline shares final verification for a fairer retrieval-strategy comparison.",
        ],
        "summary": summary,
        "records": records,
    }
