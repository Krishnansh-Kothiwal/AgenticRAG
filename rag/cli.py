import argparse
import asyncio
import importlib.util
import json
import sys
from pathlib import Path

from .config import Settings
from .schemas import Answer


def render(answer: Answer) -> str:
    rows = [f"Status: {answer.status}"]
    if answer.strategy:
        rows.append(f"Strategy: {answer.strategy}")
    rows.append("")
    if answer.status == "direct" and answer.direct_answer:
        rows.append("[DIRECT ANSWER - NOT GROUNDED IN RETRIEVED DOCUMENTS]")
        rows.append(answer.direct_answer)
    by_id = {p.id: p for p in answer.evidence}
    for claim in answer.claims:
        rows.append(f"- {claim.text}")
        for c in claim.citations:
            p = by_id[c.evidence_id]
            loc = p.uri or p.file
            rows.append(f"  [{p.source_type}] [{loc}:{c.start_line}-{c.end_line}]")
            rows.append(f"  > {c.quote}")
            if p.kind == "calculation":
                rows.extend(
                    f"  Input: {by_id[i].file}:{by_id[i].start_line}-{by_id[i].end_line}"
                    for i in p.derived_from
                )
    if answer.missing:
        rows.extend(["", "Unresolved:", *(f"- {x}" for x in answer.missing)])
    if answer.error:
        rows.extend(["", answer.error])
    rows.extend(["", "Usage: " + json.dumps(answer.usage)])
    return "\n".join(rows)


def make_parser():
    p = argparse.ArgumentParser(
        description="Agentic RAG v2 — Gemma 4 31B (Gemini) + DeepSeek V4.1 Flash (Sarvam Token Factory)"
    )
    p.add_argument("--notes", type=Path, help="Override the Markdown source directory")
    p.add_argument("--index", type=Path, help="Override the local index directory")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Inspect configuration without model downloads or API calls")

    ingest = sub.add_parser("ingest", help="Build or update the source index")
    ingest.add_argument("--rebuild", action="store_true")

    ask = sub.add_parser("ask", help="Answer a question")
    ask.add_argument("question")
    ask.add_argument(
        "--mode",
        choices=["adaptive", "full", "dense", "hybrid", "rerank", "bm25", "grep"],
        default="full",
    )
    ask.add_argument("--allow-direct", action="store_true", help="Permit ungrounded DIRECT answers")
    ask.add_argument("--enable-prism", action="store_true", help="Use Sarvam Prism for policy routing")
    ask.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "high", "max"],
        default=None,
        help="Override DEEPSEEK_REASONING_EFFORT for this run",
    )
    ask.add_argument("--json", action="store_true")
    ask.add_argument("--trace", type=Path, help="JSONL events; includes retrieved source text")
    ask.add_argument("--output", type=Path, help="Save the structured answer as JSON")

    search = sub.add_parser("search", help="Inspect retrieval without an LLM call")
    search.add_argument("query")
    search.add_argument("--mode", choices=["dense", "bm25", "hybrid", "rerank"], default="rerank")

    evaluate = sub.add_parser("evaluate", help="Run retrieval or answer ablations")
    evaluate.add_argument("--dataset", type=Path, default=Path("evals/questions.jsonl"))
    evaluate.add_argument(
        "--answers", action="store_true", help="Also run paid live LLM answer evaluations"
    )
    evaluate.add_argument(
        "--judge",
        action="store_true",
        help="Run optional LLM semantic judge (stored separately from deterministic metrics)",
    )
    evaluate.add_argument(
        "--modes", nargs="+", default=["dense", "hybrid", "rerank", "full"]
    )
    evaluate.add_argument("--allow-direct", action="store_true")
    evaluate.add_argument("--enable-prism", action="store_true")
    evaluate.add_argument("--output", type=Path, default=Path("runs/evaluation.json"))

    eval_provider = sub.add_parser(
        "eval-provider", help="Run a live smoke evaluation for one provider (requires API key)"
    )
    eval_provider.add_argument("--provider", choices=["gemini", "deepseek", "prism"], required=True)
    eval_provider.add_argument("--output", type=Path, default=None)

    eval_routing = sub.add_parser(
        "eval-routing",
        help="Compare Sarvam Prism vs DeepSeek-only routing on labeled dataset (live API calls)",
    )
    eval_routing.add_argument("--dataset", type=Path, default=Path("evals/v2_questions.jsonl"))
    eval_routing.add_argument("--allow-direct", action="store_true")
    eval_routing.add_argument("--output", type=Path, default=Path("runs/routing-comparison.json"))
    return p


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _build_brain(settings: Settings):
    """Build MultiModelBrain using explicit Gemini + Sarvam credentials (never silent Gemini-only)."""
    from .credentials import CredentialError

    missing = []
    if not settings.api_key:
        missing.append("GEMINI_API_KEY")
    if not settings.sarvam_api_key:
        missing.append("SARVAM_API_KEY")
    if missing:
        raise CredentialError(
            "Set " + " and ".join(missing) + " in .env or Streamlit Secrets."
        )
    from .llm import MultiModelBrain

    return MultiModelBrain(settings)


async def _run_live_provider_check(provider: str, settings: Settings) -> dict:
    from .providers.base import Budget
    from .schemas import DirectAnswer, RouteDecisionOutput

    budget = Budget(settings)
    if provider == "gemini":
        from .providers.gemini import GeminiAdapter

        adapter = GeminiAdapter(settings)
        out = await adapter.complete(
            "direct",
            DirectAnswer,
            {"question": "Reply with exactly: OK"},
            budget,
        )
        return {
            "execution_mode": "live",
            "provider": "gemini",
            "model": settings.model,
            "ok": True,
            "output_preview": out.answer[:120],
            "usage": budget.report(),
        }
    if provider == "deepseek":
        from .providers.sarvam import SarvamDeepSeekAdapter

        adapter = SarvamDeepSeekAdapter(settings)
        out = await adapter.complete(
            "route",
            RouteDecisionOutput,
            {
                "question": "Why does the nightly deploy run at 03:47 UTC?",
                "allow_direct_answers": False,
            },
            budget,
        )
        return {
            "execution_mode": "live",
            "provider": "sarvam",
            "model": settings.deepseek_model,
            "base_url": settings.deepseek_base_url,
            "reasoning_effort": settings.deepseek_reasoning_effort,
            "ok": True,
            "decision": out.model_dump(),
            "usage": budget.report(),
        }
    from .providers.prism import PrismClient

    client = PrismClient(settings)
    decision = await client.classify_policy(
        "Why does the nightly deploy run at 03:47 UTC?",
        allow_direct_answers=False,
        budget=budget,
    )
    return {
        "execution_mode": "live",
        "provider": "prism",
        "model": settings.prism_model,
        "endpoint": settings.prism_endpoint,
        "ok": True,
        "decision": decision.model_dump(),
        "usage": budget.report(),
    }


def main(argv=None):
    args = make_parser().parse_args(argv)
    settings = Settings.from_env()
    if args.notes:
        settings.notes_dir = args.notes.resolve()
    if args.index:
        settings.index_dir = args.index.resolve()
    if getattr(args, "allow_direct", False):
        settings.allow_direct_answers = True
    if getattr(args, "enable_prism", False):
        settings.enable_prism = True
    if getattr(args, "reasoning_effort", None):
        settings.deepseek_reasoning_effort = args.reasoning_effort
    settings.__post_init__()
    trace = None
    index = None
    try:
        if args.command == "doctor":
            checks = {
                "gemini_key_configured": bool(settings.api_key),
                "sarvam_key_configured": bool(settings.sarvam_api_key),
                "gemini_model": settings.model,
                "gemini_fallback_model": settings.fallback_model,
                "gemini_max_concurrency": settings.gemini_max_concurrency,
                "gemini_min_request_interval_seconds": settings.gemini_min_request_interval_seconds,
                "deepseek_provider": "sarvam",
                "deepseek_model": settings.deepseek_model,
                "deepseek_base_url": settings.deepseek_base_url,
                "deepseek_reasoning_effort": settings.deepseek_reasoning_effort,
                "deepseek_max_tokens": settings.deepseek_max_tokens,
                "prism_enabled": settings.enable_prism,
                "prism_model": settings.prism_model,
                "prism_endpoint": settings.prism_endpoint,
                "prism_confidence_threshold": settings.prism_confidence_threshold,
                "allow_direct_answers": settings.allow_direct_answers,
                "notes_directory": str(settings.notes_dir),
                "notes_exist": settings.notes_dir.is_dir(),
                "index_exists": (settings.index_dir / "manifest.json").exists(),
                "device": settings.device,
                "dependencies": {
                    x: (
                        __import__(x) is not None
                        and (x != "openai" or hasattr(__import__(x), "AsyncOpenAI"))
                    )
                    if importlib.util.find_spec(x) is not None
                    else False
                    for x in [
                        "pydantic_ai",
                        "openai",
                        "httpx",
                        "qdrant_client",
                        "sentence_transformers",
                        "torch",
                        "streamlit",
                    ]
                },
            }
            print(json.dumps(checks, indent=2))
            return 0

        if args.command == "eval-provider":
            report = asyncio.run(_run_live_provider_check(args.provider, settings))
            if args.output:
                save_json(args.output, report)
            print(json.dumps(report, indent=2))
            return 0

        if args.command == "eval-routing":
            from .evaluation import compare_routing_policies
            from .providers.prism import PrismClient
            from .providers.sarvam import SarvamDeepSeekAdapter

            reasoner = SarvamDeepSeekAdapter(settings)
            prism = PrismClient(settings) if settings.sarvam_api_key else None
            report = asyncio.run(
                compare_routing_policies(
                    args.dataset,
                    settings,
                    reasoner,
                    prism_client=prism,
                    execution_mode="live",
                )
            )
            save_json(args.output, report)
            print(json.dumps(report["summary"], indent=2))
            print(f"Saved {args.output}")
            return 0

        brain = None
        router = None
        if args.command == "ask" or (args.command == "evaluate" and args.answers):
            brain = _build_brain(settings)
            from .providers.prism import PrismClient
            from .routing import PolicyRouter

            prism = (
                PrismClient(settings)
                if (settings.enable_prism and settings.sarvam_api_key)
                else None
            )
            router = PolicyRouter(settings, brain, prism_client=prism)

        if args.command == "ask" and args.trace:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            trace = args.trace.open("w", encoding="utf-8")

        def event(data):
            print(f"[{data['event']}] " + str(data.get("step", "")), file=sys.stderr)
            if trace:
                trace.write(json.dumps(data, ensure_ascii=False) + "\n")
                trace.flush()

        if args.command == "ask" and args.mode == "grep":
            from .baseline import run_baseline

            answer = asyncio.run(run_baseline(args.question, settings, brain, event))
        else:
            from .models import Embedder, Reranker
            from .retrieval import Retriever
            from .store import Index

            embedder = Embedder(settings.embedding_model, settings.device)
            index = Index(settings, embedder)
            if args.command == "ingest":
                print(json.dumps(index.ingest(args.rebuild), indent=2))
                return 0
            index.load()
            needs_reranker = args.command == "evaluate" or args.mode in {
                "full",
                "rerank",
                "adaptive",
            }
            reranker = (
                Reranker(settings.reranker_model, settings.device) if needs_reranker else None
            )
            retriever = Retriever(index, reranker)
            if args.command == "search":
                print(
                    json.dumps(
                        [h.model_dump() for h in retriever.search(args.query, args.mode)],
                        indent=2,
                        ensure_ascii=False,
                    )
                )
                return 0
            if args.command == "evaluate":
                from .evaluation import evaluate

                report = asyncio.run(
                    evaluate(
                        args.dataset,
                        retriever,
                        settings,
                        brain if args.answers else None,
                        args.modes,
                        router=router,
                        judge=args.judge,
                        execution_mode="live" if args.answers else "retrieval_only",
                    )
                )
                save_json(args.output, report)
                print(json.dumps(report["summary"], indent=2))
                if report.get("judge_summary"):
                    print("Judge Summary (separate):", json.dumps(report["judge_summary"], indent=2))
                print(f"Saved {args.output}")
                return 0
            from .pipeline import Pipeline

            answer = asyncio.run(
                Pipeline(settings, retriever, brain, event, router=router).run(
                    args.question, args.mode
                )
            )
        if args.output:
            save_json(args.output, answer.model_dump())
        print(answer.model_dump_json(indent=2) if args.json else render(answer))
        return 2 if answer.status == "error" else 0
    except (ValueError, OSError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    finally:
        if index:
            index.close()
        if trace:
            trace.close()


if __name__ == "__main__":
    raise SystemExit(main())
