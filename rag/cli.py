import argparse
import asyncio
import importlib.util
import json
import sys
from pathlib import Path

from .config import Settings
from .schemas import Answer


def render(answer: Answer) -> str:
    rows = [f"Status: {answer.status}", ""]
    by_id = {p.id: p for p in answer.evidence}
    for claim in answer.claims:
        rows.append(f"- {claim.text}")
        for c in claim.citations:
            p = by_id[c.evidence_id]
            rows.append(f"  [{p.file}:{c.start_line}-{c.end_line}]")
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
    p = argparse.ArgumentParser(description="Gemini hybrid agentic RAG over local Markdown")
    p.add_argument("--notes", type=Path, help="Override the Markdown source directory")
    p.add_argument("--index", type=Path, help="Override the local index directory")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Inspect configuration without model downloads or API calls")
    ingest = sub.add_parser("ingest", help="Build or update the source index")
    ingest.add_argument("--rebuild", action="store_true")
    ask = sub.add_parser("ask", help="Answer a question")
    ask.add_argument("question")
    ask.add_argument(
        "--mode", choices=["full", "dense", "hybrid", "rerank", "bm25", "grep"], default="full"
    )
    ask.add_argument("--json", action="store_true")
    ask.add_argument("--trace", type=Path, help="JSONL events; includes retrieved source text")
    ask.add_argument("--output", type=Path, help="Save the structured answer as JSON")
    search = sub.add_parser("search", help="Inspect retrieval without a Gemini call")
    search.add_argument("query")
    search.add_argument("--mode", choices=["dense", "bm25", "hybrid", "rerank"], default="rerank")
    evaluate = sub.add_parser("evaluate", help="Run retrieval or answer ablations")
    evaluate.add_argument("--dataset", type=Path, default=Path("evals/questions.jsonl"))
    evaluate.add_argument(
        "--answers", action="store_true", help="Also run paid Gemini answer evaluations"
    )
    evaluate.add_argument("--modes", nargs="+", default=["dense", "hybrid", "rerank", "full"])
    evaluate.add_argument("--output", type=Path, default=Path("runs/evaluation.json"))
    return p


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None):
    args = make_parser().parse_args(argv)
    settings = Settings.from_env()
    if args.notes:
        settings.notes_dir = args.notes.resolve()
    if args.index:
        settings.index_dir = args.index.resolve()
    settings.__post_init__()
    trace = None
    index = None
    try:
        if args.command == "doctor":
            checks = {
                "gemini_key_configured": bool(settings.api_key),
                "gemini_model": settings.model,
                "notes_directory": str(settings.notes_dir),
                "notes_exist": settings.notes_dir.is_dir(),
                "index_exists": (settings.index_dir / "manifest.json").exists(),
                "device": settings.device,
                "dependencies": {
                    x: importlib.util.find_spec(x) is not None
                    for x in ["pydantic_ai", "qdrant_client", "sentence_transformers", "torch"]
                },
            }
            print(json.dumps(checks, indent=2))
            return 0
        if args.command == "ask" or (args.command == "evaluate" and args.answers):
            from .llm import Gemini

            brain = Gemini(settings)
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
            needs_reranker = args.command == "evaluate" or args.mode in {"full", "rerank"}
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
                    )
                )
                save_json(args.output, report)
                print(json.dumps(report["summary"], indent=2))
                print(f"Saved {args.output}")
                return 0
            from .pipeline import Pipeline

            answer = asyncio.run(
                Pipeline(settings, retriever, brain, event).run(args.question, args.mode)
            )
        if args.output:
            save_json(args.output, answer.model_dump())
        print(answer.model_dump_json(indent=2) if args.json else render(answer))
        return 2 if answer.status == "error" else 0
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    finally:
        if index:
            index.close()
        if trace:
            trace.close()


if __name__ == "__main__":
    raise SystemExit(main())
