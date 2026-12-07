"""Original list/grep/read strategy, with the same final support verifier."""

import asyncio

from .llm import Budget
from .schemas import Answer, Coverage, Draft
from .tools import SourceFiles
from .verification import verify_claims


async def run_baseline(question, settings, brain, event=None):
    sources = SourceFiles(settings.notes_dir, settings.max_file_bytes)
    evidence = {}
    budget = Budget(settings)
    emit = event or (lambda data: None)

    def list_files() -> list[str]:
        """List available Markdown documents."""
        return sources.list_files()[:100]

    def grep(pattern: str) -> list[dict]:
        """Search literal text and return bounded passages with citable evidence IDs."""
        try:
            passages = sources.grep(pattern)
            evidence.update({p.id: p for p in passages})
            emit({"event": "grep", "pattern": pattern, "hits": len(passages)})
            return [p.model_dump() for p in passages]
        except (OSError, ValueError, UnicodeError):
            return [{"error": "Search failed; use a short literal pattern"}]

    def read_file(path: str, start_line: int = 1, limit: int = 80) -> dict:
        """Read a bounded source range and register citable evidence."""
        try:
            p = sources.read_file(path, start_line, limit)
            evidence[p.id] = p
            emit({"event": "read", "file": path})
            return p.model_dump()
        except (OSError, ValueError, UnicodeError):
            return {"error": "Invalid source path or line range"}

    try:
        async with asyncio.timeout(budget.remaining()):
            draft = await brain.complete(
                "baseline",
                Draft,
                {"question": question},
                budget,
                tools=[list_files, grep, read_file],
            )
            accepted, errors = await verify_claims(
                draft.claims,
                evidence,
                sources,
                brain,
                budget,
                [p.model_dump() for p in evidence.values()],
            )
            missing = []
            if accepted:
                coverage = await brain.complete(
                    "coverage",
                    Coverage,
                    {"question": question, "verified_claims": [c.model_dump() for c in accepted]},
                    budget,
                )
                if not coverage.complete or coverage.missing_requirements:
                    missing = coverage.missing_requirements or [question]
            if errors:
                missing.append("Some baseline claims failed verification.")
            used = {c.evidence_id for claim in accepted for c in claim.citations}
            return Answer(
                question=question,
                claims=accepted,
                status="insufficient_evidence"
                if not accepted
                else "partial"
                if missing
                else "answered",
                evidence=[evidence[x] for x in sorted(used)],
                missing=missing,
                usage=budget.report(),
            )
    except Exception as exc:
        return Answer(
            question=question,
            status="error",
            usage=budget.report(),
            error=f"{type(exc).__name__}: baseline failed; check configuration and budgets",
        )
