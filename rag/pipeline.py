"""Explicit controller: plan → retrieve → assess/correct → synthesize → verify."""

import asyncio
import json
import logging
import re
from collections.abc import Callable

from .config import Settings
from .llm import Budget
from .schemas import Answer, Assessment, Coverage, Draft, Passage, Plan, Step, StepResult
from .tools import SourceFiles, digest
from .tools import calculate as arithmetic
from .verification import verify_claims

logger = logging.getLogger(__name__)


class Pipeline:
    def __init__(self, settings: Settings, retriever, brain, event: Callable | None = None):
        self.settings = settings
        self.retriever = retriever
        self.brain = brain
        self.sources = SourceFiles(settings.notes_dir, settings.max_file_bytes)
        self.event = event or (lambda event: None)

    def emit(self, kind: str, **data):
        self.event({"event": kind, **data})

    def packet(self, evidence: dict[str, Passage], preferred_ids=()) -> list[dict]:
        result, length = [], 0
        # Preserve verified supporting passages first, then prefer the newest corrective
        # evidence. Old broad matches must not crowd newly targeted reads out of context.
        ordered = list(dict.fromkeys([*preferred_ids, *reversed(evidence)]))
        for ident in ordered:
            p = evidence[ident]
            item = p.model_dump()
            size = len(json.dumps(item))
            if length + size > self.settings.max_context_chars:
                continue
            result.append(item)
            length += size
        return result

    async def run(self, question: str, mode: str = "full") -> Answer:
        if not question.strip() or len(question) > 5000:
            raise ValueError("Question must contain 1–5000 characters")
        budget = Budget(self.settings)
        evidence: dict[str, Passage] = {}
        results: dict[str, StepResult] = {}
        plan = None
        try:
            self.retriever.index.assert_fresh()
            async with asyncio.timeout(budget.remaining()):
                if mode == "full":
                    plan = await self.brain.complete(
                        "plan",
                        Plan,
                        {"question": question, "max_steps": self.settings.max_steps},
                        budget,
                    )
                    if len(plan.steps) > self.settings.max_steps:
                        raise ValueError("Planner exceeded the configured step limit")
                else:
                    plan = Plan(steps=[Step(id="s1", question=question, required_facts=[question])])
                self.emit("plan", plan=plan.model_dump())
                pending = {s.id: s for s in plan.steps}
                while pending:
                    ready = [s for s in pending.values() if set(s.depends_on) <= results.keys()]
                    if not ready:
                        raise ValueError("Plan has unresolved dependencies")
                    # Independent retrieval/assessment tasks share one usage budget and deadline.
                    batch = await asyncio.gather(
                        *[self.resolve(s, results, evidence, budget, mode) for s in ready]
                    )
                    for outcome in batch:
                        results[outcome.step_id] = outcome
                        pending.pop(outcome.step_id)
                output = await self.finish(question, plan, list(results.values()), evidence, budget)
                self.retriever.index.assert_fresh()
                return output
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            diagnostic = getattr(self.brain, "last_error", None)
            if diagnostic:
                logger.exception(
                    "GEMINI REQUEST FAILED | %s",
                    json.dumps(diagnostic, ensure_ascii=False, default=str),
                )
            else:
                logger.exception(
                    "PIPELINE FAILED OUTSIDE GEMINI REQUEST | "
                    "exception=%s message=%s",
                    type(exc).__name__,
                    str(exc),
                )
            # Preserve exact failure location in the returned answer.
            if diagnostic:
                message = (
                    f"Stage: {diagnostic['stage']}\n"
                    f"Model: {diagnostic['model']}\n"
                    f"Exception: {diagnostic['exception']}\n"
                    f"HTTP status: {diagnostic['status_code']}\n"
                    f"Provider code: {diagnostic['provider_error_code']}\n"
                    f"Provider type: {diagnostic['provider_error_type']}\n"
                    f"Provider response: {diagnostic['provider_body']}\n"
                    f"Retry after: {diagnostic['retry_after']}\n"
                    f"Underlying cause: {diagnostic['cause_type']}: "
                    f"{diagnostic['cause_message']}"
                )
            else:
                message = (
                    f"Failure outside model request: "
                    f"{type(exc).__name__}: {str(exc)}"
                )
            return Answer(
                question=question,
                status="error",
                plan=plan,
                steps=list(results.values()),
                usage=budget.report(),
                error=message,
            )

    async def resolve(self, step, results, evidence, budget, mode):
        dependencies = [results[x] for x in step.depends_on]
        if any(r.status != "resolved" for r in dependencies):
            self.emit("blocked", step=step.id)
            return StepResult(step_id=step.id, status="blocked", missing=[step.question])
        query = step.question
        for dependency in dependencies:
            supported = "; ".join(c.text for c in dependency.findings)
            query = query.replace("{{" + dependency.step_id + "}}", supported[:1000])
        if re.search(r"\{\{.+?\}\}", query):
            return StepResult(step_id=step.id, status="blocked", missing=[step.question])
        local: dict[str, Passage] = {}
        seen_queries = set()
        assessment = None
        correction_limit = self.settings.correction_rounds if mode == "full" else 0
        corrections = [query[:3000]]
        previous_fingerprint = None
        for round_number in range(correction_limit + 1):
            budget.remaining()
            before = set(local)
            for search in corrections[:3]:
                search = search.strip()[:3000]
                if not search or search.casefold() in seen_queries:
                    continue
                seen_queries.add(search.casefold())
                search_mode = "full" if mode == "full" else mode
                hits = await asyncio.to_thread(self.retriever.search, search, search_mode)
                self.emit(
                    "retrieval",
                    step=step.id,
                    round=round_number,
                    query=search,
                    hits=[h.model_dump() for h in hits],
                )
                for h in hits:
                    local[h.passage.id] = h.passage
            if assessment is not None:
                for request in assessment.reads:
                    try:
                        p = self.sources.read_file(request.file, request.start_line, request.limit)
                        local[p.id] = p
                        self.emit("read", step=step.id, file=p.file, start_line=p.start_line)
                    except (ValueError, OSError, UnicodeError):
                        self.emit("tool_error", step=step.id, tool="read_file")
                for pattern in assessment.exact_patterns:
                    try:
                        for p in self.sources.grep(pattern):
                            local[p.id] = p
                        self.emit("grep", step=step.id, pattern=pattern)
                    except (ValueError, OSError, UnicodeError):
                        self.emit("tool_error", step=step.id, tool="grep")
            evidence.update(local)
            if round_number and set(local) == before:
                self.emit("stop", step=step.id, reason="no_new_evidence")
                break
            packet = self.packet(local)
            visible = {p["id"]: local[p["id"]] for p in packet}
            assessment = await self.brain.complete(
                "assess",
                Assessment,
                {
                    "question": query,
                    "required_facts": step.required_facts,
                    "evidence": packet,
                    "files": self.sources.list_files()[:100],
                    "dependencies": [r.model_dump() for r in dependencies],
                },
                budget,
            )
            self.emit(
                "assessment",
                step=step.id,
                round=round_number,
                status=assessment.status,
                missing=assessment.missing,
            )
            valid, errors = await verify_claims(
                assessment.findings, visible, self.sources, self.brain, budget, packet
            )
            if (
                assessment.status == "sufficient"
                and valid
                and not errors
                and not assessment.missing
                and not assessment.conflicts
            ):
                return StepResult(
                    step_id=step.id, status="resolved", findings=valid, rounds=round_number + 1
                )
            fingerprint = (tuple(sorted(local)), tuple(assessment.missing), tuple(sorted(errors)))
            if fingerprint == previous_fingerprint:
                break
            previous_fingerprint = fingerprint
            corrections = assessment.queries or [
                f"{query[:2000]} {' '.join(assessment.missing)[:900]}"
            ]
        status = "conflicting" if assessment and assessment.status == "conflicting" else "missing"
        return StepResult(
            step_id=step.id,
            status=status,
            findings=valid if assessment else [],
            missing=[step.question],
            rounds=round_number + 1,
        )

    async def finish(self, question, plan, steps, evidence, budget):
        preferred = [
            c.evidence_id for s in steps for finding in s.findings for c in finding.citations
        ]
        packet = self.packet(evidence, preferred)
        visible = {p["id"]: evidence[p["id"]] for p in packet}

        def calculate(expression: str, evidence_ids: list[str]) -> dict:
            """Compute arithmetic from cited source inputs. Return citable calculation evidence."""
            if not 1 <= len(evidence_ids) <= 8:
                return {"error": "Supply one to eight source evidence IDs"}
            if any(x not in visible or visible[x].kind != "source" for x in evidence_ids):
                return {"error": "Calculation inputs must reference supplied source passages"}
            try:
                value = arithmetic(expression)
            except (ValueError, SyntaxError, ZeroDivisionError) as exc:
                return {"error": str(exc)}
            text = f"{expression} = {value!r}"
            p = Passage(
                id=digest(text + "|".join(evidence_ids)),
                file="[Python calculation]",
                start_line=1,
                end_line=1,
                char_start=0,
                char_end=len(text),
                document_hash=digest(text),
                text=text,
                kind="calculation",
                derived_from=evidence_ids,
            )
            visible[p.id] = p
            evidence[p.id] = p
            self.emit("calculation", expression=expression, result=value)
            return p.model_dump()

        visible_steps = []
        for step in steps:
            item = step.model_dump()
            item["findings"] = [
                c.model_dump()
                for c in step.findings
                if all(x.evidence_id in visible for x in c.citations)
            ]
            visible_steps.append(item)
        payload = {
            "question": question,
            "evidence": packet,
            "steps": visible_steps,
        }
        accepted = []
        errors = {}
        for attempt in range(2):
            draft = await self.brain.complete(
                "synthesize", Draft, payload, budget, tools=[calculate]
            )
            accepted, errors = await verify_claims(
                draft.claims,
                visible,
                self.sources,
                self.brain,
                budget,
                [p.model_dump() for p in visible.values()],
            )
            self.emit("verification", attempt=attempt, accepted=len(accepted), rejected=errors)
            if not errors:
                break
            payload["prior_draft"] = draft.model_dump()
            payload["feedback"] = errors
        unresolved = [
            s.question
            for s in plan.steps
            if next(r for r in steps if r.step_id == s.id).status != "resolved"
        ]
        if errors:
            unresolved.append("Some answer claims could not be verified.")
        if accepted:
            coverage = await self.brain.complete(
                "coverage",
                Coverage,
                {
                    "question": question,
                    "required_facts": [x for s in plan.steps for x in s.required_facts],
                    "verified_claims": [c.model_dump() for c in accepted],
                },
                budget,
            )
            if not coverage.complete or coverage.missing_requirements:
                unresolved.extend(coverage.missing_requirements or [question])
        unresolved = list(dict.fromkeys(unresolved))
        status = (
            "insufficient_evidence" if not accepted else "partial" if unresolved else "answered"
        )
        used = {c.evidence_id for claim in accepted for c in claim.citations}
        for ident in list(used):
            used.update(evidence[ident].derived_from)
        return Answer(
            question=question,
            status=status,
            claims=accepted,
            evidence=[evidence[i] for i in sorted(used)],
            missing=unresolved,
            plan=plan,
            steps=steps,
            usage=budget.report(),
        )
