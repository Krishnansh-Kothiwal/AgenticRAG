"""Explicit controller: (optional policy) → plan → retrieve → assess/correct → synthesize → verify."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable
from typing import Any

from .config import Settings
from .evidence import EvidenceSnapshotStore
from .llm import Budget
from .routing import PolicyRouter
from .schemas import (
    Answer,
    Assessment,
    Coverage,
    DirectAnswer,
    Draft,
    Passage,
    Plan,
    PolicyDecision,
    Step,
    StepResult,
)
from .tools import SourceFiles, digest
from .tools import calculate as arithmetic
from .verification import verify_claims

logger = logging.getLogger(__name__)


class Pipeline:
    def __init__(
        self,
        settings: Settings,
        retriever,
        brain,
        event: Callable | None = None,
        *,
        router: PolicyRouter | None = None,
        snapshot_store: EvidenceSnapshotStore | None = None,
    ):
        self.settings = settings
        self.retriever = retriever
        self.brain = brain
        self.sources = SourceFiles(settings.notes_dir, settings.max_file_bytes)
        self.event = event or (lambda event: None)
        self.router = router
        self.snapshot_store = snapshot_store
        self._trace: list[dict[str, Any]] = []

    def emit(self, kind: str, **data):
        record = {"event": kind, **data}
        self._trace.append(record)
        self.event(record)

    def _model_info(self) -> dict[str, Any]:
        info_fn = getattr(self.brain, "model_info", None)
        if callable(info_fn):
            return info_fn()
        return {
            "generation": {"provider": "gemini", "model": self.settings.model},
            "reasoning": {"provider": "gemini", "model": self.settings.model},
        }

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

    async def run(
        self,
        question: str,
        mode: str = "full",
        allowed_files: set[str] | None = None,
    ) -> Answer:
        if not question.strip() or len(question) > 5000:
            raise ValueError("Question must contain 1–5000 characters")
        allowed = (
            {f.replace("\\", "/").strip() for f in allowed_files}
            if allowed_files is not None
            else None
        )
        budget = Budget(self.settings)
        self._trace = []
        evidence: dict[str, Passage] = {}
        results: dict[str, StepResult] = {}
        plan = None
        policy: PolicyDecision | None = None
        active_strategy: str = mode

        try:
            async with asyncio.timeout(budget.remaining()):
                if mode == "adaptive":
                    router = self.router or PolicyRouter(self.settings, self.brain)
                    try:
                        files = self.sources.list_files()[:100]
                    except (OSError, ValueError):
                        files = []
                    policy = await router.decide(question, budget, available_files=files)
                    self.emit("policy", decision=policy.model_dump())

                    if policy.strategy == "DIRECT" and self.settings.allow_direct_answers:
                        direct = await self.brain.complete(
                            "direct",
                            DirectAnswer,
                            {"question": question},
                            budget,
                        )
                        text = direct.answer
                        if direct.caveats:
                            text += "\n\nCaveats:\n" + "\n".join(f"- {c}" for c in direct.caveats)
                        self.emit("direct_answer", length=len(text))
                        return Answer(
                            question=question,
                            status="direct",
                            strategy="direct",
                            direct_answer=text,
                            claims=[],
                            evidence=[],
                            policy_decision=policy.model_dump(),
                            trace=list(self._trace),
                            model_info=self._model_info(),
                            usage=budget.report(),
                        )

                    if policy.strategy == "SINGLE_HOP":
                        active_strategy = "single_hop"
                        effective_mode = "rerank"
                    else:
                        active_strategy = "multi_hop"
                        effective_mode = "full"
                else:
                    effective_mode = mode
                    if mode == "full":
                        active_strategy = "multi_hop"
                    elif mode == "rerank":
                        active_strategy = "single_hop"

                self.retriever.index.assert_fresh()

                if effective_mode == "full":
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
                self.emit("plan", plan=plan.model_dump(), strategy=active_strategy)

                pending = {s.id: s for s in plan.steps}
                while pending:
                    ready = [s for s in pending.values() if set(s.depends_on) <= results.keys()]
                    if not ready:
                        raise ValueError("Plan has unresolved dependencies")
                    # Independent retrieval/assessment tasks share one usage budget and deadline.
                    batch = await asyncio.gather(
                        *[
                            self.resolve(s, results, evidence, budget, effective_mode, allowed)
                            for s in ready
                        ]
                    )
                    for outcome in batch:
                        results[outcome.step_id] = outcome
                        pending.pop(outcome.step_id)
                output = await self.finish(
                    question,
                    plan,
                    list(results.values()),
                    evidence,
                    budget,
                    strategy=active_strategy,
                    policy=policy,
                )
                self.retriever.index.assert_fresh()
                return output
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            diagnostic = getattr(self.brain, "last_error", None)
            if diagnostic:
                logger.error(
                    "Model request failed | provider=%s stage=%s model=%s type=%s status=%s code=%s",
                    diagnostic.get("provider"),
                    diagnostic.get("stage"),
                    diagnostic.get("model"),
                    diagnostic.get("exception_type"),
                    diagnostic.get("status_code"),
                    diagnostic.get("provider_error_code"),
                )
                parts = [
                    f"Provider: {diagnostic.get('provider') or 'unknown'}",
                    f"Stage: {diagnostic.get('stage')}",
                    f"Model: {diagnostic.get('model')}",
                    f"Error type: {diagnostic.get('exception_type') or type(exc).__name__}",
                ]
                if diagnostic.get("status_code") is not None:
                    parts.append(f"HTTP status: {diagnostic.get('status_code')}")
                if diagnostic.get("provider_error_code"):
                    parts.append(f"Provider code: {diagnostic.get('provider_error_code')}")
                if diagnostic.get("retry_after") is not None:
                    parts.append(f"Retry after: {diagnostic.get('retry_after')}")
                message = "\n".join(parts)
            else:
                logger.error(
                    "Pipeline failed outside model request | exception=%s",
                    type(exc).__name__,
                )
                message = (
                    f"{type(exc).__name__}: pipeline failed; check configuration, "
                    "credentials, and budgets."
                )
            self.emit("error", error_type=type(exc).__name__)
            return Answer(
                question=question,
                status="error",
                strategy=active_strategy
                if active_strategy
                in {
                    "single_hop",
                    "multi_hop",
                    "baseline",
                    "dense",
                    "bm25",
                    "hybrid",
                    "rerank",
                    "full",
                }
                else None,
                plan=plan,
                steps=list(results.values()),
                policy_decision=policy.model_dump() if policy else None,
                trace=list(self._trace),
                model_info=self._model_info(),
                usage=budget.report(),
                error=message,
            )

    async def resolve(
        self,
        step,
        results,
        evidence,
        budget,
        mode,
        allowed_files: set[str] | None = None,
    ):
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
        valid = []
        errors = {}
        for round_number in range(correction_limit + 1):
            budget.remaining()
            before = set(local)
            for search in corrections[:3]:
                search = search.strip()[:3000]
                if not search or search.casefold() in seen_queries:
                    continue
                seen_queries.add(search.casefold())
                search_mode = "full" if mode == "full" else mode
                hits = (
                    await asyncio.to_thread(
                        self.retriever.search, search, search_mode, allowed_files=allowed_files
                    )
                    if allowed_files is not None
                    else await asyncio.to_thread(self.retriever.search, search, search_mode)
                )
                self.emit(
                    "retrieval",
                    step=step.id,
                    round=round_number,
                    query=search,
                    mode=search_mode,
                    hit_count=len(hits),
                    hits=[h.model_dump() for h in hits],
                )
                for h in hits:
                    local[h.passage.id] = h.passage
            if assessment is not None:
                for request in assessment.reads:
                    norm_req = request.file.replace("\\", "/").strip()
                    if allowed_files is not None and norm_req not in allowed_files:
                        self.emit("tool_error", step=step.id, tool="read_file")
                        continue
                    try:
                        p = self.sources.read_file(request.file, request.start_line, request.limit)
                        local[p.id] = p
                        self.emit("read", step=step.id, file=p.file, start_line=p.start_line)
                    except (ValueError, OSError, UnicodeError):
                        self.emit("tool_error", step=step.id, tool="read_file")
                for pattern in assessment.exact_patterns:
                    try:
                        found = self.sources.grep(pattern)
                        if allowed_files is not None:
                            found = [p for p in found if p.file in allowed_files]
                        for p in found:
                            local[p.id] = p
                        self.emit("grep", step=step.id, pattern=pattern, hits=len(found))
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
                conflicts=assessment.conflicts,
                proposed_queries=assessment.queries,
            )
            valid, errors = await verify_claims(
                assessment.findings,
                visible,
                self.sources,
                self.brain,
                budget,
                packet,
                external_store=self.snapshot_store,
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

    async def finish(
        self,
        question,
        plan,
        steps,
        evidence,
        budget,
        *,
        strategy: str | None = None,
        policy: PolicyDecision | None = None,
    ):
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
                source_type="calculation",
                derived_from=evidence_ids,
                untrusted=False,
            )
            visible[p.id] = p
            evidence[p.id] = p
            self.emit("calculation", expression=expression, result=value)
            return p.model_dump()

        visible_steps = []
        verified_findings = []
        verified_evidence_ids: list[str] = []
        seen_verified_ids: set[str] = set()
        for step in steps:
            item = step.model_dump()
            kept = [
                c.model_dump()
                for c in step.findings
                if all(x.evidence_id in visible for x in c.citations)
            ]
            item["findings"] = kept
            visible_steps.append(item)
            for finding in kept:
                verified_findings.append({"step_id": step.step_id, **finding})
                for cit in finding["citations"]:
                    eid = cit["evidence_id"]
                    if eid not in seen_verified_ids:
                        seen_verified_ids.add(eid)
                        verified_evidence_ids.append(eid)
        payload = {
            "question": question,
            "evidence": packet,
            "steps": visible_steps,
            "verified_evidence_ledger": {
                "verified_evidence_ids": verified_evidence_ids,
                "verified_findings": verified_findings,
            },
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
                external_store=self.snapshot_store,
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
            self.emit(
                "coverage",
                complete=coverage.complete,
                missing_requirements=coverage.missing_requirements,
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
            strategy=strategy,
            claims=accepted,
            evidence=[evidence[i] for i in sorted(used)],
            missing=unresolved,
            plan=plan,
            steps=steps,
            policy_decision=policy.model_dump() if policy else None,
            trace=list(self._trace),
            model_info=self._model_info(),
            usage=budget.report(),
        )
