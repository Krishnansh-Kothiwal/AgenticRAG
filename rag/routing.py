"""Adaptive retrieval-policy selection (DIRECT / SINGLE_HOP / MULTI_HOP).

Separates retrieval-strategy routing from query planning:
  - Optional Sarvam Prism specialist decision model chooses the strategy with
    calibrated probabilities.
  - Falls back conservatively to DeepSeek (``deepseek-flash``) when Prism is
    disabled, missing credentials (including BYOK without a user Sarvam key),
    below the configured confidence threshold, or unavailable.
  - Enforces ``allow_direct_answers=False`` deterministically so strict RAG
    never skips retrieval unexpectedly.
"""

from __future__ import annotations

import logging
from typing import Any

from .config import Settings
from .providers.base import Budget
from .schemas import PolicyDecision, RouteDecisionOutput

logger = logging.getLogger(__name__)


class PolicyRouter:
    """Chooses DIRECT, SINGLE_HOP, or MULTI_HOP before planning/retrieval."""

    def __init__(
        self,
        settings: Settings,
        brain: Any,
        prism_client: Any | None = None,
    ):
        self.settings = settings
        self.brain = brain
        self.prism_client = prism_client

    async def decide(
        self,
        question: str,
        budget: Budget,
        *,
        available_files: list[str] | None = None,
    ) -> PolicyDecision:
        fallback_reason: str | None = None
        decision: PolicyDecision | None = None

        if self.settings.enable_prism:
            if not self.settings.prism_api_key:
                fallback_reason = (
                    "prism_key_missing_byok"
                    if self.settings.credential_mode == "byok"
                    else "prism_key_missing"
                )
            elif self.prism_client is None:
                fallback_reason = "prism_client_unavailable"
            else:
                try:
                    prism_result = await self.prism_client.classify_policy(
                        question=question,
                        allow_direct_answers=self.settings.allow_direct_answers,
                        budget=budget,
                        mcp_enabled=self.settings.mcp_enabled,
                    )
                    if prism_result.confidence >= self.settings.prism_confidence_threshold:
                        decision = prism_result
                    else:
                        fallback_reason = (
                            f"prism_low_confidence:{prism_result.confidence:.3f}"
                            f"<{self.settings.prism_confidence_threshold:.3f}"
                        )
                except Exception as exc:
                    logger.warning(
                        "Sarvam Prism routing failed (%s); falling back to DeepSeek",
                        type(exc).__name__,
                    )
                    fallback_reason = f"prism_error:{type(exc).__name__}"

        if decision is None:
            raw: RouteDecisionOutput = await self.brain.complete(
                "route",
                RouteDecisionOutput,
                {
                    "question": question,
                    "allow_direct_answers": self.settings.allow_direct_answers,
                    "mcp_enabled": self.settings.mcp_enabled,
                    "has_local_documents": bool(available_files) if available_files is not None else True,
                    "sample_files": (available_files or [])[:20],
                },
                budget,
            )
            decision = PolicyDecision(
                strategy=raw.strategy,
                confidence=raw.confidence,
                reason=raw.reason,
                needs_external_evidence=raw.needs_external_evidence,
                source="deepseek",
                probabilities={raw.strategy: raw.confidence},
                fallback_used=fallback_reason is not None,
                fallback_reason=fallback_reason,
            )

        # Deterministic safety gate: never skip retrieval unless explicitly permitted.
        if decision.strategy == "DIRECT" and not self.settings.allow_direct_answers:
            note = "DIRECT disabled by configuration (allow_direct_answers=False); upgraded to SINGLE_HOP."
            decision = decision.model_copy(
                update={
                    "strategy": "SINGLE_HOP",
                    "reason": f"{decision.reason} | {note}".strip(" |"),
                }
            )
        return decision
