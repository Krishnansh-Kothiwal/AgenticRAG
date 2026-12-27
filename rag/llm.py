"""Multi-model brain facade with explicit stage routing and backward-compatible Gemini wrapper.

Stage assignment:
  - Gemma 4 31B (Google Gemini API): ``synthesize``, ``direct``
  - DeepSeek V4.1 Flash (Sarvam Token Factory V2):
      ``plan``, ``assess``, ``verify``, ``coverage``, ``baseline``, ``route``, ``judge``
"""

from __future__ import annotations

import asyncio
from typing import Any

from .config import Settings
from .providers.base import (
    COMMON,
    PROMPTS,
    Budget,
    BudgetExceeded,
    run_pydantic_ai_stage,
    sanitize_error_info,
)
from .providers.gemini import GeminiAdapter, create_gemini_model
from .providers.sarvam import SarvamDeepSeekAdapter, create_sarvam_deepseek_model

GENERATION_STAGES = frozenset({"synthesize", "direct"})
REASONING_STAGES = frozenset({"plan", "assess", "verify", "coverage", "baseline", "route", "judge"})


def create_model(
    settings: Settings | None = None,
    verify: bool = False,
    model_name: str | None = None,
):
    """Backward-compatible helper returning a Gemini ``GoogleModel``."""
    return create_gemini_model(settings=settings, verify=verify, model_name=model_name)


class MultiModelBrain:
    """Routes each orchestration stage strictly to its designated provider.

    Never silently crosses providers on failure.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        generator: Any | None = None,
        reasoner: Any | None = None,
    ):
        self.settings = settings
        self.generator = generator if generator is not None else GeminiAdapter(settings)
        self.reasoner = reasoner if reasoner is not None else SarvamDeepSeekAdapter(settings)
        self.last_call: dict[str, Any] | None = None
        self.last_error: dict[str, Any] | None = None
        self.last_attempts: list[dict[str, Any]] = []

    def provider_for(self, stage: str) -> Any:
        if stage in GENERATION_STAGES:
            return self.generator
        if stage in REASONING_STAGES:
            return self.reasoner
        raise ValueError(f"Unknown orchestration stage: {stage!r}")

    def model_info(self) -> dict[str, Any]:
        return {
            "generation": {
                "provider": getattr(self.generator, "provider_name", "gemini"),
                "model": getattr(self.generator, "model_name", self.settings.model),
                "fallback_model": self.settings.fallback_model,
                "stages": sorted(GENERATION_STAGES),
            },
            "reasoning": {
                "provider": getattr(self.reasoner, "provider_name", "sarvam"),
                "model": getattr(self.reasoner, "model_name", self.settings.deepseek_model),
                "base_url": self.settings.deepseek_base_url,
                "reasoning_effort": self.settings.deepseek_reasoning_effort,
                "max_tokens": self.settings.deepseek_max_tokens,
                "stages": sorted(REASONING_STAGES),
            },
        }

    async def complete(
        self,
        stage: str,
        output_type: type[Any],
        payload: dict[str, Any],
        budget: Budget,
        tools: tuple[Any, ...] = (),
    ) -> Any:
        adapter = self.provider_for(stage)
        self.last_error = None
        try:
            result = await adapter.complete(stage, output_type, payload, budget, tools)
            self.last_call = getattr(adapter, "last_call", None)
            self.last_attempts = list(getattr(adapter, "last_attempts", []))
            return result
        except Exception as exc:
            adapter_error = getattr(adapter, "last_error", None)
            if adapter_error:
                self.last_error = adapter_error
            else:
                self.last_error = sanitize_error_info(
                    provider=getattr(adapter, "provider_name", "unknown"),
                    stage=stage,
                    model=getattr(adapter, "model_name", "unknown"),
                    exc=exc,
                    secrets=self.settings.credentials().secret_values(),
                )
            raise


class Gemini(GeminiAdapter):
    """Backward-compatible single-provider Gemini wrapper."""

    def __init__(self, settings: Settings):
        super().__init__(settings)

    async def _complete(
        self,
        stage: str,
        output_type: type[Any],
        payload: dict[str, Any],
        budget: Budget,
        tools: tuple[Any, ...] = (),
    ) -> Any:
        selected_model_name = (
            self.settings.verify_model
            if stage == "verify" and self.settings.verify_model
            else self.settings.model
        )
        selected_model = self.verifier_model if stage == "verify" else self.model
        fallback = getattr(self, "fallback_model", None)
        self.last_error = None
        try:
            output, attempts, call_info = await run_pydantic_ai_stage(
                provider_name=self.provider_name,
                model=selected_model,
                model_name=selected_model_name,
                fallback_model=fallback,
                settings=self.settings,
                stage=stage,
                output_type=output_type,
                payload=payload,
                budget=budget,
                tools=tools,
                max_retries=self.settings.gemini_max_retries,
                timeout_seconds=self.settings.gemini_timeout_seconds,
                max_tokens=4096,
                secrets=self.settings.credentials().secret_values(),
            )
            self.last_call = call_info
            self.last_attempts = attempts
            return output
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.last_error = sanitize_error_info(
                provider=self.provider_name,
                stage=stage,
                model=selected_model_name,
                exc=exc,
                secrets=self.settings.credentials().secret_values(),
            )
            raise


__all__ = [
    "COMMON",
    "GENERATION_STAGES",
    "PROMPTS",
    "REASONING_STAGES",
    "Budget",
    "BudgetExceeded",
    "Gemini",
    "MultiModelBrain",
    "SarvamDeepSeekAdapter",
    "create_gemini_model",
    "create_model",
    "create_sarvam_deepseek_model",
]
