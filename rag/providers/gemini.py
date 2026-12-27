"""Gemini API adapter for Gemma 4 31B generation and synthesis."""

from __future__ import annotations

import asyncio
from typing import Any

from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider

from ..config import Settings
from ..credentials import CredentialError
from .base import Budget, run_pydantic_ai_stage, sanitize_error_info


def create_gemini_model(
    settings: Settings | None = None,
    verify: bool = False,
    model_name: str | None = None,
    *,
    provider: GoogleProvider | None = None,
) -> GoogleModel:
    """Create a Gemini ``GoogleModel`` bound strictly to ``settings.api_key``."""
    settings = settings or Settings.from_env()
    if provider is None:
        if not settings.api_key:
            raise CredentialError(
                "Set GEMINI_API_KEY on the server or provide your Gemini API key in BYOK mode."
            )
        provider = GoogleProvider(api_key=settings.api_key)
    selected_model = model_name or (
        settings.verify_model if verify and settings.verify_model else settings.model
    )
    return GoogleModel(selected_model, provider=provider)


class GeminiAdapter:
    """Primary generation adapter using Gemma 4 31B (``gemma-4-31b-it``)."""

    provider_name = "gemini"

    def __init__(
        self,
        settings: Settings,
        *,
        model: Any | None = None,
        verifier_model: Any | None = None,
        fallback_model: Any | None = None,
    ):
        self.settings = settings
        self.model_name = settings.model
        self.model = model if model is not None else create_gemini_model(settings)
        # Retain verify_model only as deprecated compatibility for legacy Gemini-only calls.
        self.verifier_model = (
            verifier_model
            if verifier_model is not None
            else create_gemini_model(settings, verify=True)
            if settings.verify_model and model is None
            else self.model
        )
        if fallback_model is not None:
            self.fallback_model = fallback_model
        elif model is None and settings.fallback_model and settings.fallback_model != settings.model:
            self.fallback_model = create_gemini_model(settings, model_name=settings.fallback_model)
        else:
            self.fallback_model = None
        self.semaphore = asyncio.Semaphore(settings.gemini_max_concurrency)
        self.call_lock = asyncio.Lock()
        self.last_call: dict[str, Any] | None = None
        self.last_error: dict[str, Any] | None = None
        self.last_attempts: list[dict[str, Any]] = []

    async def complete(
        self,
        stage: str,
        output_type: type[Any],
        payload: dict[str, Any],
        budget: Budget,
        tools: tuple[Any, ...] = (),
    ) -> Any:
        semaphore = getattr(self, "semaphore", None)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self.settings.gemini_max_concurrency)
            self.semaphore = semaphore
        call_lock = getattr(self, "call_lock", None)
        if call_lock is None:
            call_lock = asyncio.Lock()
            self.call_lock = call_lock
        # Serialize updates to shared RunUsage while bounding per-provider concurrency.
        async with semaphore, call_lock:
            return await self._complete(stage, output_type, payload, budget, tools)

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
