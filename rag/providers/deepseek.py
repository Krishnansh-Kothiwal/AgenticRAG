"""DeepSeek API adapter for DeepSeek V4.1 Flash (``deepseek-flash``) reasoning stages."""

from __future__ import annotations

import asyncio
from typing import Any

from ..config import Settings
from ..credentials import CredentialError
from .base import Budget, run_pydantic_ai_stage, sanitize_error_info


def create_deepseek_model(
    settings: Settings | None = None,
    model_name: str | None = None,
    *,
    http_client: Any | None = None,
    openai_client: Any | None = None,
    provider: Any | None = None,
):
    """Create a DeepSeek ``OpenAIChatModel`` bound strictly to ``settings.deepseek_api_key``.

    Never falls back to ``os.environ['DEEPSEEK_API_KEY']``.
    """
    settings = settings or Settings.from_env()
    selected_model = model_name or settings.deepseek_model

    if provider is None:
        if openai_client is None and not settings.deepseek_api_key:
            raise CredentialError(
                "Set DEEPSEEK_API_KEY on the server or provide your DeepSeek API key in BYOK mode."
            )
        try:
            from pydantic_ai.providers.deepseek import DeepSeekProvider
        except ImportError as exc:
            raise ImportError(
                "DeepSeek integration requires the 'openai' package. "
                "Install it with: uv sync (adds pydantic-ai-slim[openai])."
            ) from exc
        if openai_client is not None:
            provider = DeepSeekProvider(openai_client=openai_client)
        else:
            provider = DeepSeekProvider(
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url,
                http_client=http_client,
            )

    from pydantic_ai.models.openai import OpenAIChatModel

    return OpenAIChatModel(selected_model, provider=provider)


class DeepSeekAdapter:
    """Primary reasoning adapter using DeepSeek V4.1 Flash (``deepseek-flash``).

    Responsibilities: query planning, decomposition/rewriting, evidence sufficiency
    assessment, semantic claim verification, coverage checks, retrieval-policy routing
    fallback, and exploratory baseline tool selection.
    """

    provider_name = "deepseek"

    def __init__(
        self,
        settings: Settings,
        *,
        model: Any | None = None,
        fallback_model: Any | None = None,
    ):
        self.settings = settings
        self.model_name = settings.deepseek_model
        self.model = model if model is not None else create_deepseek_model(settings)
        # Never silently cross-fallback to another provider (e.g., Gemini).
        self.fallback_model = fallback_model
        self.semaphore = asyncio.Semaphore(settings.deepseek_max_concurrency)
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
            semaphore = asyncio.Semaphore(self.settings.deepseek_max_concurrency)
            self.semaphore = semaphore
        call_lock = getattr(self, "call_lock", None)
        if call_lock is None:
            call_lock = asyncio.Lock()
            self.call_lock = call_lock
        # Serialize mutations to shared RunUsage while enforcing per-provider concurrency.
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
        self.last_error = None
        try:
            output, attempts, call_info = await run_pydantic_ai_stage(
                provider_name=self.provider_name,
                model=self.model,
                model_name=self.model_name,
                fallback_model=getattr(self, "fallback_model", None),
                settings=self.settings,
                stage=stage,
                output_type=output_type,
                payload=payload,
                budget=budget,
                tools=tools,
                max_retries=self.settings.deepseek_max_retries,
                timeout_seconds=self.settings.deepseek_timeout_seconds,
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
                model=self.model_name,
                exc=exc,
                secrets=self.settings.credentials().secret_values(),
            )
            raise
