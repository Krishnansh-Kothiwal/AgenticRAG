"""Sarvam Token Factory V2 adapter for DeepSeek V4.1 Flash reasoning stages.

Uses Sarvam AI's OpenAI-compatible ``POST /v2/chat/completions`` endpoint
(``https://api.sarvam.ai/v2``) with model ``deepseekv4.1-flash-1017``.

Authentication:
  - Uses ``SARVAM_API_KEY`` strictly from ``settings.sarvam_api_key``.
  - Never reads ``os.environ['DEEPSEEK_API_KEY']`` or ``os.environ['OPENAI_API_KEY']``.
  - Sends both ``Authorization: Bearer <key>`` (OpenAI SDK default) and
    ``api-subscription-key: <key>`` (Sarvam recommended header).

Reasoning configuration:
  - ``deepseek_reasoning_effort``: ``none`` | ``low`` | ``high`` | ``max`` (default: ``low``).
  - Internal reasoning tokens count toward ``deepseek_max_tokens`` (default: ``4096``)
    and are billed at the output token rate. Truncated outputs raise ``ProviderError``.
"""

from __future__ import annotations

import asyncio
from typing import Any

from ..config import Settings
from ..credentials import CredentialError
from .base import Budget, run_pydantic_ai_stage, sanitize_error_info


def _build_sarvam_model_profile(reasoning_effort: str):
    """Build a strict OpenAI-compatible profile tailored to Sarvam Token Factory V2."""
    from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile

    thinking_enabled = reasoning_effort != "none"
    return OpenAIModelProfile(
        json_schema_transformer=OpenAIJsonSchemaTransformer,
        supports_json_object_output=True,
        supports_thinking=thinking_enabled,
        thinking_enabled_by_default=thinking_enabled,
        openai_chat_thinking_field="reasoning_content",
        openai_chat_send_back_thinking_parts="field",
        openai_chat_thinking_requires_field_on_tool_calls=thinking_enabled,
        supports_forced_tool_choice_with_thinking=False,
        openai_chat_supports_max_completion_tokens=False,
        openai_chat_supports_max_reasoning_effort=True,
    )


def create_sarvam_deepseek_model(
    settings: Settings | None = None,
    model_name: str | None = None,
    *,
    http_client: Any | None = None,
    openai_client: Any | None = None,
    provider: Any | None = None,
):
    """Create a Sarvam Token Factory ``OpenAIChatModel`` bound strictly to ``settings.sarvam_api_key``."""
    settings = settings or Settings.from_env()
    selected_model = model_name or settings.deepseek_model
    profile = _build_sarvam_model_profile(settings.deepseek_reasoning_effort)

    if provider is None:
        if openai_client is None and not settings.sarvam_api_key:
            raise CredentialError(
                "Set SARVAM_API_KEY on the server or provide your Sarvam API key in BYOK mode."
            )
        try:
            from openai import AsyncOpenAI
            from pydantic_ai.providers.openai import OpenAIProvider
        except ImportError as exc:
            raise ImportError(
                "Sarvam DeepSeek integration requires a working 'openai' package. "
                "Install/repair it with: uv sync"
            ) from exc

        if openai_client is None:
            openai_client = AsyncOpenAI(
                api_key=settings.sarvam_api_key,
                base_url=settings.deepseek_base_url,
                default_headers={"api-subscription-key": settings.sarvam_api_key},
                http_client=http_client,
                max_retries=0,  # Retries are controlled centrally by Pydantic AI capabilities.
            )
        provider = OpenAIProvider(openai_client=openai_client)

    from pydantic_ai.models.openai import OpenAIChatModel

    return OpenAIChatModel(selected_model, provider=provider, profile=profile)


class SarvamDeepSeekAdapter:
    """Primary reasoning adapter: DeepSeek V4.1 Flash via Sarvam Token Factory V2."""

    provider_name = "sarvam"

    def __init__(
        self,
        settings: Settings,
        *,
        model: Any | None = None,
        fallback_model: Any | None = None,
    ):
        self.settings = settings
        self.model_name = settings.deepseek_model
        self.model = model if model is not None else create_sarvam_deepseek_model(settings)
        # Never silently cross-fallback to Gemini.
        self.fallback_model = fallback_model
        self.semaphore = asyncio.Semaphore(settings.deepseek_max_concurrency)
        self.call_lock = asyncio.Lock()
        self.last_call: dict[str, Any] | None = None
        self.last_error: dict[str, Any] | None = None
        self.last_attempts: list[dict[str, Any]] = []

    def _model_settings(self) -> dict[str, Any]:
        effort = self.settings.deepseek_reasoning_effort
        settings_map: dict[str, Any] = {"openai_reasoning_effort": effort}
        return settings_map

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
                max_tokens=self.settings.deepseek_max_tokens,
                extra_model_settings=self._model_settings(),
                secrets=self.settings.credentials().secret_values(),
            )
            call_info["reasoning_effort"] = self.settings.deepseek_reasoning_effort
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
