"""Gemini API adapter for Gemma 4 31B with strict process-wide rate limiting.

Rate-limit guarantees (shared across ALL Gemini operations and Streamlit sessions):
  - Max concurrency: 1 in-flight Gemini request at a time.
  - Minimum spacing: ``GEMINI_MIN_REQUEST_INTERVAL_SECONDS`` (default: 4.0s).
  - Enforced at the Pydantic AI ``Model.request()`` layer via ``WrapperModel``, so
    planning, classification, decomposition, assessment, verification, answer
    generation, tool roundtrips, retries, AND fallback model requests all pass
    through the same shared limiter.
  - Safe across multiple ``asyncio`` event loops (e.g. concurrent Streamlit sessions).
  - Respects HTTP 429 ``retry-after`` headers and applies exponential backoff with
    jitter as a shared global cooldown before the next Gemini request.
  - Never delays DeepSeek (Sarvam Token Factory) or Sarvam Prism requests.
"""

from __future__ import annotations

import asyncio
import logging
import random
import threading
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.google import GoogleProvider

from ..config import Settings
from ..credentials import CredentialError
from .base import Budget, run_pydantic_ai_stage, sanitize_error_info

logger = logging.getLogger(__name__)


def _extract_retry_after_seconds(exc: BaseException) -> float | None:
    """Extract a numeric retry-after delay (seconds) from a provider exception, if present."""
    raw = getattr(exc, "retry_after", None)
    if raw is not None:
        try:
            val = float(raw)
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        header_val = headers.get("retry-after") or headers.get("Retry-After")
        if header_val is not None:
            try:
                val = float(header_val)
                if val > 0:
                    return val
            except (TypeError, ValueError):
                pass
    return None


def _is_rate_limit_error(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if status == 429:
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 429:
        return True
    return "429" in type(exc).__name__ or "RESOURCE_EXHAUSTED" in str(exc)


class GeminiRateLimiter:
    """Process-wide async rate limiter (max concurrency 1, minimum request spacing).

    Uses a ``threading.Lock`` and monotonic timestamps instead of an event-loop-bound
    ``asyncio.Lock`` so concurrent Streamlit sessions running separate event loops
    strictly share the exact same limiter.
    """

    def __init__(
        self,
        min_interval_seconds: float = 4.0,
        *,
        backoff_base_seconds: float = 4.0,
        backoff_max_seconds: float = 60.0,
        jitter_ratio: float = 0.25,
    ):
        self.default_min_interval = max(0.0, float(min_interval_seconds))
        self.backoff_base_seconds = max(0.1, float(backoff_base_seconds))
        self.backoff_max_seconds = max(self.backoff_base_seconds, float(backoff_max_seconds))
        self.jitter_ratio = max(0.0, float(jitter_ratio))
        self._lock = threading.Lock()
        self._in_flight = False
        self._next_allowed_at = 0.0
        self._cooldown_until = 0.0
        self._consecutive_429 = 0

    @asynccontextmanager
    async def slot(self, min_interval_seconds: float | None = None) -> AsyncGenerator[None, None]:
        """Acquire the single global Gemini request slot respecting interval and cooldown."""
        interval = (
            self.default_min_interval
            if min_interval_seconds is None
            else max(0.0, float(min_interval_seconds))
        )
        while True:
            wait_for = 0.0
            acquired = False
            with self._lock:
                now = time.monotonic()
                ready_at = max(self._next_allowed_at, self._cooldown_until)
                if not self._in_flight and now >= ready_at:
                    self._in_flight = True
                    self._next_allowed_at = now + interval
                    acquired = True
                elif self._in_flight:
                    wait_for = 0.05
                else:
                    wait_for = max(0.01, ready_at - now)
            if acquired:
                break
            await asyncio.sleep(wait_for)
        try:
            yield
        finally:
            with self._lock:
                self._in_flight = False

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_429 = 0

    def record_rate_limit(self, retry_after: float | None = None) -> float:
        """Apply global cooldown using ``retry-after`` or exponential backoff with jitter."""
        with self._lock:
            self._consecutive_429 += 1
            attempt = self._consecutive_429
            if retry_after is not None and retry_after > 0:
                delay = retry_after
            else:
                base_delay = min(
                    self.backoff_max_seconds,
                    self.backoff_base_seconds * (2 ** (attempt - 1)),
                )
                jitter = random.uniform(0.0, base_delay * self.jitter_ratio)
                delay = base_delay + jitter
            target = time.monotonic() + delay
            if target > self._cooldown_until:
                self._cooldown_until = target
            logger.warning(
                "Gemini rate limit hit (consecutive_429=%d); global cooldown %.2fs",
                attempt,
                delay,
            )
            return delay

    def reset(self, min_interval_seconds: float | None = None) -> None:
        """Reset limiter state (intended for deterministic unit tests)."""
        with self._lock:
            if min_interval_seconds is not None:
                self.default_min_interval = max(0.0, float(min_interval_seconds))
            self._in_flight = False
            self._next_allowed_at = 0.0
            self._cooldown_until = 0.0
            self._consecutive_429 = 0


_GLOBAL_GEMINI_LIMITER = GeminiRateLimiter(min_interval_seconds=4.0)


def get_global_gemini_rate_limiter() -> GeminiRateLimiter:
    """Return the single process-wide Gemini rate limiter shared by all sessions."""
    return _GLOBAL_GEMINI_LIMITER


class RateLimitedGeminiModel(WrapperModel):
    """Pydantic AI ``WrapperModel`` gating EVERY ``request()`` through the global Gemini limiter."""

    def __init__(
        self,
        wrapped: Any,
        *,
        limiter: GeminiRateLimiter | None = None,
        min_interval_seconds: float | None = None,
    ):
        super().__init__(wrapped)
        self.limiter = limiter if limiter is not None else get_global_gemini_rate_limiter()
        self.min_interval_seconds = min_interval_seconds

    async def request(
        self,
        messages: list[Any],
        model_settings: Any,
        model_request_parameters: Any,
    ) -> Any:
        async with self.limiter.slot(self.min_interval_seconds):
            try:
                response = await self.wrapped.request(
                    messages, model_settings, model_request_parameters
                )
                self.limiter.record_success()
                return response
            except Exception as exc:
                if _is_rate_limit_error(exc):
                    self.limiter.record_rate_limit(_extract_retry_after_seconds(exc))
                raise

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[Any],
        model_settings: Any,
        model_request_parameters: Any,
        run_context: Any | None = None,
    ) -> AsyncGenerator[Any, None]:
        async with self.limiter.slot(self.min_interval_seconds):
            try:
                async with self.wrapped.request_stream(
                    messages, model_settings, model_request_parameters, run_context
                ) as response_stream:
                    self.limiter.record_success()
                    yield response_stream
            except Exception as exc:
                if _is_rate_limit_error(exc):
                    self.limiter.record_rate_limit(_extract_retry_after_seconds(exc))
                raise


def _wrap_rate_limited(
    model: Any,
    *,
    limiter: GeminiRateLimiter | None = None,
    min_interval_seconds: float | None = None,
) -> Any:
    if isinstance(model, RateLimitedGeminiModel):
        return model
    return RateLimitedGeminiModel(
        model,
        limiter=limiter,
        min_interval_seconds=min_interval_seconds,
    )


def create_gemini_model(
    settings: Settings | None = None,
    verify: bool = False,
    model_name: str | None = None,
    *,
    provider: GoogleProvider | None = None,
    limiter: GeminiRateLimiter | None = None,
) -> RateLimitedGeminiModel:
    """Create a rate-limited Gemini ``GoogleModel`` bound strictly to ``settings.api_key``."""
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
    raw_model = GoogleModel(selected_model, provider=provider)
    return _wrap_rate_limited(
        raw_model,
        limiter=limiter,
        min_interval_seconds=settings.gemini_min_request_interval_seconds,
    )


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
        limiter: GeminiRateLimiter | None = None,
    ):
        self.settings = settings
        self.model_name = settings.model
        self.limiter = limiter if limiter is not None else get_global_gemini_rate_limiter()
        interval = settings.gemini_min_request_interval_seconds

        base_model = model if model is not None else create_gemini_model(settings, limiter=self.limiter)
        self.model = _wrap_rate_limited(base_model, limiter=self.limiter, min_interval_seconds=interval)

        if verifier_model is not None:
            self.verifier_model = _wrap_rate_limited(
                verifier_model, limiter=self.limiter, min_interval_seconds=interval
            )
        elif settings.verify_model and model is None:
            self.verifier_model = create_gemini_model(settings, verify=True, limiter=self.limiter)
        else:
            self.verifier_model = self.model

        if fallback_model is not None:
            self.fallback_model = _wrap_rate_limited(
                fallback_model, limiter=self.limiter, min_interval_seconds=interval
            )
        elif model is None and settings.fallback_model and settings.fallback_model != settings.model:
            self.fallback_model = create_gemini_model(
                settings, model_name=settings.fallback_model, limiter=self.limiter
            )
        else:
            self.fallback_model = None

        self.semaphore = asyncio.Semaphore(1)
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
        # Serialize mutations to shared RunUsage; global GeminiRateLimiter enforces
        # max concurrency 1 and min request spacing across ALL instances & sessions.
        call_lock = getattr(self, "call_lock", None)
        if call_lock is None:
            call_lock = asyncio.Lock()
            self.call_lock = call_lock
        async with call_lock:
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
        interval = self.settings.gemini_min_request_interval_seconds
        selected_model = _wrap_rate_limited(
            selected_model, limiter=self.limiter, min_interval_seconds=interval
        )
        if fallback is not None:
            fallback = _wrap_rate_limited(
                fallback, limiter=self.limiter, min_interval_seconds=interval
            )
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
