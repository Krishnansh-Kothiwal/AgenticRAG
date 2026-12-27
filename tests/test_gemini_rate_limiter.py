"""Tests for strict process-wide Gemini rate limiting (concurrency 1, interval spacing, 429 cooldown)."""

import asyncio
import json
import threading
import time

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from rag.config import Settings
from rag.llm import Budget
from rag.providers.gemini import (
    GeminiAdapter,
    GeminiRateLimiter,
    RateLimitedGeminiModel,
    get_global_gemini_rate_limiter,
)
from rag.schemas import Draft


def _ok_model(fn):
    return FunctionModel(fn)


def test_default_rate_limit_config():
    cfg = Settings()
    assert cfg.gemini_min_request_interval_seconds == 4.0
    assert cfg.gemini_max_concurrency == 1


async def test_limiter_enforces_spacing_and_max_concurrency_1():
    limiter = GeminiRateLimiter(min_interval_seconds=0.12)
    starts = []
    in_flight = 0
    max_in_flight = 0

    async def worker():
        nonlocal in_flight, max_in_flight
        async with limiter.slot():
            starts.append(time.monotonic())
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.03)
            in_flight -= 1

    await asyncio.gather(worker(), worker(), worker())
    assert max_in_flight == 1
    assert starts[1] - starts[0] >= 0.10
    assert starts[2] - starts[1] >= 0.10


def test_global_limiter_is_shared_across_multiple_event_loops():
    limiter = GeminiRateLimiter(min_interval_seconds=0.12)
    starts = []
    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0

    def session_thread():
        async def run():
            nonlocal in_flight, max_in_flight
            async with limiter.slot():
                with lock:
                    starts.append(time.monotonic())
                    in_flight += 1
                    max_in_flight = max(max_in_flight, in_flight)
                await asyncio.sleep(0.03)
                with lock:
                    in_flight -= 1

        asyncio.run(run())

    t1 = threading.Thread(target=session_thread)
    t2 = threading.Thread(target=session_thread)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert max_in_flight == 1
    assert len(starts) == 2
    assert abs(starts[1] - starts[0]) >= 0.10


async def test_retries_and_fallback_pass_through_shared_limiter(settings):
    limiter = GeminiRateLimiter(min_interval_seconds=0.12)
    settings.gemini_min_request_interval_seconds = 0.12
    settings.gemini_max_retries = 0
    timestamps = []

    def primary_fail(messages, info):
        timestamps.append(("primary", time.monotonic()))
        raise ModelHTTPError(status_code=503, model_name="gemma-4-31b-it")

    def fallback_ok(messages, info):
        timestamps.append(("fallback", time.monotonic()))
        part = (
            ToolCallPart(info.output_tools[0].name, {"claims": []})
            if info.output_tools
            else TextPart(json.dumps({"claims": []}))
        )
        return ModelResponse(
            parts=[part],
            usage=RequestUsage(input_tokens=5, output_tokens=5),
        )

    adapter = GeminiAdapter(
        settings,
        model=_ok_model(primary_fail),
        fallback_model=_ok_model(fallback_ok),
        limiter=limiter,
    )
    result = await adapter.complete("synthesize", Draft, {"question": "q"}, Budget(settings))
    assert result.claims == []
    assert [t[0] for t in timestamps] == ["primary", "fallback"]
    assert timestamps[1][1] - timestamps[0][1] >= 0.10


async def test_http_429_retry_after_triggers_global_cooldown():
    limiter = GeminiRateLimiter(min_interval_seconds=0.05)

    class Fake429Error(RuntimeError):
        status_code = 429
        retry_after = 0.18

    called_at = []

    def fail_once(messages, info):
        called_at.append(time.monotonic())
        if len(called_at) == 1:
            raise Fake429Error("429 RESOURCE_EXHAUSTED")
        return ModelResponse(
            parts=[],
            usage=RequestUsage(input_tokens=1, output_tokens=1),
        )

    params = ModelRequestParameters()
    wrapped = RateLimitedGeminiModel(_ok_model(fail_once), limiter=limiter, min_interval_seconds=0.05)
    with pytest.raises(Fake429Error):
        await wrapped.request([], None, params)

    await wrapped.request([], None, params)
    assert len(called_at) == 2
    assert called_at[1] - called_at[0] >= 0.15


def test_exponential_backoff_with_jitter_when_retry_after_absent():
    limiter = GeminiRateLimiter(
        min_interval_seconds=0.01,
        backoff_base_seconds=0.1,
        backoff_max_seconds=0.5,
        jitter_ratio=0.25,
    )
    d1 = limiter.record_rate_limit(None)
    d2 = limiter.record_rate_limit(None)
    assert 0.1 <= d1 <= 0.125
    assert 0.2 <= d2 <= 0.25
    limiter.record_success()
    d3 = limiter.record_rate_limit(None)
    assert 0.1 <= d3 <= 0.125


def test_gemini_adapters_share_process_global_limiter(settings):
    a = GeminiAdapter(settings, model=_ok_model(lambda m, i: ModelResponse(parts=[])))
    b = GeminiAdapter(settings, model=_ok_model(lambda m, i: ModelResponse(parts=[])))
    assert a.limiter is b.limiter is get_global_gemini_rate_limiter()
