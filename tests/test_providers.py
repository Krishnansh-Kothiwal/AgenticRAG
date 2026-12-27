"""Provider abstraction, Sarvam Token Factory, stage routing, truncation, and error-sanitization tests."""

import asyncio
import json

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from rag.credentials import CredentialError
from rag.llm import GENERATION_STAGES, REASONING_STAGES, Budget, MultiModelBrain
from rag.providers.base import ProviderError, estimate_cost_inr, estimate_cost_usd
from rag.providers.gemini import GeminiAdapter, create_gemini_model
from rag.providers.sarvam import SarvamDeepSeekAdapter, create_sarvam_deepseek_model
from rag.schemas import Coverage, Draft, Plan, Verification


def _fn_model(payload_fn, input_tokens=12, output_tokens=8, finish_reason="stop"):
    def respond(messages, info):
        data = payload_fn(messages, info)
        part = (
            ToolCallPart(info.output_tools[0].name, data)
            if info.output_tools
            else TextPart(json.dumps(data))
        )
        return ModelResponse(
            parts=[part],
            usage=RequestUsage(input_tokens=input_tokens, output_tokens=output_tokens),
            finish_reason=finish_reason,
        )

    return FunctionModel(respond)


def test_providers_require_explicit_keys_without_env_fallback(settings, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-should-not-leak")
    monkeypatch.setenv("SARVAM_API_KEY", "env-sarvam-should-not-leak")
    settings.api_key = ""
    settings.sarvam_api_key = ""

    with pytest.raises(CredentialError, match="GEMINI_API_KEY"):
        create_gemini_model(settings)
    with pytest.raises(CredentialError, match="SARVAM_API_KEY"):
        create_sarvam_deepseek_model(settings)


def test_stage_assignment_routes_generation_to_gemini_and_reasoning_to_sarvam(settings):
    gem = GeminiAdapter(settings, model=_fn_model(lambda m, i: {"claims": []}))
    sarvam = SarvamDeepSeekAdapter(settings, model=_fn_model(lambda m, i: {"complete": True}))
    brain = MultiModelBrain(settings, generator=gem, reasoner=sarvam)

    for stage in GENERATION_STAGES:
        assert brain.provider_for(stage) is gem
    for stage in REASONING_STAGES:
        assert brain.provider_for(stage) is sarvam
    with pytest.raises(ValueError, match="Unknown orchestration stage"):
        brain.provider_for("nonexistent_stage")

    info = brain.model_info()
    assert info["generation"]["model"] == "gemini-3.5-flash-lite"
    assert info["reasoning"]["provider"] == "sarvam"
    assert info["reasoning"]["model"] == "deepseekv4.1-flash-1017"
    assert info["reasoning"]["base_url"] == "https://api.sarvam.ai/v2"
    assert info["reasoning"]["reasoning_effort"] == "low"


async def test_multi_model_tracks_usage_and_sarvam_reference_cost(settings):
    settings.api_key = "test-gemini-key-secret"
    settings.sarvam_api_key = "test-sarvam-key-secret"
    gem = GeminiAdapter(
        settings,
        model=_fn_model(lambda m, i: {"claims": []}, input_tokens=100, output_tokens=50),
    )
    sarvam = SarvamDeepSeekAdapter(
        settings,
        model=_fn_model(
            lambda m, i: {
                "steps": [
                    {"id": "s1", "question": "q", "depends_on": [], "required_facts": ["f"]}
                ]
            },
            input_tokens=1000,
            output_tokens=500,
        ),
    )
    brain = MultiModelBrain(settings, generator=gem, reasoner=sarvam)
    budget = Budget(settings)

    plan = await brain.complete("plan", Plan, {"question": "q"}, budget)
    draft = await brain.complete("synthesize", Draft, {"question": "q"}, budget)
    assert plan.steps[0].id == "s1"
    assert draft.claims == []

    report = budget.report()
    assert report["model_calls"] == 2
    assert report["by_provider"]["sarvam"]["calls"] == 1
    assert report["by_provider"]["sarvam"]["input_tokens"] == 1000
    assert report["by_provider"]["gemini"]["calls"] == 1
    assert report["by_provider"]["gemini"]["input_tokens"] == 100
    assert report["estimated_cost_usd"] == pytest.approx(
        estimate_cost_usd("deepseekv4.1-flash-1017", 1000, 500)
        + estimate_cost_usd("gemini-3.5-flash-lite", 100, 50)
    )
    assert estimate_cost_inr("deepseekv4.1-flash-1017", 1_000_000, 0) == pytest.approx(14.0)
    assert estimate_cost_inr("sarvam-prism", 1_000_000, 0) == pytest.approx(4.0)


async def test_sarvam_truncated_output_raises_explicit_error(settings):
    sarvam = SarvamDeepSeekAdapter(
        settings,
        model=_fn_model(
            lambda m, i: {"complete": True, "missing_requirements": []},
            finish_reason="length",
        ),
    )
    with pytest.raises(ProviderError, match="truncated"):
        await sarvam.complete("coverage", Coverage, {"question": "q"}, Budget(settings))
    assert sarvam.last_error["provider"] == "sarvam"
    assert sarvam.last_error["exception_type"] == "ProviderError"


async def test_sarvam_does_not_silently_fallback_to_gemini(settings):
    settings.api_key = "test-gemini-key-secret"
    settings.sarvam_api_key = "test-sarvam-key-secret"
    settings.deepseek_max_retries = 0

    def fail(messages, info):
        raise RuntimeError("sarvam outage with test-sarvam-key-secret")

    gem_called = False

    def gem_ok(messages, info):
        nonlocal gem_called
        gem_called = True
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"claims": []})])

    brain = MultiModelBrain(
        settings,
        generator=GeminiAdapter(settings, model=FunctionModel(gem_ok)),
        reasoner=SarvamDeepSeekAdapter(settings, model=FunctionModel(fail)),
    )
    with pytest.raises(RuntimeError):
        await brain.complete(
            "verify", Verification, {"claims": [], "evidence": []}, Budget(settings)
        )

    assert not gem_called
    assert brain.last_error["provider"] == "sarvam"
    assert "test-sarvam-key-secret" not in str(brain.last_error)
    assert "[REDACTED]" in brain.last_error["exception"]


async def test_gemini_timeout_is_sanitized(settings):
    settings.gemini_timeout_seconds = 5.0
    settings.timeout_seconds = 0.05

    async def slow(messages, info):
        await asyncio.sleep(0.5)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"claims": []})])

    gem = GeminiAdapter(settings, model=FunctionModel(slow))
    with pytest.raises(TimeoutError):
        await gem.complete("synthesize", Draft, {"question": "q"}, Budget(settings))
    assert gem.last_error["provider"] == "gemini"
    assert gem.last_error["exception_type"] == "TimeoutError"


async def test_provider_respects_verify_and_coverage_on_sarvam(settings):
    sarvam = SarvamDeepSeekAdapter(
        settings,
        model=_fn_model(
            lambda m, i: {
                "verdicts": [{"claim_id": "c1", "status": "supported", "reason": "ok"}]
            }
        ),
    )
    gem = GeminiAdapter(settings, model=_fn_model(lambda m, i: {"claims": []}))
    brain = MultiModelBrain(settings, generator=gem, reasoner=sarvam)
    budget = Budget(settings)

    verdict = await brain.complete("verify", Verification, {"claims": []}, budget)
    assert verdict.verdicts[0].status == "supported"

    brain.reasoner = SarvamDeepSeekAdapter(
        settings,
        model=_fn_model(lambda m, i: {"complete": True, "missing_requirements": []}),
    )
    cov = await brain.complete("coverage", Coverage, {"question": "q"}, budget)
    assert cov.complete is True
