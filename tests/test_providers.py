"""Provider abstraction, stage routing, concurrency, timeout, and error-sanitization tests."""

import asyncio

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from rag.credentials import CredentialError
from rag.llm import GENERATION_STAGES, REASONING_STAGES, Budget, MultiModelBrain
from rag.providers.base import estimate_cost_usd
from rag.providers.deepseek import DeepSeekAdapter, create_deepseek_model
from rag.providers.gemini import GeminiAdapter, create_gemini_model
from rag.schemas import Coverage, Draft, Plan, Verification


def _fn_model(payload_fn, input_tokens=12, output_tokens=8, model_name=None):
    def respond(messages, info):
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, payload_fn(messages, info))],
            usage=RequestUsage(input_tokens=input_tokens, output_tokens=output_tokens),
            model_name=model_name,
        )

    return FunctionModel(respond)


def test_providers_require_explicit_keys_without_env_fallback(settings, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-should-not-leak")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-deepseek-should-not-leak")
    settings.api_key = ""
    settings.deepseek_api_key = ""

    with pytest.raises(CredentialError, match="GEMINI_API_KEY"):
        create_gemini_model(settings)
    with pytest.raises(CredentialError, match="DEEPSEEK_API_KEY"):
        create_deepseek_model(settings)


def test_stage_assignment_routes_generation_to_gemini_and_reasoning_to_deepseek(settings):
    gem = GeminiAdapter(settings, model=_fn_model(lambda m, i: {"claims": []}))
    ds = DeepSeekAdapter(settings, model=_fn_model(lambda m, i: {"complete": True}))
    brain = MultiModelBrain(settings, generator=gem, reasoner=ds)

    for stage in GENERATION_STAGES:
        assert brain.provider_for(stage) is gem
    for stage in REASONING_STAGES:
        assert brain.provider_for(stage) is ds
    with pytest.raises(ValueError, match="Unknown orchestration stage"):
        brain.provider_for("nonexistent_stage")

    info = brain.model_info()
    assert info["generation"]["model"] == "gemma-4-31b-it"
    assert info["reasoning"]["model"] == "deepseek-flash"


async def test_multi_model_tracks_usage_and_cost_per_provider(settings):
    settings.api_key = "test-gemini-key-secret"
    settings.deepseek_api_key = "test-deepseek-key-secret"
    gem = GeminiAdapter(
        settings,
        model=_fn_model(lambda m, i: {"claims": []}, input_tokens=100, output_tokens=50, model_name="gemma-4-31b-it"),
    )
    ds = DeepSeekAdapter(
        settings,
        model=_fn_model(
            lambda m, i: {
                "steps": [
                    {"id": "s1", "question": "q", "depends_on": [], "required_facts": ["f"]}
                ]
            },
            input_tokens=1000,
            output_tokens=500,
            model_name="deepseek-flash",
        ),
    )
    brain = MultiModelBrain(settings, generator=gem, reasoner=ds)
    budget = Budget(settings)

    plan = await brain.complete("plan", Plan, {"question": "q"}, budget)
    draft = await brain.complete("synthesize", Draft, {"question": "q"}, budget)
    assert plan.steps[0].id == "s1"
    assert draft.claims == []

    report = budget.report()
    assert report["model_calls"] == 2
    assert report["by_provider"]["deepseek"]["calls"] == 1
    assert report["by_provider"]["deepseek"]["input_tokens"] == 1000
    assert report["by_provider"]["gemini"]["calls"] == 1
    assert report["by_provider"]["gemini"]["input_tokens"] == 100
    assert report["estimated_cost_usd"] == pytest.approx(
        estimate_cost_usd("deepseek-flash", 1000, 500)
    )


async def test_deepseek_does_not_silently_fallback_to_gemini(settings):
    settings.api_key = "test-gemini-key-secret"
    settings.deepseek_api_key = "test-deepseek-key-secret"
    settings.deepseek_max_retries = 0

    def fail(messages, info):
        raise RuntimeError("deepseek outage with test-deepseek-key-secret")

    gem_called = False

    def gem_ok(messages, info):
        nonlocal gem_called
        gem_called = True
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"claims": []})])

    brain = MultiModelBrain(
        settings,
        generator=GeminiAdapter(settings, model=FunctionModel(gem_ok)),
        reasoner=DeepSeekAdapter(settings, model=FunctionModel(fail)),
    )
    with pytest.raises(RuntimeError):
        await brain.complete("verify", Verification, {"claims": [], "evidence": []}, Budget(settings))

    assert not gem_called
    assert brain.last_error["provider"] == "deepseek"
    assert "test-deepseek-key-secret" not in str(brain.last_error)
    assert "[REDACTED]" in brain.last_error["exception"]


async def test_gemini_within_provider_fallback_flag_and_timeout(settings):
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


async def test_provider_respects_verify_and_coverage_on_deepseek(settings):
    ds = DeepSeekAdapter(
        settings,
        model=_fn_model(
            lambda m, i: (
                {"verdicts": [{"claim_id": "c1", "status": "supported", "reason": "ok"}]}
                if i.output_tools[0].name == "final_result"
                else {}
            )
        ),
    )
    gem = GeminiAdapter(settings, model=_fn_model(lambda m, i: {"claims": []}))
    brain = MultiModelBrain(settings, generator=gem, reasoner=ds)
    budget = Budget(settings)

    verdict = await brain.complete("verify", Verification, {"claims": []}, budget)
    assert verdict.verdicts[0].status == "supported"

    ds_cov = DeepSeekAdapter(
        settings,
        model=_fn_model(lambda m, i: {"complete": True, "missing_requirements": []}),
    )
    brain.reasoner = ds_cov
    cov = await brain.complete("coverage", Coverage, {"question": "q"}, budget)
    assert cov.complete is True
