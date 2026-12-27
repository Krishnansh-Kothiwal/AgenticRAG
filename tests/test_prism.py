"""Mocked HTTPX transport tests for Sarvam Prism and PolicyRouter fallback behavior."""

import json

import httpx
import pytest
from conftest import ScriptedBrain

from rag.credentials import CredentialError
from rag.llm import Budget
from rag.providers.prism import PrismClient
from rag.routing import PolicyRouter
from rag.schemas import RouteDecisionOutput


@pytest.mark.parametrize("field_name", ["top_option", "choice"])
async def test_prism_accepts_top_option_and_choice_fields(settings, field_name):
    settings.enable_prism = True
    settings.sarvam_api_key = "sarvam-test-secret-12345"
    seen = {}

    def handle(request):
        seen["url"] = str(request.url)
        seen["header"] = request.headers.get("api-subscription-key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "sarvam-prism",
                "answers": {
                    "strategy": {
                        "type": "choice",
                        "probabilities": {"SINGLE_HOP": 0.12, "MULTI_HOP": 0.85, "DIRECT": 0.03},
                        field_name: "MULTI_HOP",
                        "confidence": 0.85,
                    }
                },
                "usage": {"input_tokens": 120},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        prism = PrismClient(settings, http_client=client)
        budget = Budget(settings)
        decision = await prism.classify_policy(
            "Compare two policies",
            allow_direct_answers=True,
            budget=budget,
        )

    assert seen["url"] == "https://api.sarvam.ai/v2/systemone"
    assert seen["header"] == "sarvam-test-secret-12345"
    body = seen["body"]
    assert "stream" not in body
    assert "max_tokens" not in body
    assert "temperature" not in body
    assert "needs_external" not in body["questions"]
    assert body["model"] == "sarvam-prism"
    assert decision.strategy == "MULTI_HOP"
    assert decision.confidence == pytest.approx(0.85)
    assert decision.source == "prism"
    assert decision.fallback_used is False
    report = budget.report()
    assert report["by_provider"]["prism"]["calls"] == 1
    assert report["by_provider"]["prism"]["input_tokens"] == 120
    assert report["estimated_cost_usd"] > 0


async def test_prism_invalid_option_falls_back_to_deepseek(settings):
    settings.enable_prism = True
    settings.sarvam_api_key = "sarvam-test-secret-12345"

    def handle(request):
        return httpx.Response(
            200,
            json={
                "model": "sarvam-prism",
                "answers": {
                    "strategy": {
                        "type": "choice",
                        "choice": "INVENTED_OPTION",
                        "probabilities": {"SINGLE_HOP": 0.5},
                        "confidence": 0.9,
                    }
                },
            },
        )

    brain = ScriptedBrain(
        route=[RouteDecisionOutput(strategy="SINGLE_HOP", confidence=0.82, reason="fallback")]
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        router = PolicyRouter(settings, brain, prism_client=PrismClient(settings, http_client=client))
        decision = await router.decide("When deploy?", Budget(settings))

    assert decision.strategy == "SINGLE_HOP"
    assert decision.source == "deepseek"
    assert decision.fallback_used is True
    assert decision.fallback_reason == "prism_error:ProviderError"


async def test_prism_low_confidence_falls_back_to_deepseek(settings):
    settings.enable_prism = True
    settings.sarvam_api_key = "sarvam-test-secret-12345"
    settings.prism_confidence_threshold = 0.75

    def handle(request):
        return httpx.Response(
            200,
            json={
                "model": "sarvam-prism",
                "answers": {
                    "strategy": {
                        "type": "choice",
                        "probabilities": {"SINGLE_HOP": 0.55, "MULTI_HOP": 0.45},
                        "top_option": "SINGLE_HOP",
                        "confidence": 0.55,
                    }
                },
            },
        )

    brain = ScriptedBrain(
        route=[RouteDecisionOutput(strategy="MULTI_HOP", confidence=0.88, reason="two docs")]
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        router = PolicyRouter(settings, brain, prism_client=PrismClient(settings, http_client=client))
        decision = await router.decide("Why 03:47 UTC?", Budget(settings))

    assert decision.strategy == "MULTI_HOP"
    assert decision.source == "deepseek"
    assert decision.fallback_used is True
    assert decision.fallback_reason.startswith("prism_low_confidence:")


async def test_prism_http_error_falls_back_and_redacts_key(settings):
    settings.enable_prism = True
    settings.sarvam_api_key = "sarvam-secret-should-not-leak"
    settings.prism_max_retries = 0

    def handle(request):
        return httpx.Response(500, text="internal error sarvam-secret-should-not-leak")

    brain = ScriptedBrain(
        route=[RouteDecisionOutput(strategy="SINGLE_HOP", confidence=0.80, reason="fallback")]
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        prism = PrismClient(settings, http_client=client)
        router = PolicyRouter(settings, brain, prism_client=prism)
        decision = await router.decide("When deploy?", Budget(settings))

    assert decision.strategy == "SINGLE_HOP"
    assert decision.fallback_used is True
    assert decision.fallback_reason == "prism_error:ProviderError"
    assert "sarvam-secret-should-not-leak" not in str(prism.last_error)


async def test_prism_requires_session_key_without_env_leak(settings, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "platform-sarvam-key-must-not-be-used")
    settings.sarvam_api_key = ""
    prism = PrismClient(settings)
    with pytest.raises(CredentialError):
        await prism.classify_policy("test", allow_direct_answers=False)
