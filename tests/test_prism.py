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


async def test_prism_sends_documented_payload_and_parses_choice_and_noul(settings):
    settings.enable_prism = True
    settings.prism_api_key = "sarvam-test-secret-12345"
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
                        "top_option": "MULTI_HOP",
                        "confidence": 0.85,
                    },
                    "needs_external": {
                        "type": "noul",
                        "noul": 0.91,
                    },
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        prism = PrismClient(settings, http_client=client)
        budget = Budget(settings)
        decision = await prism.classify_policy(
            "Compare https://docs.python.org with our deploy note",
            allow_direct_answers=True,
            budget=budget,
            mcp_enabled=True,
        )

    assert seen["url"] == "https://api.sarvam.ai/v2/systemone"
    assert seen["header"] == "sarvam-test-secret-12345"
    body = seen["body"]
    # Verify unsupported parameters are NEVER sent.
    assert "stream" not in body
    assert "max_tokens" not in body
    assert "temperature" not in body
    assert body["model"] == "sarvam-prism"
    assert decision.strategy == "MULTI_HOP"
    assert decision.confidence == pytest.approx(0.85)
    assert decision.needs_external_evidence is True
    assert decision.source == "prism"
    assert decision.fallback_used is False
    assert budget.report()["by_provider"]["prism"]["calls"] == 1


async def test_prism_low_confidence_falls_back_to_deepseek(settings):
    settings.enable_prism = True
    settings.prism_api_key = "sarvam-test-secret-12345"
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
    settings.prism_api_key = "sarvam-secret-should-not-leak"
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
    settings.prism_api_key = ""
    prism = PrismClient(settings)
    with pytest.raises(CredentialError):
        await prism.classify_policy("test", allow_direct_answers=False)
