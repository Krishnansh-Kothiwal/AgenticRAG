import asyncio
import json

import httpx
import pytest
from google import genai
from google.genai import types
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.usage import RequestUsage

from rag.llm import Budget, Gemini, create_model
from rag.schemas import Plan


async def test_real_agent_adapter_shares_request_budget(settings):
    def respond(messages, info):
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {
                        "steps": [
                            {
                                "id": "s1",
                                "question": "When deploy?",
                                "required_facts": ["time"],
                                "depends_on": [],
                            }
                        ]
                    },
                )
            ],
            usage=RequestUsage(input_tokens=10, output_tokens=10),
        )

    brain = Gemini.__new__(Gemini)
    settings.max_requests = 1
    brain.settings = settings
    brain.model = brain.verifier_model = FunctionModel(respond)
    brain.call_lock = asyncio.Lock()
    budget = Budget(settings)
    result = await brain.complete("plan", Plan, {"question": "When deploy?"}, budget)
    assert result.steps[0].id == "s1"
    assert budget.usage.requests == 1
    with pytest.raises(UsageLimitExceeded):
        await brain.complete("plan", Plan, {"question": "Another question"}, budget)


def test_gemini_provider_uses_only_explicit_key(settings):
    settings.api_key = "placeholder-key-for-construction-only"
    model = create_model(settings)
    assert model.model_name == settings.model
    assert "google" in model.system


async def test_google_sdk_http_request_and_structured_response(settings):
    seen = []

    def handle(request):
        seen.append(request)
        body = json.loads(request.content)
        declarations = [f for tool in body["tools"] for f in tool["functionDeclarations"]]
        name = declarations[0]["name"]
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": name,
                                        "args": {
                                            "steps": [
                                                {
                                                    "id": "s1",
                                                    "question": "When deploy?",
                                                    "required_facts": ["time"],
                                                    "depends_on": [],
                                                }
                                            ]
                                        },
                                    }
                                }
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 10,
                    "totalTokenCount": 20,
                },
                "modelVersion": settings.model,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http_client:
        client = genai.Client(
            api_key="mock-key-no-network",
            http_options=types.HttpOptions(httpx_async_client=http_client),
        )
        brain = Gemini.__new__(Gemini)
        brain.settings = settings
        brain.model = brain.verifier_model = GoogleModel(
            settings.model, provider=GoogleProvider(client=client)
        )
        brain.call_lock = asyncio.Lock()
        budget = Budget(settings)
        result = await brain.complete("plan", Plan, {"question": "When deploy?"}, budget)
        assert result.steps[0].id == "s1"
        assert budget.usage.requests == 1
        assert budget.usage.input_tokens == 10
        assert seen[0].url.path.endswith(":generateContent")
        await client.aio.aclose()
        client.close()
