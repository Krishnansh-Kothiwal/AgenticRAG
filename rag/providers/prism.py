"""Optional Sarvam Prism specialist decision-model adapter via direct HTTPX.

Uses Sarvam AI's documented Decisions API (``POST /v2/systemone``) with model
``sarvam-prism``. Zero additional SDK dependency.

API constraints enforced:
  - Sends typed ``choice`` and ``noul`` questions only (text/JSON state, no images).
  - Never sends ``stream``, ``max_tokens``, or ``temperature`` (rejected with HTTP 422).
  - Output tokens are not generated (probabilities returned directly).
  - Never leaks subscription keys in logs, exceptions, or telemetry.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from ..config import Settings
from ..credentials import CredentialError, redact_secrets
from ..schemas import PolicyDecision, RetrievalStrategy
from .base import Budget, ProviderCallRecord, ProviderError

_VALID_STRATEGIES = frozenset({"DIRECT", "SINGLE_HOP", "MULTI_HOP"})


class PrismClient:
    """Async direct-HTTPX client for ``sarvam-prism`` retrieval-policy classification."""

    provider_name = "prism"

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.settings = settings
        self.model_name = settings.prism_model
        self.endpoint = settings.prism_endpoint
        self._http_client = http_client
        self.semaphore = asyncio.Semaphore(settings.prism_max_concurrency)
        self.last_error: dict[str, Any] | None = None

    def _api_key(self) -> str:
        # Strict isolation: reads ONLY settings.prism_api_key, never os.environ.
        key = self.settings.prism_api_key.strip()
        if not key:
            raise CredentialError(
                "Sarvam Prism API key is not configured for this session."
            )
        return key

    def build_request_payload(
        self,
        question: str,
        *,
        allow_direct_answers: bool,
        mcp_enabled: bool,
    ) -> dict[str, Any]:
        """Build the documented ``POST /v2/systemone`` payload."""
        criteria: dict[str, str] = {
            "SINGLE_HOP": (
                "Answerable from one focused search over the local knowledge base "
                "(single document, single fact, lookup, or simple policy question)."
            ),
            "MULTI_HOP": (
                "Requires connecting multiple documents or facts, resolving dependencies, "
                "comparing conflicting sources, or performing multi-step reasoning/arithmetic."
            ),
        }
        if allow_direct_answers:
            criteria["DIRECT"] = (
                "Genuinely answerable from timeless general knowledge without consulting "
                "internal notes, repositories, URLs, or private facts."
            )

        questions: dict[str, Any] = {
            "strategy": {
                "type": "choice",
                "instructions": (
                    "Select the minimal sufficient retrieval strategy for the user's question."
                ),
                "criteria": criteria,
            }
        }
        if mcp_enabled:
            questions["needs_external"] = {
                "type": "noul",
                "instructions": (
                    "Does this question explicitly reference an external web URL, "
                    "external documentation, or a Git repository/commit history?"
                ),
            }

        return {
            "model": self.model_name,
            "state": question,
            "questions": questions,
        }

    def parse_response(self, data: dict[str, Any]) -> PolicyDecision:
        """Parse and validate a Sarvam Prism Decisions API response."""
        answers = data.get("answers")
        if not isinstance(answers, dict) or "strategy" not in answers:
            raise ProviderError(
                "Prism response missing 'answers.strategy'.",
                provider=self.provider_name,
                stage="route",
                model=self.model_name,
            )
        strat_ans = answers["strategy"]
        top_option = str(strat_ans.get("top_option", "")).upper()
        if top_option not in _VALID_STRATEGIES:
            raise ProviderError(
                f"Prism returned unsupported strategy option: {top_option!r}.",
                provider=self.provider_name,
                stage="route",
                model=self.model_name,
            )
        raw_probs = strat_ans.get("probabilities") or {}
        probs: dict[str, float] = {
            str(k).upper(): float(v)
            for k, v in raw_probs.items()
            if str(k).upper() in _VALID_STRATEGIES
        }
        # Prefer top-option probability as confidence if explicit confidence is omitted.
        confidence = float(
            strat_ans["confidence"]
            if strat_ans.get("confidence") is not None
            else probs.get(top_option, 0.0)
        )
        confidence = max(0.0, min(1.0, confidence))

        needs_external = False
        ext_ans = answers.get("needs_external")
        if isinstance(ext_ans, dict) and ext_ans.get("noul") is not None:
            needs_external = float(ext_ans["noul"]) >= 0.5

        strategy: RetrievalStrategy = top_option  # type: ignore[assignment]
        return PolicyDecision(
            strategy=strategy,
            confidence=confidence,
            reason=f"Selected by {self.model_name} (top_option={strategy}, confidence={confidence:.3f}).",
            needs_external_evidence=needs_external,
            source="prism",
            probabilities=probs,
            fallback_used=False,
        )

    async def classify_policy(
        self,
        question: str,
        *,
        allow_direct_answers: bool,
        budget: Budget | None = None,
        mcp_enabled: bool = False,
    ) -> PolicyDecision:
        key = self._api_key()
        secrets = self.settings.credentials().secret_values()
        payload = self.build_request_payload(
            question,
            allow_direct_answers=allow_direct_answers,
            mcp_enabled=mcp_enabled,
        )
        timeout = (
            min(budget.remaining(), self.settings.prism_timeout_seconds)
            if budget is not None
            else self.settings.prism_timeout_seconds
        )
        max_attempts = max(1, self.settings.prism_max_retries + 1)

        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=timeout)
        started = time.monotonic()
        last_exc: Exception | None = None
        self.last_error = None

        try:
            async with self.semaphore:
                for attempt in range(1, max_attempts + 1):
                    try:
                        response = await client.post(
                            self.endpoint,
                            json=payload,
                            headers={
                                "api-subscription-key": key,
                                "Content-Type": "application/json",
                            },
                            timeout=timeout,
                        )
                        if response.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts:
                            await asyncio.sleep(min(0.5 * attempt, 2.0))
                            continue
                        if response.status_code >= 400:
                            raise ProviderError(
                                f"Prism API returned HTTP {response.status_code}.",
                                provider=self.provider_name,
                                stage="route",
                                model=self.model_name,
                                status_code=response.status_code,
                            )
                        data = response.json()
                        decision = self.parse_response(data)
                        if budget is not None:
                            budget.record_call(
                                ProviderCallRecord(
                                    provider=self.provider_name,
                                    model=self.model_name,
                                    stage="route",
                                    ok=True,
                                    latency_ms=(time.monotonic() - started) * 1000,
                                    requests=1,
                                    input_tokens=0,
                                    output_tokens=0,
                                    estimated_cost_usd=0.0,
                                    attempts=attempt,
                                )
                            )
                        return decision
                    except ProviderError as exc:
                        last_exc = exc
                        break
                    except (httpx.TimeoutException, httpx.TransportError) as exc:
                        last_exc = exc
                        if attempt < max_attempts:
                            await asyncio.sleep(min(0.5 * attempt, 2.0))
                            continue
                        break
                    except Exception as exc:
                        last_exc = exc
                        break

            # Failure path: sanitize and record telemetry without leaking credentials.
            assert last_exc is not None
            status_code = getattr(last_exc, "status_code", None)
            self.last_error = {
                "provider": self.provider_name,
                "stage": "route",
                "model": self.model_name,
                "exception_type": type(last_exc).__name__,
                "exception": redact_secrets(f"{type(last_exc).__name__}: {last_exc}", secrets)[:300],
                "status_code": status_code,
            }
            if budget is not None:
                budget.record_call(
                    ProviderCallRecord(
                        provider=self.provider_name,
                        model=self.model_name,
                        stage="route",
                        ok=False,
                        latency_ms=(time.monotonic() - started) * 1000,
                        requests=max_attempts,
                        attempts=max_attempts,
                        error_type=type(last_exc).__name__,
                        status_code=status_code,
                    )
                )
            if isinstance(last_exc, ProviderError):
                raise last_exc
            raise ProviderError(
                redact_secrets(f"Prism routing failed: {type(last_exc).__name__}", secrets),
                provider=self.provider_name,
                stage="route",
                model=self.model_name,
                status_code=status_code,
            ) from last_exc
        finally:
            if owns_client:
                await client.aclose()
