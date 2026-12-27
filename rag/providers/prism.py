"""Optional Sarvam Prism specialist decision-model adapter via direct HTTPX.

Uses Sarvam AI's documented Decisions API (``POST /v2/systemone``) with model
``sarvam-prism`` and the shared ``SARVAM_API_KEY`` credential. Zero extra SDK dependency.

API constraints enforced:
  - Uses ``api-subscription-key`` authentication header.
  - Sends typed ``choice`` question only (text state, no images).
  - Never sends ``stream``, ``max_tokens``, or ``temperature`` (rejected with HTTP 422).
  - Accepts both ``top_option`` and ``choice`` fields in ``answers.strategy``.
  - Validates the returned option belongs to the allowed retrieval strategies;
    raises ``ProviderError`` on invalid/missing responses so PolicyRouter falls back cleanly.
  - Never leaks subscription keys in logs, URLs, exceptions, or telemetry.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from ..config import Settings
from ..credentials import CredentialError, redact_secrets
from ..schemas import PolicyDecision, RetrievalStrategy
from .base import Budget, ProviderCallRecord, ProviderError, estimate_cost_usd

_ALLOWED_STRATEGIES = frozenset({"DIRECT", "SINGLE_HOP", "MULTI_HOP"})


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
        # Strict isolation: reads ONLY settings.sarvam_api_key, never os.environ.
        key = self.settings.sarvam_api_key.strip()
        if not key:
            raise CredentialError("SARVAM_API_KEY is not configured for Sarvam Prism.")
        return key

    def build_request_payload(
        self,
        question: str,
        *,
        allow_direct_answers: bool,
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
                "internal notes, policies, or private facts."
            )

        return {
            "model": self.model_name,
            "state": question,
            "questions": {
                "strategy": {
                    "type": "choice",
                    "instructions": (
                        "Select the minimal sufficient retrieval strategy for the user's question."
                    ),
                    "criteria": criteria,
                }
            },
        }

    def parse_response(self, data: dict[str, Any]) -> PolicyDecision:
        """Parse and strictly validate a Sarvam Prism Decisions API response.

        Accepts either ``top_option`` or ``choice`` inside ``answers.strategy``.
        Raises ``ProviderError`` if neither contains a valid retrieval strategy.
        """
        if not isinstance(data, dict):
            raise ProviderError(
                "Prism response must be a JSON object.",
                provider=self.provider_name,
                stage="route",
                model=self.model_name,
                error_code="invalid_response",
            )
        answers = data.get("answers")
        if not isinstance(answers, dict) or not isinstance(answers.get("strategy"), dict):
            raise ProviderError(
                "Prism response missing 'answers.strategy'.",
                provider=self.provider_name,
                stage="route",
                model=self.model_name,
                error_code="missing_strategy_answer",
            )
        strat_ans = answers["strategy"]
        # Accept both documented field names: 'top_option' and 'choice'.
        raw_selected = strat_ans.get("top_option")
        if raw_selected is None or str(raw_selected).strip() == "":
            raw_selected = strat_ans.get("choice")

        selected = str(raw_selected).strip().upper() if raw_selected is not None else ""
        if selected not in _ALLOWED_STRATEGIES:
            raise ProviderError(
                f"Prism returned missing or unsupported strategy option: {raw_selected!r}.",
                provider=self.provider_name,
                stage="route",
                model=self.model_name,
                error_code="invalid_strategy_option",
            )

        raw_probs = strat_ans.get("probabilities") or {}
        probs: dict[str, float] = {}
        if isinstance(raw_probs, dict):
            for k, v in raw_probs.items():
                key = str(k).strip().upper()
                if key in _ALLOWED_STRATEGIES:
                    try:
                        probs[key] = float(v)
                    except (TypeError, ValueError):
                        continue

        raw_conf = strat_ans.get("confidence")
        if raw_conf is not None:
            try:
                confidence = float(raw_conf)
            except (TypeError, ValueError) as exc:
                raise ProviderError(
                    "Prism returned non-numeric confidence value.",
                    provider=self.provider_name,
                    stage="route",
                    model=self.model_name,
                    error_code="invalid_confidence",
                ) from exc
        else:
            confidence = probs.get(selected, 0.0)
        confidence = max(0.0, min(1.0, confidence))

        strategy: RetrievalStrategy = selected  # type: ignore[assignment]
        return PolicyDecision(
            strategy=strategy,
            confidence=confidence,
            reason=f"Selected by {self.model_name} (strategy={strategy}, confidence={confidence:.3f}).",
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
    ) -> PolicyDecision:
        key = self._api_key()
        secrets = self.settings.credentials().secret_values()
        payload = self.build_request_payload(
            question,
            allow_direct_answers=allow_direct_answers,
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
                        if (
                            response.status_code in {429, 500, 502, 503, 504}
                            and attempt < max_attempts
                        ):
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
                        usage = data.get("usage") if isinstance(data, dict) else None
                        input_tokens = int((usage or {}).get("input_tokens") or (usage or {}).get("prompt_tokens") or 0)
                        if budget is not None:
                            budget.record_call(
                                ProviderCallRecord(
                                    provider=self.provider_name,
                                    model=self.model_name,
                                    stage="route",
                                    ok=True,
                                    latency_ms=(time.monotonic() - started) * 1000,
                                    requests=1,
                                    input_tokens=input_tokens,
                                    output_tokens=0,
                                    estimated_cost_usd=estimate_cost_usd(
                                        self.model_name, input_tokens, 0
                                    ),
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
