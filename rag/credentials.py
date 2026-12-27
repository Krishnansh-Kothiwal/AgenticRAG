"""Strict server-side credential resolution for Default and BYOK modes.

Required credentials in both modes:
  - ``GEMINI_API_KEY``: Google Gemini API (Gemma 4 31B generation & synthesis).
  - ``SARVAM_API_KEY``: Sarvam AI (authenticates BOTH DeepSeek V4.1 Flash via
    Token Factory AND optional Sarvam Prism Decisions API).

Security invariants:
  - Never mutates global ``os.environ``.
  - Never falls back from BYOK credentials to platform credentials.
  - Never includes secret values in ``repr()``, logs, URLs, or error messages.
  - Never persists BYOK credentials to disk.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

CredentialMode = Literal["default", "byok"]

_SECRET_PATTERNS = (
    # Google / Gemini API keys (AIza...)
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),
    # Generic sk- keys
    re.compile(r"\bsk-[0-9A-Za-z_\-]{12,}\b"),
    # Sarvam subscription keys (sk_... variants if issued)
    re.compile(r"\bsk_[0-9A-Za-z_\-]{12,}\b"),
    # Bearer tokens and common key query/header fragments
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"',;}]+"),
    re.compile(r"(?i)(x-goog-api-key\s*[:=]\s*)[^\s\"',;}]+"),
    re.compile(r"(?i)(api[-_]?subscription[-_]?key\s*[:=]\s*)[^\s\"',;}]+"),
    re.compile(r"(?i)((?:api[_-]?key|access[_-]?token|secret)\s*[:=]\s*['\"]?)[^\s\"',;&}]+"),
)


class CredentialError(ValueError):
    """Raised when required provider credentials are missing or invalid."""


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Remove known secret values and common credential patterns from text."""
    if not text:
        return text
    cleaned = str(text)
    for secret in sorted({s for s in secrets if s and len(s) >= 6}, key=len, reverse=True):
        cleaned = cleaned.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS[:3]:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    for pattern in _SECRET_PATTERNS[3:]:
        cleaned = pattern.sub(r"\1[REDACTED]", cleaned)
    return cleaned


@dataclass(frozen=True)
class Credentials:
    """Resolved, immutable per-request/per-session credentials."""

    mode: CredentialMode
    gemini_api_key: str = field(default="", repr=False)
    sarvam_api_key: str = field(default="", repr=False)

    def secret_values(self) -> tuple[str, ...]:
        return tuple(v for v in (self.gemini_api_key, self.sarvam_api_key) if v)

    def status_summary(self) -> dict[str, object]:
        """Safe, non-secret status summary suitable for UI, logs, and diagnostics."""
        return {
            "mode": self.mode,
            "gemini_configured": bool(self.gemini_api_key),
            "sarvam_configured": bool(self.sarvam_api_key),
            "deepseek_auth_source": "sarvam_api_key" if self.sarvam_api_key else None,
            "prism_auth_source": "sarvam_api_key" if self.sarvam_api_key else None,
        }

    def redact(self, text: str) -> str:
        return redact_secrets(text, self.secret_values())


def _clean_key(value: str | None) -> str:
    return (value or "").strip()


def validate_key_format(value: str, provider: str) -> None:
    """Lightweight format sanity checks without rejecting valid vendor variants."""
    if not value:
        raise CredentialError(f"Missing {provider} API key.")
    if any(ch.isspace() for ch in value):
        raise CredentialError(f"{provider} API key must not contain whitespace.")
    if len(value) < 8:
        raise CredentialError(f"{provider} API key appears too short.")


def load_platform_credentials(
    env: Mapping[str, str] | None = None,
    secrets: Mapping[str, object] | None = None,
) -> Credentials:
    """Read platform-owned server-side credentials without mutating ``os.environ``."""
    source_env = os.environ if env is None else env
    source_secrets = secrets or {}

    def pick(*names: str) -> str:
        for name in names:
            val = source_env.get(name)
            if isinstance(val, str) and val.strip():
                return val.strip()
        for name in names:
            val = source_secrets.get(name)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return ""

    return Credentials(
        mode="default",
        gemini_api_key=pick("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        sarvam_api_key=pick("SARVAM_API_KEY", "SARVAM_SUBSCRIPTION_KEY"),
    )


def resolve_credentials(
    mode: CredentialMode,
    *,
    platform_env: Mapping[str, str] | None = None,
    platform_secrets: Mapping[str, object] | None = None,
    user_gemini_key: str | None = None,
    user_sarvam_key: str | None = None,
    require_gemini: bool = True,
    require_sarvam: bool = True,
) -> Credentials:
    """Resolve credentials under strict Default vs BYOK precedence.

    DEFAULT:
      - Gemini   = platform GEMINI_API_KEY
      - DeepSeek = platform SARVAM_API_KEY (via Sarvam Token Factory)
      - Prism    = platform SARVAM_API_KEY (when enabled)

    BYOK:
      - Gemini   = user Gemini API key (never falls back to platform)
      - DeepSeek = user Sarvam API key (never falls back to platform)
      - Prism    = user Sarvam API key (when enabled; never falls back to platform)
    """
    if mode not in ("default", "byok"):
        raise CredentialError(f"Unsupported credential mode: {mode!r}. Use 'default' or 'byok'.")

    if mode == "default":
        creds = load_platform_credentials(env=platform_env, secrets=platform_secrets)
        missing = []
        if require_gemini and not creds.gemini_api_key:
            missing.append("GEMINI_API_KEY")
        if require_sarvam and not creds.sarvam_api_key:
            missing.append("SARVAM_API_KEY")
        if missing:
            raise CredentialError(
                "Default mode is missing server-side credentials: "
                + ", ".join(missing)
                + ". Configure them on the server or switch to BYOK mode."
            )
        return creds

    gemini_key = _clean_key(user_gemini_key)
    sarvam_key = _clean_key(user_sarvam_key)

    missing = []
    if require_gemini and not gemini_key:
        missing.append("Gemini API key")
    if require_sarvam and not sarvam_key:
        missing.append("Sarvam API key")
    if missing:
        raise CredentialError(
            "BYOK mode requires user-supplied credentials for: "
            + ", ".join(missing)
            + ". Platform credentials are never used as a fallback in BYOK mode."
        )

    if gemini_key:
        validate_key_format(gemini_key, "Gemini")
    if sarvam_key:
        validate_key_format(sarvam_key, "Sarvam")

    return Credentials(
        mode="byok",
        gemini_api_key=gemini_key,
        sarvam_api_key=sarvam_key,
    )
