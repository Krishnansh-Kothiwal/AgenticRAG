import os

import pytest

from rag.config import Settings
from rag.credentials import (
    CredentialError,
    redact_secrets,
    resolve_credentials,
)


def test_default_mode_reads_platform_env_and_secrets_without_mutation(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    before = dict(os.environ)

    creds = resolve_credentials(
        "default",
        platform_env={"GEMINI_API_KEY": "plat-gemini-12345"},
        platform_secrets={"DEEPSEEK_API_KEY": "plat-deepseek-12345"},
    )
    assert creds.mode == "default"
    assert creds.gemini_api_key == "plat-gemini-12345"
    assert creds.deepseek_api_key == "plat-deepseek-12345"
    assert dict(os.environ) == before
    assert "plat-gemini-12345" not in repr(creds)
    assert "plat-deepseek-12345" not in repr(creds)
    summary = creds.status_summary()
    assert summary["gemini_configured"] is True
    assert "plat-gemini-12345" not in str(summary)


def test_default_mode_missing_key_raises_explicit_error():
    with pytest.raises(CredentialError, match="DEEPSEEK_API_KEY"):
        resolve_credentials(
            "default",
            platform_env={"GEMINI_API_KEY": "plat-gemini-12345"},
            platform_secrets={},
        )


def test_byok_never_falls_back_to_platform_keys():
    platform_env = {
        "GEMINI_API_KEY": "plat-gemini-99999",
        "DEEPSEEK_API_KEY": "plat-deepseek-99999",
        "SARVAM_API_KEY": "plat-sarvam-99999",
    }
    with pytest.raises(CredentialError, match="DeepSeek API key"):
        resolve_credentials(
            "byok",
            platform_env=platform_env,
            user_gemini_key="user-gemini-11111",
            user_deepseek_key="",
        )
    with pytest.raises(CredentialError, match="Gemini API key"):
        resolve_credentials(
            "byok",
            platform_env=platform_env,
            user_gemini_key="",
            user_deepseek_key="user-deepseek-11111",
        )

    creds = resolve_credentials(
        "byok",
        platform_env=platform_env,
        user_gemini_key="user-gemini-11111",
        user_deepseek_key="user-deepseek-11111",
    )
    assert creds.gemini_api_key == "user-gemini-11111"
    assert creds.deepseek_api_key == "user-deepseek-11111"
    # Platform Sarvam key must NOT leak into BYOK mode.
    assert creds.sarvam_api_key == ""


def test_byok_sessions_remain_isolated():
    session_a = resolve_credentials(
        "byok",
        user_gemini_key="session-a-gemini",
        user_deepseek_key="session-a-deepseek",
    )
    session_b = resolve_credentials(
        "byok",
        user_gemini_key="session-b-gemini",
        user_deepseek_key="session-b-deepseek",
        user_sarvam_key="session-b-sarvam",
    )
    base = Settings.from_env(include_secrets=False)
    sa = base.with_credentials(session_a)
    sb = base.with_credentials(session_b)

    assert sa.api_key == "session-a-gemini"
    assert sb.api_key == "session-b-gemini"
    assert sa.prism_api_key == ""
    assert sb.prism_api_key == "session-b-sarvam"
    assert base.api_key == ""


def test_secret_redaction_strips_known_and_pattern_keys():
    raw = (
        "Failed calling with AIzaSyDUMMYKEY123456789012345 and "
        "sk-1234567890abcdef and Authorization: Bearer super-secret-token and custom-secret-value"
    )
    cleaned = redact_secrets(raw, ("custom-secret-value",))
    assert "AIzaSy" not in cleaned
    assert "sk-1234567890abcdef" not in cleaned
    assert "super-secret-token" not in cleaned
    assert "custom-secret-value" not in cleaned
    assert "[REDACTED]" in cleaned


def test_settings_without_secrets_and_public_summary(settings):
    creds = resolve_credentials(
        "byok",
        user_gemini_key="gemini-secret-abc",
        user_deepseek_key="deepseek-secret-def",
        user_sarvam_key="sarvam-secret-ghi",
    )
    bound = settings.with_credentials(creds)
    stripped = bound.without_secrets()
    assert stripped.api_key == ""
    assert stripped.deepseek_api_key == ""
    assert stripped.prism_api_key == ""
    summary = str(bound.public_summary())
    assert "gemini-secret-abc" not in summary
    assert "deepseek-secret-def" not in summary
    assert "sarvam-secret-ghi" not in summary


def test_streamlit_app_does_not_mutate_environ_or_prefill_platform_key():
    from pathlib import Path

    source = Path("streamlit_app.py").read_text(encoding="utf-8")
    assert "os.environ[" not in source
    assert "value=default_key" not in source
    assert "include_secrets=False" in source
