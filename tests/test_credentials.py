import asyncio
import os

import pytest

from rag.config import Settings
from rag.credentials import (
    CredentialError,
    redact_secrets,
    resolve_credentials,
)


def test_default_mode_reads_gemini_and_sarvam_without_env_mutation(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    before = dict(os.environ)

    creds = resolve_credentials(
        "default",
        platform_env={"GEMINI_API_KEY": "plat-gemini-12345"},
        platform_secrets={"SARVAM_API_KEY": "plat-sarvam-12345"},
    )
    assert creds.mode == "default"
    assert creds.gemini_api_key == "plat-gemini-12345"
    assert creds.sarvam_api_key == "plat-sarvam-12345"
    assert dict(os.environ) == before
    assert "plat-gemini-12345" not in repr(creds)
    assert "plat-sarvam-12345" not in repr(creds)
    summary = creds.status_summary()
    assert summary["gemini_configured"] is True
    assert summary["sarvam_configured"] is True
    assert summary["deepseek_auth_source"] == "sarvam_api_key"
    assert summary["prism_auth_source"] == "sarvam_api_key"
    assert "plat-sarvam-12345" not in str(summary)


def test_default_mode_missing_key_raises_explicit_error():
    with pytest.raises(CredentialError, match="SARVAM_API_KEY"):
        resolve_credentials(
            "default",
            platform_env={"GEMINI_API_KEY": "plat-gemini-12345"},
            platform_secrets={},
        )
    with pytest.raises(CredentialError, match="GEMINI_API_KEY"):
        resolve_credentials(
            "default",
            platform_env={"SARVAM_API_KEY": "plat-sarvam-12345"},
            platform_secrets={},
        )


def test_byok_requires_gemini_and_sarvam_and_never_falls_back():
    platform_env = {
        "GEMINI_API_KEY": "plat-gemini-99999",
        "SARVAM_API_KEY": "plat-sarvam-99999",
    }
    with pytest.raises(CredentialError, match="Sarvam API key"):
        resolve_credentials(
            "byok",
            platform_env=platform_env,
            user_gemini_key="user-gemini-11111",
            user_sarvam_key="",
        )
    with pytest.raises(CredentialError, match="Gemini API key"):
        resolve_credentials(
            "byok",
            platform_env=platform_env,
            user_gemini_key="",
            user_sarvam_key="user-sarvam-11111",
        )

    creds = resolve_credentials(
        "byok",
        platform_env=platform_env,
        user_gemini_key="user-gemini-11111",
        user_sarvam_key="user-sarvam-11111",
    )
    assert creds.gemini_api_key == "user-gemini-11111"
    assert creds.sarvam_api_key == "user-sarvam-11111"


async def test_concurrent_byok_sessions_remain_isolated():
    base = Settings.from_env(include_secrets=False)

    async def session_task(tag: str):
        creds = resolve_credentials(
            "byok",
            user_gemini_key=f"gemini-key-{tag}",
            user_sarvam_key=f"sarvam-key-{tag}",
        )
        bound = base.with_credentials(creds)
        await asyncio.sleep(0.01)
        return bound.api_key, bound.sarvam_api_key

    res_a, res_b = await asyncio.gather(session_task("alpha01"), session_task("bravo02"))
    assert res_a == ("gemini-key-alpha01", "sarvam-key-alpha01")
    assert res_b == ("gemini-key-bravo02", "sarvam-key-bravo02")
    assert base.api_key == ""
    assert base.sarvam_api_key == ""


def test_secret_redaction_strips_known_and_pattern_keys():
    raw = (
        "Failed calling with AIzaSyDUMMYKEY123456789012345 and "
        "sk-1234567890abcdef and sk_sarvam_1234567890 and "
        "Authorization: Bearer super-secret-token and custom-secret-value"
    )
    cleaned = redact_secrets(raw, ("custom-secret-value",))
    assert "AIzaSy" not in cleaned
    assert "sk-1234567890abcdef" not in cleaned
    assert "sk_sarvam_1234567890" not in cleaned
    assert "super-secret-token" not in cleaned
    assert "custom-secret-value" not in cleaned
    assert "[REDACTED]" in cleaned


def test_settings_without_secrets_and_public_summary(settings):
    creds = resolve_credentials(
        "byok",
        user_gemini_key="gemini-secret-abc",
        user_sarvam_key="sarvam-secret-ghi",
    )
    bound = settings.with_credentials(creds)
    stripped = bound.without_secrets()
    assert stripped.api_key == ""
    assert stripped.sarvam_api_key == ""
    summary = str(bound.public_summary())
    assert "gemini-secret-abc" not in summary
    assert "sarvam-secret-ghi" not in summary
    assert "DEEPSEEK_API_KEY" not in summary


def test_settings_validates_reasoning_effort_and_max_tokens(settings):
    with pytest.raises(ValueError, match="deepseek_reasoning_effort"):
        settings.__class__(notes_dir=settings.notes_dir, index_dir=settings.index_dir, deepseek_reasoning_effort="ultra")
    with pytest.raises(ValueError, match="deepseek_max_tokens"):
        settings.__class__(notes_dir=settings.notes_dir, index_dir=settings.index_dir, deepseek_max_tokens=0)


def test_streamlit_app_does_not_mutate_environ_or_prefill_platform_key():
    from pathlib import Path

    source = Path("streamlit_app.py").read_text(encoding="utf-8")
    assert "os.environ[" not in source
    assert "value=default_key" not in source
    assert "include_secrets=False" in source
    assert "DEEPSEEK_API_KEY" not in source
