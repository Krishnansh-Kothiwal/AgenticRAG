import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

from .credentials import Credentials


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass
class Settings:
    # Paths
    notes_dir: Path = Path("notes")
    index_dir: Path = Path(".rag-index")

    # Primary generation provider (Gemini / Gemma 4 31B)
    model: str = "gemma-4-31b-it"
    fallback_model: str = "gemma-4-26b-a4b-it"
    # Deprecated compatibility field; unused by default multi-model routing.
    verify_model: str = ""
    api_key: str = field(default="", repr=False)
    gemini_max_concurrency: int = 2
    gemini_max_retries: int = 2
    gemini_timeout_seconds: float = 60.0

    # Primary reasoning provider (DeepSeek V4.1 Flash)
    deepseek_model: str = "deepseek-flash"
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_api_key: str = field(default="", repr=False)
    deepseek_max_concurrency: int = 3
    deepseek_max_retries: int = 2
    deepseek_timeout_seconds: float = 60.0

    # Optional decision model (Sarvam Prism via direct HTTPX)
    enable_prism: bool = False
    prism_model: str = "sarvam-prism"
    prism_endpoint: str = "https://api.sarvam.ai/v2/systemone"
    prism_api_key: str = field(default="", repr=False)
    prism_confidence_threshold: float = 0.65
    prism_timeout_seconds: float = 15.0
    prism_max_retries: int = 1
    prism_max_concurrency: int = 4

    # Credential mode
    credential_mode: Literal["default", "byok"] = "default"

    # Adaptive retrieval policy
    allow_direct_answers: bool = False

    # Local retrieval models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    device: str = "cpu"
    chunk_tokens: int = 180
    overlap_tokens: int = 30
    retrieval_k: int = 30
    rerank_k: int = 6
    rrf_k: int = 60

    # Orchestration limits & budgets
    max_steps: int = 5
    correction_rounds: int = 2
    max_requests: int = 40
    max_input_tokens: int = 150000
    max_output_tokens: int = 30000
    timeout_seconds: float = 180
    max_file_bytes: int = 2_000_000
    max_context_chars: int = 48000

    # Optional MCP integration (fail-closed defaults)
    mcp_enabled: bool = False
    mcp_fetch_allowed_domains: tuple[str, ...] = ()
    mcp_repo_roots: tuple[str, ...] = ()
    mcp_timeout_seconds: float = 15.0
    mcp_max_response_bytes: int = 200_000
    mcp_max_calls_per_question: int = 6

    def __post_init__(self):
        self.notes_dir = Path(self.notes_dir).resolve()
        self.index_dir = Path(self.index_dir).resolve()
        if self.index_dir == self.notes_dir or self.index_dir.is_relative_to(self.notes_dir):
            raise ValueError("The index must be outside the source directory.")
        if self.chunk_tokens < 16 or not 0 <= self.overlap_tokens < self.chunk_tokens:
            raise ValueError("Invalid chunk size or overlap.")
        if self.credential_mode not in ("default", "byok"):
            raise ValueError("credential_mode must be 'default' or 'byok'")
        if not 0.0 <= self.prism_confidence_threshold <= 1.0:
            raise ValueError("prism_confidence_threshold must be between 0.0 and 1.0")
        for name in (
            "retrieval_k",
            "rerank_k",
            "rrf_k",
            "max_steps",
            "max_requests",
            "max_input_tokens",
            "max_output_tokens",
            "timeout_seconds",
            "gemini_max_concurrency",
            "deepseek_max_concurrency",
            "prism_max_concurrency",
            "gemini_timeout_seconds",
            "deepseek_timeout_seconds",
            "prism_timeout_seconds",
            "mcp_timeout_seconds",
            "mcp_max_response_bytes",
            "mcp_max_calls_per_question",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in (
            "correction_rounds",
            "gemini_max_retries",
            "deepseek_max_retries",
            "prism_max_retries",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")

    def with_credentials(self, creds: Credentials) -> "Settings":
        """Return a shallow copy bound to resolved per-session credentials."""
        return replace(
            self,
            credential_mode=creds.mode,
            api_key=creds.gemini_api_key,
            deepseek_api_key=creds.deepseek_api_key,
            prism_api_key=creds.sarvam_api_key,
        )

    def without_secrets(self) -> "Settings":
        """Return a copy stripped of all API keys, safe for caching or diagnostics."""
        return replace(
            self,
            api_key="",
            deepseek_api_key="",
            prism_api_key="",
        )

    def credentials(self) -> Credentials:
        """Build an immutable ``Credentials`` view of this settings instance."""
        return Credentials(
            mode=self.credential_mode,
            gemini_api_key=self.api_key,
            deepseek_api_key=self.deepseek_api_key,
            sarvam_api_key=self.prism_api_key,
        )

    def public_summary(self) -> dict[str, object]:
        """Return non-sensitive model and policy configuration for UI/traces."""
        return {
            "credential_mode": self.credential_mode,
            "generation_model": self.model,
            "generation_fallback_model": self.fallback_model,
            "reasoning_model": self.deepseek_model,
            "deepseek_base_url": self.deepseek_base_url,
            "prism_enabled": self.enable_prism,
            "prism_model": self.prism_model if self.enable_prism else None,
            "prism_confidence_threshold": self.prism_confidence_threshold,
            "allow_direct_answers": self.allow_direct_answers,
            "mcp_enabled": self.mcp_enabled,
            "mcp_fetch_allowed_domains": list(self.mcp_fetch_allowed_domains),
            "mcp_repo_roots": list(self.mcp_repo_roots),
            "embedding_model": self.embedding_model,
            "reranker_model": self.reranker_model,
        }

    @classmethod
    def from_env(cls, *, include_secrets: bool = True):
        load_dotenv(override=False)
        return cls(
            notes_dir=Path(os.getenv("RAG_NOTES_DIR", "notes")),
            index_dir=Path(os.getenv("RAG_INDEX_DIR", ".rag-index")),
            api_key=(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", ""))
            if include_secrets
            else "",
            model=os.getenv("GEMINI_MODEL", "gemma-4-31b-it"),
            fallback_model=os.getenv("GEMINI_FALLBACK_MODEL", "gemma-4-26b-a4b-it"),
            verify_model=os.getenv("GEMINI_VERIFY_MODEL", ""),
            gemini_max_concurrency=int(os.getenv("GEMINI_MAX_CONCURRENCY", "2")),
            gemini_max_retries=int(os.getenv("GEMINI_MAX_RETRIES", "2")),
            gemini_timeout_seconds=float(os.getenv("GEMINI_TIMEOUT_SECONDS", "60")),
            deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
            deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "") if include_secrets else "",
            deepseek_max_concurrency=int(os.getenv("DEEPSEEK_MAX_CONCURRENCY", "3")),
            deepseek_max_retries=int(os.getenv("DEEPSEEK_MAX_RETRIES", "2")),
            deepseek_timeout_seconds=float(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "60")),
            enable_prism=_parse_bool(os.getenv("ENABLE_PRISM"), False),
            prism_model=os.getenv("PRISM_MODEL", "sarvam-prism"),
            prism_endpoint=os.getenv("PRISM_ENDPOINT", "https://api.sarvam.ai/v2/systemone"),
            prism_api_key=(
                os.getenv("SARVAM_API_KEY") or os.getenv("SARVAM_SUBSCRIPTION_KEY", "")
            )
            if include_secrets
            else "",
            prism_confidence_threshold=float(os.getenv("PRISM_CONFIDENCE_THRESHOLD", "0.65")),
            prism_timeout_seconds=float(os.getenv("PRISM_TIMEOUT_SECONDS", "15")),
            prism_max_retries=int(os.getenv("PRISM_MAX_RETRIES", "1")),
            allow_direct_answers=_parse_bool(os.getenv("ALLOW_DIRECT_ANSWERS"), False),
            embedding_model=os.getenv("RAG_EMBEDDING_MODEL", cls.embedding_model),
            reranker_model=os.getenv("RAG_RERANKER_MODEL", cls.reranker_model),
            device=os.getenv("RAG_DEVICE", "cpu"),
            max_requests=int(os.getenv("RAG_MAX_REQUESTS", "40")),
            max_input_tokens=int(os.getenv("RAG_MAX_INPUT_TOKENS", "150000")),
            max_output_tokens=int(os.getenv("RAG_MAX_OUTPUT_TOKENS", "30000")),
            timeout_seconds=float(os.getenv("RAG_TIMEOUT_SECONDS", "180")),
            mcp_enabled=_parse_bool(os.getenv("MCP_ENABLED"), False),
            mcp_fetch_allowed_domains=_parse_csv(os.getenv("MCP_FETCH_ALLOWED_DOMAINS")),
            mcp_repo_roots=_parse_csv(os.getenv("MCP_REPO_ROOTS")),
            mcp_timeout_seconds=float(os.getenv("MCP_TIMEOUT_SECONDS", "15")),
            mcp_max_response_bytes=int(os.getenv("MCP_MAX_RESPONSE_BYTES", "200000")),
            mcp_max_calls_per_question=int(os.getenv("MCP_MAX_CALLS_PER_QUESTION", "6")),
        )
