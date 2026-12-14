import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


@dataclass
class Settings:
    notes_dir: Path = Path("notes")
    index_dir: Path = Path(".rag-index")
    model: str = "gemma-4-26b-a4b-it"
    fallback_model: str = "gemma-4-31b-it"
    verify_model: str = ""
    api_key: str = field(default="", repr=False)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    device: str = "cpu"
    chunk_tokens: int = 180
    overlap_tokens: int = 30
    retrieval_k: int = 30
    rerank_k: int = 6
    rrf_k: int = 60
    max_steps: int = 5
    correction_rounds: int = 2
    max_requests: int = 40
    max_input_tokens: int = 150000
    max_output_tokens: int = 30000
    timeout_seconds: float = 180
    max_file_bytes: int = 2_000_000
    max_context_chars: int = 48000

    def __post_init__(self):
        self.notes_dir = self.notes_dir.resolve()
        self.index_dir = self.index_dir.resolve()
        if self.index_dir == self.notes_dir or self.index_dir.is_relative_to(self.notes_dir):
            raise ValueError("The index must be outside the source directory.")
        if self.chunk_tokens < 16 or not 0 <= self.overlap_tokens < self.chunk_tokens:
            raise ValueError("Invalid chunk size or overlap.")
        for name in (
            "retrieval_k",
            "rerank_k",
            "rrf_k",
            "max_steps",
            "max_requests",
            "max_input_tokens",
            "max_output_tokens",
            "timeout_seconds",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.correction_rounds < 0:
            raise ValueError("correction_rounds must be nonnegative")

    @classmethod
    def from_env(cls):
        load_dotenv(override=False)
        return cls(
            notes_dir=Path(os.getenv("RAG_NOTES_DIR", "notes")),
            index_dir=Path(os.getenv("RAG_INDEX_DIR", ".rag-index")),
            api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", ""),
            model=os.getenv(
                "GEMINI_MODEL",
                "gemma-4-26b-a4b-it",
            ),
            fallback_model=os.getenv(
                "GEMINI_FALLBACK_MODEL",
                "gemma-4-31b-it",
            ),
            verify_model=os.getenv("GEMINI_VERIFY_MODEL", ""),
            embedding_model=os.getenv("RAG_EMBEDDING_MODEL", cls.embedding_model),
            reranker_model=os.getenv("RAG_RERANKER_MODEL", cls.reranker_model),
            device=os.getenv("RAG_DEVICE", "cpu"),
            max_requests=int(os.getenv("RAG_MAX_REQUESTS", "40")),
            max_input_tokens=int(os.getenv("RAG_MAX_INPUT_TOKENS", "150000")),
            max_output_tokens=int(os.getenv("RAG_MAX_OUTPUT_TOKENS", "30000")),
            timeout_seconds=float(os.getenv("RAG_TIMEOUT_SECONDS", "180")),
        )
