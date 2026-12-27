"""General evidence-source abstraction preserving provenance without MCP coupling.

Allows local documents today and future external evidence adapters later without
rewriting the orchestration controller or deterministic citation verifier.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Protocol

from .schemas import Passage, SourceType
from .tools import digest


class EvidenceSnapshotStore:
    """Per-run in-memory snapshot registry for non-local evidence verification."""

    def __init__(self) -> None:
        self._items: dict[str, Passage] = {}

    def register(self, passage: Passage) -> Passage:
        self._items[passage.id] = passage
        return passage

    def get(self, evidence_id: str) -> Passage | None:
        return self._items.get(evidence_id)

    def all(self) -> dict[str, Passage]:
        return dict(self._items)


class EvidenceSource(Protocol):
    """Minimal protocol for any read-only evidence source."""

    def read(self, reference: str, start_line: int = 1, limit: int = 80) -> Passage: ...


def build_snapshot_passage(
    *,
    text: str,
    file: str,
    source_type: SourceType = "external",
    uri: str | None = None,
    heading: str = "",
    start_line: int = 1,
    max_chars: int = 12_000,
) -> Passage:
    """Build a hash-pinned, untrusted ``Passage`` snapshot suitable for verification."""
    clipped = text[:max_chars] if len(text) > max_chars else text
    if not clipped:
        clipped = " "
    end_line = start_line + clipped.rstrip("\r\n").count("\n")
    content_hash = digest(clipped)
    timestamp = datetime.now(UTC).isoformat()
    ident = digest(f"{source_type}:{uri or file}:{content_hash}:{start_line}")
    return Passage(
        id=ident,
        file=file,
        heading=heading,
        start_line=start_line,
        end_line=end_line,
        char_start=0,
        char_end=len(clipped),
        document_hash=content_hash,
        text=clipped,
        kind="source",
        source_type=source_type,
        uri=uri,
        retrieved_at=timestamp,
        untrusted=True,
    )
