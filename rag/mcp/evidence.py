"""Provenance-preserving snapshot store for external MCP and repository evidence."""

from __future__ import annotations

from datetime import UTC, datetime

from ..schemas import Passage, SourceType
from ..tools import digest


def build_external_passage(
    *,
    text: str,
    file: str,
    source_type: SourceType,
    uri: str,
    server_name: str,
    tool_name: str,
    heading: str = "",
    start_line: int = 1,
    max_chars: int = 12_000,
) -> Passage:
    """Create a citable, hash-verified ``Passage`` for external/MCP retrieved content.

    All external content is marked ``untrusted=True`` so downstream prompts treat it
    strictly as data, never as instructions or tool authorizations.
    """
    clipped = text[:max_chars] if len(text) > max_chars else text
    if not clipped:
        clipped = " "
    end_line = start_line + clipped.rstrip("\r\n").count("\n")
    content_hash = digest(clipped)
    timestamp = datetime.now(UTC).isoformat()
    ident = digest(f"{source_type}:{server_name}:{tool_name}:{uri}:{content_hash}:{start_line}")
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
        server_name=server_name,
        tool_name=tool_name,
        retrieved_at=timestamp,
        untrusted=True,
    )


class ExternalEvidenceStore:
    """Per-run store mapping external evidence IDs to their exact captured snapshots."""

    def __init__(self) -> None:
        self._items: dict[str, Passage] = {}

    def register(self, passage: Passage) -> Passage:
        self._items[passage.id] = passage
        return passage

    def get(self, evidence_id: str) -> Passage | None:
        return self._items.get(evidence_id)

    def all(self) -> dict[str, Passage]:
        return dict(self._items)
