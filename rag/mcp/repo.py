"""Bounded, read-only local repository file reading and literal search tools.

Pairs with official ``mcp-server-git`` (which provides Git history/status/diff/show
only) so working-tree code inspection stays inside the same evidence and security model.
Every passage produced here is tagged ``source_type="repo_working_tree"`` to distinguish
it clearly from committed Git objects (``source_type="git_committed"``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..schemas import Passage
from .evidence import ExternalEvidenceStore, build_external_passage
from .security import (
    DENIED_FILENAMES,
    DENIED_SUFFIXES,
    MCPSecurityError,
    validate_repo_path,
    validate_repo_root,
)

TEXT_SUFFIXES = frozenset(
    {
        ".py",
        ".md",
        ".txt",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
        ".jsonl",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".go",
        ".rs",
        ".java",
        ".sql",
        ".sh",
        ".ini",
        ".cfg",
    }
)


class LocalRepoTools:
    """Read-only, root-allowlisted repository inspection without shell execution."""

    server_name = "local-repo"

    def __init__(
        self,
        allowed_roots: Sequence[str | Path],
        *,
        max_file_bytes: int = 200_000,
        max_chars: int = 12_000,
        evidence_store: ExternalEvidenceStore | None = None,
    ):
        self.allowed_roots = tuple(allowed_roots)
        self.max_file_bytes = max_file_bytes
        self.max_chars = max_chars
        self.evidence_store = evidence_store

    def list_files(self, repo_root: str | Path, limit: int = 200) -> list[str]:
        root = validate_repo_root(repo_root, self.allowed_roots)
        if not 1 <= limit <= 1000:
            raise MCPSecurityError("limit must be between 1 and 1000")
        results: list[str] = []
        for path in sorted(root.rglob("*")):
            if len(results) >= limit:
                break
            rel = path.relative_to(root)
            if any(
                part in {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache"}
                for part in rel.parts
            ):
                continue
            if path.is_symlink() or not path.is_file():
                continue
            if path.name.lower() in DENIED_FILENAMES or path.name.lower().startswith(".env."):
                continue
            if path.suffix.lower() in DENIED_SUFFIXES or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            try:
                if path.stat().st_size > self.max_file_bytes:
                    continue
                if not path.resolve().is_relative_to(root):
                    continue
            except OSError:
                continue
            results.append(str(rel).replace("\\", "/"))
        return results

    def read_file(
        self,
        repo_root: str | Path,
        relative_path: str,
        start_line: int = 1,
        limit: int = 80,
    ) -> Passage:
        if start_line < 1 or not 1 <= limit <= 200:
            raise MCPSecurityError("Read requires start_line >= 1 and 1 <= limit <= 200")
        target = validate_repo_path(
            Path(repo_root),
            relative_path,
            self.allowed_roots,
            max_file_bytes=self.max_file_bytes,
        )
        root = validate_repo_root(repo_root, self.allowed_roots)
        text = target.read_bytes().decode("utf-8", errors="replace")
        lines = text.splitlines(keepends=True)
        if start_line > len(lines) and lines:
            raise MCPSecurityError("start_line is past the end of the file")
        excerpt = "".join(lines[start_line - 1 : start_line - 1 + limit])
        norm_rel = str(target.relative_to(root)).replace("\\", "/")
        passage = build_external_passage(
            text=excerpt,
            file=f"repo:{norm_rel}",
            source_type="repo_working_tree",
            uri=target.as_uri(),
            server_name=self.server_name,
            tool_name="repo_read_file",
            heading=f"working-tree:{norm_rel}",
            start_line=1,
            max_chars=self.max_chars,
        )
        if self.evidence_store is not None:
            self.evidence_store.register(passage)
        return passage

    def grep(
        self,
        repo_root: str | Path,
        pattern: str,
        limit: int = 8,
    ) -> list[Passage]:
        """Literal case-insensitive substring search (no regex, no shell)."""
        if not pattern or len(pattern) > 200 or not 1 <= limit <= 30:
            raise MCPSecurityError("Use a nonempty literal pattern <= 200 chars and limit <= 30")
        root = validate_repo_root(repo_root, self.allowed_roots)
        needle = pattern.casefold()
        hits: list[Passage] = []
        for rel in self.list_files(root, limit=500):
            try:
                target = validate_repo_path(
                    root, rel, self.allowed_roots, max_file_bytes=self.max_file_bytes
                )
                content = target.read_bytes().decode("utf-8", errors="replace")
            except (MCPSecurityError, OSError):
                continue
            for idx, line in enumerate(content.splitlines(), 1):
                if needle in line.casefold():
                    excerpt = "\n".join(
                        content.splitlines()[max(0, idx - 2) : idx + 3]
                    )
                    passage = build_external_passage(
                        text=excerpt,
                        file=f"repo:{rel}@{idx}",
                        source_type="repo_working_tree",
                        uri=f"{target.as_uri()}#L{idx}",
                        server_name=self.server_name,
                        tool_name="repo_grep",
                        heading=f"working-tree:{rel}:L{idx}",
                        start_line=1,
                        max_chars=self.max_chars,
                    )
                    if self.evidence_store is not None:
                        self.evidence_store.register(passage)
                    hits.append(passage)
                    if len(hits) >= limit:
                        return hits
        return hits
