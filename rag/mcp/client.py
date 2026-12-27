"""Optional official MCP SDK client adapters for Fetch and read-only Git servers."""

from __future__ import annotations

import asyncio
import importlib.util
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import httpx

from ..config import Settings
from ..providers.base import Budget
from ..schemas import Passage
from .evidence import ExternalEvidenceStore, build_external_passage
from .repo import LocalRepoTools
from .security import (
    FETCH_ALLOWED_TOOLS,
    GIT_ALLOWED_TOOLS,
    MCPSecurityError,
    safe_http_fetch,
    validate_fetch_url,
    validate_repo_root,
)

_URL_RE = re.compile(r"https?://[^\s)\]>'\"]+")


def is_mcp_sdk_available() -> bool:
    """Return True if the optional official ``mcp`` Python SDK is installed."""
    return importlib.util.find_spec("mcp") is not None


def validate_tool_allowed(server: str, tool_name: str) -> None:
    """Enforce strict read-only tool allowlisting for MCP servers."""
    if server == "git":
        if tool_name not in GIT_ALLOWED_TOOLS:
            raise MCPSecurityError(
                f"Git MCP tool {tool_name!r} is forbidden. Allowed read-only tools: "
                + ", ".join(sorted(GIT_ALLOWED_TOOLS))
            )
    elif server == "fetch":
        if tool_name not in FETCH_ALLOWED_TOOLS:
            raise MCPSecurityError(
                f"Fetch MCP tool {tool_name!r} is forbidden. Allowed tools: "
                + ", ".join(sorted(FETCH_ALLOWED_TOOLS))
            )
    else:
        raise MCPSecurityError(f"Unknown MCP server: {server!r}")


class MCPFetchTool:
    """Read-only web-document fetcher with fail-closed allowlist and SSRF protection."""

    server_name = "mcp-server-fetch"

    def __init__(
        self,
        settings: Settings,
        evidence_store: ExternalEvidenceStore | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        resolver: Callable[..., list[tuple]] | None = None,
        sdk_caller: Callable[[str, dict[str, Any]], Awaitable[str]] | None = None,
    ):
        self.settings = settings
        self.evidence_store = evidence_store
        self.http_client = http_client
        self.resolver = resolver
        self.sdk_caller = sdk_caller

    async def fetch(self, url: str, budget: Budget | None = None) -> Passage:
        validate_tool_allowed("fetch", "fetch")
        safe_url = validate_fetch_url(
            url,
            self.settings.mcp_fetch_allowed_domains,
            resolver=self.resolver,
        )
        if budget is not None:
            budget.consume_mcp_call()

        if self.sdk_caller is not None:
            text = await asyncio.wait_for(
                self.sdk_caller("fetch", {"url": safe_url, "max_length": self.settings.mcp_max_response_bytes}),
                timeout=self.settings.mcp_timeout_seconds,
            )
            final_url = safe_url
        else:
            final_url, text = await safe_http_fetch(
                safe_url,
                self.settings.mcp_fetch_allowed_domains,
                timeout_seconds=self.settings.mcp_timeout_seconds,
                max_bytes=self.settings.mcp_max_response_bytes,
                http_client=self.http_client,
                resolver=self.resolver,
            )
        if len(text.encode("utf-8", errors="replace")) > self.settings.mcp_max_response_bytes:
            raise MCPSecurityError(
                f"Fetched content exceeds {self.settings.mcp_max_response_bytes} byte limit."
            )
        passage = build_external_passage(
            text=text,
            file=f"fetch:{final_url}",
            source_type="mcp_fetch",
            uri=final_url,
            server_name=self.server_name,
            tool_name="fetch",
            heading=f"external-fetch:{final_url}",
        )
        if self.evidence_store is not None:
            self.evidence_store.register(passage)
        return passage


class MCPGitTool:
    """Read-only wrapper over official ``mcp-server-git`` with strict tool allowlisting."""

    server_name = "mcp-server-git"

    def __init__(
        self,
        settings: Settings,
        evidence_store: ExternalEvidenceStore | None = None,
        *,
        sdk_caller: Callable[[str, dict[str, Any]], Awaitable[str]] | None = None,
    ):
        self.settings = settings
        self.evidence_store = evidence_store
        self.sdk_caller = sdk_caller

    async def call(
        self,
        tool_name: str,
        repo_root: str,
        arguments: dict[str, Any] | None = None,
        budget: Budget | None = None,
    ) -> Passage:
        validate_tool_allowed("git", tool_name)
        root = validate_repo_root(repo_root, self.settings.mcp_repo_roots)
        if budget is not None:
            budget.consume_mcp_call()

        args = {"repo_path": str(root), **(arguments or {})}
        if self.sdk_caller is not None:
            output = await asyncio.wait_for(
                self.sdk_caller(tool_name, args),
                timeout=self.settings.mcp_timeout_seconds,
            )
        else:
            if not is_mcp_sdk_available():
                raise RuntimeError(
                    "Git MCP requires the optional 'mcp' extra: pip install '.[mcp]'"
                )
            output = await self._call_stdio_git(tool_name, str(root), args)

        if len(output.encode("utf-8", errors="replace")) > self.settings.mcp_max_response_bytes:
            output = output[: self.settings.mcp_max_response_bytes]
        ref = str((arguments or {}).get("revision") or "HEAD")
        passage = build_external_passage(
            text=output,
            file=f"git:{root.name}:{tool_name}",
            source_type="git_committed",
            uri=f"git://{root.name}/{tool_name}#{ref}",
            server_name=self.server_name,
            tool_name=tool_name,
            heading=f"git-committed:{tool_name}",
        )
        if self.evidence_store is not None:
            self.evidence_store.register(passage)
        return passage

    async def _call_stdio_git(
        self, tool_name: str, repo_path: str, arguments: dict[str, Any]
    ) -> str:
        """Invoke official ``mcp-server-git`` over stdio via the official Python MCP SDK."""
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(
            command="mcp-server-git",
            args=["--repository", repo_path],
        )
        async with asyncio.timeout(self.settings.mcp_timeout_seconds):
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, arguments)
                    return "\n".join(
                        getattr(block, "text", str(block)) for block in (result.content or [])
                    )


class MCPManager:
    """Coordinates optional Fetch MCP, Git MCP, and bounded local repo tools under one budget."""

    def __init__(
        self,
        settings: Settings,
        evidence_store: ExternalEvidenceStore | None = None,
        *,
        fetch_tool: MCPFetchTool | None = None,
        git_tool: MCPGitTool | None = None,
        repo_tools: LocalRepoTools | None = None,
    ):
        self.settings = settings
        self.evidence_store = evidence_store or ExternalEvidenceStore()
        self.fetch_tool = fetch_tool or MCPFetchTool(settings, self.evidence_store)
        self.git_tool = git_tool or MCPGitTool(settings, self.evidence_store)
        self.repo_tools = repo_tools or LocalRepoTools(
            settings.mcp_repo_roots,
            max_file_bytes=min(settings.max_file_bytes, settings.mcp_max_response_bytes),
            evidence_store=self.evidence_store,
        )

    async def gather_for_question(
        self,
        question: str,
        budget: Budget,
        *,
        urls: Sequence[str] | None = None,
    ) -> tuple[list[Passage], list[dict[str, Any]]]:
        """Gather bounded external evidence only for explicit allowlisted URLs."""
        passages: list[Passage] = []
        logs: list[dict[str, Any]] = []
        candidates = list(urls) if urls is not None else _URL_RE.findall(question)
        for url in candidates[: self.settings.mcp_max_calls_per_question]:
            try:
                p = await self.fetch_tool.fetch(url, budget=budget)
                passages.append(p)
                logs.append(
                    {
                        "tool": "fetch",
                        "server": self.fetch_tool.server_name,
                        "uri": p.uri,
                        "ok": True,
                        "evidence_id": p.id,
                        "content_hash": p.document_hash,
                    }
                )
            except Exception as exc:
                logs.append(
                    {
                        "tool": "fetch",
                        "server": self.fetch_tool.server_name,
                        "uri": url,
                        "ok": False,
                        "error_type": type(exc).__name__,
                        "reason": str(exc)[:200],
                    }
                )
        return passages, logs
