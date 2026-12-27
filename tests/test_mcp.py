"""Security, allowlist, SSRF, provenance, and verification tests for MCP modules."""

import socket

import httpx
import pytest
from conftest import ScriptedBrain

from rag.llm import Budget
from rag.mcp import (
    ExternalEvidenceStore,
    LocalRepoTools,
    MCPFetchTool,
    MCPGitTool,
    MCPManager,
    MCPSecurityError,
    build_external_passage,
    safe_http_fetch,
    validate_fetch_url,
    validate_repo_path,
    validate_tool_allowed,
)
from rag.schemas import Citation, Claim
from rag.tools import SourceFiles
from rag.verification import integrity_errors, verify_claims


def _public_resolver(host, port, type=0):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def _private_resolver(host, port, type=0):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]


def _metadata_resolver(host, port, type=0):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port))]


def test_fetch_url_is_fail_closed_when_allowlist_empty():
    with pytest.raises(MCPSecurityError, match="fail-closed"):
        validate_fetch_url("https://docs.python.org/3/", (), resolver=_public_resolver)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://docs.python.org/file",
        "https://user:pass@docs.python.org/secret",
        "https://evil-docs.python.org/",
        "https://127.0.0.1/",
        "https://169.254.169.254/latest/meta-data/",
        "https://localhost/",
    ],
)
def test_fetch_url_blocks_schemes_credentials_ssrf_and_non_allowlisted_domains(url):
    with pytest.raises(MCPSecurityError):
        validate_fetch_url(url, ("docs.python.org",), resolver=_public_resolver)


def test_fetch_url_blocks_dns_rebinding_to_private_or_metadata_ips():
    with pytest.raises(MCPSecurityError, match="non-public"):
        validate_fetch_url("https://docs.python.org/", ("docs.python.org",), resolver=_private_resolver)
    with pytest.raises(MCPSecurityError, match="non-public"):
        validate_fetch_url("https://docs.python.org/", ("docs.python.org",), resolver=_metadata_resolver)


async def test_safe_http_fetch_revalidates_redirects_and_enforces_size_limit():
    def handle_redirect(request):
        if "docs.python.org" in str(request.url):
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data"})
        return httpx.Response(200, text="should never reach")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_redirect)) as client:
        with pytest.raises(MCPSecurityError):
            await safe_http_fetch(
                "https://docs.python.org/3/",
                ("docs.python.org",),
                http_client=client,
                resolver=_public_resolver,
            )

    def handle_large(request):
        return httpx.Response(200, text="x" * 500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_large)) as client:
        with pytest.raises(MCPSecurityError, match="byte limit"):
            await safe_http_fetch(
                "https://docs.python.org/3/",
                ("docs.python.org",),
                max_bytes=100,
                http_client=client,
                resolver=_public_resolver,
            )


@pytest.mark.parametrize("tool", ["git_commit", "git_add", "git_reset", "git_checkout", "git_branch", "shell"])
def test_git_mcp_blocks_write_and_arbitrary_tools(tool):
    with pytest.raises(MCPSecurityError, match="forbidden"):
        validate_tool_allowed("git", tool)


def test_git_mcp_allows_readonly_tools():
    for tool in ("git_status", "git_log", "git_diff", "git_diff_staged", "git_diff_unstaged", "git_show"):
        validate_tool_allowed("git", tool)


async def test_mcp_git_and_fetch_preserve_provenance_and_verify(settings, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("VALUE = 42\n# Important constant\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=should-never-read\n", encoding="utf-8")

    settings.mcp_enabled = True
    settings.mcp_fetch_allowed_domains = ("docs.python.org",)
    settings.mcp_repo_roots = (str(repo),)

    store = ExternalEvidenceStore()

    async def fake_git(tool_name, args):
        return "commit abc123\nAuthor: Dev\nMessage: Add retry logic\n"

    async def fake_fetch(tool_name, args):
        return "Python 3.12 supports type parameter syntax.\n"

    git_tool = MCPGitTool(settings, store, sdk_caller=fake_git)
    fetch_tool = MCPFetchTool(settings, store, resolver=_public_resolver, sdk_caller=fake_fetch)
    repo_tools = LocalRepoTools(settings.mcp_repo_roots, evidence_store=store)

    git_p = await git_tool.call("git_log", str(repo), budget=Budget(settings))
    fetch_p = await fetch_tool.fetch("https://docs.python.org/3.12/", budget=Budget(settings))
    local_p = repo_tools.read_file(repo, "app.py")

    assert git_p.source_type == "git_committed"
    assert fetch_p.source_type == "mcp_fetch"
    assert local_p.source_type == "repo_working_tree"
    assert git_p.untrusted is True and fetch_p.untrusted is True and local_p.untrusted is True

    # Sensitive file access and path traversal must be rejected.
    with pytest.raises(MCPSecurityError):
        validate_repo_path(repo, ".env", settings.mcp_repo_roots)
    with pytest.raises(MCPSecurityError):
        validate_repo_path(repo, "../outside.txt", settings.mcp_repo_roots)
    assert ".env" not in repo_tools.list_files(repo)

    # Literal grep works without regex injection.
    assert repo_tools.grep(repo, "VALUE = 42")
    assert repo_tools.grep(repo, ".*") == []

    # Verification validates external citation verbatim against captured snapshot.
    claim = Claim(
        id="ext1",
        text="Python 3.12 supports type parameter syntax.",
        citations=[
            Citation(
                evidence_id=fetch_p.id,
                quote="Python 3.12 supports type parameter syntax.",
                start_line=1,
                end_line=1,
            )
        ],
    )
    accepted, errors = await verify_claims(
        [claim],
        {fetch_p.id: fetch_p},
        SourceFiles(settings.notes_dir),
        ScriptedBrain(),
        Budget(settings),
        [fetch_p.model_dump()],
        external_store=store,
    )
    assert len(accepted) == 1 and not errors

    # Tampered external passage hash must fail deterministic integrity check.
    tampered = fetch_p.model_copy(update={"text": "Tampered text\n"})
    assert integrity_errors(
        claim, {tampered.id: tampered}, SourceFiles(settings.notes_dir), external_store=store
    )


async def test_mcp_manager_records_failure_without_crashing(settings):
    settings.mcp_enabled = True
    settings.mcp_fetch_allowed_domains = ()  # fail-closed
    manager = MCPManager(settings)
    passages, logs = await manager.gather_for_question(
        "Check https://example.com/doc", Budget(settings)
    )
    assert passages == []
    assert len(logs) == 1 and logs[0]["ok"] is False


def test_build_external_passage_sets_hash_and_timestamp():
    p = build_external_passage(
        text="line1\nline2\n",
        file="fetch:https://docs.python.org/",
        source_type="mcp_fetch",
        uri="https://docs.python.org/",
        server_name="mcp-server-fetch",
        tool_name="fetch",
    )
    assert p.start_line == 1 and p.end_line == 2
    assert p.retrieved_at is not None
    assert len(p.document_hash) == 64
