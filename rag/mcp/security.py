"""Security gates for MCP Fetch, Git MCP, and bounded local repository access."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable, Sequence
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx

# Strict read-only tool allowlists.
GIT_ALLOWED_TOOLS = frozenset(
    {
        "git_status",
        "git_log",
        "git_diff",
        "git_diff_staged",
        "git_diff_unstaged",
        "git_show",
    }
)
FETCH_ALLOWED_TOOLS = frozenset({"fetch"})

# Filenames/patterns that must never be exposed by local repo read/search tools.
DENIED_FILENAMES = frozenset(
    {".env", ".env.local", ".env.production", ".env.staging", "secrets.toml", "credentials.json"}
)
DENIED_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".keystore", ".jks", ".pyc"})


class MCPSecurityError(ValueError):
    """Raised when an MCP URL, tool name, or repository path violates security policy."""


def _is_forbidden_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _domain_allowed(host: str, allowed_domains: Sequence[str]) -> bool:
    normalized = host.strip(".").lower()
    for entry in allowed_domains:
        rule = entry.strip().strip(".").lower()
        if not rule:
            continue
        if normalized == rule or normalized.endswith("." + rule):
            return True
    return False


def validate_fetch_url(
    url: str,
    allowed_domains: Sequence[str],
    *,
    resolver: Callable[..., list[tuple]] | None = None,
) -> str:
    """Validate an external URL with fail-closed domain allowlist and SSRF protection."""
    if not allowed_domains:
        raise MCPSecurityError(
            "External fetch is disabled (fail-closed). Configure MCP_FETCH_ALLOWED_DOMAINS first."
        )
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise MCPSecurityError(f"Unsupported URL scheme: {parsed.scheme!r}. Only http/https allowed.")
    if parsed.username or parsed.password:
        raise MCPSecurityError("URLs containing embedded credentials are forbidden.")
    host = parsed.hostname
    if not host:
        raise MCPSecurityError("URL must include a hostname.")
    if host.lower() in {"localhost", "localhost.localdomain", "metadata.google.internal"}:
        raise MCPSecurityError(f"Blocked internal hostname: {host!r}")
    if not _domain_allowed(host, allowed_domains):
        raise MCPSecurityError(
            f"Domain {host!r} is not in MCP_FETCH_ALLOWED_DOMAINS allowlist."
        )

    # Reject literal forbidden IP addresses immediately.
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None
    if literal_ip is not None:
        if _is_forbidden_ip(literal_ip):
            raise MCPSecurityError(f"Blocked non-public IP address: {host!r}")
        return url.strip()

    # Resolve DNS and verify EVERY resolved address is public/global.
    resolve_fn = resolver or socket.getaddrinfo
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = resolve_fn(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise MCPSecurityError(f"DNS resolution failed for {host!r}.") from exc
    if not infos:
        raise MCPSecurityError(f"DNS resolution returned no addresses for {host!r}.")
    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError as exc:
            raise MCPSecurityError(f"Invalid resolved IP address for {host!r}.") from exc
        if _is_forbidden_ip(ip):
            raise MCPSecurityError(
                f"Blocked fetch to {host!r}: resolves to non-public IP address."
            )
    return url.strip()


async def safe_http_fetch(
    url: str,
    allowed_domains: Sequence[str],
    *,
    timeout_seconds: float = 15.0,
    max_bytes: int = 200_000,
    max_redirects: int = 3,
    http_client: httpx.AsyncClient | None = None,
    resolver: Callable[..., list[tuple]] | None = None,
) -> tuple[str, str]:
    """Fetch a URL enforcing allowlist, SSRF checks, redirect revalidation, timeout, and size cap."""
    current = validate_fetch_url(url, allowed_domains, resolver=resolver)
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=False)
    try:
        for _ in range(max_redirects + 1):
            async with client.stream(
                "GET",
                current,
                headers={"User-Agent": "AgenticRAG-v2-MCPFetch/1.0"},
                timeout=timeout_seconds,
                follow_redirects=False,
            ) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise MCPSecurityError("Redirect response missing Location header.")
                    next_url = urljoin(current, location)
                    current = validate_fetch_url(next_url, allowed_domains, resolver=resolver)
                    continue
                response.raise_for_status()
                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise MCPSecurityError(
                            f"Fetched response exceeds {max_bytes} byte limit."
                        )
                    chunks.append(chunk)
                content = b"".join(chunks).decode("utf-8", errors="replace")
                return current, content
        raise MCPSecurityError(f"Exceeded maximum redirect limit ({max_redirects}).")
    finally:
        if owns_client:
            await client.aclose()


def validate_repo_root(repo_root: str | Path, allowed_roots: Sequence[str | Path]) -> Path:
    """Verify ``repo_root`` matches or sits inside an explicitly allowlisted root."""
    if not allowed_roots:
        raise MCPSecurityError(
            "Local repository access is disabled (fail-closed). Configure MCP_REPO_ROOTS first."
        )
    raw = Path(repo_root)
    if raw.is_symlink():
        raise MCPSecurityError("Symlink repository roots are forbidden.")
    resolved = raw.resolve()
    if not resolved.is_dir():
        raise MCPSecurityError(f"Repository root is not a directory: {resolved}")
    for allowed in allowed_roots:
        allowed_path = Path(allowed).resolve()
        if resolved == allowed_path or resolved.is_relative_to(allowed_path):
            return resolved
    raise MCPSecurityError("Repository root is not in MCP_REPO_ROOTS allowlist.")


def validate_repo_path(
    repo_root: Path,
    relative_path: str,
    allowed_roots: Sequence[str | Path],
    *,
    max_file_bytes: int = 200_000,
) -> Path:
    """Resolve and validate a single read-only file inside an allowlisted repository root."""
    root = validate_repo_root(repo_root, allowed_roots)
    rel = Path(relative_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise MCPSecurityError("Path traversal or absolute paths are forbidden.")
    if any(part == ".git" for part in rel.parts):
        raise MCPSecurityError("Direct access to .git internals is forbidden.")
    if rel.name.lower() in DENIED_FILENAMES or rel.name.lower().startswith(".env."):
        raise MCPSecurityError(f"Access to sensitive file {rel.name!r} is forbidden.")
    if rel.suffix.lower() in DENIED_SUFFIXES:
        raise MCPSecurityError(f"Access to file type {rel.suffix!r} is forbidden.")

    # Reject symlinks anywhere along the path before resolving.
    cursor = root
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise MCPSecurityError("Symlinks are forbidden inside repository inspection.")

    target = (root / rel).resolve()
    if not target.is_relative_to(root):
        raise MCPSecurityError("Resolved path escapes repository root.")
    if not target.is_file():
        raise MCPSecurityError(f"File not found: {relative_path}")
    if target.stat().st_size > max_file_bytes:
        raise MCPSecurityError(f"File exceeds {max_file_bytes} byte limit.")
    return target
