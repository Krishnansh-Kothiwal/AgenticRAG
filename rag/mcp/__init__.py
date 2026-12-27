"""Optional, read-only MCP integration (Fetch + Git + bounded local repo tools)."""

from .client import (
    MCPFetchTool,
    MCPGitTool,
    MCPManager,
    is_mcp_sdk_available,
    validate_tool_allowed,
)
from .evidence import ExternalEvidenceStore, build_external_passage
from .repo import LocalRepoTools
from .security import (
    FETCH_ALLOWED_TOOLS,
    GIT_ALLOWED_TOOLS,
    MCPSecurityError,
    safe_http_fetch,
    validate_fetch_url,
    validate_repo_path,
    validate_repo_root,
)

__all__ = [
    "FETCH_ALLOWED_TOOLS",
    "GIT_ALLOWED_TOOLS",
    "ExternalEvidenceStore",
    "LocalRepoTools",
    "MCPFetchTool",
    "MCPGitTool",
    "MCPManager",
    "MCPSecurityError",
    "build_external_passage",
    "is_mcp_sdk_available",
    "safe_http_fetch",
    "validate_fetch_url",
    "validate_repo_path",
    "validate_repo_root",
    "validate_tool_allowed",
]
