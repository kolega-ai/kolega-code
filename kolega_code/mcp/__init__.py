"""Model Context Protocol (MCP) integration for Kolega Code."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import (
        MCP_CONFIG_RELATIVE_PATH,
        MCP_GLOBAL_CONFIG_FILENAME,
        LoadedMCPConfig,
        MCPOAuthConfig,
        MCPScope,
        MCPServerConfig,
        load_mcp_config,
        load_mcp_config_for,
        server_fingerprint,
    )
    from .service import MCPService, MCPVerificationResult
    from .tools import build_mcp_tool_extension

_LAZY_EXPORTS: dict[str, str] = {
    "MCP_CONFIG_RELATIVE_PATH": ".config",
    "MCP_GLOBAL_CONFIG_FILENAME": ".config",
    "LoadedMCPConfig": ".config",
    "MCPOAuthConfig": ".config",
    "MCPScope": ".config",
    "MCPServerConfig": ".config",
    "load_mcp_config": ".config",
    "load_mcp_config_for": ".config",
    "server_fingerprint": ".config",
    "MCPService": ".service",
    "MCPVerificationResult": ".service",
    "build_mcp_tool_extension": ".tools",
}

__all__ = [
    "MCP_CONFIG_RELATIVE_PATH",
    "MCP_GLOBAL_CONFIG_FILENAME",
    "LoadedMCPConfig",
    "MCPOAuthConfig",
    "MCPScope",
    "MCPServerConfig",
    "MCPService",
    "MCPVerificationResult",
    "build_mcp_tool_extension",
    "load_mcp_config",
    "load_mcp_config_for",
    "server_fingerprint",
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
