"""Language Server Protocol integration for Kolega Code.

Provides auto-detection of project languages, management of language server
subprocesses, and diagnostic queries wired into the agent's edit/write tools.

Public API
----------

- ``LspManager``: lifecycle manager for language server processes.
- ``LspConfig``: user-facing configuration (wired into ``AgentConfig``).
- ``LspRegistry``: loads and merges preset + user language definitions.
- ``LanguageSpec``, ``LanguageServerSpec``: dataclasses describing a language
  and its available servers.
- ``LspDiagnostic``: mirrors the LSP ``Diagnostic`` struct.
- ``format_diagnostics``: format a list of ``LspDiagnostic`` as markdown
  (appended to edit/write tool results).
- ``format_no_diagnostics``: "no diagnostics" confirmation message.
- ``format_missing_prompt``: user-facing prompt about missing language servers.
- ``format_detected_summary``: summary of detected languages shown at startup.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .client import LspClientError, LspDiagnostic, PublishDiagnosticsParams, parse_publish_diagnostics
    from .config import LanguageServerSpec, LanguageSpec, LspConfig, platform_key
    from .diagnostics import (
        MissingServer,
        dedupe_and_sort,
        extract_lsp_label,
        format_detected_summary,
        format_diagnostics,
        format_missing_prompt,
        format_no_diagnostics,
    )
    from .manager import LspManager
    from .registry import LspRegistry, load_project_lsp_config

_LAZY_EXPORTS: dict[str, str] = {
    "LspClientError": ".client",
    "LspDiagnostic": ".client",
    "PublishDiagnosticsParams": ".client",
    "parse_publish_diagnostics": ".client",
    "LanguageServerSpec": ".config",
    "LanguageSpec": ".config",
    "LspConfig": ".config",
    "platform_key": ".config",
    "MissingServer": ".diagnostics",
    "dedupe_and_sort": ".diagnostics",
    "extract_lsp_label": ".diagnostics",
    "format_detected_summary": ".diagnostics",
    "format_diagnostics": ".diagnostics",
    "format_missing_prompt": ".diagnostics",
    "format_no_diagnostics": ".diagnostics",
    "LspManager": ".manager",
    "LspRegistry": ".registry",
    "load_project_lsp_config": ".registry",
}

__all__ = [
    "LanguageServerSpec",
    "LanguageSpec",
    "LspClientError",
    "LspConfig",
    "LspDiagnostic",
    "LspManager",
    "LspRegistry",
    "MissingServer",
    "PublishDiagnosticsParams",
    "dedupe_and_sort",
    "extract_lsp_label",
    "format_detected_summary",
    "format_diagnostics",
    "format_missing_prompt",
    "format_no_diagnostics",
    "load_project_lsp_config",
    "parse_publish_diagnostics",
    "platform_key",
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
