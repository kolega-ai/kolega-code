"""Shared Kolega agent runtime package.

Everything importable directly from ``kolega_code`` is the supported public
API for host applications (KolegaPlatform, kolega-comply) and sandbox
providers (kolega-code-e2b). Deeper module paths are internal and may move
between releases; import from here instead.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .agent.baseagent import BaseAgent
    from .agent.browseragent import BrowserAgent
    from .agent.coder import CoderAgent
    from .agent.generalagent import GeneralAgent
    from .agent.investigationagent import InvestigationAgent
    from .agent.planningagent import PlanningAgent
    from .agent.common import LogMixin
    from .agent.compression import HistoryCompressor
    from .agent.context import AgentContext, AgentServices, Telemetry, WorkspaceInfo
    from .agent.conversation import Conversation
    from .agent.errors import AgentError, MaxAgentIterationsExceeded
    from .agent.prompt_provider import (
        AgentMode,
        AgentType,
        MissingPromptTemplateError,
        PromptContext,
        PromptExtension,
        PromptProvider,
    )
    from .agent.tool_backend.base_tool import BaseTool
    from .agent.tools import ToolCollection, ToolCollectionConfig, ToolExtension
    from .cli.skills import skill_extensions
    from .config import AgentConfig, CustomEndpointConfig, ModelConfig, ModelProvider, RateLimitConfig
    from .events import AgentConnectionManager, AgentEvent, AgentEventEmitter, AgentStatus
    from .extensions import (
        KolegaExtensionBundle,
        KolegaExtensionFactory,
        KolegaExtensionHost,
        KolegaExtensionLoadError,
    )
    from .llm.client import LLMClient
    from .llm.instrumented_client import InstrumentedLLMClient
    from .llm.ledger import LlmCallOrigin, current_llm_call_origin, helper_origin, llm_call_origin
    from .llm.models import (
        ImageBlock,
        Message,
        MessageHistory,
        TextBlock,
        ThinkingBlock,
        ToolCall,
        ToolDefinition,
        ToolParameter,
        ToolResult,
    )
    from .llm.providers.tinker_trace import TinkerTraceRecord
    from .llm.providers.token_trace import TokenTraceRecord
    from .sandbox.base import ProjectManifest, SandboxConfig, SandboxHandle, SandboxManager
    from .sandbox.local import LocalSandboxManager
    from .sandbox.serializer import TerminalStateSerializer
    from .sandbox.utils import (
        get_git_diff_from_sandbox,
        get_modified_files_from_sandbox,
        parse_git_status_output,
    )
    from .services.base import BrowserManager, TerminalManager
    from .services.browser import PlaywrightBrowserManager
    from .services.file_system import FileSystem, LocalFileSystem
    from .services.terminal import LocalTerminalManager
    from .tools import Tool, ToolError, ToolPolicy, ToolRegistry

_LAZY_EXPORTS: dict[str, str] = {
    # Agents
    "BaseAgent": ".agent.baseagent",
    "BrowserAgent": ".agent.browseragent",
    "CoderAgent": ".agent.coder",
    "GeneralAgent": ".agent.generalagent",
    "InvestigationAgent": ".agent.investigationagent",
    "PlanningAgent": ".agent.planningagent",
    # Agent collaborators
    "HistoryCompressor": ".agent.compression",
    "AgentContext": ".agent.context",
    "AgentServices": ".agent.context",
    "Telemetry": ".agent.context",
    "WorkspaceInfo": ".agent.context",
    "Conversation": ".agent.conversation",
    "AgentError": ".agent.errors",
    "MaxAgentIterationsExceeded": ".agent.errors",
    "AgentEventEmitter": ".events",
    # Configuration
    "AgentConfig": ".config",
    "CustomEndpointConfig": ".config",
    "ModelConfig": ".config",
    "ModelProvider": ".config",
    "RateLimitConfig": ".config",
    # Events and connection management
    "AgentConnectionManager": ".events",
    "AgentEvent": ".events",
    "AgentStatus": ".events",
    # CLI-selected extensions
    "KolegaExtensionBundle": ".extensions",
    "KolegaExtensionFactory": ".extensions",
    "KolegaExtensionHost": ".extensions",
    "KolegaExtensionLoadError": ".extensions",
    # LLM
    "LLMClient": ".llm.client",
    "InstrumentedLLMClient": ".llm.instrumented_client",
    "LlmCallOrigin": ".llm.ledger",
    "current_llm_call_origin": ".llm.ledger",
    "helper_origin": ".llm.ledger",
    "llm_call_origin": ".llm.ledger",
    # From dependency-free leaf modules: importing .llm.providers.tinker itself
    # loads the optional native stack (tinker-cookbook -> torch) when installed.
    "TinkerTraceRecord": ".llm.providers.tinker_trace",
    "TokenTraceRecord": ".llm.providers.token_trace",
    "ImageBlock": ".llm.models",
    "Message": ".llm.models",
    "MessageHistory": ".llm.models",
    "TextBlock": ".llm.models",
    "ThinkingBlock": ".llm.models",
    "ToolCall": ".llm.models",
    "ToolDefinition": ".llm.models",
    "ToolParameter": ".llm.models",
    "ToolResult": ".llm.models",
    # Prompts
    "AgentMode": ".agent.prompt_provider",
    "AgentType": ".agent.prompt_provider",
    "MissingPromptTemplateError": ".agent.prompt_provider",
    "PromptContext": ".agent.prompt_provider",
    "PromptExtension": ".agent.prompt_provider",
    "PromptProvider": ".agent.prompt_provider",
    # Tools
    "BaseTool": ".agent.tool_backend.base_tool",
    "ToolCollection": ".agent.tools",
    "ToolCollectionConfig": ".agent.tools",
    "ToolExtension": ".agent.tools",
    "skill_extensions": ".cli.skills",
    "Tool": ".tools",
    "ToolError": ".tools",
    "ToolPolicy": ".tools",
    "ToolRegistry": ".tools",
    # Host environment services
    "LogMixin": ".agent.common",
    "BrowserManager": ".services.base",
    "TerminalManager": ".services.base",
    "PlaywrightBrowserManager": ".services.browser",
    "FileSystem": ".services.file_system",
    "LocalFileSystem": ".services.file_system",
    "LocalTerminalManager": ".services.terminal",
    # Sandbox abstractions (implemented by provider packages such as kolega-code-e2b)
    "ProjectManifest": ".sandbox.base",
    "SandboxConfig": ".sandbox.base",
    "SandboxHandle": ".sandbox.base",
    "SandboxManager": ".sandbox.base",
    "LocalSandboxManager": ".sandbox.local",
    "TerminalStateSerializer": ".sandbox.serializer",
    "get_git_diff_from_sandbox": ".sandbox.utils",
    "get_modified_files_from_sandbox": ".sandbox.utils",
    "parse_git_status_output": ".sandbox.utils",
}

__all__ = [
    # Agents
    "BaseAgent",
    "BrowserAgent",
    "CoderAgent",
    "GeneralAgent",
    "InvestigationAgent",
    "PlanningAgent",
    # Agent collaborators
    "AgentContext",
    "AgentServices",
    "Telemetry",
    "AgentError",
    "MaxAgentIterationsExceeded",
    "WorkspaceInfo",
    "Conversation",
    "HistoryCompressor",
    "AgentEventEmitter",
    # Configuration
    "AgentConfig",
    "CustomEndpointConfig",
    "ModelConfig",
    "ModelProvider",
    "RateLimitConfig",
    # Events and connection management
    "AgentConnectionManager",
    "AgentEvent",
    "AgentStatus",
    # CLI-selected extensions
    "KolegaExtensionBundle",
    "KolegaExtensionFactory",
    "KolegaExtensionHost",
    "KolegaExtensionLoadError",
    # LLM
    "LLMClient",
    "InstrumentedLLMClient",
    "LlmCallOrigin",
    "current_llm_call_origin",
    "helper_origin",
    "llm_call_origin",
    "TinkerTraceRecord",
    "TokenTraceRecord",
    "ImageBlock",
    "Message",
    "MessageHistory",
    "TextBlock",
    "ThinkingBlock",
    "ToolCall",
    "ToolDefinition",
    "ToolParameter",
    "ToolResult",
    # Prompts
    "AgentMode",
    "AgentType",
    "MissingPromptTemplateError",
    "PromptContext",
    "PromptExtension",
    "PromptProvider",
    # Tools
    "BaseTool",
    "ToolCollection",
    "ToolCollectionConfig",
    "ToolExtension",
    "skill_extensions",
    "Tool",
    "ToolError",
    "ToolPolicy",
    "ToolRegistry",
    # Services
    "LogMixin",
    "BrowserManager",
    "TerminalManager",
    "PlaywrightBrowserManager",
    "FileSystem",
    "LocalFileSystem",
    "LocalTerminalManager",
    # Sandbox
    "ProjectManifest",
    "SandboxConfig",
    "SandboxHandle",
    "SandboxManager",
    "LocalSandboxManager",
    "TerminalStateSerializer",
    "get_git_diff_from_sandbox",
    "get_modified_files_from_sandbox",
    "parse_git_status_output",
]

__version__ = "0.65.0"


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
