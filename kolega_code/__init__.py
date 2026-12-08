"""Shared Kolega agent runtime package.

Everything importable directly from ``kolega_code`` is the supported public
API for host applications (KolegaPlatform, kolega-comply) and sandbox
providers (kolega-code-e2b). Deeper module paths are internal and may move
between releases; import from here instead.
"""

# Agents
from .agent.baseagent import BaseAgent
from .agent.browseragent import BrowserAgent
from .agent.coder import CoderAgent
from .agent.generalagent import GeneralAgent
from .agent.investigationagent import InvestigationAgent
from .agent.planningagent import PlanningAgent

# Agent collaborators
from .agent.compression import HistoryCompressor
from .agent.context import AgentContext, AgentServices, Telemetry, WorkspaceInfo
from .agent.conversation import Conversation
from .agent.errors import AgentError, MaxAgentIterationsExceeded
from .events import AgentEventEmitter

# Configuration
from .config import AgentConfig, CustomEndpointConfig, ModelConfig, ModelProvider, RateLimitConfig

# Events and connection management
from .events import AgentConnectionManager
from .events import AgentEvent, AgentStatus

# CLI-selected extensions
from .extensions import (
    KolegaExtensionBundle,
    KolegaExtensionFactory,
    KolegaExtensionHost,
    KolegaExtensionLoadError,
)

# LLM clients and message models
from .llm.client import LLMClient
from .llm.instrumented_client import InstrumentedLLMClient
from .llm.ledger import LlmCallOrigin, current_llm_call_origin, helper_origin, llm_call_origin

# From dependency-free leaf modules: importing .llm.providers.tinker itself
# loads the optional native stack (tinker-cookbook -> torch) when installed.
from .llm.providers.tinker_trace import TinkerTraceRecord
from .llm.providers.token_trace import TokenTraceRecord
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

# Prompts
from .agent.prompt_provider import (
    AgentMode,
    AgentType,
    MissingPromptTemplateError,
    PromptContext,
    PromptExtension,
    PromptProvider,
)

# Tools
from .agent.tool_backend.base_tool import BaseTool
from .agent.tools import ToolCollection, ToolCollectionConfig, ToolExtension
from .cli.skills import skill_extensions
from .tools import Tool, ToolError, ToolPolicy, ToolRegistry

# Host environment services
from .agent.common import LogMixin
from .services.base import BrowserManager, TerminalManager
from .services.browser import PlaywrightBrowserManager
from .services.file_system import FileSystem, LocalFileSystem
from .services.terminal import LocalTerminalManager

# Sandbox abstractions (implemented by provider packages such as kolega-code-e2b)
from .sandbox.base import ProjectManifest, SandboxConfig, SandboxHandle, SandboxManager
from .sandbox.local import LocalSandboxManager
from .sandbox.serializer import TerminalStateSerializer
from .sandbox.utils import (
    get_git_diff_from_sandbox,
    get_modified_files_from_sandbox,
    parse_git_status_output,
)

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

__version__ = "0.62.0"
