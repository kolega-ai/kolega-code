from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kolega_code.config import AgentConfig, ModelConfig, ModelProvider, RateLimitConfig
    from kolega_code.events import AgentConnectionManager, AgentEvent, AgentStatus, ArtifactPurpose, ArtifactRef
    from kolega_code.events import KnownEventType
    from kolega_code.services.base import TerminalManager

    from .baseagent import BaseAgent
    from .browseragent import BrowserAgent
    from .coder import CoderAgent
    from .custom_agents import CustomAgent, CustomAgentCatalog, CustomAgentDefinition
    from .errors import AgentError, MaxAgentIterationsExceeded
    from .generalagent import GeneralAgent
    from .investigationagent import InvestigationAgent
    from .planningagent import PlanningAgent
    from .prompt_provider import MissingPromptTemplateError, PromptExtension, PromptProvider
    from .tools import ToolExtension

_LAZY_EXPORTS: dict[str, str] = {
    # Export base agent
    "BaseAgent": ".baseagent",
    # Export concrete agents
    "CoderAgent": ".coder",
    "InvestigationAgent": ".investigationagent",
    "BrowserAgent": ".browseragent",
    "GeneralAgent": ".generalagent",
    "PlanningAgent": ".planningagent",
    "CustomAgent": ".custom_agents",
    "CustomAgentCatalog": ".custom_agents",
    "CustomAgentDefinition": ".custom_agents",
    # Export agent errors
    "AgentError": ".errors",
    "MaxAgentIterationsExceeded": ".errors",
    # Export agent models
    "AgentStatus": "kolega_code.events",
    "AgentEvent": "kolega_code.events",
    "ArtifactPurpose": "kolega_code.events",
    "ArtifactRef": "kolega_code.events",
    "KnownEventType": "kolega_code.events",
    # Export configuration
    "AgentConfig": "kolega_code.config",
    "ModelConfig": "kolega_code.config",
    "ModelProvider": "kolega_code.config",
    "RateLimitConfig": "kolega_code.config",
    "AgentConnectionManager": "kolega_code.events",
    "TerminalManager": "kolega_code.services.base",
    "MissingPromptTemplateError": ".prompt_provider",
    "PromptExtension": ".prompt_provider",
    "PromptProvider": ".prompt_provider",
    "ToolExtension": ".tools",
}

__all__ = [
    "BaseAgent",
    "CoderAgent",
    "InvestigationAgent",
    "BrowserAgent",
    "GeneralAgent",
    "PlanningAgent",
    "CustomAgent",
    "CustomAgentCatalog",
    "CustomAgentDefinition",
    "AgentError",
    "MaxAgentIterationsExceeded",
    "AgentStatus",
    "AgentEvent",
    "ArtifactPurpose",
    "ArtifactRef",
    "KnownEventType",
    "AgentConfig",
    "ModelConfig",
    "RateLimitConfig",
    "ModelProvider",
    "AgentConnectionManager",
    "TerminalManager",
    "MissingPromptTemplateError",
    "PromptExtension",
    "PromptProvider",
    "ToolExtension",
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
