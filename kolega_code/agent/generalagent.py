from pathlib import Path
from typing import Any, Dict, List, Optional

from .baseagent import BaseAgent
from kolega_code.config import AgentConfig
from kolega_code.events import AgentConnectionManager
from .prompt_provider import AgentMode, AgentType, PromptExtension, PromptProvider
from .tools import ToolCollection, ToolCollectionConfig


class GeneralAgent(BaseAgent):
    """
    A general-purpose sub-agent with the full workspace toolset.

    Dispatched by a parent agent to complete one self-contained task autonomously
    (multiple GeneralAgents may run concurrently on independent tasks). It cannot
    spawn further sub-agents, and its final message is returned to the parent as
    the task report.
    """

    agent_name = "general-agent"

    def __init__(
        self,
        project_path: str | Path,
        workspace_id: str,
        thread_id: str,
        connection_manager: AgentConnectionManager,
        config: AgentConfig,
        sub_agent: bool = True,
        filesystem=None,
        terminal_manager=None,
        browser_manager=None,
        langfuse_client=None,
        user_id: Optional[str] = None,
        user_email: Optional[str] = None,
        project_template_slug: Optional[str] = None,
        protected_files: Optional[List[str]] = None,
        agent_mode: Optional["AgentMode"] = None,
        workspace_env_var_descriptions: Optional[Dict[str, str]] = None,
        workspace_memories: Optional[List[str]] = None,
        prompt_provider: Optional[PromptProvider] = None,
        prompt_extensions: Optional[List[PromptExtension]] = None,
        tool_extensions: Optional[List[Any]] = None,
        permission_mode: Optional[Any] = None,
        permission_callback: Optional[Any] = None,
        usage_recorder: Optional[Any] = None,
        usage_ledger: Optional[Any] = None,
        llm_trace_sink: Optional[Any] = None,
        sub_agent_recorder: Optional[Any] = None,
        hook_dispatcher: Optional[Any] = None,
        max_iterations: Optional[int] = None,
        memory_manager: Optional[Any] = None,
    ) -> None:
        """
        Initialize a new GeneralAgent instance.

        Args:
            project_path: File system path to the project root directory
            workspace_id: Identifier for the workspace
            thread_id: Identifier for the thread
            connection_manager: Manager for handling agent connections
            config: Agent configuration
            sub_agent: Whether this agent is a sub-agent of another agent
            filesystem: Optional filesystem implementation
            terminal_manager: Optional terminal manager implementation
            browser_manager: Optional browser manager implementation
            langfuse_client: Optional Langfuse client for LLM observability
            user_id: Optional ID of user who created this job
            user_email: Optional email of user who created this job
            project_template_slug: Optional slug of the project template being used
            protected_files: Optional list of file basenames protected from edits in vibe mode
            agent_mode: Optional agent mode inherited from the dispatching agent
            workspace_env_var_descriptions: Optional mapping of workspace environment variable descriptions
            workspace_memories: Optional list of workspace memories to inject into prompts
            prompt_extensions: Host-provided prompt sections for app-specific context
            tool_extensions: Host-provided tool providers for app-specific tools
            usage_recorder: Optional callback for recording normalized LLM usage
            sub_agent_recorder: Optional callback for persisting sub-agent conversation state
        """
        super().__init__(
            project_path,
            workspace_id,
            thread_id,
            connection_manager,
            config,
            sub_agent=sub_agent,
            filesystem=filesystem,
            terminal_manager=terminal_manager,
            browser_manager=browser_manager,
            langfuse_client=langfuse_client,
            user_id=user_id,
            user_email=user_email,
            project_template_slug=project_template_slug,
            protected_files=protected_files,
            agent_mode=agent_mode,
            workspace_env_var_descriptions=workspace_env_var_descriptions,
            workspace_memories=workspace_memories,
            prompt_provider=prompt_provider,
            prompt_extensions=prompt_extensions,
            tool_extensions=tool_extensions,
            permission_mode=permission_mode,
            permission_callback=permission_callback,
            usage_recorder=usage_recorder,
            usage_ledger=usage_ledger,
            llm_trace_sink=llm_trace_sink,
            sub_agent_recorder=sub_agent_recorder,
            hook_dispatcher=hook_dispatcher,
            max_iterations=max_iterations,
            memory_manager=memory_manager,
        )

        # Full coder-style toolset, minus sub-agent dispatch (a dispatched agent
        # may not fan out further) and build tools in CLI mode.
        tool_exclusions = [
            "execute_terminal_command",
            "get_tool_list",
            "log_error",
            "log_info",
            # Recursion guard: a general sub-agent may not spawn further sub-agents
            *ToolCollection.agent_dispatch_tools,
        ]
        mode_value = self.agent_mode.value if isinstance(self.agent_mode, AgentMode) else self.agent_mode
        if mode_value in (AgentMode.CLI.value, AgentMode.ASK.value):
            tool_exclusions.extend(["build_backend", "build_frontend", "generate_image"])

        tool_config = ToolCollectionConfig(
            tool_exclusions=tool_exclusions,
            include_memory_tools=True,
            memory_write_access=True,
        )

        self.tool_collection = ToolCollection(
            self.project_path,
            self.workspace_id,
            self.thread_id,
            self.connection_manager,
            self.config,
            caller=self,
            tool_config=tool_config,
            filesystem=self.filesystem,
            terminal_manager=self.terminal_manager,
            browser_manager=self.browser_manager,
            langfuse_client=self.langfuse_client,
            tool_extensions=self.tool_extensions,
        )

        self._initialize_system_prompt()

    def _initialize_system_prompt(self):
        """Initialize system prompt using PromptProvider and project overrides."""
        prompt_text = self.build_agent_system_prompt(AgentType.GENERAL, self.agent_mode)
        self.system_prompt = self.system_prompt_message(prompt_text)
