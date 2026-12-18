"""Tests for the unified AgentTool dispatch mechanism."""

import pytest
from typing import Any, ClassVar, Optional
from collections.abc import Awaitable, Callable
from unittest.mock import ANY, AsyncMock, Mock, MagicMock, patch
import uuid
import builtins
import asyncio
import json
import time

from kolega_code.agent.tool_backend.agent_tool import AgentTool
from kolega_code.agent.orchestration.accounting import WorkflowRunAccounting
from kolega_code.agent.orchestration.budget import Budget
from kolega_code.config import AgentConfig, ModelConfig, ModelProvider, RateLimitConfig
from kolega_code.llm.models import Message, TextBlock


@pytest.fixture
def mock_config():
    """Create a mock agent configuration."""
    return AgentConfig(
        anthropic_api_key="test-key",
        openai_api_key="test-key",
        long_context_config=ModelConfig(
            provider=ModelProvider.ANTHROPIC, model="test-model", rate_limits=RateLimitConfig()
        ),
        fast_config=ModelConfig(provider=ModelProvider.ANTHROPIC, model="test-model", rate_limits=RateLimitConfig()),
    )


@pytest.fixture
def mock_connection_manager():
    """Create a mock connection manager."""
    manager = AsyncMock()
    manager.broadcast_event = AsyncMock()
    return manager


class MockSubAgentRecorder:
    def __init__(self):
        self.start_conversation = AsyncMock(return_value="test-conversation-id")
        self.record_message = AsyncMock()
        self.complete_conversation = AsyncMock()
        self.fail_conversation = AsyncMock()
        self.interrupt_conversation = AsyncMock()


@pytest.fixture
def mock_caller():
    """Create a mock caller agent."""
    caller = Mock()
    caller.agent_name = "test-caller"
    caller.log_info = AsyncMock()
    caller.current_tool_call_id = "test-tool-call-id"  # Set a test tool call ID for sub-agent creation
    caller.sub_agent = False  # Caller is not a sub-agent
    caller.protected_files = ["custom.lock"]
    caller.workspace_env_var_descriptions = {"API_TOKEN": "Token for external API"}
    caller.workspace_memories = []
    caller.prompt_extensions = []
    caller.tool_extensions = []
    caller.usage_recorder = None
    caller.sub_agent_recorder = MockSubAgentRecorder()
    caller.max_iterations = None
    return caller


@pytest.fixture
def agent_tool(tmp_path, mock_connection_manager, mock_config, mock_caller):
    """Create an AgentTool instance for testing."""
    return AgentTool(
        project_path=tmp_path,
        workspace_id="test-workspace",
        thread_id=str(uuid.uuid4()),
        connection_manager=mock_connection_manager,
        config=mock_config,
        caller=mock_caller,
    )


class MockAgent:
    """Mock agent class for testing."""

    agent_name = "mock-agent"
    default_stream_messages = []
    last_instance: ClassVar[Optional["MockAgent"]] = None

    def __init__(self, *args, **kwargs):
        self.init_kwargs = kwargs
        self.recap_agent_outcome = AsyncMock(return_value="Mock agent completed")
        self._stream_messages = list(self.default_stream_messages)
        self.session_context_message = Message(
            role="user",
            content=[TextBlock('<system-reminder source="session">\nMock session context\n</system-reminder>')],
        )
        self._message_history = [self.session_context_message.to_dict()]
        self.total_tokens_used = 0  # Add token count attribute
        MockAgent.last_instance = self

    def setup_streaming(self, messages):
        """Setup the process_message_stream to return an async generator."""
        self._stream_messages = messages

    @classmethod
    def configure_streaming(cls, messages):
        """Configure default messages for the next instantiated agent."""
        cls.default_stream_messages = messages

    async def process_message_stream(self, task):
        """Mock implementation of process_message_stream that returns an async generator."""
        # Add the task as a user message to history
        self._message_history.append({"role": "user", "content": [{"type": "text", "text": task}]})

        # Simulate assistant responses
        for msg in self._stream_messages:
            if msg.get("complete", False):
                # Add completed message to history
                self._message_history.append(
                    {"role": "assistant", "content": [{"type": "text", "text": msg.get("content", "")}]}
                )
            yield msg

    def dump_message_history(self):
        """Mock implementation of dump_message_history."""
        return self._message_history

    async def cleanup(self):
        """Mock implementation of cleanup."""
        pass


class MockInvestigationAgent(MockAgent):
    """Mock investigation agent."""

    agent_name = "investigation-agent"


class MockBrowserAgent(MockAgent):
    """Mock browser agent."""

    agent_name = "browser-agent"


class MockCodingAgent(MockAgent):
    """Mock coding agent."""

    agent_name = "coding-agent"


@pytest.mark.asyncio
class TestAgentTool:
    """Test suite for AgentTool."""

    async def test_dispatch_agent_standard_flow(self, agent_tool, mock_connection_manager, mock_caller):
        """Test standard agent dispatch flow with consistent status messages."""
        # Save original import before patching
        original_import = builtins.__import__

        # Mock the dynamic import
        with patch.object(builtins, "__import__") as mock_import:
            mock_module = MagicMock()
            mock_module.MockAgent = MockAgent

            def mock_import_func(name, *args, **kwargs):
                if name == "test.module":
                    return mock_module
                return original_import(name, *args, **kwargs)

            mock_import.side_effect = mock_import_func

            # Configure mock agent with streaming response
            MockAgent.configure_streaming(
                [
                    {"content": "Processing...", "complete": False, "uuid": str(uuid.uuid4())},
                    {"content": "Done.", "complete": True, "uuid": str(uuid.uuid4())},
                ]
            )
            MockAgent.last_instance = None

            # Dispatch the agent
            result = await agent_tool._dispatch_agent(agent_class_import="test.module.MockAgent", task="Test task")

            # Verify result
            assert result == "Mock agent completed"
            assert MockAgent.last_instance is not None
            assert MockAgent.last_instance.init_kwargs["max_iterations"] is None

            # Verify start status was sent
            start_event_calls = [
                call
                for call in mock_connection_manager.broadcast_event.call_args_list
                if call[0][0].content.get("status") == "GENERATING"
            ]
            assert len(start_event_calls) == 1
            assert start_event_calls[0][0][0].content["message"] == "Starting mock-agent task"

            # Verify completion status was sent
            end_event_calls = [
                call
                for call in mock_connection_manager.broadcast_event.call_args_list
                if call[0][0].content.get("status") == "STOPPED"
            ]
            assert len(end_event_calls) == 1
            assert end_event_calls[0][0][0].content["message"] == "Completed mock-agent task"

            assert mock_caller.sub_agent_recorder.start_conversation.await_count == 1
            assert mock_caller.sub_agent_recorder.record_message.await_count >= 1
            assert mock_caller.sub_agent_recorder.complete_conversation.await_count == 1

            # Verify agent was created and cleaned up
            assert str(uuid.uuid4()) not in agent_tool.agents
            # Ensure protected files were forwarded to the sub-agent
            assert MockAgent.last_instance is not None
            assert MockAgent.last_instance.init_kwargs.get("protected_files") == mock_caller.protected_files
            assert (
                MockAgent.last_instance.init_kwargs.get("workspace_env_var_descriptions")
                == mock_caller.workspace_env_var_descriptions
            )
            MockAgent.configure_streaming([])

    async def test_dispatch_agent_inherits_parent_max_iterations(self, agent_tool, mock_caller):
        original_import = builtins.__import__
        mock_caller.max_iterations = 3

        with patch.object(builtins, "__import__") as mock_import:
            mock_module = MagicMock()
            mock_module.MockAgent = MockAgent

            def mock_import_func(name, *args, **kwargs):
                if name == "test.module":
                    return mock_module
                return original_import(name, *args, **kwargs)

            mock_import.side_effect = mock_import_func
            MockAgent.configure_streaming(
                [{"content": "Done.", "complete": True, "uuid": str(uuid.uuid4()), "type": "response"}]
            )
            MockAgent.last_instance = None

            await agent_tool._dispatch_agent(agent_class_import="test.module.MockAgent", task="Test task")

        assert MockAgent.last_instance is not None
        assert MockAgent.last_instance.init_kwargs["max_iterations"] == 3
        MockAgent.configure_streaming([])

    async def test_nested_dispatch_inherits_workflow_depth_and_grouping(
        self,
        agent_tool: AgentTool,
        mock_connection_manager: AsyncMock,
        mock_caller: Mock,
    ) -> None:
        original_import = builtins.__import__
        mock_caller.sub_agent = True
        mock_caller.sub_agent_context = {
            "agent_id": "parent-agent",
            "workflow_run_id": "workflow-run",
            "phase": "Verify",
            "depth": 1,
            "max_agent_depth": 2,
        }
        accounting = WorkflowRunAccounting(Budget(), agent_cap=2)
        parent_reservation = accounting.reserve_agent()
        mock_caller._workflow_accounting = accounting
        mock_caller._accounting_reservation = parent_reservation

        with patch.object(builtins, "__import__") as mock_import:
            mock_module = MagicMock()
            mock_module.MockAgent = MockAgent

            def mock_import_func(name: str, *args: Any, **kwargs: Any) -> Any:
                if name == "test.module":
                    return mock_module
                return original_import(name, *args, **kwargs)

            mock_import.side_effect = mock_import_func
            MockAgent.configure_streaming(
                [{"content": "Done.", "complete": True, "uuid": str(uuid.uuid4()), "type": "response"}]
            )
            MockAgent.last_instance = None

            await agent_tool._dispatch_agent(agent_class_import="test.module.MockAgent", task="Nested task")

        assert MockAgent.last_instance is not None
        context = MockAgent.last_instance.sub_agent_context
        assert context["workflow_run_id"] == "workflow-run"
        assert context["phase"] == "Verify"
        assert context["parent_agent_id"] == "parent-agent"
        assert context["depth"] == 2
        assert context["max_agent_depth"] == 2
        assert MockAgent.last_instance._workflow_accounting is accounting
        assert MockAgent.last_instance._accounting_reservation is not parent_reservation
        assert accounting.agent_count == 2

        start_event = next(
            call.args[0]
            for call in mock_connection_manager.broadcast_event.call_args_list
            if call.args[0].content.get("status") == "GENERATING"
        )
        assert start_event.sub_agent_info["depth"] == 2
        assert start_event.sub_agent_info["workflow_run_id"] == "workflow-run"
        MockAgent.configure_streaming([])

    async def test_nested_dispatch_rejects_cap_after_routing_but_before_conversation_or_events(
        self,
        agent_tool: AgentTool,
        mock_connection_manager: AsyncMock,
        mock_caller: Mock,
    ) -> None:
        accounting = WorkflowRunAccounting(Budget(), agent_cap=1)
        accounting.reserve_agent()
        mock_caller.sub_agent = True
        mock_caller.sub_agent_context = {
            "workflow_run_id": "workflow-run",
            "depth": 1,
            "max_agent_depth": 2,
        }
        mock_caller._workflow_accounting = accounting

        with patch.object(builtins, "__import__") as mock_import:
            with pytest.raises(Exception, match="lifetime agent cap"):
                await agent_tool._dispatch_agent(agent_class_import="test.module.MockAgent", task="Nested task")

        # The class/role must be known to validate routing before the reservation.
        mock_import.assert_called_once_with("test.module", fromlist=["MockAgent"])
        assert accounting.agent_count == 1
        assert mock_caller.sub_agent_recorder.start_conversation.await_count == 0
        assert not any(
            call.args[0].content.get("status") == "GENERATING"
            for call in mock_connection_manager.broadcast_event.call_args_list
        )

    @pytest.mark.parametrize(
        "context",
        [
            {"workflow_run_id": "run", "depth": True, "max_agent_depth": 2},
            {"workflow_run_id": "run", "depth": 1, "max_agent_depth": "2"},
            {"workflow_run_id": "run", "depth": 0, "max_agent_depth": 2},
            {"workflow_run_id": "run", "depth": 1, "max_agent_depth": 3},
            {"workflow_run_id": "run", "depth": 2, "max_agent_depth": 2},
        ],
    )
    async def test_nested_dispatch_rejects_invalid_or_over_depth_context_before_import(
        self,
        context: dict[str, Any],
        agent_tool: AgentTool,
        mock_caller: Mock,
    ) -> None:
        accounting = WorkflowRunAccounting(Budget(), agent_cap=3)
        mock_caller.sub_agent = True
        mock_caller.sub_agent_context = context
        mock_caller._workflow_accounting = accounting

        with patch.object(builtins, "__import__") as mock_import:
            with pytest.raises(RuntimeError, match="workflow"):
                await agent_tool._dispatch_agent(agent_class_import="test.module.MockAgent", task="Nested task")

        mock_import.assert_not_called()
        assert accounting.agent_count == 0

    async def test_dispatch_agent_uses_execution_id_for_sub_agent_conversation(
        self, agent_tool, mock_connection_manager, mock_caller
    ):
        """Sub-agent records must use internal execution IDs, not provider tool IDs."""
        original_import = builtins.__import__
        mock_caller.current_provider_tool_call_id = "dispatch_investigation_agent_0"
        mock_caller.current_tool_execution_id = "tool_exec_unique_123"
        mock_caller.current_tool_call_id = "tool_exec_unique_123"

        with patch.object(builtins, "__import__") as mock_import:
            mock_module = MagicMock()
            mock_module.MockAgent = MockAgent

            def mock_import_func(name, *args, **kwargs):
                if name == "test.module":
                    return mock_module
                return original_import(name, *args, **kwargs)

            mock_import.side_effect = mock_import_func
            MockAgent.configure_streaming(
                [{"content": "Done.", "complete": True, "uuid": str(uuid.uuid4()), "type": "response"}]
            )
            MockAgent.last_instance = None

            await agent_tool._dispatch_agent(agent_class_import="test.module.MockAgent", task="Test task")

        conversation_payload = mock_caller.sub_agent_recorder.start_conversation.call_args.args[0]
        assert conversation_payload["parent_tool_call_id"] == "tool_exec_unique_123"
        assert conversation_payload["parent_tool_call_id"] != mock_caller.current_provider_tool_call_id
        assert MockAgent.last_instance is not None
        assert MockAgent.last_instance.parent_tool_call_id == "tool_exec_unique_123"

        sub_agent_events = [
            call.args[0]
            for call in mock_connection_manager.broadcast_event.call_args_list
            if call.args[0].sub_agent_info
        ]
        assert sub_agent_events
        assert sub_agent_events[0].sub_agent_info["parent_tool_call_id"] == "tool_exec_unique_123"
        MockAgent.configure_streaming([])

    async def test_streamed_chunks_are_not_rebroadcast_as_chat_messages(self, agent_tool, mock_connection_manager):
        """BaseAgent already mirrors prose and reasoning onto the event stream.

        Re-broadcasting them here put the same text on the stream twice: once as
        a uuid-keyed delta a projection folds into one entry, and once as a
        chat_message trail that folded into a second, chunk-per-item copy beside
        it. Only chunk types the agent does not mirror still need broadcasting.
        """
        original_import = builtins.__import__

        with patch.object(builtins, "__import__") as mock_import:
            mock_module = MagicMock()
            mock_module.MockAgent = MockAgent

            def mock_import_func(name, *args, **kwargs):
                if name == "test.module":
                    return mock_module
                return original_import(name, *args, **kwargs)

            mock_import.side_effect = mock_import_func
            MockAgent.configure_streaming(
                [
                    {"content": "weighing ", "complete": False, "uuid": "th", "type": "thinking"},
                    {"content": "options.", "complete": True, "uuid": "th", "type": "thinking"},
                    {"content": "Done.", "complete": True, "uuid": "r1", "type": "response"},
                ]
            )
            MockAgent.last_instance = None

            await agent_tool._dispatch_agent(agent_class_import="test.module.MockAgent", task="Test task")

        chat_messages = [
            call.args[0]
            for call in mock_connection_manager.broadcast_event.call_args_list
            if call.args[0].event_type == "chat_message" and "text" in call.args[0].content
        ]
        assert chat_messages == [], "streamed chunks must reach the stream only as deltas"
        # The dispatch lifecycle still announces itself.
        statuses = [
            call.args[0].content["status"]
            for call in mock_connection_manager.broadcast_event.call_args_list
            if "status" in call.args[0].content
        ]
        assert statuses == ["GENERATING", "STOPPED"]
        MockAgent.configure_streaming([])

    async def test_large_mirrored_stream_dispatch_stays_linear(
        self, agent_tool, mock_connection_manager, monkeypatch: pytest.MonkeyPatch
    ):
        """Per-chunk work must not grow with the text already streamed.

        The dispatch loop once kept every mirrored chunk in an unused
        uuid-keyed dict with ``content += chunk``, re-copying the whole reply
        per delta. A multi-megabyte child report then blocked the parent event
        loop for seconds; nothing read that dict.
        """

        class StreamingChild(MockAgent):
            agent_name = "general-agent"

            async def process_message_stream(self, task: str):
                self._message_history.append({"role": "user", "content": [{"type": "text", "text": task}]})
                body = "x" * 50
                for _ in range(80_000):  # ~4 MB of mirrored prose
                    yield {"type": "response", "content": body, "complete": False, "uuid": "stream"}
                self._message_history.append({"role": "assistant", "content": [{"type": "text", "text": body}]})
                yield {"type": "response", "content": "done", "complete": True, "uuid": "stream"}

        monkeypatch.setattr("kolega_code.agent.generalagent.GeneralAgent", StreamingChild)

        started = time.perf_counter()
        result = await agent_tool.dispatch_general_agent("stream task")
        elapsed = time.perf_counter() - started

        assert result == "Mock agent completed"
        chat_messages = [
            call.args[0]
            for call in mock_connection_manager.broadcast_event.call_args_list
            if call.args[0].event_type == "chat_message" and "text" in call.args[0].content
        ]
        assert chat_messages == [], "mirrored chunks must not be rebroadcast"
        # Generous bound: re-copying the stream per chunk took over 30s here.
        assert elapsed < 3.0, f"streamed dispatch took {elapsed:.2f}s — the loop is copying the stream per chunk"

    async def test_all_agents_get_consistent_status_messages(self, agent_tool):
        """Test that all agent types get consistent start/end/error messages."""
        # This is a meta-test to ensure our simplification goal is achieved

        # Test data for different agent types
        test_agents = [
            ("investigation", agent_tool.dispatch_investigation_agent, "Investigate code"),
            ("browser", agent_tool.dispatch_browser_agent, "Browse website"),
            ("coding", agent_tool.dispatch_coding_agent, "Write code"),
        ]

        for agent_type, dispatch_method, task in test_agents:
            # Mock the underlying dispatch to verify it gets called with consistent pattern
            with patch.object(agent_tool, "_dispatch_agent") as mock_dispatch:
                mock_dispatch.return_value = f"{agent_type} completed"

                await dispatch_method(task)

                # Verify the dispatch was called with the task
                assert mock_dispatch.called
                call_args = mock_dispatch.call_args
                assert call_args[1]["task"] == task

    async def test_dispatch_investigation_agent(self, agent_tool):
        """Test investigation agent dispatch."""
        with patch.object(agent_tool, "_dispatch_agent") as mock_dispatch:
            mock_dispatch.return_value = "Investigation completed"

            result = await agent_tool.dispatch_investigation_agent("Investigate this code")

            mock_dispatch.assert_called_once_with(
                agent_class_import="kolega_code.agent.investigationagent.InvestigationAgent",
                task="Investigate this code",
                model_override=None,
                background=False,
            )
            assert result == "Investigation completed"

    async def test_dispatch_browser_agent(self, agent_tool):
        """Test browser agent dispatch."""
        with patch.object(agent_tool, "_dispatch_agent") as mock_dispatch:
            mock_dispatch.return_value = "Browser task completed"

            result = await agent_tool.dispatch_browser_agent("Browse the web")

            mock_dispatch.assert_called_once_with(
                agent_class_import="kolega_code.agent.browseragent.BrowserAgent",
                task="Browse the web",
                model_override=None,
                browser_manager_override=ANY,
                background=False,
            )
            assert agent_tool.browser_manager is mock_dispatch.call_args.kwargs["browser_manager_override"]
            assert result == "Browser task completed"

    async def test_workflow_agent_receives_concrete_browser_manager(self, agent_tool):
        browser_manager = Mock()

        agent = agent_tool._construct_workflow_sub_agent(
            MockAgent,
            config=None,
            extra_tool_extensions=None,
            browser_manager_override=browser_manager,
        )

        assert agent.init_kwargs["browser_manager"] is browser_manager

    async def test_dispatch_coding_agent(self, agent_tool):
        """Test coding agent dispatch."""
        with patch.object(agent_tool, "_dispatch_agent") as mock_dispatch:
            mock_dispatch.return_value = "Coding completed"

            result = await agent_tool.dispatch_coding_agent("Write some code")

            mock_dispatch.assert_called_once_with(
                agent_class_import="kolega_code.agent.coder.CoderAgent",
                task="Write some code",
                model_override=None,
                background=False,
            )
            assert result == "Coding completed"

    async def test_list_subagent_models_accepts_blank_optional_provider(self, agent_tool: AgentTool) -> None:
        catalog = await agent_tool.list_subagent_models("")

        assert catalog.startswith("# Available sub-agent models")
        assert "`anthropic/" in catalog
        assert "`openai/" in catalog
        assert not catalog.lstrip().startswith("{")

    async def test_atomic_override_is_applied_and_reported_without_mutating_parent(
        self,
        agent_tool: AgentTool,
        mock_connection_manager: AsyncMock,
    ) -> None:
        original_import = builtins.__import__
        parent_general = agent_tool.config.model_config_for_agent("investigation-agent")

        with patch.object(builtins, "__import__") as mock_import:
            mock_module = MagicMock()
            mock_module.InvestigationAgent = MockInvestigationAgent

            def mock_import_func(name: str, *args: Any, **kwargs: Any) -> Any:
                if name == "kolega_code.agent.investigationagent":
                    return mock_module
                return original_import(name, *args, **kwargs)

            mock_import.side_effect = mock_import_func
            MockInvestigationAgent.configure_streaming([])
            MockAgent.last_instance = None

            await agent_tool.dispatch_investigation_agent(
                "Investigate",
                {
                    "provider": "openai",
                    "model": "gpt-5.4",
                    "thinking_effort": "high",
                },
            )

        assert MockAgent.last_instance is not None
        child_config = MockAgent.last_instance.init_kwargs["config"]
        selected = child_config.model_config_for_agent("investigation-agent")
        assert selected.provider == ModelProvider.OPENAI
        assert selected.model == "gpt-5.4"
        assert selected.thinking_effort == "high"
        assert agent_tool.config.model_config_for_agent("investigation-agent") is parent_general

        start_event = next(
            call.args[0]
            for call in mock_connection_manager.broadcast_event.call_args_list
            if call.args[0].content.get("status") == "GENERATING"
        )
        assert start_event.sub_agent_info["requested_routing"] == {
            "provider": "openai",
            "model": "gpt-5.4",
            "thinking_effort": "high",
        }
        assert start_event.sub_agent_info["effective_routing"] == {
            "provider": "openai",
            "model": "gpt-5.4",
            "thinking_effort": "high",
        }
        MockInvestigationAgent.configure_streaming([])

    async def test_override_is_scoped_to_direct_worker_for_same_role_child(
        self,
        agent_tool: AgentTool,
        mock_connection_manager: AsyncMock,
    ) -> None:
        """A depth-2 same-role child starts from the inherited role default."""
        original_import = builtins.__import__
        mock_module = MagicMock()
        mock_module.InvestigationAgent = MockInvestigationAgent

        def mock_import_func(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "kolega_code.agent.investigationagent":
                return mock_module
            return original_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=mock_import_func):
            MockInvestigationAgent.configure_streaming([])
            await agent_tool.dispatch_investigation_agent(
                "Direct worker",
                {"provider": "openai", "model": "gpt-5.4", "thinking_effort": "high"},
            )
            direct_worker = MockAgent.last_instance
            assert direct_worker is not None
            assert getattr(direct_worker, "_subagent_dispatch_config") is agent_tool.config

            direct_config = direct_worker.init_kwargs["config"]
            assert direct_config.model_config_for_agent("investigation-agent").model == "gpt-5.4"

            nested_tool = AgentTool(
                project_path=agent_tool.project_path,
                workspace_id=agent_tool.workspace_id,
                thread_id=agent_tool.thread_id,
                connection_manager=mock_connection_manager,
                config=direct_config,
                caller=direct_worker,
            )
            await nested_tool.dispatch_investigation_agent("Same-role child")

        nested_worker = MockAgent.last_instance
        assert nested_worker is not None
        nested_route = nested_worker.init_kwargs["config"].model_config_for_agent("investigation-agent")
        assert nested_route.provider == ModelProvider.ANTHROPIC
        assert nested_route.model == "test-model"

    async def test_invalid_override_precedes_conversation_events_and_workflow_reservation(
        self,
        agent_tool: AgentTool,
        mock_connection_manager: AsyncMock,
        mock_caller: Mock,
    ) -> None:
        original_import = builtins.__import__
        accounting = WorkflowRunAccounting(Budget(), agent_cap=2)
        mock_caller.sub_agent = True
        mock_caller.sub_agent_context = {
            "workflow_run_id": "workflow-run",
            "depth": 1,
            "max_agent_depth": 2,
        }
        mock_caller._workflow_accounting = accounting

        with patch.object(builtins, "__import__") as mock_import:
            mock_module = MagicMock()
            mock_module.InvestigationAgent = MockInvestigationAgent

            def mock_import_func(name: str, *args: Any, **kwargs: Any) -> Any:
                if name == "kolega_code.agent.investigationagent":
                    return mock_module
                return original_import(name, *args, **kwargs)

            mock_import.side_effect = mock_import_func
            with pytest.raises(ValueError, match="missing required field.*thinking_effort"):
                await agent_tool.dispatch_investigation_agent(
                    "Investigate",
                    {"provider": "openai", "model": "gpt-5.4"},
                )

        assert accounting.agent_count == 0
        assert mock_caller.sub_agent_recorder.start_conversation.await_count == 0
        assert mock_connection_manager.broadcast_event.await_count == 0

    async def test_browser_override_rejects_nonvision_route_before_lifecycle(
        self,
        agent_tool: AgentTool,
        mock_connection_manager: AsyncMock,
        mock_caller: Mock,
    ) -> None:
        agent_tool.config = agent_tool.config.model_copy(update={"deepseek_api_key": "test-key"})

        with pytest.raises(ValueError, match="vision-capable"):
            await agent_tool.dispatch_browser_agent(
                "Browse",
                {
                    "provider": "deepseek",
                    "model": "deepseek-v4-pro",
                    "thinking_effort": "high",
                },
            )

        assert mock_caller.sub_agent_recorder.start_conversation.await_count == 0
        assert mock_connection_manager.broadcast_event.await_count == 0

    async def test_workflow_markdown_renders_supplied_routing_metadata(self, agent_tool: AgentTool, tmp_path) -> None:
        markdown = tmp_path / "agent.md"
        agent_tool._write_workflow_agent_markdown(
            {"markdown": markdown},
            metadata={
                "actual_agent_type": "InvestigationAgent",
                "requested_routing": {"provider": "openai", "model": "gpt-5.4", "effort": "high"},
                "effective_routing": {"provider": "openai", "model": "gpt-5.4", "effort": "high"},
            },
            prompt="Investigate",
            status="completed",
        )

        rendered = markdown.read_text(encoding="utf-8")
        assert "- Actual agent type: InvestigationAgent" in rendered
        assert '- Requested routing: {"effort": "high", "model": "gpt-5.4", "provider": "openai"}' in rendered
        assert '- Effective routing: {"effort": "high", "model": "gpt-5.4", "provider": "openai"}' in rendered

    async def test_agent_name_consistency(self, agent_tool):
        """Test that all agent names follow kebab-case convention."""
        # This test verifies our agent name assumptions
        test_agents = [
            ("kolega_code.agent.investigationagent.InvestigationAgent", "investigation-agent"),
            ("kolega_code.agent.browseragent.BrowserAgent", "browser-agent"),
            ("kolega_code.agent.coder.CoderAgent", "coding-agent"),
        ]

        original_import = builtins.__import__

        for class_import, expected_name in test_agents:
            with patch.object(builtins, "__import__") as mock_import:
                # Create appropriate mock class based on the import
                if "InvestigationAgent" in class_import:
                    mock_class = MockInvestigationAgent
                elif "BrowserAgent" in class_import:
                    mock_class = MockBrowserAgent
                elif "CoderAgent" in class_import:
                    mock_class = MockCodingAgent
                else:
                    mock_class = MockAgent

                mock_module = MagicMock()
                setattr(mock_module, class_import.split(".")[-1], mock_class)

                def mock_import_func(name, *args, **kwargs):
                    module_base = class_import.rsplit(".", 1)[0]
                    if name == module_base:
                        return mock_module
                    return original_import(name, *args, **kwargs)

                mock_import.side_effect = mock_import_func

                # Just verify we can get the agent name
                module_path, class_name = class_import.rsplit(".", 1)
                agent_class = getattr(mock_module, class_name)
                assert agent_class.agent_name == expected_name

    async def _create_mock_stream(self, messages):
        """Helper to create async generator for mock message stream."""
        for msg in messages:
            yield msg


@pytest.mark.asyncio
async def test_dispatch_agent_threads_callers_usage_ledger(agent_tool, mock_caller):
    """Sub-agents (including the goal verifier) share the caller's usage ledger."""
    from kolega_code.llm.ledger import UsageLedger

    ledger = UsageLedger()
    mock_caller.usage_ledger = ledger
    original_import = builtins.__import__

    with patch.object(builtins, "__import__") as mock_import:
        mock_module = MagicMock()
        mock_module.MockAgent = MockAgent

        def mock_import_func(name, *args, **kwargs):
            if name == "test.module":
                return mock_module
            return original_import(name, *args, **kwargs)

        mock_import.side_effect = mock_import_func
        MockAgent.configure_streaming([{"content": "Done.", "complete": True, "uuid": str(uuid.uuid4())}])
        MockAgent.last_instance = None

        await agent_tool._dispatch_agent(agent_class_import="test.module.MockAgent", task="Test task")

    assert MockAgent.last_instance is not None
    assert MockAgent.last_instance.init_kwargs["usage_ledger"] is ledger


def test_construct_workflow_sub_agent_threads_callers_usage_ledger(agent_tool, mock_caller):
    from kolega_code.llm.ledger import UsageLedger

    ledger = UsageLedger()
    mock_caller.usage_ledger = ledger

    agent = agent_tool._construct_workflow_sub_agent(MockAgent, config=None, extra_tool_extensions=None)

    assert agent.init_kwargs["usage_ledger"] is ledger


@pytest.mark.asyncio
async def test_dispatch_agent_threads_callers_llm_trace_sink(agent_tool, mock_caller):
    """Sub-agents inherit the caller's LLM trace sink, exactly like the usage ledger."""
    sink = lambda record: None  # noqa: E731
    mock_caller.llm_trace_sink = sink
    original_import = builtins.__import__

    with patch.object(builtins, "__import__") as mock_import:
        mock_module = MagicMock()
        mock_module.MockAgent = MockAgent

        def mock_import_func(name, *args, **kwargs):
            if name == "test.module":
                return mock_module
            return original_import(name, *args, **kwargs)

        mock_import.side_effect = mock_import_func
        MockAgent.configure_streaming([{"content": "Done.", "complete": True, "uuid": str(uuid.uuid4())}])
        MockAgent.last_instance = None

        await agent_tool._dispatch_agent(agent_class_import="test.module.MockAgent", task="Test task")

    assert MockAgent.last_instance is not None
    assert MockAgent.last_instance.init_kwargs["llm_trace_sink"] is sink


def test_construct_workflow_sub_agent_threads_callers_llm_trace_sink(agent_tool, mock_caller):
    sink = lambda record: None  # noqa: E731
    mock_caller.llm_trace_sink = sink

    agent = agent_tool._construct_workflow_sub_agent(MockAgent, config=None, extra_tool_extensions=None)

    assert agent.init_kwargs["llm_trace_sink"] is sink


@pytest.mark.asyncio
class TestDispatchPermissions:
    """Dispatched sub-agents run AUTO regardless of the parent's mode."""

    async def test_dispatch_agent_forces_auto_permission_mode(self, agent_tool, mock_connection_manager, mock_caller):
        import builtins

        from unittest.mock import patch

        from kolega_code.permissions import PermissionMode, auto_allow_permission_callback

        async def parent_callback(request):  # noqa: ANN001
            raise AssertionError("the parent callback must not reach sub-agents")

        mock_caller.permission_mode = PermissionMode.ASK
        mock_caller.permission_callback = parent_callback

        original_import = builtins.__import__
        with patch.object(builtins, "__import__") as mock_import:
            mock_module = MagicMock()
            mock_module.MockAgent = MockAgent

            def mock_import_func(name, *args, **kwargs):
                if name == "test.module":
                    return mock_module
                return original_import(name, *args, **kwargs)

            mock_import.side_effect = mock_import_func
            MockAgent.configure_streaming([{"content": "Done.", "complete": True, "uuid": str(uuid.uuid4())}])
            MockAgent.last_instance = None
            try:
                await agent_tool._dispatch_agent(agent_class_import="test.module.MockAgent", task="Test task")
            finally:
                MockAgent.configure_streaming([])

        assert MockAgent.last_instance is not None
        assert MockAgent.last_instance.init_kwargs["permission_mode"] == PermissionMode.AUTO
        assert MockAgent.last_instance.init_kwargs["permission_callback"] is auto_allow_permission_callback


class BackgroundJobsStub:
    """Session-owner API double; event gates, not sleeps, control execution."""

    def __init__(self) -> None:
        self.start = asyncio.Event()
        self.start.set()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.tasks: dict[str, asyncio.Task[None]] = {}

    async def submit(
        self,
        job_id: str,
        run: Callable[[], Awaitable[str]],
        *,
        agent_type: str,
        task: str,
        metadata: Optional[dict] = None,
    ) -> dict:
        job = {"job_id": job_id, "state": "accepted", "agent_type": agent_type, "task": task, "metadata": metadata}
        self.jobs[job_id] = job

        async def execute() -> None:
            try:
                await self.start.wait()
                job["state"] = "running"
                job["result"] = await run()
                job["state"] = "completed"
            except asyncio.CancelledError:
                job["state"] = "cancelled"
            except Exception as exc:
                job["state"] = "failed"
                job["error"] = str(exc)

        self.tasks[job_id] = asyncio.create_task(execute())
        return {"job_id": job_id, "state": "accepted"}

    def snapshot(self, job_id: Optional[str] = None) -> list[dict]:
        return [dict(job) for key, job in self.jobs.items() if job_id is None or key == job_id]

    async def cancel(self, job_id: str) -> dict:
        self.tasks[job_id].cancel()
        await self.tasks[job_id]
        return self.snapshot(job_id)[0]

    async def settle(self) -> None:
        await asyncio.wait_for(asyncio.gather(*self.tasks.values()), timeout=3)


@pytest.fixture
def background_dispatch(
    mock_caller: Mock, monkeypatch: pytest.MonkeyPatch
) -> tuple[BackgroundJobsStub, asyncio.Event, asyncio.Event, list[MockAgent]]:
    manager = BackgroundJobsStub()
    entered = asyncio.Event()
    release = asyncio.Event()
    instances: list[MockAgent] = []
    mock_caller.get_background_jobs = lambda: manager
    mock_caller.session_recorder = None
    mock_caller.sub_agent_context = None

    class GatedAgent(MockAgent):
        agent_name = "general-agent"

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.recap_agent_outcome = AsyncMock(return_value="full final report\n" * 500)
            self.cleanup = AsyncMock()
            instances.append(self)

        async def process_message_stream(self, task: str):
            entered.set()
            await release.wait()
            if task == "fail":
                raise RuntimeError("child failed")
            yield {"type": "response", "content": "finished", "complete": True}

    monkeypatch.setattr("kolega_code.agent.generalagent.GeneralAgent", GatedAgent)
    return manager, entered, release, instances


@pytest.mark.asyncio
async def test_background_receipt_precedes_real_completion_and_retains_full_report(
    agent_tool: AgentTool, mock_caller: Mock, background_dispatch
) -> None:
    manager, entered, release, instances = background_dispatch
    receipt = json.loads(await asyncio.wait_for(agent_tool.dispatch_general_agent("work", background=True), timeout=3))
    assert receipt["state"] == "accepted"
    await asyncio.wait_for(entered.wait(), timeout=3)
    job_id = receipt["job_id"]
    assert not manager.tasks[job_id].done()
    assert instances[0].sub_agent_context["agent_id"] == job_id
    assert instances[0].sub_agent_context["background"] is True
    assert agent_tool.agents[job_id] is instances[0]
    assert mock_caller.sub_agent_recorder.complete_conversation.await_count == 0
    release.set()
    await manager.settle()
    assert not agent_tool.agents
    status = json.loads(await agent_tool.agent_job("status", job_id))[0]
    assert status["state"] == "completed"
    assert status["result"] == "full final report\n" * 500
    assert len(status["result"]) > 2000
    assert mock_caller.sub_agent_recorder.complete_conversation.await_count == 1
    instances[0].cleanup.assert_awaited_once()


@pytest.mark.asyncio
async def test_foreground_dispatch_still_waits_for_real_report(agent_tool: AgentTool, background_dispatch) -> None:
    manager, entered, release, instances = background_dispatch
    task = asyncio.create_task(agent_tool.dispatch_general_agent("work"))
    await asyncio.wait_for(entered.wait(), timeout=3)
    assert not task.done()
    assert not manager.jobs
    assert instances[0].sub_agent_context["background"] is False
    release.set()
    assert await asyncio.wait_for(task, timeout=3) == "full final report\n" * 500


@pytest.mark.asyncio
async def test_background_captures_launch_context_before_queued_execution(
    agent_tool: AgentTool, mock_caller: Mock, background_dispatch
) -> None:
    manager, entered, release, instances = background_dispatch
    manager.start.clear()
    mock_caller.current_tool_execution_id = "launch-execution"
    mock_caller.protected_files = ["launch.lock"]
    mock_caller.max_iterations = 7
    mock_caller.session_recorder = Mock()
    recorder = mock_caller.session_recorder
    recorder.current_turn_id = "launch-turn"
    receipt = json.loads(await agent_tool.dispatch_general_agent("work", background=True))
    assert not entered.is_set()
    assert mock_caller.sub_agent_recorder.start_conversation.await_count == 0
    mock_caller.current_tool_execution_id = "later-execution"
    mock_caller.protected_files.append("later.lock")
    mock_caller.max_iterations = 100
    recorder.current_turn_id = "later-turn"
    agent_tool.config.long_context_config.model = "later-model"
    manager.start.set()
    await asyncio.wait_for(entered.wait(), timeout=3)
    assert instances[0].parent_tool_call_id == "launch-execution"
    assert instances[0].init_kwargs["protected_files"] == ["launch.lock"]
    assert instances[0].init_kwargs["max_iterations"] == 7
    assert instances[0].init_kwargs["config"].long_context_config.model != "later-model"
    assert recorder.scoped_child.return_value.record_agent_started.call_args.kwargs["turn_id"] == "launch-turn"
    assert manager.jobs[receipt["job_id"]]["metadata"]["turn_id"] == "launch-turn"
    release.set()
    await manager.settle()


@pytest.mark.asyncio
async def test_background_errors_are_real_failed_jobs(
    agent_tool: AgentTool, mock_caller: Mock, background_dispatch
) -> None:
    manager, entered, release, _ = background_dispatch
    receipt = json.loads(await agent_tool.dispatch_general_agent("fail", background=True))
    await asyncio.wait_for(entered.wait(), timeout=3)
    release.set()
    await manager.settle()
    job = json.loads(await agent_tool.agent_job("status", receipt["job_id"]))[0]
    assert job["state"] == "failed"
    assert job["error"] == "child failed"
    assert mock_caller.sub_agent_recorder.fail_conversation.await_count == 1
    assert not agent_tool.agents


@pytest.mark.asyncio
async def test_background_cancel_joins_the_real_child(
    agent_tool: AgentTool, mock_caller: Mock, background_dispatch
) -> None:
    manager, entered, _, instances = background_dispatch
    receipt = json.loads(await agent_tool.dispatch_general_agent("work", background=True))
    await asyncio.wait_for(entered.wait(), timeout=3)
    cancelled = json.loads(await agent_tool.agent_job("cancel", receipt["job_id"]))
    assert cancelled["state"] == "cancelled"
    assert manager.tasks[receipt["job_id"]].done()
    assert not agent_tool.agents
    assert mock_caller.sub_agent_recorder.interrupt_conversation.await_count == 1
    assert json.loads(await agent_tool.agent_job("list"))[0]["state"] == "cancelled"
    instances[0].cleanup.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("context", [None, {"workflow_run_id": "workflow", "depth": 1, "max_agent_depth": 3}])
async def test_background_descendants_rejected_before_admission(
    agent_tool: AgentTool, mock_caller: Mock, background_dispatch, context
) -> None:
    manager, _, _, _ = background_dispatch
    mock_caller.sub_agent = context is None
    mock_caller.sub_agent_context = context
    with pytest.raises(ValueError, match="sub-agent or workflow"):
        await agent_tool.dispatch_general_agent("work", background=True)
    assert not manager.jobs
    assert mock_caller.sub_agent_recorder.start_conversation.await_count == 0


@pytest.mark.asyncio
async def test_background_route_validation_precedes_admission(
    agent_tool: AgentTool, mock_caller: Mock, background_dispatch
) -> None:
    manager, _, _, _ = background_dispatch
    with pytest.raises(ValueError):
        await agent_tool.dispatch_general_agent("work", model_override={}, background=True)
    assert not manager.jobs
    assert mock_caller.sub_agent_recorder.start_conversation.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("background", ["false", "true", 0, 1, None, {}, []])
async def test_dispatch_backend_rejects_non_boolean_before_admission(
    agent_tool: AgentTool, mock_caller: Mock, mock_connection_manager: AsyncMock, background_dispatch, background: Any
) -> None:
    manager, entered, release, instances = background_dispatch
    release.set()
    with pytest.raises(ValueError, match="background must be a boolean"):
        await agent_tool.dispatch_general_agent("work", background=background)
    assert not manager.jobs
    assert not entered.is_set()
    assert not instances
    mock_caller.sub_agent_recorder.start_conversation.assert_not_awaited()
    mock_connection_manager.broadcast_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_background_missing_owner_is_explicit_and_has_no_lifecycle_side_effects(
    agent_tool: AgentTool, mock_caller: Mock, background_dispatch
) -> None:
    mock_caller.get_background_jobs = lambda: None
    with pytest.raises(RuntimeError, match="no background job owner"):
        await agent_tool.dispatch_general_agent("work", background=True)
    assert mock_caller.sub_agent_recorder.start_conversation.await_count == 0
    assert not agent_tool.agents


@pytest.mark.asyncio
async def test_all_specialized_dispatch_methods_forward_background(agent_tool: AgentTool, mock_caller: Mock) -> None:
    mock_caller.custom_agent_catalog.has_agents.return_value = True
    definition = mock_caller.custom_agent_catalog.get.return_value
    definition.name = "custom-helper"
    definition.tools = None
    with (
        patch.object(agent_tool, "_dispatch_agent", new_callable=AsyncMock) as dispatch,
        patch.object(agent_tool, "_eligible_custom_agent_tools", return_value={"read"}),
    ):
        dispatch.return_value = '{"job_id": "accepted-job", "state": "accepted"}'
        for method in (
            agent_tool.dispatch_general_agent,
            agent_tool.dispatch_investigation_agent,
            agent_tool.dispatch_coding_agent,
            agent_tool.dispatch_browser_agent,
        ):
            assert json.loads(await method("work", background=True))["job_id"] == "accepted-job"
            assert dispatch.await_args is not None
            assert dispatch.await_args.kwargs["background"] is True
        await agent_tool.dispatch_custom_agent("custom-helper", "work", background=True)
        assert dispatch.await_args is not None
        assert dispatch.await_args.kwargs["background"] is True
        assert dispatch.await_args.kwargs["agent_kwargs"]["allowed_tools"] == ["read"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("operation", "job_id"), [("invalid", None), ("status", None), ("cancel", ""), ("list", "id")])
async def test_job_control_rejects_invalid_operations(
    agent_tool: AgentTool, background_dispatch, operation: str, job_id: Optional[str]
) -> None:
    with pytest.raises(ValueError):
        await agent_tool.agent_job(operation, job_id)


@pytest.mark.asyncio
async def test_background_browser_lock_covers_real_execution_not_submission(
    agent_tool: AgentTool, background_dispatch, monkeypatch
) -> None:
    from kolega_code.services.base import browser_manager_agent_lock
    from kolega_code.services.browser import PlaywrightBrowserManager

    manager, entered, release, instances = background_dispatch
    selected = PlaywrightBrowserManager()
    agent_tool.browser_manager = selected
    # Reuse the gated implementation with the browser role.
    from kolega_code.agent.generalagent import GeneralAgent

    class GatedBrowser(GeneralAgent):
        agent_name = "browser-agent"

    monkeypatch.setattr("kolega_code.agent.browseragent.BrowserAgent", GatedBrowser)
    monkeypatch.setattr("kolega_code.agent.tool_backend.agent_tool.supports_vision", lambda *_: True)
    lock = browser_manager_agent_lock(selected)
    async with lock:
        first = json.loads(
            await asyncio.wait_for(agent_tool.dispatch_browser_agent("first", background=True), timeout=3)
        )
        second = json.loads(
            await asyncio.wait_for(agent_tool.dispatch_browser_agent("second", background=True), timeout=3)
        )
        assert not entered.is_set()
    await asyncio.wait_for(entered.wait(), timeout=3)
    assert lock.locked()
    assert len(instances) == 1
    assert not manager.tasks[first["job_id"]].done()
    assert not manager.tasks[second["job_id"]].done()
    release.set()
    await manager.settle()
    assert len(instances) == 2
    assert not lock.locked()


@pytest.mark.asyncio
async def test_dispatch_integrates_with_real_session_supervisor(
    agent_tool: AgentTool, mock_caller: Mock, background_dispatch
) -> None:
    from kolega_code.session.background import BackgroundAgentManager

    _, entered, release, instances = background_dispatch
    manager = BackgroundAgentManager()
    mock_caller.get_background_jobs = lambda: manager
    receipt = json.loads(await agent_tool.dispatch_general_agent("work", background=True))
    assert receipt["state"] == "accepted"
    await asyncio.wait_for(entered.wait(), timeout=3)
    assert manager.active_count == 1
    assert instances[0].sub_agent_context["agent_id"] == receipt["job_id"]
    release.set()
    await asyncio.wait_for(manager.wait(), timeout=3)
    status = json.loads(await agent_tool.agent_job("status", receipt["job_id"]))[0]
    assert status["status"] == "completed"
    assert status["result"] == "full final report\n" * 500
    assert manager.pending_count == 1
    assert not agent_tool.agents


@pytest.mark.asyncio
async def test_foreground_cancellation_still_interrupts_child(
    agent_tool: AgentTool, mock_caller: Mock, background_dispatch
) -> None:
    manager, entered, _, instances = background_dispatch
    task = asyncio.create_task(agent_tool.dispatch_general_agent("work"))
    await asyncio.wait_for(entered.wait(), timeout=3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not manager.jobs
    assert not agent_tool.agents
    assert mock_caller.sub_agent_recorder.interrupt_conversation.await_count == 1
    instances[0].cleanup.assert_awaited_once()


@pytest.mark.asyncio
async def test_background_browser_vision_validation_precedes_admission(
    agent_tool: AgentTool, mock_caller: Mock, background_dispatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, _, _, _ = background_dispatch
    monkeypatch.setattr("kolega_code.agent.tool_backend.agent_tool.supports_vision", lambda *_: False)
    with pytest.raises(ValueError, match="vision-capable"):
        await agent_tool.dispatch_browser_agent("work", background=True)
    assert not manager.jobs
    assert mock_caller.sub_agent_recorder.start_conversation.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("context", "is_child", "expected_parent", "expected_depth"),
    [
        (None, False, "root", 1),
        ({}, False, "root", 1),
        ({"agent_id": ""}, False, "root", 1),
        ({"agent_id": "  "}, False, "root", 1),
        ({"agent_id": 123}, False, "root", 1),
        (None, True, "root", 2),
        ({"agent_id": "parent", "depth": 4}, True, "parent", 5),
        ({"agent_id": "parent", "depth": True}, True, "parent", 2),
    ],
)
async def test_ordinary_child_emits_real_parent_linkage(
    agent_tool: AgentTool,
    mock_caller: Mock,
    mock_connection_manager: AsyncMock,
    background_dispatch: Any,
    context: Any,
    is_child: bool,
    expected_parent: str,
    expected_depth: int,
) -> None:
    _, _, release, instances = background_dispatch
    mock_caller.sub_agent_context = context
    mock_caller.sub_agent = is_child
    mock_caller.current_tool_execution_id = "execution-id"
    mock_caller.current_tool_call_id = "wire-id"
    release.set()

    await agent_tool.dispatch_general_agent("ordinary child")

    child = instances[0]
    assert child.sub_agent_context["parent_agent_id"] == expected_parent
    assert child.sub_agent_context["depth"] == expected_depth
    assert child.sub_agent_context["parent_tool_call_id"] == "execution-id"
    assert child.sub_agent_context["background"] is False
    assert child.sub_agent_context["effective_routing"]["model"] == "test-model"
    events = [
        call.args[0] for call in mock_connection_manager.broadcast_event.call_args_list if call.args[0].sub_agent_info
    ]
    assert [event.content["status"] for event in events] == ["GENERATING", "STOPPED"]
    assert all(event.sub_agent_info == child.sub_agent_context for event in events)
    assert events[-1].content["total_tokens"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("context", "expected_parent"),
    [(None, "root"), ({"agent_id": ""}, "root"), ({"agent_id": "root-launch", "depth": 0}, "root-launch")],
)
async def test_background_child_captures_parent_linkage_before_queue(
    agent_tool: AgentTool,
    mock_caller: Mock,
    mock_connection_manager: AsyncMock,
    background_dispatch: Any,
    context: Any,
    expected_parent: str,
) -> None:
    manager, _, release, instances = background_dispatch
    manager.start.clear()
    mock_caller.sub_agent_context = context
    mock_caller.current_tool_execution_id = "queued-execution"
    receipt = json.loads(await agent_tool.dispatch_general_agent("queued child", background=True))
    if isinstance(context, dict):
        context.update(agent_id="wrong-parent", depth=99)
    mock_caller.sub_agent_context = {"agent_id": "other-turn", "depth": 8}
    mock_caller.current_tool_execution_id = "later-execution"
    release.set()
    manager.start.set()
    await manager.settle()

    info = instances[0].sub_agent_context
    assert info["parent_agent_id"] == expected_parent
    assert info["depth"] == 1
    assert info["parent_tool_call_id"] == "queued-execution"
    assert info["background"] is True
    assert info["agent_id"] == receipt["job_id"]
    statuses = [
        call.args[0] for call in mock_connection_manager.broadcast_event.call_args_list if call.args[0].sub_agent_info
    ]
    assert len(statuses) == 2
    assert all(event.sub_agent_info == info for event in statuses)


@pytest.mark.asyncio
async def test_parallel_foreground_dispatch_snapshots_parent_before_recorder_yield(
    agent_tool: AgentTool, mock_caller: Mock, mock_connection_manager: AsyncMock, background_dispatch: Any
) -> None:
    _, _, release, instances = background_dispatch
    admitted = asyncio.Event()
    resume = asyncio.Event()
    release.set()
    context = {"agent_id": "first-parent", "depth": 3}
    mock_caller.sub_agent_context = context
    mock_caller.current_tool_execution_id = "first-execution"

    async def start(payload: dict) -> str:
        if payload["initial_task"] == "first":
            admitted.set()
            await resume.wait()
        return payload["initial_task"]

    mock_caller.sub_agent_recorder.start_conversation.side_effect = start
    first = asyncio.create_task(agent_tool.dispatch_general_agent("first"))
    await asyncio.wait_for(admitted.wait(), timeout=10)
    context.update(agent_id="second-parent", depth=6)
    mock_caller.current_tool_execution_id = "second-execution"
    second = asyncio.create_task(agent_tool.dispatch_general_agent("second"))
    try:
        await asyncio.wait_for(second, timeout=10)
    finally:
        resume.set()
        await asyncio.wait_for(first, timeout=10)

    by_task = {child.sub_agent_context["task_full"]: child.sub_agent_context for child in instances}
    assert by_task["first"]["parent_agent_id"] == "first-parent"
    assert by_task["first"]["depth"] == 4
    assert by_task["first"]["parent_tool_call_id"] == "first-execution"
    assert by_task["second"]["parent_agent_id"] == "second-parent"
    assert by_task["second"]["depth"] == 7
    assert by_task["second"]["parent_tool_call_id"] == "second-execution"
    assert by_task["first"]["agent_id"] != by_task["second"]["agent_id"]
    for call in mock_connection_manager.broadcast_event.call_args_list:
        info = call.args[0].sub_agent_info
        if info:
            assert info == by_task[info["task_full"]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("context", "expected_parent", "expected_depth"),
    [
        (None, "root", 1),
        ({"agent_id": ""}, "root", 1),
        ({"agent_id": "workflow-parent", "depth": 4}, "workflow-parent", 5),
    ],
)
async def test_workflow_child_linkage_is_foreground_and_not_overridden_by_extra(
    agent_tool: AgentTool,
    mock_caller: Mock,
    mock_connection_manager: AsyncMock,
    context: Any,
    expected_parent: str,
    expected_depth: int,
) -> None:
    mock_caller.sub_agent_context = context
    mock_caller.sub_agent = context is not None and context.get("depth") == 4
    mock_caller.current_tool_execution_id = "workflow-execution"
    mock_caller.session_recorder = None
    entered = asyncio.Event()
    resume = asyncio.Event()
    routing = {"provider": "supplied-provider", "model": "supplied-model", "effort": None}
    extra = {
        "workflow_run_id": "workflow-run",
        "depth": 1,
        "background": True,
        "parent_agent_id": "forged",
        "effective_routing": routing,
        "requested_routing": None,
    }

    class WorkflowChild(MockAgent):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.total_tokens_used: int = 37

        async def process_message_stream(self, task: str) -> Any:
            yield {"type": "notice", "content": "workflow message", "complete": True}

    async def start(payload: dict) -> str:
        entered.set()
        await resume.wait()
        return "workflow-conversation"

    mock_caller.sub_agent_recorder.start_conversation.side_effect = start
    accounting = WorkflowRunAccounting(Budget(), 10)
    task = asyncio.create_task(
        agent_tool.dispatch_workflow_agent(
            WorkflowChild,
            "workflow child",
            workflow_accounting=accounting,
            reservation=accounting.reserve_agent(),
            sub_agent_info_extra=extra,
        )
    )
    await asyncio.wait_for(entered.wait(), timeout=10)
    if isinstance(context, dict):
        context.update(agent_id="late-parent", depth=90)
    mock_caller.current_tool_execution_id = "late-execution"
    routing["model"] = "late-model"
    resume.set()
    result, tokens, structured = await asyncio.wait_for(task, timeout=10)

    assert result == "Mock agent completed"
    assert tokens == 37
    assert structured is None
    events = [
        call.args[0] for call in mock_connection_manager.broadcast_event.call_args_list if call.args[0].sub_agent_info
    ]
    assert len(events) == 3
    for event in events:
        info = event.sub_agent_info
        assert info["parent_agent_id"] == expected_parent
        assert info["depth"] == expected_depth
        assert info["parent_tool_call_id"] == "workflow-execution"
        assert info["background"] is False
        assert info["workflow_run_id"] == "workflow-run"
        assert info["effective_routing"] == {"provider": "supplied-provider", "model": "supplied-model", "effort": None}
        assert info["requested_routing"] is None
    assert events[-1].content["total_tokens"] == 37


class SettledWorkflowChild(MockAgent):
    """A workflow sub-agent whose cleanup is observable."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.cleanup = AsyncMock()

    async def process_message_stream(self, task: str) -> Any:
        yield {"type": "notice", "content": "workflow message", "complete": True}


def _workflow_child_class(stream: Any = None) -> tuple[type, list[Any]]:
    """Build a workflow sub-agent class whose instances record themselves."""
    instances: list[Any] = []

    class WorkflowChild(SettledWorkflowChild):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            instances.append(self)

    if stream is not None:
        WorkflowChild.process_message_stream = stream
    return WorkflowChild, instances


def _dispatch_workflow(agent_tool: AgentTool, agent_class: Any) -> Any:
    accounting = WorkflowRunAccounting(Budget(), agent_cap=2)
    return agent_tool.dispatch_workflow_agent(
        agent_class,
        "workflow child",
        workflow_accounting=accounting,
        reservation=accounting.reserve_agent(),
    )


@pytest.mark.asyncio
async def test_workflow_agent_is_cleaned_up_and_deregistered_on_completion(agent_tool: AgentTool, mock_caller) -> None:
    mock_caller.session_recorder = None
    child_class, instances = _workflow_child_class()

    result, _tokens, _structured = await asyncio.wait_for(_dispatch_workflow(agent_tool, child_class), timeout=10)

    assert result == "Mock agent completed"
    instances[0].cleanup.assert_awaited_once()
    assert not agent_tool.agents


@pytest.mark.asyncio
async def test_workflow_agent_is_cleaned_up_when_it_fails(agent_tool: AgentTool, mock_caller) -> None:
    mock_caller.session_recorder = None

    async def fail(self: Any, task: str) -> Any:
        yield {"type": "notice", "content": "starting", "complete": False}
        raise RuntimeError("workflow child failed")

    child_class, instances = _workflow_child_class(fail)

    with pytest.raises(RuntimeError, match="workflow child failed"):
        await asyncio.wait_for(_dispatch_workflow(agent_tool, child_class), timeout=10)

    instances[0].cleanup.assert_awaited_once()
    assert not agent_tool.agents


@pytest.mark.asyncio
async def test_workflow_agent_is_cleaned_up_when_the_dispatch_is_cancelled(agent_tool: AgentTool, mock_caller) -> None:
    mock_caller.session_recorder = None
    entered = asyncio.Event()
    release = asyncio.Event()

    async def gated(self: Any, task: str) -> Any:
        entered.set()
        await release.wait()
        yield {"type": "notice", "content": "late workflow message", "complete": True}

    child_class, instances = _workflow_child_class(gated)
    dispatch = asyncio.create_task(_dispatch_workflow(agent_tool, child_class))
    await asyncio.wait_for(entered.wait(), timeout=10)
    dispatch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(dispatch, timeout=10)

    instances[0].cleanup.assert_awaited_once()
    assert not agent_tool.agents
