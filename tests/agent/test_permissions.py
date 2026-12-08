import os
import stat
import uuid
from unittest.mock import AsyncMock

import pytest

from kolega_code.agent.baseagent import BaseAgent
from kolega_code.config import AgentConfig, ModelConfig, ModelProvider, RateLimitConfig
from kolega_code.events import AgentConnectionManager
from kolega_code.llm.models import ToolCall
from kolega_code.llm.models import ToolDefinition
from kolega_code.permissions import (
    PermissionDecision,
    PermissionKind,
    PermissionMode,
    PermissionRule,
    ProjectPermissionStore,
    allow_rule_options,
    permission_request_for_tool,
)
from kolega_code.tools import Tool, ToolRegistry


@pytest.fixture
def agent_config():
    return AgentConfig(
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "test_key"),
        long_context_config=ModelConfig(
            provider=ModelProvider.ANTHROPIC,
            model="claude-haiku-4-5-20251001",
            rate_limits=RateLimitConfig(),
        ),
        fast_config=ModelConfig(
            provider=ModelProvider.ANTHROPIC,
            model="claude-haiku-4-5-20251001",
            rate_limits=RateLimitConfig(),
        ),
    )


def test_permission_store_writes_private_file_and_directory(tmp_path):
    store = ProjectPermissionStore(tmp_path)
    rule = PermissionRule.create(
        kind=PermissionKind.COMMAND,
        tool="*",
        match_type="exact",
        pattern="npm test",
    )

    old_umask = os.umask(0)
    try:
        store.save([rule])
    finally:
        os.umask(old_umask)

    if os.name != "nt":
        assert stat.S_IMODE((tmp_path / ".kolega").stat().st_mode) == 0o700
        assert stat.S_IMODE(store.path.stat().st_mode) == 0o600


def test_permission_store_matches_command_rules(tmp_path):
    request = permission_request_for_tool(
        "exec_command",
        {"command": "npm run test -- --watch=false"},
    )
    assert request is not None
    store = ProjectPermissionStore(tmp_path)
    store.save(
        [
            PermissionRule.create(
                kind=PermissionKind.COMMAND,
                tool="*",
                match_type="prefix",
                pattern="npm run",
            )
        ]
    )

    assert store.first_match(request) is not None
    assert (tmp_path / ".kolega" / "permissions.json").exists()


def test_allow_rule_options_for_command_include_exact_prefix_and_executable():
    request = permission_request_for_tool("exec_command", {"command": "npm run test"})
    assert request is not None

    options = allow_rule_options(request)
    rules = {(option.rule.match_type, option.rule.pattern) for option in options}

    assert ("exact", "npm run test") in rules
    assert ("prefix", "npm run") in rules
    assert ("executable", "npm") in rules


def test_edit_permission_rule_can_scope_to_path():
    request = permission_request_for_tool("write", {"path": "src/new.py", "content": ""})
    assert request is not None
    rule = PermissionRule.create(
        kind=PermissionKind.EDIT,
        tool="write",
        match_type="path",
        pattern="src/new.py",
    )

    assert rule.matches(request)


@pytest.mark.parametrize(
    ("tool_name", "inputs", "expected_path"),
    [
        (
            "edit",
            {"file_path": "/outside/claude.py", "old_string": "old", "new_string": "new"},
            "/outside/claude.py",
        ),
        (
            "edit",
            {"file_path": "../outside/claude.py", "old_string": "old", "new_string": "new"},
            "../outside/claude.py",
        ),
        ("edit", {"path": "/outside/hashline.py", "edits": []}, "/outside/hashline.py"),
        ("edit", {"path": "../outside/hashline.py", "edits": []}, "../outside/hashline.py"),
        ("write", {"path": "/outside/write.py", "content": ""}, "/outside/write.py"),
        ("write", {"file_path": "../outside/write.py", "content": ""}, "../outside/write.py"),
        ("multi_edit", {"path": "/outside/multi.py", "blocks": ""}, "/outside/multi.py"),
        ("multi_edit", {"path": "../outside/multi.py", "blocks": ""}, "../outside/multi.py"),
        (
            "apply_patch",
            {"input": "*** Begin Patch\n*** Add File: /outside/patch.py\n+x = 1\n*** End Patch\n"},
            "/outside/patch.py",
        ),
        (
            "apply_patch",
            {"input": "*** Begin Patch\n*** Add File: ../outside/patch.py\n+x = 1\n*** End Patch\n"},
            "../outside/patch.py",
        ),
        (
            "lsp_edit",
            {"operation": "format_document", "path": "/outside/lsp.py"},
            "/outside/lsp.py",
        ),
        (
            "lsp_edit",
            {"operation": "format_document", "path": "../outside/lsp.py"},
            "../outside/lsp.py",
        ),
        (
            "browser_take_screenshot",
            {"filename": "/tmp/screenshots/home-1440.png"},
            "/tmp/screenshots/home-1440.png",
        ),
        (
            "browser_take_screenshot",
            {"filename": "../outside/shot.png"},
            "../outside/shot.png",
        ),
    ],
)
def test_edit_permissions_retain_external_path_spelling(
    tool_name: str,
    inputs: dict[str, object],
    expected_path: str,
) -> None:
    request = permission_request_for_tool(tool_name, inputs)

    assert request is not None
    assert request.kind == PermissionKind.EDIT
    assert request.path == expected_path
    rule = PermissionRule.create(
        kind=PermissionKind.EDIT,
        tool=tool_name,
        match_type="path",
        pattern=expected_path,
    )
    assert rule.matches(request)


def test_edit_permission_does_not_canonicalize_path() -> None:
    raw_path = "/outside/dir/../target.py"
    request = permission_request_for_tool("write", {"path": raw_path, "content": ""})

    assert request is not None
    assert request.path == raw_path
    canonicalized_rule = PermissionRule.create(
        kind=PermissionKind.EDIT,
        tool="write",
        match_type="path",
        pattern="/outside/target.py",
    )
    assert not canonicalized_rule.matches(request)


def test_claude_edit_permission_uses_file_path():
    request = permission_request_for_tool(
        "edit",
        {"file_path": "src/app.py", "old_string": "old", "new_string": "new"},
    )

    assert request is not None
    assert request.path == "src/app.py"


@pytest.mark.parametrize("inputs", [{}, {"full_page": True}, {"filename": None}, {"filename": ""}, {"filename": "   "}])
def test_browser_take_screenshot_without_filename_is_not_edit_gated(inputs: dict[str, object]) -> None:
    assert permission_request_for_tool("browser_take_screenshot", inputs) is None


def test_browser_take_screenshot_with_filename_is_edit_gated() -> None:
    request = permission_request_for_tool("browser_take_screenshot", {"filename": "/tmp/shots/home.png"})

    assert request is not None
    assert request.kind == PermissionKind.EDIT
    assert request.path == "/tmp/shots/home.png"
    assert request.summary == "browser_take_screenshot /tmp/shots/home.png"
    options = allow_rule_options(request)
    assert any(opt.rule.match_type == "path" and opt.rule.pattern == "/tmp/shots/home.png" for opt in options)


def test_hashline_rename_permission_includes_source_and_destination():
    request = permission_request_for_tool(
        "edit",
        {"path": "src/old.py", "edits": [], "rename": "src/new.py"},
    )

    assert request is not None
    assert request.path == "src/old.py -> src/new.py"
    assert request.summary == "edit src/old.py -> src/new.py"


@pytest.mark.parametrize(
    ("source", "destination"),
    [
        ("../outside/old.py", "/outside/new.py"),
        ("/outside/old.py", "../outside/new.py"),
    ],
)
def test_hashline_rename_permission_retains_external_source_and_destination(source: str, destination: str) -> None:
    request = permission_request_for_tool(
        "edit",
        {"path": source, "edits": [], "rename": destination},
    )

    assert request is not None
    assert request.kind == PermissionKind.EDIT
    assert request.path == f"{source} -> {destination}"
    assert request.summary == f"edit {source} -> {destination}"


def test_single_file_apply_patch_permission_can_scope_to_path():
    request = permission_request_for_tool(
        "apply_patch",
        {"input": "*** Begin Patch\n*** Add File: src/new.py\n+x = 1\n*** End Patch\n"},
    )
    assert request is not None
    rule = PermissionRule.create(
        kind=PermissionKind.EDIT,
        tool="apply_patch",
        match_type="path",
        pattern="src/new.py",
    )

    assert request.path == "src/new.py"
    assert rule.matches(request)


def test_path_rule_never_authorizes_multi_file_apply_patch():
    request = permission_request_for_tool(
        "apply_patch",
        {
            "input": (
                "*** Begin Patch\n"
                "*** Add File: src/one.py\n+one = 1\n"
                "*** Add File: src/two.py\n+two = 2\n"
                "*** End Patch\n"
            )
        },
    )
    assert request is not None
    rule = PermissionRule.create(
        kind=PermissionKind.EDIT,
        tool="apply_patch",
        match_type="path",
        pattern="src/one.py",
    )

    assert request.path == ""
    assert not rule.matches(request)
    assert all(option.rule.match_type != "path" for option in allow_rule_options(request))


def test_lsp_edit_permission_is_gated_as_edit():
    request = permission_request_for_tool(
        "lsp_edit",
        {"operation": "rename", "path": "src/app.py", "line": 3, "symbol": "old", "new_name": "new"},
    )

    assert request is not None
    assert request.kind == PermissionKind.EDIT
    assert request.summary == "lsp_edit src/app.py"


def test_resolve_permission_is_gated_as_edit():
    """resolve mutates files (applies a pending lsp_edit preview), so it is an edit tool."""
    request = permission_request_for_tool(
        "resolve",
        {"action_id": "act-123", "decision": "apply"},
    )

    assert request is not None
    assert request.kind == PermissionKind.EDIT
    # resolve has no path input; the pending action id stays visible in the inputs.
    assert request.summary == "resolve"


def test_lsp_edit_rename_file_permission_summary_includes_destination():
    request = permission_request_for_tool(
        "lsp_edit",
        {"operation": "rename_file", "path": "src/old.py", "new_path": "src/new.py"},
    )

    assert request is not None
    assert request.kind == PermissionKind.EDIT
    assert request.summary == "lsp_edit src/old.py -> src/new.py"


@pytest.mark.parametrize(
    ("source", "destination"),
    [
        ("../outside/old.py", "/outside/new.py"),
        ("/outside/old.py", "../outside/new.py"),
    ],
)
def test_lsp_edit_rename_file_permission_retains_external_source_and_destination(source: str, destination: str) -> None:
    request = permission_request_for_tool(
        "lsp_edit",
        {"operation": "rename_file", "path": source, "new_path": destination},
    )

    assert request is not None
    assert request.kind == PermissionKind.EDIT
    assert request.path == f"{source} -> {destination}"
    assert request.summary == f"lsp_edit {source} -> {destination}"


@pytest.mark.asyncio
async def test_execute_single_tool_denies_gated_tool_before_dispatch(tmp_path, agent_config, monkeypatch):
    handler = AsyncMock(return_value="command ran")

    class TestTools:
        def registry(self):
            return ToolRegistry(
                [
                    Tool(
                        name="exec_command",
                        definition=ToolDefinition(name="exec_command", description="", parameters=[]),
                        handler=handler,
                    )
                ]
            )

    async def deny(_request):
        return PermissionDecision(allowed=False, reason="No.")

    agent = BaseAgent(
        project_path=tmp_path,
        workspace_id="test_workspace",
        thread_id=str(uuid.uuid4()),
        connection_manager=AsyncMock(spec=AgentConnectionManager),
        config=agent_config,
        permission_mode=PermissionMode.ASK,
        permission_callback=deny,
    )
    monkeypatch.setattr(agent, "tool_collection", TestTools())
    agent.send_chat_message = AsyncMock()
    agent.log_info = AsyncMock()
    agent.log_warning = AsyncMock()

    result = await agent.execute_single_tool(
        ToolCall(
            id="tool_1",
            name="exec_command",
            input={"command": "npm run test"},
            execution_id="exec_1",
        )
    )

    assert result.is_error is True
    assert "Permission denied" in result.content
    handler.assert_not_awaited()


def test_send_message_permission_is_gated_as_message():
    request = permission_request_for_tool(
        "send_message",
        {"recipient": "deploy-bot", "text": "Please rerun the nightly job\n\nthanks"},
    )

    assert request is not None
    assert request.kind == PermissionKind.MESSAGE
    assert request.summary == "to deploy-bot: Please rerun the nightly job"


def test_message_permission_summary_truncates_to_first_line():
    request = permission_request_for_tool("send_message", {"recipient": "p", "text": "x" * 200 + "\nsecond line"})

    assert request is not None
    line = request.summary.split("\n")[0]
    assert len(request.summary) < 100
    assert "second line" not in request.summary
    assert line.startswith("to p: ")
    assert request.summary.endswith("...")


def test_message_permission_without_recipient_still_renders():
    request = permission_request_for_tool("send_message", {"recipient": "", "text": ""})

    assert request is not None
    assert request.summary == ""
    assert request.kind == PermissionKind.MESSAGE


def test_message_tool_rule_allows_any_recipient():
    request = permission_request_for_tool("send_message", {"recipient": "deploy-bot", "text": "hi"})
    assert request is not None

    rule = PermissionRule.create(
        kind=PermissionKind.MESSAGE, tool="send_message", match_type="tool", pattern="send_message"
    )
    assert rule.matches(request)
    wildcard = PermissionRule.create(kind=PermissionKind.MESSAGE, tool="*", match_type="tool", pattern="*")
    assert wildcard.matches(request)


def test_message_recipient_rule_is_name_scoped():
    request = permission_request_for_tool("send_message", {"recipient": "Deploy-Bot", "text": "hi"})
    assert request is not None
    other = permission_request_for_tool("send_message", {"recipient": "other", "text": "hi"})
    assert other is not None

    rule = PermissionRule.create(
        kind=PermissionKind.MESSAGE, tool="send_message", match_type="recipient", pattern="deploy-bot"
    )
    assert rule.matches(request)  # case-insensitive recipient match
    assert not rule.matches(other)


def test_edit_rules_never_match_message_requests():
    """A path/tool edit grant must not authorize sending messages."""
    request = permission_request_for_tool("send_message", {"recipient": "p", "text": "hi"})
    assert request is not None

    rule = PermissionRule.create(kind=PermissionKind.EDIT, tool="*", match_type="tool", pattern="*")
    assert not rule.matches(request)


def test_allow_rule_options_for_message_include_recipient_and_blanket():
    request = permission_request_for_tool("send_message", {"recipient": "deploy-bot", "text": "hi"})
    assert request is not None

    options = allow_rule_options(request)
    rules = {(option.rule.match_type, option.rule.pattern) for option in options}

    assert ("recipient", "deploy-bot") in rules
    assert ("tool", "send_message") in rules


def test_message_rule_options_without_recipient_offer_blanket_only():
    request = permission_request_for_tool("send_message", {"text": "hi"})
    assert request is not None

    options = allow_rule_options(request)
    assert [(option.rule.match_type, option.rule.pattern) for option in options] == [("tool", "send_message")]


@pytest.mark.asyncio
async def test_execute_single_tool_denies_message_before_dispatch(tmp_path, agent_config, monkeypatch):
    """The MESSAGE kind rides the same ASK-mode gate as commands and edits."""
    handler = AsyncMock(return_value="sent")

    class TestTools:
        def registry(self):
            return ToolRegistry(
                [
                    Tool(
                        name="send_message",
                        definition=ToolDefinition(name="send_message", description="", parameters=[]),
                        handler=handler,
                    )
                ]
            )

    async def deny(_request):
        return PermissionDecision(allowed=False, reason="No.")

    agent = BaseAgent(
        project_path=tmp_path,
        workspace_id="test_workspace",
        thread_id=str(uuid.uuid4()),
        connection_manager=AsyncMock(spec=AgentConnectionManager),
        config=agent_config,
        permission_mode=PermissionMode.ASK,
        permission_callback=deny,
    )
    monkeypatch.setattr(agent, "tool_collection", TestTools())
    agent.send_chat_message = AsyncMock()
    agent.log_info = AsyncMock()
    agent.log_warning = AsyncMock()

    result = await agent.execute_single_tool(
        ToolCall(
            id="tool_2",
            name="send_message",
            input={"recipient": "peer", "text": "hello"},
            execution_id="exec_2",
        )
    )

    assert result.is_error is True
    assert "Permission denied" in result.content
    handler.assert_not_awaited()
