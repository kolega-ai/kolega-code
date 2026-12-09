import asyncio
import os
import shlex
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kolega_code.agent.baseagent import BaseAgent
from kolega_code.agent.eval.bridge import ToolBridge
from kolega_code.agent.eval.kernel import EvalKernelManager, KernelUnavailableError
from kolega_code.agent.tool_backend.eval_tool import EvalTool
from kolega_code.config import AgentConfig, ModelConfig, ModelProvider
from kolega_code.llm.models import ToolCall, ToolDefinition, ToolResult
from kolega_code.permissions import PermissionDecision, PermissionMode
from kolega_code.sandbox import AsyncSandboxFileSystem, SandboxTerminalManager
from kolega_code.tools import Tool, ToolError, ToolRegistry

pytestmark = pytest.mark.asyncio


class ProcessHandle:
    def __init__(self, proc, on_stdout, on_stderr):
        self.proc = proc
        self.pid = proc.pid
        self.callbacks = (on_stdout, on_stderr)

    @property
    def exit_code(self):
        return self.proc.returncode

    async def wait(self):
        async def pump(stream, callback):
            while chunk := await stream.read(4096):
                callback(chunk)

        await asyncio.gather(pump(self.proc.stdout, self.callbacks[0]), pump(self.proc.stderr, self.callbacks[1]))
        await self.proc.wait()

    async def kill(self):
        if self.proc.returncode is None:
            self.proc.kill()
        await self.proc.wait()
        return True


class Sandbox:
    def __init__(self, root: Path, js_runtime: str | None = None):
        self.commands = self
        self.files = self
        self.root = root
        self.js_runtime = js_runtime
        self.handles = {}
        self.launches = []
        self.missing_runtime = False

    async def run(self, command, *, cwd=None, envs=None, background=False, **kwargs):
        self.launches.append((command, cwd, envs))
        if self.missing_runtime:
            return SimpleNamespace(exit_code=127, stdout="")
        if command.startswith("if bun"):
            return SimpleNamespace(exit_code=0, stdout=self.js_runtime)

        argv = shlex.split(command)
        if background:
            assert argv[:2] == ["exec", "--"]
            assert kwargs["stdin"] and not kwargs["retain_output"]
            argv = argv[2:]
        argv = [str(self.root / arg.removeprefix("/tmp/")) if arg.startswith("/tmp/") else arg for arg in argv]
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            env={"PATH": os.environ["PATH"], **(envs or {})},
            stdin=asyncio.subprocess.PIPE if background else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if background:
            handle = ProcessHandle(proc, kwargs["on_stdout"], kwargs["on_stderr"])
            self.handles[handle.pid] = handle
            return handle
        stdout, stderr = await proc.communicate()
        return SimpleNamespace(exit_code=proc.returncode, stdout=stdout.decode(), stderr=stderr.decode())

    async def send_stdin(self, pid, data, **kwargs):
        stdin = self.handles[pid].proc.stdin
        stdin.write(data)
        await stdin.drain()

    async def write(self, file_path, source):
        (self.root / file_path.removeprefix("/tmp/")).write_text(source, encoding="utf-8")


def make_eval(cwd, sandbox, caller, *, terminal_sandbox=None, enabled=True):
    filesystem = AsyncSandboxFileSystem(sandbox, root_path=str(cwd)) if sandbox is not None else None
    terminal = SandboxTerminalManager(terminal_sandbox or sandbox, "w", "t") if sandbox or terminal_sandbox else None
    return EvalTool(
        Path("."),
        "w",
        "t",
        AsyncMock(),
        SimpleNamespace(eval_enabled=enabled, eval_python_path="/invalid-host-python"),
        caller,
        filesystem,
        terminal_manager=terminal,
    )


@pytest.mark.parametrize("runtime", ["python3", "node", "bun"])
async def test_persistent_kernel_uses_sandbox_workspace_and_permission_dispatch(tmp_path, monkeypatch, runtime):
    if shutil.which(runtime) is None:
        pytest.skip(f"{runtime} is unavailable")
    monkeypatch.setenv("KOLEGA_TEST_HOST_SENTINEL", "host-only")
    (tmp_path / "sandbox-marker").write_text("remote", encoding="utf-8")
    bridge = AsyncMock(side_effect=AssertionError("sandbox eval must not open an HTTP bridge"))
    monkeypatch.setattr(ToolBridge, "ensure", bridge)
    sandbox = Sandbox(tmp_path, runtime)

    async def dispatch(call: ToolCall) -> ToolResult:
        if call.name == "exec_command":
            return ToolResult(tool_use_id=call.id, content="Permission denied", name=call.name, is_error=True)
        assert isinstance(call.input, dict)
        file_path = call.input["file_path"]
        if file_path == "first":
            await second_request.wait()
        else:
            second_request.set()
        return ToolResult(tool_use_id=call.id, content=file_path, name=call.name, is_error=False)

    second_request = asyncio.Event()
    caller = SimpleNamespace(execute_single_tool=AsyncMock(side_effect=dispatch))
    tool = make_eval(tmp_path, sandbox, caller)
    lang = "py" if runtime == "python3" else "js"
    try:
        init = (
            'marker = read("sandbox-marker")\nassert env("KOLEGA_TEST_HOST_SENTINEL") is None\nmarker'
            if lang == "py"
            else 'const marker = read("sandbox-marker"); if (env("KOLEGA_TEST_HOST_SENTINEL")) throw Error("host"); marker'
        )
        assert "remote" in await tool.eval(lang, init)
        assert "remote" in await tool.eval(lang, "marker")
        assert len(sandbox.handles) == 1
        if lang == "py":
            code = 'parallel([lambda: tool.read(file_path="first"), lambda: tool.read(file_path="second-🌍")])'
            denied = 'tool.exec_command(command="invalid")'
            blocked = 'tool.run_workflow(code="invalid")'
        else:
            code = 'return await parallel([() => tool.read({file_path:"first"}), () => tool.read({file_path:"second-🌍"})])'
            denied = 'await tool.exec_command({command:"invalid"})'
            blocked = 'await tool.run_workflow({code:"invalid"})'
        output = await tool.eval(lang, code, timeout=10)
        assert "first" in output and "second-🌍" in output
        assert "Permission denied" in await tool.eval(lang, denied)
        assert "not available from sandbox eval" in await tool.eval(lang, blocked)
        assert caller.execute_single_tool.await_count == 3
        bridge.assert_not_awaited()
    finally:
        await tool.shutdown_if_owner()
    assert all(handle.exit_code is not None for handle in sandbox.handles.values())
    assert not list(tmp_path.glob("kolega-eval-*"))


async def test_missing_runtime_does_not_fall_back_to_host(tmp_path):
    sandbox = Sandbox(tmp_path)
    sandbox.missing_runtime = True
    tool = make_eval(tmp_path, sandbox, SimpleNamespace())
    try:
        with pytest.raises(KernelUnavailableError, match=r"inside|sandbox PATH"):
            await tool.eval("py", "42")
    finally:
        await tool.shutdown_if_owner()
    assert len(sandbox.launches) == 1
    assert not sandbox.handles


async def test_sandbox_callback_respects_the_agent_permission_gate(tmp_path, monkeypatch, isolated_cli_env):
    sandbox = Sandbox(tmp_path)
    handler = AsyncMock()
    deny = AsyncMock(return_value=PermissionDecision(allowed=False, reason="test policy"))
    agent = BaseAgent(
        project_path=tmp_path,
        workspace_id="w",
        thread_id="t",
        connection_manager=AsyncMock(),
        config=AgentConfig(
            anthropic_api_key="test-key",
            long_context_config=ModelConfig(provider=ModelProvider.ANTHROPIC, model="claude-haiku-4-5-20251001"),
        ),
        permission_mode=PermissionMode.ASK,
        permission_callback=deny,
    )
    registry = ToolRegistry(
        [
            Tool(
                name="exec_command",
                definition=ToolDefinition(name="exec_command", description="", parameters=[]),
                handler=handler,
            )
        ]
    )
    monkeypatch.setattr(agent, "tool_collection", SimpleNamespace(registry=lambda: registry))
    for method in ("send_chat_message", "log_info", "log_warning"):
        monkeypatch.setattr(agent, method, AsyncMock())
    tool = make_eval(tmp_path, sandbox, agent)
    try:
        result = await tool.eval("py", 'tool.exec_command(command="echo should-not-run")')
        assert "Permission denied for exec_command: test policy" in result
        deny.assert_awaited_once()
        handler.assert_not_awaited()
    finally:
        await tool.shutdown_if_owner()


@pytest.mark.parametrize("kind", ["mixed", "different_handles", "disabled"])
async def test_sandbox_eval_fails_closed(tmp_path, kind):
    sandbox = Sandbox(tmp_path)
    tool = make_eval(
        tmp_path,
        None if kind == "mixed" else sandbox,
        SimpleNamespace(),
        terminal_sandbox=Sandbox(tmp_path) if kind != "disabled" else None,
        enabled=kind != "disabled",
    )
    assert not tool.available
    with pytest.raises(ToolError, match="use exec_command"):
        await tool.eval("py", "42")
    assert not sandbox.launches


async def test_cancelled_sandbox_cell_drains_callback_and_reaps_kernel(tmp_path):
    sandbox = Sandbox(tmp_path)
    waiting = asyncio.Event()
    drained = asyncio.Event()

    async def dispatch(call):
        waiting.set()
        try:
            await asyncio.Future()
        finally:
            drained.set()

    tool = make_eval(tmp_path, sandbox, SimpleNamespace(execute_single_tool=dispatch))
    task = asyncio.create_task(tool.eval("py", 'tool.read(file_path="wait")'))
    try:
        await asyncio.wait_for(waiting.wait(), timeout=15)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=15)
        assert drained.is_set()
        assert all(handle.exit_code is not None for handle in sandbox.handles.values())
        assert "42" in await tool.eval("py", "42")
        assert len(sandbox.handles) == 2
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await tool.shutdown_if_owner()


async def test_sandbox_timeout_stops_kernel_and_loses_state(tmp_path):
    sandbox = Sandbox(tmp_path)
    manager = EvalKernelManager(
        workspace_id="w",
        thread_id="t",
        project_path=tmp_path,
        config=SimpleNamespace(),
        sandbox=sandbox,
        sandbox_cwd=str(tmp_path),
    )
    try:
        result = await manager.execute(
            language="py", code="import time\nmarker = 42\ntime.sleep(60)", agent=SimpleNamespace(), timeout=0.1
        )
        assert result.interrupted and "state was lost" in " ".join(result.notes)
        assert all(handle.exit_code is not None for handle in sandbox.handles.values())
        result = await manager.execute(language="py", code="marker", agent=SimpleNamespace(), timeout=10)
        assert result.error is not None and result.error.ename == "NameError"
    finally:
        await manager.shutdown()


async def test_sandbox_manager_cannot_reuse_local_or_other_sandbox_kernel(tmp_path):
    def manager(sandbox=None):
        return EvalKernelManager.for_thread(
            workspace_id="w",
            thread_id="t",
            project_path=tmp_path,
            config=SimpleNamespace(),
            sandbox=sandbox,
            sandbox_cwd=str(tmp_path) if sandbox is not None else None,
        )

    sandbox, other = Sandbox(tmp_path), Sandbox(tmp_path)
    local, remote, replacement = manager(), manager(sandbox), manager(other)
    try:
        assert len({local, remote, replacement}) == 3
        assert manager(sandbox) is remote
    finally:
        await asyncio.gather(local.shutdown(), remote.shutdown(), replacement.shutdown())
