"""Host-side eval kernel lifecycle: subprocess management and the cell executor.

``BaseKernel`` owns one kernel subprocess and speaks the NDJSON protocol from
``protocol.py``: a background reader task routes frames to the currently
executing cell, timeouts interrupt via SIGINT (escalating to SIGKILL, which
costs the kernel its state), and shutdown drains gracefully.

``EvalKernelManager`` owns one kernel per language for an agent session.
Local tool callbacks travel over loopback HTTP; sandbox callbacks use the
kernel stream. Both dispatch through the executing agent's tool path.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import signal
import sys
import uuid
from dataclasses import dataclass, field, replace
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Coroutine, Dict, List, Optional, Tuple

from kolega_code.llm.models import ImageBlock, TextBlock, ToolCall
from kolega_code.services.terminal import build_child_env
from kolega_code.tools import ToolError

from .bridge import LIST_TOOLS_OP, BridgeRegistration, ToolBridge
from .env import EvalEnvironmentError, EvalEnvironmentManager, KernelEnvInfo, default_state_dir
from .protocol import (
    FRAME_DISPLAY,
    FRAME_DONE,
    FRAME_ERROR,
    FRAME_RESULT,
    FRAME_STATUS,
    FRAME_STDERR,
    FRAME_STDOUT,
    FRAME_STREAM_LIMIT,
    FRAME_TOOL_CALL,
    STATUS_OK,
    ProtocolError,
    encode_frame,
    parse_frame,
)

if TYPE_CHECKING:
    from kolega_code.sandbox.eval_process import SandboxEvalProcess

STARTUP_TIMEOUT_S = 30.0
INTERRUPT_GRACE_S = 5.0
SHUTDOWN_GRACE_S = 1.0
_MAX_CELL_TOOL_CALLS = 1024
_MAX_PARALLEL_CELL_TOOL_CALLS = 32
_SANDBOX_CALLBACK_TOOLS = frozenset(
    {
        "read",
        "read_image",
        "write",
        "edit",
        "multi_edit",
        "exec_command",
        "write_stdin",
        "kill_command",
        "list_sessions",
    }
)


@dataclass
class KernelErrorInfo:
    ename: str
    evalue: str
    traceback: List[str]


@dataclass
class EvalCellResult:
    """Accumulated outcome of one executed cell."""

    status: str = "ok"
    stdout: str = ""
    stderr: str = ""
    result_bundle: Dict[str, Any] = field(default_factory=dict)
    displays: List[Dict[str, Any]] = field(default_factory=list)
    statuses: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[KernelErrorInfo] = None
    interrupted: bool = False
    notes: List[str] = field(default_factory=list)


class KernelUnavailableError(ToolError):
    """The requested kernel could not be started or reached."""


class _Execution:
    """Accumulator for the frames of one in-flight cell."""

    def __init__(self, msg_id: int, run_id: str, bridge: Optional[BridgeRegistration] = None) -> None:
        self.msg_id = msg_id
        self.run_id = run_id
        self.done = asyncio.Event()
        self.result = EvalCellResult()
        self.bridge = bridge
        self.tool_requests: set[int] = set()
        self._stdout_parts: List[str] = []
        self._stderr_parts: List[str] = []

    def append_stdout(self, text: str) -> None:
        if text:
            self._stdout_parts.append(text)

    def append_stderr(self, text: str) -> None:
        if text:
            self._stderr_parts.append(text)

    def finish_output(self) -> None:
        """Join streamed frames once; ``result.stdout += data`` was quadratic per frame."""
        self.result.stdout = "".join(self._stdout_parts)
        self.result.stderr = "".join(self._stderr_parts)

    def handle_frame(self, frame: Dict[str, Any]) -> None:
        frame_type = frame.get("type")
        result = self.result
        if frame_type == FRAME_STDOUT:
            self.append_stdout(str(frame.get("data") or ""))
        elif frame_type == FRAME_STDERR:
            self.append_stderr(str(frame.get("data") or ""))
        elif frame_type == FRAME_DISPLAY:
            bundle = frame.get("bundle")
            if isinstance(bundle, dict):
                result.displays.append(bundle)
        elif frame_type == FRAME_RESULT:
            bundle = frame.get("bundle")
            if isinstance(bundle, dict):
                result.result_bundle = bundle
        elif frame_type == FRAME_STATUS:
            event = frame.get("event")
            if isinstance(event, dict):
                result.statuses.append(event)
        elif frame_type == FRAME_ERROR:
            traceback = frame.get("traceback")
            result.error = KernelErrorInfo(
                ename=str(frame.get("ename") or "Error"),
                evalue=str(frame.get("evalue") or ""),
                traceback=[str(line) for line in traceback] if isinstance(traceback, list) else [],
            )
        elif frame_type == FRAME_DONE:
            result.status = str(frame.get("status") or "error")
            self.done.set()
        # "started" frames need no handling.


class BaseKernel:
    """One kernel subprocess speaking the NDJSON cell protocol."""

    def __init__(self, *, language: str, cwd: str, env: Dict[str, str], sandbox: Any = None) -> None:
        self.language = language
        self.cwd = cwd
        self.env = env
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._sandbox_process: Optional[SandboxEvalProcess] = None
        self.sandbox: Any = sandbox
        self._reader_task: Optional[asyncio.Task] = None
        self._stderr_task: Optional[asyncio.Task] = None
        self._stderr_tail: List[str] = []
        self._current: Optional[_Execution] = None
        self._msg_id = 0
        self._alive = False
        # Guards against overlapping execute() calls; the manager serializes per
        # language, and a non-blocking check there turns re-entry into an error.
        self._exec_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()

    # -- subclass hooks -----------------------------------------------------

    def argv(self) -> List[str]:
        raise NotImplementedError

    def init_cells(self) -> List[str]:
        """Silent setup cells run once after spawn (prelude etc.)."""
        return []

    # -- lifecycle ----------------------------------------------------------

    @property
    def alive(self) -> bool:
        if self.sandbox is not None:
            return self._alive and self._sandbox_process is not None and self._sandbox_process.alive
        return self._alive and self._proc is not None and self._proc.returncode is None

    async def start(self) -> None:
        if self.alive:
            return
        await self.shutdown()
        self._stderr_tail.clear()
        if self.sandbox is not None:
            from kolega_code.sandbox.eval_process import SandboxEvalProcess

            self._sandbox_process = await SandboxEvalProcess.start(
                self.sandbox, self.argv(), cwd=self.cwd, env=self.env, frame_limit=FRAME_STREAM_LIMIT
            )
        else:
            self._proc = await asyncio.create_subprocess_exec(
                *self.argv(),
                cwd=self.cwd,
                env=self.env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=FRAME_STREAM_LIMIT,
            )
        self._alive = True
        self._reader_task = asyncio.create_task(self._reader_loop())
        self._stderr_task = asyncio.create_task(self._stderr_loop())
        try:
            for cell in self.init_cells():
                await asyncio.wait_for(self._run_silent(cell), timeout=STARTUP_TIMEOUT_S)
        except (Exception, asyncio.CancelledError):
            await self.shutdown()
            raise

    async def shutdown(self, timeout: float = SHUTDOWN_GRACE_S) -> None:
        self._alive = False
        current = self._current
        if current is not None and current.bridge is not None:
            current.bridge.cancel_in_flight()
        sandbox_process = self._sandbox_process
        if sandbox_process is not None:
            try:
                await sandbox_process.close()
            finally:
                self._sandbox_process = None
                await self._finish_shutdown()
            return
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(encode_frame({"type": "exit"}))
                    proc.stdin.close()
                    await asyncio.wait_for(proc.stdin.wait_closed(), timeout=timeout)
            except (BrokenPipeError, ConnectionError, RuntimeError, asyncio.TimeoutError):
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                self._kill_proc(proc)
                try:
                    await asyncio.wait_for(proc.wait(), timeout=timeout)
                except asyncio.TimeoutError:
                    pass
        await self._finish_shutdown()

    async def _finish_shutdown(self) -> None:
        tasks = tuple(task for task in (self._reader_task, self._stderr_task) if task is not None)
        for task in tasks:
            task.cancel()
        self._reader_task = None
        self._stderr_task = None
        current = self._current
        if current is not None and not current.done.is_set():
            current.result.status = "error"
            current.result.notes.append("kernel was shut down mid-cell")
            current.done.set()
        self._current = None
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _kill_proc(self, proc: asyncio.subprocess.Process) -> None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass

    # -- protocol I/O -------------------------------------------------------

    async def _reader_loop(self) -> None:
        if self._sandbox_process is not None:
            readline = self._sandbox_process.read_stdout_line
        else:
            assert self._proc is not None and self._proc.stdout is not None
            readline = self._proc.stdout.readline
        try:
            while True:
                line = await readline()
                if not line:
                    break
                try:
                    frame = parse_frame(line)
                except ProtocolError:
                    # C-level writes bypass the kernel's stream capture and land
                    # raw on fd 1; surface them as stdout rather than crashing.
                    current = self._current
                    if current is not None:
                        current.append_stdout(line.decode("utf-8", "replace"))
                    continue
                self._route_frame(frame)
        except (OSError, RuntimeError, asyncio.IncompleteReadError, ValueError) as exc:
            self._stderr_tail.append(str(exc))
        finally:
            self._alive = False
            current = self._current
            if current is not None and not current.done.is_set():
                current.result.status = "error"
                current.result.notes.append("kernel exited unexpectedly; its state was lost")
                if self._stderr_tail:
                    current.append_stderr("".join(self._stderr_tail[-20:]))
                current.done.set()

    async def _stderr_loop(self) -> None:
        sandbox_process = self._sandbox_process
        if sandbox_process is None:
            assert self._proc is not None and self._proc.stderr is not None
            stderr = self._proc.stderr
        try:
            while True:
                chunk = await sandbox_process.read_stderr() if sandbox_process is not None else await stderr.read(4096)
                if not chunk:
                    break
                self._stderr_tail.append(chunk.decode("utf-8", "replace"))
                del self._stderr_tail[:-50]
        except (OSError, RuntimeError, ValueError):
            pass

    def _route_frame(self, frame: Dict[str, Any]) -> None:
        current = self._current
        if current is None or current.done.is_set() or frame.get("id") != current.msg_id:
            return
        if frame["type"] == FRAME_TOOL_CALL:
            self._route_tool_call(current, frame)
            return
        current.handle_frame(frame)

    def _route_tool_call(self, execution: _Execution, frame: Dict[str, Any]) -> None:
        bridge = execution.bridge
        request_id = frame.get("request_id")
        name, args = frame.get("name"), frame.get("args")
        if (
            bridge is None
            or bridge.cancelled
            or frame.get("run") != execution.run_id
            or type(frame.get("id")) is not int
            or type(request_id) is not int
            or request_id <= 0
            or request_id in execution.tool_requests
            or not isinstance(name, str)
            or not name
            or not isinstance(args, dict)
        ):
            return
        if len(execution.tool_requests) >= _MAX_CELL_TOOL_CALLS or len(bridge.tasks) >= _MAX_PARALLEL_CELL_TOOL_CALLS:
            execution.result.status = "error"
            execution.result.notes.append("sandbox eval exceeded the tool callback limit; kernel state was lost")
            self._alive = False
            bridge.cancel_in_flight()
            execution.done.set()
            return
        execution.tool_requests.add(request_id)
        task = asyncio.create_task(self._respond_to_tool_call(execution, bridge, request_id, name, args))
        bridge.tasks.add(task)
        task.add_done_callback(bridge.tasks.discard)

    async def _respond_to_tool_call(
        self, execution: _Execution, bridge: BridgeRegistration, request_id: int, name: str, args: dict[str, Any]
    ) -> None:
        if execution.done.is_set() or bridge.cancelled:
            return
        reply = {"type": "tool_result", "id": execution.msg_id, "run": execution.run_id, "request_id": request_id}
        try:
            if name == LIST_TOOLS_OP:
                value = bridge.tool_lister() if bridge.tool_lister else []
            else:
                value = await bridge.tool_caller(name, args)
            data = encode_frame({**reply, "ok": True, "value": value})
            if len(data) > FRAME_STREAM_LIMIT:
                raise ToolError("tool result is too large for the sandbox eval bridge")
        except Exception as exc:
            data = encode_frame({**reply, "ok": False, "error": (str(exc) or type(exc).__name__)[:4096]})
        async with self._write_lock:
            if self._current is execution and not execution.done.is_set() and not bridge.cancelled:
                try:
                    await self._send_frame(data)
                except KernelUnavailableError as exc:
                    execution.result.status = "error"
                    execution.result.notes.append(str(exc))
                    execution.done.set()

    async def _write_frame(self, frame: Dict[str, Any]) -> None:
        async with self._write_lock:
            await self._send_frame(encode_frame(frame))

    async def _send_frame(self, data: bytes) -> None:
        if self._sandbox_process is not None and self.alive:
            if len(data) > FRAME_STREAM_LIMIT:
                raise ToolError("sandbox eval input frame is too large")
            try:
                await self._sandbox_process.write(data)
            except Exception as exc:
                self._alive = False
                raise KernelUnavailableError(f"{self.language} sandbox kernel input failed: {exc}") from exc
            return
        if not self.alive or self._proc is None or self._proc.stdin is None:
            raise KernelUnavailableError(f"{self.language} kernel is not running")
        try:
            self._proc.stdin.write(data)
            await self._proc.stdin.drain()
        except (BrokenPipeError, ConnectionError, RuntimeError) as exc:
            self._alive = False
            raise KernelUnavailableError(f"{self.language} kernel pipe broke: {exc}") from exc

    # -- execution ----------------------------------------------------------

    async def _run_silent(self, code: str) -> None:
        execution = await self._begin_execution(code, run_id="", silent=True)
        await execution.done.wait()
        if execution.result.status != STATUS_OK:
            detail = ""
            if execution.result.error is not None:
                detail = f"{execution.result.error.ename}: {execution.result.error.evalue}"
            raise KernelUnavailableError(f"{self.language} kernel init failed: {detail or 'unknown error'}")

    async def _begin_execution(
        self, code: str, *, run_id: str, silent: bool, bridge: Optional[BridgeRegistration] = None
    ) -> _Execution:
        self._msg_id += 1
        execution = _Execution(self._msg_id, run_id, bridge)
        self._current = execution
        await self._write_frame(
            {
                "type": "exec",
                "id": execution.msg_id,
                "run": run_id,
                "code": code,
                "cwd": self.cwd,
                "silent": silent,
            }
        )
        return execution

    async def execute(
        self, code: str, *, run_id: str, timeout: Optional[float], bridge: Optional[BridgeRegistration] = None
    ) -> EvalCellResult:
        """Run one cell, interrupting on timeout/cancellation."""
        if self._exec_lock.locked():
            raise ToolError(f"{self.language} kernel is busy with another cell")
        async with self._exec_lock:
            if not self.alive:
                raise KernelUnavailableError(f"{self.language} kernel is not running")
            execution: Optional[_Execution] = None
            try:
                execution = await self._begin_execution(code, run_id=run_id, silent=False, bridge=bridge)
                if timeout is not None and timeout > 0:
                    await asyncio.wait_for(execution.done.wait(), timeout=timeout)
                else:
                    await execution.done.wait()
            except asyncio.TimeoutError:
                assert execution is not None
                execution.result.interrupted = True
                note = await self._interrupt(execution)
                execution.result.status = "error"
                execution.result.notes.append(f"cell timed out after {timeout}s; {note}")
                return self._finish(execution)
            except asyncio.CancelledError:
                if self._current is not None:
                    self._current.result.interrupted = True
                    await self._interrupt(self._current)
                raise
            finally:
                self._current = None
                if bridge is not None:
                    bridge.cancel_in_flight()
                    if bridge.tasks:
                        await asyncio.gather(*bridge.tasks, return_exceptions=True)
                if self.sandbox is not None and not self.alive:
                    await self.shutdown()
            return self._finish(execution)

    async def _interrupt(self, execution: _Execution) -> str:
        """SIGINT the cell; escalate to kill. Returns a human note."""
        if self.sandbox is not None:
            await self.shutdown()
            return "sandbox kernel was stopped and its state was lost"
        proc = self._proc
        if proc is None or proc.returncode is not None:
            return "kernel was already dead"
        if sys.platform == "win32":
            # No reliable per-process Ctrl-C for detached children here.
            self._kill_proc(proc)
        else:
            try:
                proc.send_signal(signal.SIGINT)
            except ProcessLookupError:
                return "kernel was already dead"
        try:
            await asyncio.wait_for(execution.done.wait(), timeout=INTERRUPT_GRACE_S)
            return "interrupted (KeyboardInterrupt)"
        except asyncio.TimeoutError:
            self._kill_proc(proc)
            try:
                await asyncio.wait_for(execution.done.wait(), timeout=SHUTDOWN_GRACE_S)
            except asyncio.TimeoutError:
                pass
            return "cell did not interrupt; the kernel was killed and its state was lost"

    def _finish(self, execution: _Execution) -> EvalCellResult:
        execution.finish_output()
        return execution.result


class SandboxKernel(BaseKernel):
    def __init__(self, *, sandbox: Any, language: str, cwd: str, argv: List[str], init_cells: List[str]) -> None:
        env = {"KOLEGA_EVAL_TOOL_TRANSPORT": "stdio"}
        if language == "py":
            env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        super().__init__(language=language, cwd=cwd, env=env, sandbox=sandbox)
        self._argv = argv
        self._init_cells = init_cells

    def argv(self) -> List[str]:
        return self._argv

    def init_cells(self) -> List[str]:
        return self._init_cells


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------


def _cfg_str(config: object, name: str, default: Optional[str] = None) -> Optional[str]:
    """Read a string AgentConfig field, tolerating Mock configs in tests."""
    value = getattr(config, name, default)
    return value if isinstance(value, str) and value.strip() else default


def _cfg_str_list(config: object, name: str) -> List[str]:
    value = getattr(config, name, None)
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if isinstance(item, str)]
    return []


def serialize_tool_result(result: Any) -> Dict[str, Any]:
    """Flatten an agent ToolResult into the JSON value returned to kernels."""
    content = getattr(result, "content", "")
    texts: List[str] = []
    images: List[Dict[str, str]] = []
    if isinstance(content, str):
        texts.append(content)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, TextBlock):
                texts.append(block.text)
            elif isinstance(block, ImageBlock):
                images.append({"mime_type": block.media_type, "data": block.data})
            elif hasattr(block, "to_markdown"):
                texts.append(str(block.to_markdown()))
            else:
                texts.append(str(block))
    else:
        texts.append(str(content))
    value: Dict[str, Any] = {"text": "\n".join(texts)}
    if images:
        value["images"] = images
    if getattr(result, "is_error", False):
        raise ToolError(value["text"] or "tool call failed")
    return value


class EvalKernelManager:
    """Owns the session's kernels (one per language) and bridge registrations."""

    _registry: ClassVar[Dict[tuple, "EvalKernelManager"]] = {}

    @staticmethod
    def _key(workspace_id: str, thread_id: str, sandbox: Any, sandbox_cwd: Optional[str]) -> tuple:
        if sandbox is None:
            return workspace_id, thread_id
        return workspace_id, thread_id, id(sandbox), sandbox_cwd

    @classmethod
    def find_thread(
        cls, workspace_id: str, thread_id: str, sandbox: Any = None, sandbox_cwd: Optional[str] = None
    ) -> Optional["EvalKernelManager"]:
        return cls._registry.get(cls._key(workspace_id, thread_id, sandbox, sandbox_cwd))

    @classmethod
    def for_thread(
        cls,
        *,
        workspace_id: str,
        thread_id: str,
        project_path: Path,
        config: object,
        scratchpad_dir: Optional[Path] = None,
        sandbox: Any = None,
        sandbox_cwd: Optional[str] = None,
    ) -> "EvalKernelManager":
        """Shared manager for an agent session; sub-agents join the same one."""
        key = cls._key(workspace_id, thread_id, sandbox, sandbox_cwd)
        manager = cls._registry.get(key)
        if manager is None or manager._shutdown:
            manager = cls(
                workspace_id=workspace_id,
                thread_id=thread_id,
                project_path=project_path,
                config=config,
                scratchpad_dir=scratchpad_dir,
                sandbox=sandbox,
                sandbox_cwd=sandbox_cwd,
            )
            cls._registry[key] = manager
        return manager

    def __init__(
        self,
        *,
        workspace_id: str,
        thread_id: str,
        project_path: Path,
        config: object,
        scratchpad_dir: Optional[Path] = None,
        sandbox: Any = None,
        sandbox_cwd: Optional[str] = None,
    ) -> None:
        self.workspace_id = workspace_id
        self.thread_id = thread_id
        self.project_path = Path(project_path)
        self.config = config
        self.scratchpad_dir = Path(scratchpad_dir) if scratchpad_dir else None
        self._sandbox: Any = sandbox
        self._sandbox_cwd = sandbox_cwd
        self._sandbox_runners: dict[str, str] = {}
        self._sandbox_runner_dirs: set[str] = set()
        self.session_id = uuid.uuid4().hex
        self._kernels: Dict[str, BaseKernel] = {}
        self._locks: Dict[str, asyncio.Lock] = {}
        self._env_manager: Optional[EvalEnvironmentManager] = None
        self._env_info: Optional[KernelEnvInfo] = None
        self._shutdown = False
        self._sandbox_cells: set[asyncio.Task[EvalCellResult]] = set()

    @property
    def is_shutdown(self) -> bool:
        return self._shutdown

    # -- kernels ------------------------------------------------------------

    def _kernel_child_env(self) -> Dict[str, str]:
        """Base env for kernel subprocesses, shared by the py and js kernels.

        KOLEGA_SCRATCHPAD matches the variable injected into terminal sessions,
        so eval cells and shell commands share one durable session location.
        """
        env = build_child_env()
        env["KOLEGA_EVAL_TOOL_TRANSPORT"] = "http"
        if self.scratchpad_dir is not None:
            env["KOLEGA_SCRATCHPAD"] = str(self.scratchpad_dir)
        return env

    def _env_manager_for_thread(self) -> EvalEnvironmentManager:
        if self._env_manager is None:
            env_path_raw = _cfg_str(self.config, "eval_env_path")
            self._env_manager = EvalEnvironmentManager(
                env_path=Path(env_path_raw).expanduser() if env_path_raw else None,
                extra_packages=_cfg_str_list(self.config, "eval_kernel_packages"),
                override_python=_cfg_str(self.config, "eval_python_path"),
                legacy_python_version=_cfg_str(self.config, "eval_python_version"),
            )
        return self._env_manager

    async def _ensure_env(self) -> KernelEnvInfo:
        if self._env_info is None:
            try:
                info = await self._env_manager_for_thread().ensure()
            except EvalEnvironmentError as exc:
                raise KernelUnavailableError(str(exc)) from exc
            if info.provisioned_now:
                # The one-time setup note belongs only to the kernel start that
                # actually provisioned; later starts must reuse the env quietly.
                self._env_info = replace(info, provisioned_now=False, note=None)
                return info
            self._env_info = info
        return self._env_info

    async def _start_python_kernel(self) -> Tuple[BaseKernel, List[str]]:
        from .py_kernel import PythonKernel

        env_info = await self._ensure_env()
        bridge = await ToolBridge.ensure()
        kernel_env = self._kernel_child_env()
        kernel_env.update(
            {
                "KOLEGA_TOOL_BRIDGE_URL": bridge.url,
                "KOLEGA_TOOL_BRIDGE_TOKEN": bridge.token,
                "KOLEGA_TOOL_BRIDGE_SESSION": self.session_id,
                "KOLEGA_EVAL_ENV_PATH": str(env_info.env_path or ""),
                "KOLEGA_EVAL_BUNDLE": ",".join(env_info.bundle),
                "KOLEGA_EVAL_PIP_INSTALL_CMD": json.dumps(env_info.pip_install_cmd),
                "PYTHONUNBUFFERED": "1",
                "PYTHONIOENCODING": "utf-8",
            }
        )
        kernel = PythonKernel(
            cwd=str(self.project_path),
            env=kernel_env,
            python_path=env_info.python,
            state_dir=default_state_dir(),
        )
        await kernel.start()
        notes = [env_info.note] if env_info.note else []
        return kernel, notes

    async def _start_js_kernel(self) -> Tuple[BaseKernel, List[str]]:
        from .js_kernel import JsKernel, probe_js_runtime

        runtime = probe_js_runtime(self.config)
        if runtime is None:
            raise KernelUnavailableError(
                "JavaScript kernel unavailable: neither 'bun' nor 'node' (>= 18) was found on PATH. "
                "Install Bun (https://bun.sh) or Node.js, or use language='py'."
            )
        bridge = await ToolBridge.ensure()
        js_home = default_state_dir() / "eval-js"
        js_home.mkdir(parents=True, exist_ok=True)
        package_json = js_home / "package.json"
        if not package_json.exists():
            package_json.write_text("{}\n", encoding="utf-8")
        kernel_env = self._kernel_child_env()
        npm_cmd = runtime.npm_install_cmd(js_home)
        kernel_env.update(
            {
                "KOLEGA_TOOL_BRIDGE_URL": bridge.url,
                "KOLEGA_TOOL_BRIDGE_TOKEN": bridge.token,
                "KOLEGA_TOOL_BRIDGE_SESSION": self.session_id,
                "KOLEGA_EVAL_JS_HOME": str(js_home),
                "KOLEGA_EVAL_NPM_INSTALL_CMD": json.dumps(npm_cmd),
                "NODE_PATH": str(js_home / "node_modules"),
            }
        )
        kernel = JsKernel(
            cwd=str(self.project_path),
            env=kernel_env,
            runtime=runtime,
            state_dir=default_state_dir(),
        )
        await kernel.start()
        return kernel, [f"JavaScript kernel running on {runtime.name} ({runtime.path})."]

    async def _get_or_start_kernel(self, language: str) -> Tuple[BaseKernel, List[str]]:
        kernel = self._kernels.get(language)
        if kernel is not None and kernel.alive:
            return kernel, []
        restarted = kernel is not None
        if kernel is not None:
            await kernel.shutdown()
            self._kernels.pop(language, None)
        if self._sandbox is not None:
            kernel, notes = await self._start_sandbox_kernel(language)
        elif language == "py":
            kernel, notes = await self._start_python_kernel()
        elif language == "js":
            kernel, notes = await self._start_js_kernel()
        else:
            raise ToolError(f"unsupported eval language {language!r}; use 'py' or 'js'")
        self._kernels[language] = kernel
        if restarted:
            notes = list(notes) + ["The previous kernel died; restarted with fresh state."]
        return kernel, notes

    async def _start_sandbox_kernel(self, language: str) -> Tuple[BaseKernel, List[str]]:
        from kolega_code.sandbox.eval_process import prepare_sandbox_runner

        cwd = self._sandbox_cwd
        if cwd is None:
            raise KernelUnavailableError("sandbox eval requires a sandbox workspace path")
        if language == "py":
            from .py_kernel import python_init_cells

            required = "Python 3.11+ (`python3`)"
            probe = """python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))'"""
            init = python_init_cells(cwd)
        elif language == "js":
            required = "Bun or Node.js 18+"
            probe = (
                """if bun --version >/dev/null 2>&1; then printf bun; """
                """elif node -e 'process.exit(+process.versions.node.split(".")[0] < 18)' """
                """ >/dev/null 2>&1; then printf node; else exit 1; fi"""
            )
            init = [files("kolega_code.agent.eval").joinpath("prelude.js").read_text(encoding="utf-8")]
        else:
            raise ToolError(f"unsupported eval language {language!r}; use 'py' or 'js'")

        try:
            runtime = await self._sandbox.commands.run(probe, cwd=cwd, timeout=10, request_timeout=10)
            if runtime.exit_code != 0:
                raise RuntimeError(f"runtime probe exited with status {runtime.exit_code}")
            if language == "py":
                executable = "python3"
            else:
                executable = runtime.stdout.strip()
                if executable not in {"bun", "node"}:
                    raise RuntimeError("unexpected runtime probe result")
        except Exception as exc:
            raise KernelUnavailableError(
                f"Sandbox {language} eval requires {required} on the sandbox PATH. "
                "Check the runtime and workspace in the sandbox or use exec_command."
            ) from exc

        filename = f"runner.{language}"
        try:
            runner = self._sandbox_runners.get(language)
            if runner is None:
                directory = self._sandbox_runner_directory(language)
                if directory not in self._sandbox_runner_dirs:
                    await self._sandbox.commands.run(
                        f"mkdir -m 700 -- {shlex.quote(directory)}", timeout=5, request_timeout=5
                    )
                    self._sandbox_runner_dirs.add(directory)
                runner = await prepare_sandbox_runner(
                    self._sandbox,
                    filename=filename,
                    source=files("kolega_code.agent.eval").joinpath(filename).read_text(encoding="utf-8"),
                    directory=directory,
                )
                self._sandbox_runners[language] = runner
            argv = [executable, "-u", runner] if language == "py" else [executable, runner]
            kernel = SandboxKernel(sandbox=self._sandbox, language=language, cwd=cwd, argv=argv, init_cells=init)
            await kernel.start()
        except Exception as exc:
            raise KernelUnavailableError(
                f"Could not start the {language} kernel inside the sandbox: {exc}. Use exec_command instead."
            ) from exc
        return kernel, []

    def _sandbox_runner_directory(self, language: str) -> str:
        return f"/tmp/kolega-eval-{self.session_id}-{language}"

    async def _stop_kernel(self, language: str) -> None:
        kernel = self._kernels.pop(language, None)
        if kernel is not None:
            await kernel.shutdown()

    # -- bridge -------------------------------------------------------------

    def _make_tool_caller(self, agent: object) -> Callable[[str, Any], Coroutine[Any, Any, Any]]:
        async def call(name: str, args: Any) -> Any:
            if not isinstance(args, dict):
                raise ToolError(f"tool {name!r} via the eval bridge needs an object of arguments")
            if self._sandbox is not None and name not in _SANDBOX_CALLBACK_TOOLS:
                raise ToolError(f"tool {name!r} is not available from sandbox eval")
            if name == "eval":
                language = str(args.get("language") or "")
                if language in self._locks and self._locks[language].locked():
                    raise ToolError(
                        f"the {language} kernel is busy running this cell; call eval with another "
                        "language or run it after this cell finishes"
                    )
            tool_call = ToolCall(id=f"eval-{uuid.uuid4().hex}", name=name, input=args)
            result = await agent.execute_single_tool(tool_call)  # type: ignore[attr-defined]
            return serialize_tool_result(result)

        return call

    def _make_tool_lister(self, agent: object) -> Callable[[], List[Dict[str, str]]]:
        def list_tools() -> List[Dict[str, str]]:
            collection = getattr(agent, "tool_collection", None)
            if collection is None:
                return []
            tools: List[Dict[str, str]] = []
            for definition in collection.get_tool_list():
                if self._sandbox is not None and definition.name not in _SANDBOX_CALLBACK_TOOLS:
                    continue
                summary = (definition.description or "").strip().splitlines()
                tools.append({"name": definition.name, "summary": summary[0] if summary else ""})
            return tools

        return list_tools

    # -- public API ---------------------------------------------------------

    async def execute(
        self,
        *,
        language: str,
        code: str,
        agent: object,
        timeout: Optional[float],
        reset: bool = False,
    ) -> EvalCellResult:
        """Run one cell on the session's kernel for ``language``."""
        if self._shutdown:
            raise ToolError("the eval kernel manager for this session has been shut down")
        if self._sandbox is None:
            return await self._execute(language, code, agent, timeout, reset)
        task = asyncio.create_task(self._execute(language, code, agent, timeout, reset))
        self._sandbox_cells.add(task)
        try:
            return await task
        finally:
            self._sandbox_cells.discard(task)

    async def _execute(
        self, language: str, code: str, agent: object, timeout: Optional[float], reset: bool
    ) -> EvalCellResult:
        lock = self._locks.setdefault(language, asyncio.Lock())
        if lock.locked():
            raise ToolError(
                f"the {language} kernel is busy with another cell. Wait for it to finish, "
                "or pass reset=true to restart it."
            )
        async with lock:
            if reset:
                await self._stop_kernel(language)
            kernel, notes = await self._get_or_start_kernel(language)
            run_id = uuid.uuid4().hex
            registration = BridgeRegistration(
                tool_caller=self._make_tool_caller(agent),
                tool_lister=self._make_tool_lister(agent),
            )
            if self._sandbox is not None:
                result = await kernel.execute(code, run_id=run_id, timeout=timeout, bridge=registration)
                result.notes = notes + result.notes
                return result
            bridge = await ToolBridge.ensure()
            unregister = bridge.register(self.session_id, run_id, registration)
            try:
                try:
                    result = await kernel.execute(code, run_id=run_id, timeout=timeout)
                except KernelUnavailableError:
                    # Kernel died between liveness check and write; retry once on
                    # a fresh kernel so a crash does not fail the user's cell.
                    await self._stop_kernel(language)
                    kernel, notes = await self._get_or_start_kernel(language)
                    notes = list(notes) + ["The kernel died at cell start; retried on a fresh kernel (state lost)."]
                    result = await kernel.execute(code, run_id=run_id, timeout=timeout)
            finally:
                unregister()
            result.notes = notes + result.notes
            return result

    async def shutdown(self) -> None:
        """Shut down every kernel and unregister the manager (owner only)."""
        if self._shutdown:
            return
        self._shutdown = True
        key = self._key(self.workspace_id, self.thread_id, self._sandbox, self._sandbox_cwd)
        try:
            cells = tuple(self._sandbox_cells)
            for cell in cells:
                cell.cancel()
            if cells:
                await asyncio.gather(*cells, return_exceptions=True)
            try:
                results = await asyncio.gather(
                    *(self._stop_kernel(language) for language in list(self._kernels)),
                    return_exceptions=True,
                )
            finally:
                if self._sandbox_runner_dirs:
                    directories = shlex.join(sorted(self._sandbox_runner_dirs))
                    await self._sandbox.commands.run(f"rm -rf -- {directories}", timeout=5, request_timeout=5)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        finally:
            if EvalKernelManager._registry.get(key) is self:
                del EvalKernelManager._registry[key]
