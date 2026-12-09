from __future__ import annotations

import asyncio
import shlex
from collections import deque
from collections.abc import Coroutine
from pathlib import PurePosixPath
from typing import Any, TypeVar

# Mirror eval.protocol.FRAME_STREAM_LIMIT without importing the eval package.
_DEFAULT_FRAME_LIMIT = 16 * 1024 * 1024
_QUEUE_ITEMS = 256
_STDERR_BYTES = 256 * 1024
_START_REQUEST_TIMEOUT = 20.0
_START_TIMEOUT = 30.0
_DRAIN_TIMEOUT = 5.0

_T = TypeVar("_T")
_tasks: set[asyncio.Task[Any]] = set()


def _task(coro: Coroutine[Any, Any, _T]) -> asyncio.Task[_T]:
    task = asyncio.create_task(coro)
    _tasks.add(task)
    task.add_done_callback(_forget_task)
    return task


def _forget_task(task: asyncio.Task[Any]) -> None:
    _tasks.discard(task)
    if not task.cancelled():
        task.exception()


async def _settled(task: asyncio.Task[Any], timeout: float) -> bool:
    done, _ = await asyncio.wait((task,), timeout=timeout)
    return bool(done)


async def _cleanup_rpc(coro: Coroutine[Any, Any, Any]) -> bool:
    task = _task(coro)
    if not await _settled(task, _DRAIN_TIMEOUT):
        task.cancel()
        return False
    return not task.cancelled() and task.exception() is None


class _Output:
    def __init__(self, byte_limit: int) -> None:
        self._byte_limit: int = byte_limit
        self._items: deque[bytes] = deque()
        self._size: int = 0
        self._ready: asyncio.Event = asyncio.Event()
        self._finished: bool = False

    def feed(self, data: bytes) -> bool:
        if len(self._items) >= _QUEUE_ITEMS or self._size + len(data) > self._byte_limit:
            return False
        self._items.append(data)
        self._size += len(data)
        self._ready.set()
        return True

    def finish(self, *, discard: bool = False) -> None:
        if discard:
            self._items.clear()
            self._size = 0
        self._finished = True
        self._ready.set()

    async def read(self) -> bytes:
        while not self._items:
            if self._finished:
                return b""
            self._ready.clear()
            await self._ready.wait()
        data = self._items.popleft()
        self._size -= len(data)
        return data


class SandboxEvalProcess:
    def __init__(self, commands: Any, frame_limit: int) -> None:
        self._commands: Any = commands
        self._frame_limit: int = frame_limit
        self._stdout: _Output = _Output(2 * (frame_limit + 1))
        self._stderr: _Output = _Output(_STDERR_BYTES)
        self._partial: bytearray = bytearray()
        self._write_lock: asyncio.Lock = asyncio.Lock()
        self._handle: Any = None
        self._wait_task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._closing: bool = False
        self._exited: bool = False
        self._failure: tuple[type[Exception], str] | None = None

    @classmethod
    async def start(
        cls,
        sandbox: Any,
        argv: list[str],
        *,
        cwd: str,
        env: dict[str, str],
        frame_limit: int = _DEFAULT_FRAME_LIMIT,
    ) -> SandboxEvalProcess:
        if not argv or not argv[0] or any("\0" in arg for arg in argv):
            raise ValueError("expected a nonempty sandbox command argv without NUL bytes")
        if frame_limit <= 0:
            raise ValueError("sandbox stdout frame limit must be positive")

        process = cls(sandbox.commands, frame_limit)
        # The launcher owns any handle returned after the caller leaves.
        launch = _task(process._launch(f"exec -- {shlex.join(argv)}", cwd, dict(env)))
        try:
            if not await _settled(launch, _START_TIMEOUT):
                raise TimeoutError("sandbox eval process did not start in time")
            launch.result()
        except asyncio.CancelledError:
            process._begin_close()
            loop = asyncio.get_running_loop()
            deadline = loop.time() + _DRAIN_TIMEOUT
            await _settled(launch, _DRAIN_TIMEOUT)
            if process._close_task is not None:
                await _settled(process._close_task, max(0.0, deadline - loop.time()))
            raise
        except Exception:
            process._begin_close()
            raise
        return process

    async def _launch(self, command: str, cwd: str, env: dict[str, str]) -> None:
        handle = await self._commands.run(
            command,
            background=True,
            stdin=True,
            cwd=cwd,
            envs=env,
            on_stdout=self._on_stdout,
            on_stderr=self._on_stderr,
            timeout=0,
            request_timeout=_START_REQUEST_TIMEOUT,
            retain_output=False,
        )
        self._handle = handle
        self._wait_task = _task(self._watch_exit(handle))
        if self._closing:
            self._begin_close()

    @property
    def alive(self) -> bool:
        return self._handle is not None and not self._closing and not self._exit_confirmed(self._handle)

    def _exit_confirmed(self, handle: Any) -> bool:
        return self._exited or getattr(handle, "exit_code", None) is not None

    def _fail(self, error: type[Exception], message: str) -> None:
        self._failure = (error, message)
        self._begin_close()

    def _on_stdout(self, chunk: str | bytes) -> None:
        if self._closing or self._exited or not chunk:
            return
        start = 0
        while start < len(chunk):
            remaining = self._frame_limit - len(self._partial)
            scan_end = start + remaining + 1
            newline = (
                chunk.find("\n", start, scan_end) if isinstance(chunk, str) else chunk.find(b"\n", start, scan_end)
            )
            end = len(chunk) if newline < 0 else newline + 1
            delimiter = int(newline >= 0)
            if end - start - delimiter > remaining:
                self._fail(ValueError, f"sandbox eval stdout line exceeds {self._frame_limit} bytes")
                return
            piece = chunk[start:end]
            data = piece.encode("utf-8", "replace") if isinstance(piece, str) else piece
            if len(data) - delimiter > remaining:
                self._fail(ValueError, f"sandbox eval stdout line exceeds {self._frame_limit} bytes")
                return
            if newline < 0:
                self._partial.extend(data)
                return
            if self._partial:
                self._partial.extend(data)
                data = bytes(self._partial)
                self._partial.clear()
            if not self._stdout.feed(data):
                self._fail(BufferError, "sandbox eval stdout exceeded its buffer limit")
                return
            start = end

    def _on_stderr(self, chunk: str | bytes) -> None:
        if self._closing or self._exited or not chunk:
            return
        if len(chunk) > _STDERR_BYTES or not self._stderr.feed(
            chunk.encode("utf-8", "replace") if isinstance(chunk, str) else chunk
        ):
            self._fail(BufferError, "sandbox eval stderr exceeded its buffer limit")

    async def _watch_exit(self, handle: Any) -> None:
        try:
            await handle.wait()
        except asyncio.CancelledError:
            if not self._closing:
                self._fail(ConnectionError, "sandbox eval command stream was cancelled")
            raise
        except Exception:
            # SDK wait() also raises on normal, nonzero process exit.
            if not self._exit_confirmed(handle):
                if not self._closing:
                    self._fail(ConnectionError, "sandbox eval command stream ended without a process exit")
                return
        self._exited = True
        if self._closing:
            return
        if self._partial:
            if not self._stdout.feed(bytes(self._partial)):
                self._fail(BufferError, "sandbox eval stdout exceeded its buffer limit")
                return
            self._partial.clear()
        self._stdout.finish()
        self._stderr.finish()

    async def read_stdout_line(self) -> bytes:
        data = await self._stdout.read()
        if self._failure is not None:
            error, message = self._failure
            raise error(message)
        return data

    async def read_stderr(self) -> bytes:
        return await self._stderr.read()

    async def write(self, data: bytes) -> None:
        async with self._write_lock:
            if not self.alive:
                raise BrokenPipeError("sandbox eval process is not running")
            if data:
                await self._commands.send_stdin(self._handle.pid, data, request_timeout=_DRAIN_TIMEOUT)

    def _begin_close(self) -> None:
        self._closing = True
        self._stdout.finish(discard=True)
        self._stderr.finish(discard=True)
        self._partial.clear()
        if self._wait_task is not None and self._close_task is None:
            self._close_task = _task(self._shutdown(self._handle, self._wait_task))
            self._handle = None

    async def _shutdown(self, handle: Any, waiter: asyncio.Task[None]) -> None:
        killed_or_gone = self._exit_confirmed(handle) or await _cleanup_rpc(handle.kill())
        await _settled(waiter, _DRAIN_TIMEOUT)
        # Cancelling wait() alone doesn't close the SDK's event generator.
        disconnect = getattr(handle, "disconnect", None)
        disconnected = disconnect is None or await _cleanup_rpc(disconnect())
        if not waiter.done():
            waiter.cancel()
        if not disconnected:
            raise ConnectionError("could not disconnect sandbox eval command stream")
        if not killed_or_gone and not self._exit_confirmed(handle):
            raise ConnectionError("could not confirm sandbox eval process termination")

    async def close(self) -> None:
        self._begin_close()
        if self._close_task is not None:
            await asyncio.shield(self._close_task)


async def prepare_sandbox_runner(sandbox: Any, *, filename: str, source: str, directory: str) -> str:
    """Upload to a caller-provisioned private sandbox directory, overwriting the named file."""
    root = PurePosixPath(directory)
    if not root.is_absolute() or ".." in root.parts or "\0" in directory:
        raise ValueError("runner directory must be an absolute sandbox path without parent traversal or NUL bytes")
    if filename in ("", ".", "..") or "/" in filename or "\0" in filename:
        raise ValueError("runner filename must be a single sandbox path component")
    path = str(root / filename)
    await sandbox.files.write(path, source)
    return path
