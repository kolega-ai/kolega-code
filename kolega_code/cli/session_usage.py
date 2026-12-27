"""Durable request facts and a deduplicated, all-epochs lifetime usage fold."""

from __future__ import annotations

import asyncio
import copy
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from decimal import Decimal, InvalidOperation, localcontext
import logging
from dataclasses import dataclass
from typing import Any, Callable, Generator, Iterable, Literal, Optional, TypeVar
import uuid

from kolega_code.llm.ledger import SettledRequest, UsageLedger

from .session_journal import SessionEvent, SessionJournal, SessionRecorder

logger = logging.getLogger(__name__)

LLM_MESSAGE_EVENT = "llm.message"
LLM_REQUEST_FAILED_EVENT = "llm.request_failed"
LLM_RUN_STARTED_EVENT = "llm.run_started"
LLM_REQUEST_STARTED_EVENT = "llm.request_started"
LLM_REQUEST_SETTLED_EVENT = "llm.request_settled"
LLM_USAGE_OBSERVED_EVENT = "llm.usage_observed"
LLM_RUN_FINISHED_EVENT = "llm.run_finished"

_CLOSE_TIMEOUT_SECONDS = 10.0

_TOKEN_SUM_FIELDS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cache_read_input_tokens",
    "cache_write_input_tokens",
    "reasoning_output_tokens",
)
_OUTCOMES: dict[str, str] = {
    "responded": "responses",
    "failed": "failed",
    "cancelled": "failed",
    "open": "open",
    "abandoned": "abandoned",
}


CloseStatus = Literal["pending", "committed", "not_committed", "unknown"]
_T = TypeVar("_T")


async def _wait_for_owned(future: asyncio.Future[_T]) -> _T:
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            continue
    return future.result()


async def _run_owned_io(function: Callable[..., _T], /, *args: Any, **kwargs: Any) -> _T:
    # Executor futures survive runner-wide Task cancellation, unlike to_thread Tasks.
    context = copy_context()

    def run() -> _T:
        return context.run(function, *args, **kwargs)

    future = asyncio.get_running_loop().run_in_executor(None, run)
    return await _wait_for_owned(future)


@dataclass(frozen=True, slots=True)
class UsageCloseResult:
    """A settled append receipt, independently of observed I/O diagnostics."""

    status: CloseStatus
    io_errors: int = 0

    @property
    def committed(self) -> bool:
        return self.status == "committed"


@dataclass(frozen=True, slots=True)
class _PendingEvent:
    kind: str
    recorder: SessionRecorder
    turn_id: Optional[str]
    epoch_id: str
    payload: dict[str, Any]
    message_dict: Optional[dict[str, Any]] = None
    receipt: Optional[asyncio.Future[CloseStatus]] = None


@dataclass(frozen=True, slots=True)
class _UsageEventScope:
    recorder: SessionRecorder
    turn_id: Optional[str]


@dataclass(frozen=True, slots=True)
class _RequestOwner:
    recorder: SessionRecorder
    turn_id: Optional[str]
    epoch_id: str


_usage_event_scope: ContextVar[Optional[_UsageEventScope]] = ContextVar("session_usage_scope", default=None)


def current_session_usage_scope() -> Optional[_UsageEventScope]:
    """Return the task-local journaling override for usage events, if any."""
    return _usage_event_scope.get()


@contextmanager
def session_usage_scope(recorder: SessionRecorder, *, turn_id: Optional[str] = None) -> Generator[None]:
    """Override usage-event ownership for work running in this task tree.

    ``turn_id`` defaults to the current scope's captured turn when nested, so a
    background child can preserve the parent's launch turn while narrower child
    scopes replace only the owning agent stamp.
    """
    previous = _usage_event_scope.get()
    resolved_turn_id = turn_id if turn_id is not None else (previous.turn_id if previous is not None else None)
    token = _usage_event_scope.set(_UsageEventScope(recorder=recorder, turn_id=resolved_turn_id))
    try:
        yield
    finally:
        try:
            _usage_event_scope.reset(token)
        except ValueError:
            _usage_event_scope.set(previous)


class SessionUsageSink:
    """Ledger observer that journals settled LLM requests off the event loop.

    Notification is synchronous on the event loop and does only cheap work: a
    ``message.to_dict()`` snapshot (the agent mutates the Message object after
    settlement) plus a queue put. A single drainer task performs the blocking
    journal writes in the executor in FIFO order, so journal order
    matches settlement order and the journal's lock serializes us against the
    session recorder.

    An optional frontend owner defers cancellation-triggered closure until it
    finishes. Explicit close remains its producer-settled authorization.
    """

    def __init__(
        self,
        journal: SessionJournal,
        recorder: SessionRecorder,
        ledger: UsageLedger,
        *,
        mode: str,
        run_metadata: Optional[dict[str, Any]] = None,
        owner_task: Optional[asyncio.Task[Any]] = None,
    ) -> None:
        self._journal = journal
        self._recorder = recorder
        self._ledger = ledger
        self._mode = mode
        self._run_metadata = run_metadata
        self._queue: asyncio.Queue[Optional[_PendingEvent]] = asyncio.Queue()
        self._drainer: Optional[asyncio.Task[None]] = None
        self._start_task: Optional[asyncio.Task[None]] = None
        self._start_ready: Optional[asyncio.Future[None]] = None
        self._close_started: Optional[asyncio.Future[None]] = None
        self._owner_task = owner_task
        self._owner_close_requested = False
        self._closed = False
        self._sink_id = uuid.uuid4().hex
        self._close_task: Optional[asyncio.Task[UsageCloseResult]] = None
        self._close_result: Optional[UsageCloseResult] = None
        self._stop_queued = False
        self._io_errors = 0
        self._requests: dict[tuple[str, str], dict[str, Any]] = {}
        self._owners: dict[tuple[str, str], _RequestOwner] = {}
        self._revisions: dict[tuple[str, str], int] = {}
        self._evidence: dict[tuple[str, str], dict[str, Any]] = {}
        self._settled: set[tuple[str, str]] = set()
        self._flush_timeouts = 0

    async def start(self) -> None:
        """Write the accounting-start marker and begin draining.

        The marker is written synchronously (awaited) so it lands before any
        turn this run can journal — coverage boundaries are exact. A marker
        failure is counted but does not prevent attaching: missing coverage
        only ever under-reports, never fabricates.
        """
        if self._closed:
            return
        if self._start_task is None:
            self._start_ready = asyncio.get_running_loop().create_future()
            self._close_started = asyncio.get_running_loop().create_future()
            self._start_task = asyncio.create_task(self._start())
            self._start_task.add_done_callback(self._mark_started)
        # A live owner must await startup, not its own deferred close.
        started = self._start_task if self._owner_task is None else self._start_ready
        assert started is not None
        await asyncio.shield(started)
        if self._start_task.done():
            self._start_task.result()

    def _mark_started(self, _task: Optional[asyncio.Future[None]] = None) -> None:
        # Cancelled startup owns finalization, so closers must not await its Task.
        if self._start_ready is not None and not self._start_ready.done():
            self._start_ready.set_result(None)

    async def _start(self) -> None:
        try:
            await _run_owned_io(
                self._journal.append,
                LLM_RUN_STARTED_EVENT,
                actor="system",
                payload={
                    **(self._run_metadata or {}),
                    "run_id": self._ledger.run_id,
                    "sink_id": self._sink_id,
                    "mode": self._mode,
                    "accounting_version": 2,
                },
            )
        except Exception:
            self._io_errors += 1
            self._ledger.note_persist_failure()
            logger.exception("Failed to write the usage accounting-start marker")
        self._drainer = asyncio.create_task(self._drain())
        self._mark_started()
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            self._request_implicit_close()
            assert self._close_started is not None
            await _wait_for_owned(self._close_started)
            await self.wait_closed()

    def on_begin(self, request: SettledRequest) -> None:
        if self._closed:
            return
        key = (request.run_id, request.request_id)
        if key in self._owners:
            return
        self._owners[key] = self._capture_owner()
        self._enqueue(LLM_REQUEST_STARTED_EVENT, request, self._base_payload(request))

    def on_response(self, settled: SettledRequest, message: Any) -> None:
        if self._closed or not self._settle(settled, "responded"):
            return
        if settled.origin is not None and settled.origin.kind == "history":
            return
        message_dict: Optional[dict[str, Any]] = None
        if message is not None:
            to_dict = getattr(message, "to_dict", None)
            if callable(to_dict):
                result = to_dict()
                if isinstance(result, dict):
                    message_dict = result
        self._enqueue(LLM_MESSAGE_EVENT, settled, self._base_payload(settled), message_dict)

    def on_failure(self, settled: SettledRequest) -> None:
        if self._closed or not self._settle(settled, "failed"):
            return
        payload = self._base_payload(settled)
        payload["error"] = settled.error or "unknown error"
        self._enqueue(LLM_REQUEST_FAILED_EVENT, settled, payload)

    def on_observation(self, request: SettledRequest) -> None:
        if self._closed:
            return
        key = (request.run_id, request.request_id)
        if key not in self._settled:
            return
        payload = self._base_payload(request)
        revision = _revision(payload)
        if revision <= self._revisions.get(key, -1):
            return
        self._revisions[key] = revision
        evidence = {name: payload.get(name) for name in ("usage", "observation", "cost")}
        if evidence == self._evidence.get(key):
            return
        self._evidence[key] = copy.deepcopy(evidence)
        self._enqueue(LLM_USAGE_OBSERVED_EVENT, request, payload)

    async def flush(self, *, timeout: float = _CLOSE_TIMEOUT_SECONDS) -> bool:
        if self._drainer is None:
            return self._queue.empty()
        try:
            await asyncio.wait_for(self._queue.join(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            self._flush_timeouts += 1
            self._ledger.note_persist_failure()
            return False

    @property
    def persistence_failures(self) -> int:
        return self._ledger.persist_failures

    @property
    def io_errors(self) -> int:
        return self._io_errors

    @property
    def close_result(self) -> Optional[UsageCloseResult]:
        return self._close_result

    def _close_after_owner(self, _task: asyncio.Task[Any]) -> None:
        self._begin_close()

    def _request_implicit_close(self) -> None:
        if self._close_task is not None:
            return
        if self._owner_task is None or self._owner_task.done():
            self._begin_close()
        elif not self._owner_close_requested:
            # The frontend must settle its producers before authorizing a close.
            self._owner_close_requested = True
            self._owner_task.add_done_callback(self._close_after_owner)

    def _begin_close(self) -> asyncio.Task[UsageCloseResult]:
        if self._close_task is None:
            self._closed = True
            self._close_result = UsageCloseResult("pending", self._io_errors)
            self._close_task = asyncio.create_task(self._finish_run())
            if self._close_started is not None and not self._close_started.done():
                self._close_started.set_result(None)
            if self._owner_close_requested and self._owner_task is not None:
                self._owner_task.remove_done_callback(self._close_after_owner)
        return self._close_task

    async def aclose(self, *, timeout: Optional[float] = _CLOSE_TIMEOUT_SECONDS) -> UsageCloseResult:
        """Bound a wait, never the writer. Repeated calls share one final append.

        A pending receipt does not permit ownership release or session rebind.
        Those callers must use ``wait_closed`` before releasing resources.
        """
        close_task = self._begin_close()
        if self._close_result is not None and self._close_result.status != "pending":
            return self._close_result
        try:
            return await asyncio.wait_for(asyncio.shield(close_task), timeout=timeout)
        except TimeoutError:
            if close_task.done():
                return close_task.result()
            self._close_result = UsageCloseResult("pending", self._io_errors)
            return self._close_result

    async def wait_closed(self) -> UsageCloseResult:
        """Cancellation-resistant ownership barrier, not a bounded client wait.

        Shutdown/handoff must not release the journal while a thread can still
        append. A caller needing interruptible waiting should use ``aclose``.
        """
        while True:
            try:
                return await self.aclose(timeout=None)
            except asyncio.CancelledError:
                if self._close_task is not None and self._close_task.cancelled():
                    await self._stop_drainer()
                    if self._close_result is None or self._close_result.status == "pending":
                        self._ledger.note_persist_failure()
                        self._close_result = UsageCloseResult("unknown", self._io_errors)
                    return self._close_result

    async def _finish_run(self) -> UsageCloseResult:
        status: CloseStatus = "unknown"
        receipt: Optional[asyncio.Future[CloseStatus]] = None
        try:
            if self._start_ready is not None:
                await asyncio.shield(self._start_ready)
            if self._drainer is None:
                status = "not_committed"
            else:
                # join only establishes FIFO quiescence, never successful persistence.
                await self._queue.join()
                counts = {
                    name: 0 for name in ("requests", "responses", "failed", "open", "abandoned", "partial", "missing")
                }
                for request in self._requests.values():
                    counts["requests"] += 1
                    state = _state(request.get("state"))
                    counts[{"responded": "responses", "cancelled": "failed"}.get(state, state)] += 1
                    tokens, raw = _token_evidence(request)
                    complete = raw.get("complete") is not False and all(
                        tokens[name] is not None for name in ("input_tokens", "output_tokens", "total_tokens")
                    )
                    partial = not complete and any(value is not None for value in tokens.values())
                    counts["partial"] += int(partial)
                    counts["missing"] += int(not complete and not partial)
                payload = {
                    "run_id": self._ledger.run_id,
                    "sink_id": self._sink_id,
                    "accounting_version": 2,
                    "mode": self._mode,
                    "counts": counts,
                    "persist_failures": self._ledger.persist_failures,
                    "flush_timeouts": self._flush_timeouts,
                    "io_errors": self._io_errors,
                }
                receipt = asyncio.get_running_loop().create_future()
                self._queue.put_nowait(
                    _PendingEvent(
                        LLM_RUN_FINISHED_EVENT,
                        self._recorder,
                        None,
                        self._journal.epoch_id,
                        payload,
                        receipt=receipt,
                    )
                )
                status = await asyncio.shield(receipt)
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("Could not prepare the usage finish receipt")
        finally:
            await self._stop_drainer()
            if receipt is not None and receipt.done() and not receipt.cancelled():
                status = receipt.result()
            elif status == "unknown":
                self._ledger.note_persist_failure()
            self._close_result = UsageCloseResult(status, self._io_errors)
        return self._close_result

    async def _stop_drainer(self) -> None:
        if self._start_ready is not None:
            await _wait_for_owned(self._start_ready)
        if self._drainer is not None:
            if not self._stop_queued:
                self._stop_queued = True
                self._queue.put_nowait(None)
            try:
                await _wait_for_owned(self._drainer)
            except asyncio.CancelledError:
                pass

    def _reconcile_finish(self, item: _PendingEvent) -> CloseStatus:
        """Only inspect after the actual append settled; never repair evidence."""
        journal = item.recorder.journal
        events = journal.read_events(repair_tail=False)
        if journal.tail_requires_recovery:
            return "unknown"
        finishes = [
            event.payload
            for event in events
            if event.event_type == LLM_RUN_FINISHED_EVENT
            and event.payload.get("run_id") == item.payload["run_id"]
            and event.payload.get("sink_id") == self._sink_id
        ]
        if not finishes:
            return "not_committed"
        return "committed" if all(payload == item.payload for payload in finishes) else "unknown"

    def _capture_owner(self) -> _RequestOwner:
        scope = current_session_usage_scope()
        recorder = scope.recorder if scope is not None else self._recorder
        turn_id = scope.turn_id if scope is not None else recorder.current_turn_id
        return _RequestOwner(recorder, turn_id, recorder.journal.epoch_id)

    def _enqueue(
        self,
        kind: str,
        request: SettledRequest,
        payload: dict[str, Any],
        message_dict: Optional[dict[str, Any]] = None,
    ) -> None:
        key = (request.run_id, request.request_id)
        owner = self._owners.setdefault(key, self._capture_owner())
        self._queue.put_nowait(
            _PendingEvent(
                kind, owner.recorder, owner.turn_id, owner.epoch_id, copy.deepcopy(payload), copy.deepcopy(message_dict)
            )
        )

    def _settle(self, request: SettledRequest, state: str) -> bool:
        key = (request.run_id, request.request_id)
        if key in self._settled:
            return False
        self._settled.add(key)
        payload = self._base_payload(request)
        payload["state"] = _state(payload.get("state"), state)
        self._revisions[key] = _revision(payload)
        self._evidence[key] = copy.deepcopy({name: payload.get(name) for name in ("usage", "observation", "cost")})
        self._enqueue(LLM_REQUEST_SETTLED_EVENT, request, payload)
        return True

    def _base_payload(self, settled: SettledRequest) -> dict[str, Any]:
        origin = settled.origin.to_payload() if settled.origin is not None else {"kind": "unknown"}
        to_payload = getattr(settled, "to_payload", None)
        serialized = to_payload() if callable(to_payload) else None
        payload: dict[str, Any] = dict(serialized) if isinstance(serialized, dict) else {}
        payload.update(
            {
                "request_id": settled.request_id,
                "run_id": settled.run_id,
                "sink_id": self._sink_id,
                "provider": settled.provider,
                "model": settled.model,
                "origin": origin,
            }
        )
        for name in ("prompt_id", "state", "revision", "observation", "cost", "pinned_pricing", "started_at"):
            value = getattr(settled, name, None)
            if name not in payload and value is not None:
                serializer = getattr(value, "to_payload", None) or getattr(value, "to_dict", None)
                payload[name] = serializer() if callable(serializer) else getattr(value, "value", value)
        payload.setdefault("revision", 0)
        if "usage" not in payload:
            payload["usage"] = settled.usage.to_dict() if settled.usage is not None else None
        self._requests[(settled.run_id, settled.request_id)] = copy.deepcopy(payload)
        return payload

    async def _drain(self) -> None:
        while True:
            try:
                item = await self._queue.get()
            except asyncio.CancelledError:
                self._request_implicit_close()
                continue
            status: CloseStatus = "committed"
            try:
                if item is None:
                    return
                await _run_owned_io(self._write, item)
            except Exception:
                self._io_errors += 1
                status = "unknown"
                if item is not None and item.receipt is not None:
                    try:
                        status = await _run_owned_io(self._reconcile_finish, item)
                    except Exception:
                        logger.exception("Could not reconcile the usage finish receipt")
                if status != "committed":
                    self._ledger.note_persist_failure()
                logger.exception("Failed to journal a usage event; continuing")
            finally:
                if item is not None and item.receipt is not None:
                    item.receipt.set_result(status)
                self._queue.task_done()
            # Deferred writer cancellation must finalize, not wait on an idle queue.
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                self._request_implicit_close()

    def _write(self, item: _PendingEvent) -> None:
        if item.kind == LLM_MESSAGE_EVENT:
            prepared: Optional[dict[str, Any]] = None
            refs: list[dict[str, Any]] = []
            if item.message_dict is not None:
                prepared, refs = item.recorder.journal.prepare_message(item.message_dict)
            if prepared is not None:
                # The ledger's call-identity stamp duplicates this event's own
                # top-level request_id; keep the journaled message clean.
                metadata = prepared.get("usage_metadata")
                if isinstance(metadata, dict):
                    metadata.pop("llm_call", None)
            item.recorder.journal.append(
                LLM_MESSAGE_EVENT,
                actor="assistant",
                payload={**item.payload, "message": prepared},
                turn_id=item.turn_id,
                epoch_id=item.epoch_id,
                artifacts=refs,
                agent=item.recorder.agent_stamp,
            )
        else:
            item.recorder.journal.append(
                item.kind,
                actor="system",
                payload=item.payload,
                turn_id=item.turn_id,
                epoch_id=item.epoch_id,
                agent=item.recorder.agent_stamp,
            )


def _revision(payload: dict[str, Any]) -> int:
    value = payload.get("revision", 0)
    return value if type(value) is int and value >= 0 else -1


def _state(value: Any, default: str = "open") -> str:
    value = getattr(value, "value", value)
    return value if value in ("open", "responded", "failed", "cancelled", "abandoned") else default


def _identity(payload: dict[str, Any]) -> Optional[tuple[str, str]]:
    request_id = payload.get("request_id")
    run_id = payload.get("run_id")
    if isinstance(request_id, str) and request_id and isinstance(run_id, str) and run_id:
        return run_id, request_id
    message = payload.get("message")
    metadata = message.get("usage_metadata") if isinstance(message, dict) else None
    call = metadata.get("llm_call") if isinstance(metadata, dict) else None
    call = call if isinstance(call, dict) else {}
    request_id = request_id or payload.get("llm_call_id") or call.get("llm_call_id")
    run_id = run_id or call.get("run_id") or ""
    if not isinstance(request_id, str) or not request_id or not isinstance(run_id, str):
        return None
    return run_id, request_id


def _boundary(payload: dict[str, Any]) -> Optional[tuple[str, str]]:
    run_id = payload.get("run_id")
    sink_id = payload.get("sink_id", "")
    if not isinstance(run_id, str) or not run_id or not isinstance(sink_id, str):
        return None
    if "sink_id" in payload and not sink_id:
        return None
    return run_id, sink_id


def _token_evidence(payload: dict[str, Any]) -> tuple[dict[str, Optional[int]], dict[str, Any]]:
    observation = payload.get("observation")
    message = payload.get("message")
    usage = payload.get("usage")
    if isinstance(observation, dict):
        raw = observation.get("usage", observation)
    elif isinstance(usage, dict):
        raw = usage
    else:
        raw = message.get("usage") if isinstance(message, dict) else {}
    raw = raw if isinstance(raw, dict) else {}
    if raw.get("reported") is False:
        raw = {}
    values = {name: value if type(value := raw.get(name)) is int and value >= 0 else None for name in _TOKEN_SUM_FIELDS}
    inp, out = values["input_tokens"], values["output_tokens"]
    if inp is not None and out is not None:
        values["total_tokens"] = inp + out
    return values, raw


def _amount(value: Any) -> Optional[Decimal]:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        return None
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        return None
    return result if result.is_finite() and result >= 0 else None


@dataclass
class _FoldedRequest:
    payload: dict[str, Any]
    state: str = "open"
    revision: int = -1
    terminal: bool = False


_COUNT_FIELDS = (
    "requests",
    "responses",
    "reported",
    "unreported",
    "failed",
    "open",
    "abandoned",
    "partial",
    "missing",
)


class _DuplicateSessionUsageEvent(ValueError):
    """The accumulator only accepts appended events with fresh IDs."""


class _ExactDecimalSum:
    """Decimal total that preserves the trailing-zero scale sequential addition has."""

    __slots__ = ("_total", "_count", "_exponents")

    def __init__(self) -> None:
        self._total = Decimal(0)
        self._count = 0
        self._exponents: dict[int, int] = {}

    def clone(self) -> "_ExactDecimalSum":
        other = _ExactDecimalSum.__new__(_ExactDecimalSum)
        other._total = self._total
        other._count = self._count
        other._exponents = dict(self._exponents)
        return other

    @property
    def count(self) -> int:
        return self._count

    def add(self, value: Decimal, sign: int) -> None:
        exponent = int(value.as_tuple().exponent)
        if sign > 0:
            self._total += value
            self._count += 1
            self._exponents[exponent] = self._exponents.get(exponent, 0) + 1
            return
        self._total -= value
        self._count -= 1
        remaining = self._exponents[exponent] - 1
        if remaining:
            self._exponents[exponent] = remaining
        else:
            del self._exponents[exponent]

    def value(self) -> Decimal:
        exponent = min(0, min(self._exponents)) if self._exponents else 0
        total = self._total
        if total.as_tuple().exponent == exponent:
            return total
        digits = len(total.as_tuple().digits)
        with localcontext() as ctx:
            ctx.prec = max(28, digits + abs(exponent) + abs(int(total.as_tuple().exponent)) + 4)
            return total.quantize(Decimal((0, (1,), exponent)))


class _CostRow:
    __slots__ = ("reported", "estimated", "requests", "reported_requests", "estimated_requests", "token_cost_subtotal")

    def __init__(self) -> None:
        self.reported = _ExactDecimalSum()
        self.estimated = _ExactDecimalSum()
        self.requests = 0
        self.reported_requests = 0
        self.estimated_requests = 0
        self.token_cost_subtotal: Optional[_ExactDecimalSum] = None

    def clone(self) -> "_CostRow":
        other = _CostRow.__new__(_CostRow)
        other.reported = self.reported.clone()
        other.estimated = self.estimated.clone()
        other.requests = self.requests
        other.reported_requests = self.reported_requests
        other.estimated_requests = self.estimated_requests
        other.token_cost_subtotal = self.token_cost_subtotal.clone() if self.token_cost_subtotal is not None else None
        return other


class _UsageSummary:
    """Mutable aggregate state updated as fact payloads are added or superseded."""

    __slots__ = ("counts", "sums", "known", "detail", "rows", "money", "credits", "cost_counts")

    def __init__(self) -> None:
        self.counts = {name: 0 for name in _COUNT_FIELDS}
        self.sums = {name: 0 for name in _TOKEN_SUM_FIELDS}
        self.known = {name: 0 for name in _TOKEN_SUM_FIELDS}
        self.detail = {
            "reported_missing_cache_read": 0,
            "reported_missing_cache_write": 0,
            "reported_missing_reasoning": 0,
        }
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}
        self.money: dict[str, _CostRow] = {}
        self.credits: dict[str, _CostRow] = {}
        self.cost_counts = {"reported": 0, "estimated": 0, "missing": 0, "partial": 0}

    def _new_row(self) -> dict[str, Any]:
        return {
            **{k: 0 for k in self.counts},
            **{k: 0 for k in self.sums},
            "known_requests": {name: 0 for name in _TOKEN_SUM_FIELDS},
            "cost_counts": {name: 0 for name in self.cost_counts},
            "money": {},
            "credits": {},
        }

    def clone(self) -> "_UsageSummary":
        other = _UsageSummary.__new__(_UsageSummary)
        other.counts = dict(self.counts)
        other.sums = dict(self.sums)
        other.known = dict(self.known)
        other.detail = dict(self.detail)
        other.cost_counts = dict(self.cost_counts)
        other.money = {denomination: row.clone() for denomination, row in self.money.items()}
        other.credits = {denomination: row.clone() for denomination, row in self.credits.items()}
        other.rows = {}
        for key, row in self.rows.items():
            other.rows[key] = {
                **{name: row[name] for name in self.counts},
                **{name: row[name] for name in self.sums},
                "known_requests": dict(row["known_requests"]),
                "cost_counts": dict(row["cost_counts"]),
                "money": {denomination: item.clone() for denomination, item in row["money"].items()},
                "credits": {denomination: item.clone() for denomination, item in row["credits"].items()},
            }
        return other

    @staticmethod
    def _adjust_cost_bucket(
        bucket: dict[str, _CostRow],
        denomination: str,
        source_key: str,
        requests_key: str,
        amount: Decimal,
        token_subtotal: Optional[Decimal],
        sign: int,
    ) -> None:
        row = bucket.get(denomination)
        if row is None:
            row = _CostRow()
            bucket[denomination] = row
        if source_key == "reported":
            row.reported.add(amount, sign)
        else:
            row.estimated.add(amount, sign)
        row.requests += sign
        if requests_key == "reported_requests":
            row.reported_requests += sign
        else:
            row.estimated_requests += sign
        if token_subtotal is not None:
            if row.token_cost_subtotal is None:
                row.token_cost_subtotal = _ExactDecimalSum()
            row.token_cost_subtotal.add(token_subtotal, sign)
            if row.token_cost_subtotal.count == 0:
                row.token_cost_subtotal = None
        if row.requests == 0:
            del bucket[denomination]

    def _apply_cost(self, payload: dict[str, Any], row: dict[str, Any], sign: int) -> None:
        cost = payload.get("cost")
        if not isinstance(cost, dict):
            observation = payload.get("observation")
            cost = observation.get("cost") if isinstance(observation, dict) else None
        if not isinstance(cost, dict):
            self.cost_counts["missing"] += sign
            row["cost_counts"]["missing"] += sign
            return
        source = cost.get("source")
        amount = _amount(cost.get("amount"))
        subtotal_only = amount is None and source == "estimated"
        if subtotal_only:
            amount = _amount(cost.get("known_subtotal"))
        currency = cost.get("currency")
        cost_denomination = cost.get("denomination")
        denomination = currency or cost_denomination
        if (
            source not in ("provider_reported", "estimated")
            or amount is None
            or not isinstance(denomination, str)
            or not denomination
        ):
            self.cost_counts["missing"] += sign
            row["cost_counts"]["missing"] += sign
            return
        non_monetary = bool(
            cost.get("kind") in ("credits", "credit")
            or cost.get("unit") in ("credits", "credit")
            or cost.get("denomination_kind") in ("credits", "credit")
            or cost_denomination in ("credits", "credit", "provider_credits")
            or not currency
            or denomination.lower() in ("credits", "credit")
        )
        if non_monetary and isinstance(cost_denomination, str):
            denomination = cost_denomination
        raw_subtotal = cost.get("token_cost_subtotal")
        token_subtotal = _amount(raw_subtotal) if raw_subtotal is not None else None
        partial_cost = (
            subtotal_only
            or cost.get("complete") is not True
            or cost.get("missing_components")
            or cost.get("unavailable_reasons")
        )
        source_key = "reported" if source == "provider_reported" else "estimated"
        requests_key = "reported_requests" if source == "provider_reported" else "estimated_requests"
        global_bucket = self.credits if non_monetary else self.money
        row_bucket = row["credits"] if non_monetary else row["money"]
        for cost_counts_target, bucket in ((self.cost_counts, global_bucket), (row["cost_counts"], row_bucket)):
            self._adjust_cost_bucket(bucket, denomination, source_key, requests_key, amount, token_subtotal, sign)
            cost_counts_target[source_key] += sign
            if partial_cost:
                cost_counts_target["partial"] += sign

    def apply_contribution(self, payload: dict[str, Any], state: str, sign: int) -> None:
        values, raw = _token_evidence(payload)
        provider = str(raw.get("provider") or payload.get("provider") or "unknown")
        model = str(raw.get("model") or payload.get("model") or "unknown")
        row_key = (provider, model)
        row = self.rows.get(row_key)
        if row is None:
            row = self._new_row()
            self.rows[row_key] = row
        complete = (
            raw.get("complete") is not False
            and values["input_tokens"] is not None
            and values["output_tokens"] is not None
            and values["total_tokens"] is not None
        )
        partial = not complete and any(value is not None for value in values.values())
        outcome = _OUTCOMES[state]
        for target in (self.counts, row):
            target["requests"] += sign
            target[outcome] += sign
            target["reported"] += sign * int(complete)
            target["unreported"] += sign * int(state == "responded" and not complete)
            target["partial"] += sign * int(partial)
            target["missing"] += sign * int(not complete and not partial)
        for name, value in values.items():
            if value is not None:
                self.sums[name] += sign * value
                row[name] += sign * value
                self.known[name] += sign
                row["known_requests"][name] += sign
        if complete:
            self.detail["reported_missing_cache_read"] += sign * int(values["cache_read_input_tokens"] is None)
            self.detail["reported_missing_cache_write"] += sign * int(values["cache_write_input_tokens"] is None)
            self.detail["reported_missing_reasoning"] += sign * int(values["reasoning_output_tokens"] is None)
        self._apply_cost(payload, row, sign)
        if row["requests"] == 0:
            del self.rows[row_key]


def _cost_rows(source: dict[str, _CostRow]) -> dict[str, dict[str, Any]]:
    return {
        denomination: {
            "reported": str(row.reported.value()),
            "estimated": str(row.estimated.value()),
            "total": str(row.reported.value() + row.estimated.value()),
            "requests": row.requests,
            "reported_requests": row.reported_requests,
            "estimated_requests": row.estimated_requests,
            **(
                {"token_cost_subtotal": str(row.token_cost_subtotal.value())}
                if row.token_cost_subtotal is not None
                else {}
            ),
        }
        for denomination, row in sorted(source.items())
    }


def _cost_payload(
    cost_counts: dict[str, int],
    money: dict[str, _CostRow],
    credits: dict[str, _CostRow],
    request_counts: dict[str, Any],
    *,
    coverage_full: bool,
) -> dict[str, Any]:
    return {
        **cost_counts,
        "missing_requests": cost_counts["missing"],
        "partial_requests": cost_counts["partial"],
        "currencies": _cost_rows(money),
        "non_monetary": _cost_rows(credits),
        "complete": (
            coverage_full
            and not (
                cost_counts["missing"]
                or cost_counts["partial"]
                or request_counts["open"]
                or request_counts["abandoned"]
            )
        ),
    }


class SessionUsageFold:
    """Incremental session-usage projection over appended journal events.

    ``derive_session_usage`` runs this over a complete event list. Long-lived
    publishers feed only newly appended relevant events and read the projected
    summary without rescanning history.
    """

    def __init__(self, *, live_run_id: Optional[str] = None) -> None:
        self._live_run_id = live_run_id
        self._event_ids: set[str] = set()
        self._facts: dict[tuple[str, str], _FoldedRequest] = {}
        self._fact_ids: set[str] = set()
        self._runs: dict[tuple[str, str], dict[str, Any]] = {}
        self._finished: dict[tuple[str, str], dict[str, Any]] = {}
        self._boundary_facts: dict[tuple[str, str], set[tuple[str, str]]] = {}
        self._finish_failures: dict[tuple[str, str], int] = {}
        self._finish_expected: dict[tuple[str, str], int] = {}
        self._conflicts: set[tuple[str, str]] = set()
        self._malformed = 0
        self._fact_turns: set[tuple[str, Optional[str]]] = set()
        self._call_runs: dict[str, set[str]] = {}
        self._turn_events: list[tuple[str, Optional[tuple[str, str]]]] = []
        self._turn_seen_marker = False
        self._turn_active_run: Optional[tuple[str, str]] = None
        self._turn_pre_accounting = 0
        self._turn_uninstrumented = 0
        self._turn_legacy = 0
        self._turn_finish_boundaries: set[tuple[str, str]] = set()
        self._turn_coverage_dirty = False
        self._open_v2_runs: set[tuple[str, str]] = set()
        self._has_non_v2_run = False
        self._last_run_boundary: dict[str, tuple[str, str]] = {}
        self._orphan_boundaries: set[tuple[str, str]] = set()
        self._run_failures: dict[str, int] = {}
        self._persist_failures = 0
        self._lost_requests = 0
        self._count_mismatches = 0
        self._identity_boundary_counts: dict[tuple[str, str], int] = {}
        self._duplicate_boundaries = 0
        self._legacy_candidates: list[tuple[SessionEvent, Optional[tuple[str, str]]]] = []
        self._nonterminal: dict[str, set[tuple[str, str]]] = {}
        self._summary = _UsageSummary()
        self._summary_ready = False

    def _effective_state(self, key: tuple[str, str], request: _FoldedRequest) -> str:
        return self._resolved_state(key[0], request.state, request.terminal)

    def _resolved_state(self, run_id: str, state: str, terminal: bool) -> str:
        if terminal:
            return state
        return "open" if run_id == self._live_run_id else "abandoned"

    def _apply_turn_event(self, event_type: str, boundary: Optional[tuple[str, str]]) -> None:
        if event_type == LLM_RUN_STARTED_EVENT:
            self._turn_active_run = boundary if boundary in self._runs else None
            self._turn_seen_marker = True
        elif self._turn_active_run in self._finished and boundary == self._turn_active_run:
            self._turn_active_run = None

    def _record_finish(self, boundary: tuple[str, str], expected: int, failures: int) -> None:
        previous_failures = self._finish_failures.get(boundary)
        if previous_failures is None or failures > previous_failures:
            self._finish_failures[boundary] = failures
        else:
            failures = previous_failures
        run_id = boundary[0]
        previous_run_failures = self._run_failures.get(run_id, 0)
        if failures > previous_run_failures:
            self._persist_failures += failures - previous_run_failures
            self._run_failures[run_id] = failures
        previous_expected = self._finish_expected.get(boundary)
        if previous_expected is not None and expected <= previous_expected:
            return
        actual = len(self._boundary_facts.get(boundary, ()))
        if previous_expected is not None:
            self._lost_requests -= max(0, previous_expected - actual)
            self._count_mismatches -= int(actual > previous_expected)
        self._finish_expected[boundary] = expected
        self._lost_requests += max(0, expected - actual)
        self._count_mismatches += int(actual > expected)

    def _recompute_turn_coverage(self) -> None:
        active_run: Optional[tuple[str, str]] = None
        pre_accounting_turns = 0
        uninstrumented_turns = 0
        legacy_turns = 0
        seen_marker = False
        for event_type, boundary in self._turn_events:
            if event_type == LLM_RUN_STARTED_EVENT:
                active_run = boundary if boundary in self._runs else None
                seen_marker = True
            elif event_type == LLM_RUN_FINISHED_EVENT and active_run in self._finished and boundary == active_run:
                active_run = None
            elif event_type == "turn.started":
                if not seen_marker:
                    pre_accounting_turns += 1
                if active_run is None:
                    uninstrumented_turns += 1
                elif self._runs[active_run].get("accounting_version") != 2:
                    legacy_turns += 1
        self._turn_active_run = active_run
        self._turn_pre_accounting = pre_accounting_turns
        self._turn_uninstrumented = uninstrumented_turns
        self._turn_legacy = legacy_turns
        self._turn_seen_marker = seen_marker
        self._turn_coverage_dirty = False

    def add_event(self, event: SessionEvent) -> None:
        if event.event_id in self._event_ids:
            raise _DuplicateSessionUsageEvent(event.event_id)
        self._event_ids.add(event.event_id)
        payload = event.payload
        event_type = event.event_type
        key = self._event_key(payload)
        if event_type in (LLM_RUN_STARTED_EVENT, LLM_RUN_FINISHED_EVENT):
            self._record_run_event(event_type, payload)
            return
        if event_type in (LLM_REQUEST_STARTED_EVENT, LLM_REQUEST_SETTLED_EVENT, LLM_USAGE_OBSERVED_EVENT):
            self._record_fact_event(event, event_type, payload, key)
            return
        if event_type == "turn.started":
            self._record_turn_started()
        if event_type in (LLM_MESSAGE_EVENT, LLM_REQUEST_FAILED_EVENT, "assistant.message"):
            self._record_legacy_candidate(event, payload, key)

    def _event_key(self, payload: dict[str, Any]) -> Optional[tuple[str, str]]:
        if "request_id" not in payload and "llm_call_id" not in payload and "message" not in payload:
            return None
        key = _identity(payload)
        if key is not None and key[0]:
            self._call_runs.setdefault(key[1], set()).add(key[0])
        return key

    def _record_run_event(self, event_type: str, payload: dict[str, Any]) -> None:
        boundary = _boundary(payload)
        self._turn_events.append((event_type, boundary))
        if boundary is None:
            self._malformed += 1
            self._apply_turn_event(event_type, boundary)
            return
        prior_finish = False
        if event_type == LLM_RUN_FINISHED_EVENT:
            recorded_finish = self._record_finish_event(boundary, payload)
            if recorded_finish is None:
                self._apply_turn_event(event_type, boundary)
                return
            prior_finish = recorded_finish
        target = self._runs if event_type == LLM_RUN_STARTED_EVENT else self._finished
        if boundary in target and target[boundary] != payload:
            self._conflicts.add(boundary)
        inserted = boundary not in target
        target.setdefault(boundary, payload)
        if event_type == LLM_RUN_STARTED_EVENT:
            self._apply_run_start(boundary, payload, inserted)
        elif inserted:
            self._apply_run_finish(boundary, prior_finish)
        self._apply_turn_event(event_type, boundary)

    def _record_finish_event(self, boundary: tuple[str, str], payload: dict[str, Any]) -> Optional[bool]:
        prior_finish = boundary in self._turn_finish_boundaries
        self._turn_finish_boundaries.add(boundary)
        run_counts = payload.get("counts")
        expected = run_counts.get("requests") if isinstance(run_counts, dict) else None
        failures = payload.get("persist_failures", 0)
        if type(expected) is not int or expected < 0 or type(failures) is not int or failures < 0:
            self._malformed += 1
            return None
        self._record_finish(boundary, expected, failures)
        return prior_finish

    def _apply_run_start(self, boundary: tuple[str, str], payload: dict[str, Any], inserted: bool) -> None:
        if not inserted:
            return
        self._orphan_boundaries.discard(boundary)
        self._last_run_boundary[boundary[0]] = boundary
        if payload.get("accounting_version") != 2:
            self._has_non_v2_run = True
        elif boundary not in self._finished:
            self._open_v2_runs.add(boundary)

    def _apply_run_finish(self, boundary: tuple[str, str], prior_finish: bool) -> None:
        if boundary in self._runs:
            self._open_v2_runs.discard(boundary)
        else:
            self._orphan_boundaries.add(boundary)
        if prior_finish:
            self._turn_coverage_dirty = True

    def _record_fact_event(
        self,
        event: SessionEvent,
        event_type: str,
        payload: dict[str, Any],
        key: Optional[tuple[str, str]],
    ) -> None:
        boundary = _boundary(payload)
        revision = _revision(payload)
        if key is None or boundary is None or revision < 0:
            self._malformed += 1
            return
        self._remember_boundary_identity(boundary, key)
        self._fact_turns.add((event.epoch_id, event.turn_id))
        request = self._facts.get(key)
        old_payload: Optional[dict[str, Any]] = None
        old_state = "open"
        old_terminal = False
        if request is None:
            request = _FoldedRequest(payload)
            self._facts[key] = request
            self._fact_ids.add(key[1])
        else:
            old_payload = request.payload
            old_state = request.state
            old_terminal = request.terminal
            if not old_terminal:
                self._nonterminal.get(key[0], set()).discard(key)
        if event_type == LLM_REQUEST_SETTLED_EVENT and not request.terminal:
            self._settle_request(request, payload)
        self._merge_request(request, payload, revision)
        if not request.terminal:
            self._nonterminal.setdefault(key[0], set()).add(key)
        self._update_live_summary(key, request, old_payload, old_state, old_terminal)

    def _remember_boundary_identity(self, boundary: tuple[str, str], key: tuple[str, str]) -> None:
        boundary_identities = self._boundary_facts.get(boundary)
        if boundary_identities is None:
            boundary_identities = set()
            self._boundary_facts[boundary] = boundary_identities
            if boundary not in self._runs:
                self._orphan_boundaries.add(boundary)
        if key in boundary_identities:
            return
        boundary_identities.add(key)
        prior_identities = self._identity_boundary_counts.get(key, 0)
        if prior_identities == 1:
            self._duplicate_boundaries += 1
        self._identity_boundary_counts[key] = prior_identities + 1
        expected = self._finish_expected.get(boundary)
        if expected is None:
            return
        previous_actual = len(boundary_identities) - 1
        actual = previous_actual + 1
        self._lost_requests += max(0, expected - actual) - max(0, expected - previous_actual)
        self._count_mismatches += int(actual > expected) - int(previous_actual > expected)

    def _settle_request(self, request: _FoldedRequest, payload: dict[str, Any]) -> None:
        request.state = _state(payload.get("state"), "abandoned")
        if request.state == "open" or payload.get("state") not in ("responded", "failed", "cancelled", "abandoned"):
            self._malformed += 1
            request.state = "abandoned"
        request.terminal = True

    @staticmethod
    def _merge_request(request: _FoldedRequest, payload: dict[str, Any], revision: int) -> None:
        if revision < request.revision:
            return
        if "usage" in payload and "observation" not in payload:
            request.payload = {**request.payload, "observation": None}
        request.payload = {**request.payload, **payload}
        request.revision = revision

    def _update_live_summary(
        self,
        key: tuple[str, str],
        request: _FoldedRequest,
        old_payload: Optional[dict[str, Any]],
        old_state: str,
        old_terminal: bool,
    ) -> None:
        if not self._summary_ready:
            return
        new_state = self._effective_state(key, request)
        if old_payload is not None:
            old_effective = self._resolved_state(key[0], old_state, old_terminal)
            if old_payload is not request.payload or old_effective != new_state:
                self._summary.apply_contribution(old_payload, old_effective, -1)
                self._summary.apply_contribution(request.payload, new_state, 1)
        else:
            self._summary.apply_contribution(request.payload, new_state, 1)

    def _record_turn_started(self) -> None:
        self._turn_events.append(("turn.started", None))
        if not self._turn_seen_marker:
            self._turn_pre_accounting += 1
        if self._turn_active_run is None:
            self._turn_uninstrumented += 1
        elif self._runs[self._turn_active_run].get("accounting_version") != 2:
            self._turn_legacy += 1

    def _record_legacy_candidate(
        self, event: SessionEvent, payload: dict[str, Any], key: Optional[tuple[str, str]]
    ) -> None:
        if payload.get("origin_type") == "synthetic":
            return
        # Empty-run legacy identities still count toward ambiguous IDs before
        # being skipped, so only a fully identified fact match is permanent.
        if key is not None and key[0] and key in self._facts:
            return
        self._legacy_candidates.append((event, key))

    def _set_live_run_id(self, live_run_id: Optional[str]) -> None:
        if live_run_id == self._live_run_id:
            return
        if not self._summary_ready:
            self._live_run_id = live_run_id
            return
        previous = self._live_run_id
        affected: set[tuple[str, str]] = set()
        if previous is not None:
            affected.update(self._nonterminal.get(previous, ()))
        if live_run_id is not None:
            affected.update(self._nonterminal.get(live_run_id, ()))
        for key in affected:
            request = self._facts.get(key)
            if request is None or request.terminal:
                continue
            old_state = "open" if key[0] == previous else "abandoned"
            new_state = "open" if key[0] == live_run_id else "abandoned"
            if old_state != new_state:
                self._summary.apply_contribution(request.payload, old_state, -1)
                self._summary.apply_contribution(request.payload, new_state, 1)
        self._live_run_id = live_run_id

    def _legacy_summary(self, base: _UsageSummary) -> tuple[_UsageSummary, dict[str, Any]]:
        legacy: dict[tuple[str, str], _FoldedRequest] = {}
        legacy_identities: set[tuple[str, str]] = set()
        legacy_events = 0
        uncovered_assistant_turns: set[tuple[str, Optional[str]]] = set()
        ambiguous_legacy_ids: set[str] = set()
        for event, stored_key in self._legacy_candidates:
            payload = event.payload
            if payload.get("origin_type") == "synthetic":
                continue
            key = stored_key
            if key is not None and not key[0]:
                candidates = self._call_runs.get(key[1], set())
                if len(candidates) == 1:
                    key = (next(iter(candidates)), key[1])
                elif len(candidates) > 1:
                    ambiguous_legacy_ids.add(key[1])
            if key in self._facts or (key is not None and not key[0] and key[1] in self._fact_ids):
                continue
            legacy_events += 1
            if event.event_type == "assistant.message":
                uncovered_assistant_turns.add((event.epoch_id, event.turn_id))
            if key is None:
                message_id = payload.get("message_id")
                key = ("legacy_message" if message_id else "legacy_event", str(message_id or event.event_id))
                legacy_identities.add(key)
            state = "failed" if event.event_type == LLM_REQUEST_FAILED_EVENT else "responded"
            previous = legacy.get(key)
            if previous is None:
                legacy[key] = _FoldedRequest(payload, state)
            else:
                values, _ = _token_evidence(payload)
                if any(value is not None for value in values.values()):
                    previous.payload = payload
                if state == "failed":
                    previous.state = state
        summary = base.clone()
        for request in legacy.values():
            summary.apply_contribution(request.payload, request.state, 1)
        return summary, {
            "legacy_requests": len(legacy),
            "legacy_identity_requests": len(legacy_identities),
            "legacy_events": legacy_events,
            "ambiguous_legacy_ids": len(ambiguous_legacy_ids),
            "uncovered_assistant_turns": len(uncovered_assistant_turns.difference(self._fact_turns)),
        }

    def result(self, *, live_run_id: Optional[str] = None) -> dict[str, Any]:
        if not self._summary_ready:
            self._live_run_id = live_run_id
            self._summary = _UsageSummary()
            for (run_id, _), request in self._facts.items():
                state = self._effective_state((run_id, _), request)
                self._summary.apply_contribution(request.payload, state, 1)
            self._summary_ready = True
        else:
            self._set_live_run_id(live_run_id)
        if self._legacy_candidates:
            summary, legacy_metrics = self._legacy_summary(self._summary)
        else:
            summary = self._summary
            legacy_metrics = {
                "legacy_requests": 0,
                "legacy_identity_requests": 0,
                "legacy_events": 0,
                "ambiguous_legacy_ids": 0,
                "uncovered_assistant_turns": 0,
            }
        if self._turn_coverage_dirty:
            self._recompute_turn_coverage()
        live_boundary = self._last_run_boundary.get(live_run_id) if live_run_id is not None else None
        unclosed_runs = len(self._open_v2_runs) - int(live_boundary in self._open_v2_runs)
        orphan_runs = len(self._orphan_boundaries)
        persist_failures = self._persist_failures
        lost_requests = self._lost_requests
        count_mismatches = self._count_mismatches
        duplicate_boundaries = self._duplicate_boundaries
        malformed = self._malformed + len(self._conflicts) + count_mismatches + duplicate_boundaries
        coverage = {
            "accounted_runs": len(self._runs),
            "pre_accounting_turns": self._turn_pre_accounting,
            "uninstrumented_turns": self._turn_uninstrumented,
            "legacy_turns": self._turn_legacy,
            "legacy_requests": legacy_metrics["legacy_requests"],
            "legacy_identity_requests": legacy_metrics["legacy_identity_requests"],
            "legacy_events": legacy_metrics["legacy_events"],
            "ambiguous_legacy_ids": legacy_metrics["ambiguous_legacy_ids"],
            "uncovered_assistant_turns": legacy_metrics["uncovered_assistant_turns"],
            "unclosed_runs": unclosed_runs,
            "orphan_runs": orphan_runs,
            "malformed_facts": malformed,
            "lost_requests": lost_requests,
        }
        coverage["full"] = (
            (bool(self._runs) or summary.counts["requests"] == 0)
            and not persist_failures
            and not self._has_non_v2_run
            and not any(value for name, value in coverage.items() if name != "accounted_runs")
        )
        counts = summary.counts
        sums = summary.sums
        known_out = dict(summary.known)
        detail_out = dict(summary.detail)
        costs = _cost_payload(
            summary.cost_counts,
            summary.money,
            summary.credits,
            counts,
            coverage_full=bool(coverage["full"]),
        )
        breakdown = []
        for (provider, model), row in sorted(summary.rows.items()):
            row_body = {
                **{name: row[name] for name in counts},
                **{name: row[name] for name in sums},
                "known_requests": dict(row["known_requests"]),
            }
            row_costs = _cost_payload(
                row["cost_counts"],
                row["money"],
                row["credits"],
                row_body,
                coverage_full=bool(coverage["full"]),
            )
            breakdown.append({"provider": provider, "model": model, **row_body, "costs": row_costs})
        persistence = {
            "persist_failures": persist_failures,
            "unclosed_runs": unclosed_runs,
            "lost_requests": lost_requests,
            "healthy": not (persist_failures or malformed or lost_requests or unclosed_runs or orphan_runs),
        }
        return {
            **dict(counts),
            **dict(sums),
            "breakdown": breakdown,
            "coverage": coverage,
            "detail": detail_out,
            "known_fields": known_out,
            "complete": bool(coverage["full"])
            and not (counts["partial"] or counts["missing"] or counts["open"] or counts["abandoned"]),
            "known_requests": known_out,
            "detail_complete": {name: known_out[name] == counts["requests"] for name in _TOKEN_SUM_FIELDS[3:]},
            "costs": costs,
            "persist_failures": persist_failures,
            "persistence": persistence,
        }


def derive_session_usage(events: Iterable[SessionEvent], *, live_run_id: Optional[str] = None) -> dict[str, Any]:
    """Fold immutable recorded evidence, never current prices or replayed history."""
    event_list = list({event.event_id: event for event in events}.values())
    fold = SessionUsageFold(live_run_id=live_run_id)
    for event in event_list:
        fold.add_event(event)
    return fold.result(live_run_id=live_run_id)
