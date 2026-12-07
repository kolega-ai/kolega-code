"""Retry policy for stalled streams: bounded in attempts *and* in wall clock.

Attempt counts alone are not a budget. Four attempts against a five-minute
deadline is twenty minutes of silence, which reads as a frozen application. A
stall that never produced a single character is treated as an unreachable
endpoint and retried once.

Both budgets belong to one turn. A turn that ended without a clean stream —
retries exhausted, or cancelled mid-backoff — leaves them armed, and the next
prompt must not inherit them.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import kolega_code.agent.baseagent as baseagent_module
from kolega_code.agent.baseagent import BaseAgent
from kolega_code.llm.exceptions import (
    LLMConnectionError,
    LLMInternalServerError,
    LLMRateLimitError,
    LLMStreamStalled,
    LLMTimeout,
)
from kolega_code.llm.models import Message, TextBlock

from .compaction_helpers import FakeLLM, FakeStream

#: The strip's label budget on a 120-column terminal; longer text is cut mid-word.
_STRIP_BUDGET = 52


def _zero_output_stall(timeout_s: float = 90.0) -> LLMStreamStalled:
    return LLMStreamStalled(
        "No response from the endpoint",
        provider="deepseek",
        stage="first_chunk",
        timeout_s=timeout_s,
        bytes_received=0,
        partial_output=False,
    )


def _partial_stall(timeout_s: float = 300.0) -> LLMStreamStalled:
    return LLMStreamStalled(
        "The response stalled mid-stream",
        provider="deepseek",
        stage="stream",
        timeout_s=timeout_s,
        bytes_received=120,
        partial_output=True,
    )


async def _no_sleep(_delay: float) -> None:
    return None


def _status_events(mock_connection_manager) -> list:
    return [
        call.args[0]
        for call in mock_connection_manager.broadcast_event.await_args_list
        if call.args[0].event_type == "llm_status_update"
    ]


@pytest.fixture
def endpoint(base_agent, monkeypatch):
    """Give the agent a resolvable endpoint so messages can name it."""
    monkeypatch.setattr(base_agent.llm.provider, "base_url", "https://api.example.test", raising=False)
    return "https://api.example.test"


@pytest.mark.asyncio
async def test_zero_output_stall_is_retried_only_once(base_agent):
    with patch("kolega_code.agent.baseagent.asyncio.sleep", side_effect=_no_sleep):
        await base_agent.handle_llm_error(_zero_output_stall())

        with pytest.raises(LLMStreamStalled):
            await base_agent.handle_llm_error(_zero_output_stall())


@pytest.mark.asyncio
async def test_partial_stream_stall_keeps_the_normal_attempt_budget(base_agent):
    cap = base_agent.primary_model_config.rate_limits.loop_max_retries

    with patch("kolega_code.agent.baseagent.asyncio.sleep", side_effect=_no_sleep):
        for _ in range(cap):
            await base_agent.handle_llm_error(_partial_stall())
        with pytest.raises(LLMStreamStalled):
            await base_agent.handle_llm_error(_partial_stall())


@pytest.mark.asyncio
async def test_wall_clock_budget_stops_retries(base_agent):
    """Even a patient attempt cap must not buy unbounded silence."""
    base_agent._llm_retry_budget_seconds = 0.0

    with (
        patch("kolega_code.agent.baseagent.asyncio.sleep", side_effect=_no_sleep),
        pytest.raises(LLMStreamStalled),
    ):
        await base_agent.handle_llm_error(_partial_stall())


@pytest.mark.asyncio
async def test_retry_status_carries_structure_for_the_transcript(base_agent, mock_connection_manager, endpoint):
    with patch("kolega_code.agent.baseagent.asyncio.sleep", side_effect=_no_sleep):
        await base_agent.handle_llm_error(_partial_stall())

    events = _status_events(mock_connection_manager)
    assert len(events) == 1
    content = events[0].content
    assert content["retry"] is True
    assert content["attempt"] == 1
    assert content["cap"] == base_agent.primary_model_config.rate_limits.loop_max_retries
    assert content["stalled"] is True
    assert content["partial_output"] is True
    message = content["message"]
    assert message.startswith("Response timed out — retrying (1/")
    assert len(message) <= _STRIP_BUDGET
    assert endpoint not in message
    assert "stalled" not in message.lower()


@pytest.mark.asyncio
async def test_rate_limit_retry_uses_the_same_short_notice(base_agent, mock_connection_manager):
    body = "OpenAI APIError: Error code: 429 - Rate limit reached for gpt-5 on requests per min (RPM): Limit 500."

    with patch("kolega_code.agent.baseagent.asyncio.sleep", side_effect=_no_sleep):
        await base_agent.handle_llm_error(LLMRateLimitError(message=body, provider="openai"))

    message = _status_events(mock_connection_manager)[0].content["message"]
    assert message.startswith("Retrying request (1/")
    assert len(message) <= _STRIP_BUDGET
    assert "429" not in message


@pytest.mark.asyncio
@pytest.mark.parametrize("received", [0, 1])
async def test_stall_heartbeat_fits_the_status_strip(base_agent, mock_connection_manager, received: int) -> None:
    await base_agent._emit_stream_wait_status(received, waited_s=75.0, limit_s=90.0)

    content = _status_events(mock_connection_manager)[0].content
    assert content["message"] == "Waiting for response…"
    assert len(content["message"]) <= _STRIP_BUDGET
    assert content["seconds_since_data"] == 75.0
    assert content["timeout_s"] == 90.0


@pytest.mark.asyncio
async def test_exhausted_message_counts_attempts_without_the_endpoint(base_agent, mock_connection_manager, endpoint):
    base_agent._llm_retry_budget_seconds = 0.0

    with (
        patch("kolega_code.agent.baseagent.asyncio.sleep", side_effect=_no_sleep),
        pytest.raises(LLMStreamStalled),
    ):
        await base_agent.handle_llm_error(_zero_output_stall(timeout_s=91.0))

    events = [event for event in _status_events(mock_connection_manager) if event.content["status"] == "error"]
    assert events, "no terminal error status was emitted"
    message = events[-1].content["message"]
    assert message.startswith("Response timed out after 1 attempt")
    assert len(message) <= _STRIP_BUDGET
    assert endpoint not in message
    assert "VPN" not in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (LLMConnectionError("offline"), "Retrying request (1/"),
        (LLMInternalServerError("overloaded"), "Retrying request (1/"),
        (LLMTimeout("read timed out"), "Response timed out — retrying (1/"),
    ],
    ids=["connection", "overload", "timeout"],
)
async def test_retry_message_describes_the_failure_without_claiming_a_connection_issue(
    base_agent, mock_connection_manager, error: Exception, expected: str
) -> None:
    with patch("kolega_code.agent.baseagent.asyncio.sleep", side_effect=_no_sleep):
        await base_agent.handle_llm_error(error)

    content = _status_events(mock_connection_manager)[0].content
    assert content["retry"] is True
    assert content["message"].startswith(expected)
    assert len(content["message"]) <= _STRIP_BUDGET


class _Clock:
    """``time`` as ``baseagent`` sees it, so an outage can outlast the retry budget."""

    def __init__(self) -> None:
        self.offset = 0.0

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    def monotonic(self) -> float:
        return time.monotonic() + self.offset


@pytest.fixture
def clock(base_agent, monkeypatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(baseagent_module, "time", clock)
    return clock


def _script_provider(agent: BaseAgent, *outcomes: Any) -> AsyncMock:
    """Make each model request pop one outcome: a stream to read, or an error to raise."""
    agent.system_prompt = Message(role="system", content=[TextBlock(text="sys")])
    agent.tool_collection = MagicMock()
    agent.tool_collection.get_tool_list = MagicMock(return_value=[])
    llm = FakeLLM(token_script=[100])
    llm.stream = AsyncMock(side_effect=list(outcomes))
    agent.llm = cast(Any, llm)
    agent.log_info = AsyncMock()
    return llm.stream


def _back_online() -> FakeStream:
    return FakeStream(Message(role="assistant", content=[TextBlock(text="back online")], stop_reason="end_turn"))


async def _run_turn(agent: BaseAgent, text: str) -> list[dict]:
    return [chunk async for chunk in agent.process_message_stream(text)]


def _assert_next_turn_recovers(
    stream: AsyncMock, mock_connection_manager, chunks: list[dict], requests_before: int
) -> None:
    assert stream.await_count == requests_before + 2
    assert chunks[-1]["complete"] is True
    retry = [event for event in _status_events(mock_connection_manager) if event.content.get("retry")][-1]
    assert retry.content["attempt"] == 1


#: How long the user is away before trying again, in retry budgets.
_AWAY = [0.0, 2.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("away", _AWAY, ids=["at-once", "after-the-budget-expired"])
async def test_exhausted_retries_do_not_lock_out_the_next_turn(
    base_agent, mock_connection_manager, clock: _Clock, away: float
) -> None:
    cap = base_agent.primary_model_config.rate_limits.loop_max_retries
    stream = _script_provider(
        base_agent,
        *([LLMConnectionError("offline")] * (cap + 1)),
        LLMConnectionError("offline"),
        _back_online(),
    )

    with patch("kolega_code.agent.baseagent.asyncio.sleep", side_effect=_no_sleep):
        with pytest.raises(LLMConnectionError):
            await _run_turn(base_agent, "first")
        assert stream.await_count == cap + 1

        clock.offset = away * base_agent._llm_retry_budget_seconds
        chunks = await _run_turn(base_agent, "second")

    _assert_next_turn_recovers(stream, mock_connection_manager, chunks, requests_before=cap + 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("away", _AWAY, ids=["at-once", "after-the-budget-expired"])
async def test_cancellation_during_the_backoff_does_not_lock_out_the_next_turn(
    base_agent, mock_connection_manager, clock: _Clock, away: float
) -> None:
    """Esc during ``Retrying request…`` ends the turn with the retry state still armed."""
    stream = _script_provider(base_agent, LLMConnectionError("offline"), LLMConnectionError("offline"), _back_online())
    in_backoff = asyncio.Event()
    backoff_released = asyncio.Event()

    async def sleep(delay: float) -> None:
        if delay > 0 and not backoff_released.is_set():
            in_backoff.set()
            await backoff_released.wait()

    with patch("kolega_code.agent.baseagent.asyncio.sleep", side_effect=sleep):
        first = asyncio.create_task(_run_turn(base_agent, "first"))
        await asyncio.wait_for(in_backoff.wait(), timeout=10)
        first.cancel()
        backoff_released.set()
        with pytest.raises(asyncio.CancelledError):
            await first

        clock.offset = away * base_agent._llm_retry_budget_seconds
        chunks = await _run_turn(base_agent, "second")

    _assert_next_turn_recovers(stream, mock_connection_manager, chunks, requests_before=1)
