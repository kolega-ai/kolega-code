"""``BaseAgent.cleanup`` releases the agent's LLM client
(kolega-ai/kolega-code#1349)."""

from __future__ import annotations

import asyncio
import gc
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

import kolega_code.agent.baseagent as baseagent_module
from kolega_code.llm.client import LLMClient
from kolega_code.llm.models import Message, MessageHistory, TextBlock

from tests.agent.compaction_helpers import FakeLLM, build_agent

from ._stub_llm_server import StubLLMServer, collect_stranded_clients


def _agent(tmp_path, llm: Any = None) -> Any:
    agent, _ = build_agent(tmp_path)
    agent.tool_collection = MagicMock()
    agent.tool_collection.cleanup = AsyncMock()
    agent.log_warning = AsyncMock()
    if llm is not None:
        agent.llm = llm
    return agent


class _GatedClose:
    """A client whose close blocks until released, then records that it finished."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = asyncio.Event()

    async def aclose(self) -> None:
        self.entered.set()
        await self.release.wait()
        self.finished.set()


@pytest.mark.asyncio
async def test_cleanup_awaits_the_llm_client_close(tmp_path) -> None:
    llm = Mock()
    llm.aclose = AsyncMock()
    agent = _agent(tmp_path, llm)

    await agent.cleanup()

    llm.aclose.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("llm_factory", "drop_attribute"),
    [(lambda: FakeLLM(), False), (Mock, False), (None, True)],
    ids=["FakeLLM", "Mock", "missing"],
)
async def test_cleanup_tolerates_an_llm_stand_in_without_aclose(tmp_path, llm_factory, drop_attribute: bool) -> None:
    agent = _agent(tmp_path)
    if drop_attribute:
        del agent.llm
    else:
        agent.llm = llm_factory()

    await agent.cleanup()

    agent.tool_collection.cleanup.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_cleanup_closes_the_llm_client_after_tool_cleanup_fails(tmp_path) -> None:
    llm = Mock()
    llm.aclose = AsyncMock()
    agent = _agent(tmp_path, llm)
    agent.tool_collection.cleanup = AsyncMock(side_effect=RuntimeError("tool cleanup failed"))

    with pytest.raises(RuntimeError, match="tool cleanup failed"):
        await agent.cleanup()

    llm.aclose.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_cleanup_logs_a_failed_llm_close_and_still_completes(tmp_path) -> None:
    llm = Mock()
    llm.aclose = AsyncMock(side_effect=RuntimeError("close failed"))
    agent = _agent(tmp_path, llm)

    await agent.cleanup()

    agent.tool_collection.cleanup.assert_awaited_once_with()
    agent.log_warning.assert_awaited_once()
    assert "close failed" in agent.log_warning.await_args.args[0]


@pytest.mark.asyncio
async def test_llm_close_finishes_when_cleanup_is_cancelled(tmp_path) -> None:
    llm = _GatedClose()
    agent = _agent(tmp_path, llm)

    cleanup = asyncio.create_task(agent.cleanup())
    await asyncio.wait_for(llm.entered.wait(), timeout=10)
    cleanup.cancel()
    llm.release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(cleanup, timeout=10)

    assert llm.finished.is_set()


@pytest.mark.asyncio
async def test_llm_close_wait_is_bounded_and_the_close_is_not_abandoned(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(baseagent_module, "_LLM_CLIENT_CLOSE_TIMEOUT", 0.2)
    llm = _GatedClose()
    agent = _agent(tmp_path, llm)
    # The retained set is process-wide; other tests may hold entries of their own.
    retained_before = set(baseagent_module._STREAM_CLEANUP_TASKS)

    await agent.cleanup()

    assert not llm.finished.is_set()
    assert len(baseagent_module._STREAM_CLEANUP_TASKS - retained_before) == 1
    llm.release.set()
    await asyncio.wait_for(llm.finished.wait(), timeout=10)
    # The retention is dropped in the task's done-callback, a loop iteration later.
    for _ in range(10):
        await asyncio.sleep(0)
    assert not (baseagent_module._STREAM_CLEANUP_TASKS - retained_before)


def test_agent_cleaned_up_on_its_own_loop_leaves_nothing_for_the_next_loop(tmp_path, stub_llm: StubLLMServer) -> None:
    """A task worker runs each job on its own loop; the next job must not inherit a failure."""
    collect_stranded_clients()

    async def job_one() -> Any:
        agent = _agent(tmp_path)
        agent.llm = LLMClient(
            provider="custom:stub-agent",
            api_key="stub-key",
            base_url=stub_llm.base_url,
            api_style="openai_responses",
            max_retries=0,
            model="stub-model",
        )
        messages = MessageHistory([Message(role="user", content=[TextBlock(text="ping")])])
        system = Message(role="system", content=[TextBlock(text="You are a helpful assistant.")])
        message = await agent.llm.generate(model="stub-model", messages=messages, system=system)
        assert message.get_text_content() == "pong"
        assert stub_llm.open_connections >= 1
        await agent.cleanup()
        return agent

    async def job_two() -> list[dict[str, Any]]:
        reported: list[dict[str, Any]] = []
        asyncio.get_running_loop().set_exception_handler(lambda _loop, context: reported.append(context))
        holder.pop("agent")
        for _ in range(5):
            gc.collect()
            await asyncio.sleep(0)
        return reported

    holder: dict[str, Any] = {"agent": asyncio.run(job_one())}
    reported = asyncio.run(job_two())

    assert reported == []
    assert stub_llm.open_connections == 0
