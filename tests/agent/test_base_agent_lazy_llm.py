from unittest.mock import AsyncMock, Mock

import pytest

from kolega_code.agent.context import AgentContext

from .compaction_helpers import build_agent


def test_base_agent_defers_llm_client_until_first_access(tmp_path, monkeypatch) -> None:
    created: list[str] = []
    client = Mock()

    def create(self, agent_name: str):
        created.append(agent_name)
        return client

    monkeypatch.setattr(AgentContext, "create_llm_client", create)
    agent, _ = build_agent(tmp_path)

    assert created == []
    assert agent.llm is client
    assert agent.llm is client
    assert created == [agent.agent_name]


@pytest.mark.asyncio
async def test_base_agent_cleanup_does_not_create_an_unused_llm_client(tmp_path, monkeypatch) -> None:
    created: list[str] = []
    monkeypatch.setattr(AgentContext, "create_llm_client", lambda self, agent_name: created.append(agent_name))
    agent, _ = build_agent(tmp_path)
    assert agent.tool_collection is not None
    agent.tool_collection.cleanup = AsyncMock()

    await agent.cleanup()

    assert created == []


@pytest.mark.asyncio
async def test_base_agent_cleanup_closes_a_lazily_created_llm_client(tmp_path, monkeypatch) -> None:
    client = Mock()
    client.aclose = AsyncMock()
    monkeypatch.setattr(AgentContext, "create_llm_client", lambda self, agent_name: client)
    agent, _ = build_agent(tmp_path)
    assert agent.tool_collection is not None
    agent.tool_collection.cleanup = AsyncMock()

    assert agent.llm is client
    await agent.cleanup()

    client.aclose.assert_awaited_once_with()


def test_base_agent_llm_stand_in_can_be_replaced_and_removed(tmp_path, monkeypatch) -> None:
    created: list[str] = []
    client = Mock()

    def create(self, agent_name: str):
        created.append(agent_name)
        return client

    monkeypatch.setattr(AgentContext, "create_llm_client", create)
    agent, _ = build_agent(tmp_path)

    agent.llm = client
    assert agent.llm is client
    assert created == []

    del agent.llm
    assert agent.llm is client
    assert created == [agent.agent_name]
