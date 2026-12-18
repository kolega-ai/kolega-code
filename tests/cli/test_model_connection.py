from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from kolega_code.cli.config import key_status
from kolega_code.cli.model_connection import test_model_connection as run_model_connection_probe
from kolega_code.config import ModelProvider
from kolega_code.llm.exceptions import LLMAuthenticationError
from kolega_code.llm.models import Message, TextBlock


PROBE_MODEL = "claude-opus-5"


async def _probe(**kwargs):
    """Probe the Anthropic credential, the way the Providers page does."""
    return await run_model_connection_probe(ModelProvider.ANTHROPIC, PROBE_MODEL, api_key="test-key", **kwargs)


@pytest.mark.asyncio
async def test_model_connection_sends_a_tiny_tool_free_request(tmp_path: Path) -> None:
    calls: dict[str, object] = {}

    class FakeClient:
        async def generate(self, **kwargs):
            calls["generate"] = kwargs
            return Message(role="assistant", content=[TextBlock(text="OK")])

    def factory(**kwargs):
        calls["factory"] = kwargs
        return FakeClient()

    result = await _probe(client_factory=factory)

    assert result.ok is True
    assert PROBE_MODEL in result.message
    factory_args = calls["factory"]
    assert isinstance(factory_args, dict)
    assert factory_args["provider"] == ModelProvider.ANTHROPIC
    assert factory_args["api_key"] == "test-key"
    assert factory_args["max_retries"] == 0
    request = calls["generate"]
    assert isinstance(request, dict)
    assert request["max_completion_tokens"] == 32
    assert request["tools"] == []
    # The Anthropic provider family requires a system message; the probe must
    # always send one or Test Connection dies on its assert (thinking_machines,
    # anthropic, moonshot, zai, kimi_coding).
    system = request["system"]
    assert system.role == "system"
    assert system.get_text_content() == "Reply with OK."
    history = request["messages"]
    assert history[0].content[0].text == "Reply with OK."


@pytest.mark.asyncio
async def test_model_connection_satisfies_anthropic_family_system_requirement(tmp_path: Path) -> None:
    """The probe request must not trip AnthropicProvider's `assert system is not None`."""

    class FakeAnthropicFamilyClient:
        async def generate(self, **kwargs):
            # Mirrors kolega_code/llm/providers/anthropic.py: system is required.
            assert kwargs["system"] is not None
            return Message(role="assistant", content=[TextBlock(text="OK")])

    result = await _probe(client_factory=lambda **_kwargs: FakeAnthropicFamilyClient())

    assert result.ok is True


@pytest.mark.asyncio
async def test_model_connection_normalizes_authentication_errors(tmp_path: Path) -> None:
    def factory(**_kwargs):
        raise LLMAuthenticationError("bad key", provider="anthropic")

    result = await _probe(client_factory=factory)

    assert result.ok is False
    assert "could not authenticate" in result.message
    assert "test-key" not in result.message


@pytest.mark.asyncio
async def test_model_connection_times_out(tmp_path: Path) -> None:
    class SlowClient:
        async def generate(self, **_kwargs):
            await asyncio.sleep(1)
            return Message(role="assistant", content=[TextBlock(text="OK")])

    result = await _probe(client_factory=lambda **_kwargs: SlowClient(), timeout=0.001)

    assert result.ok is False
    assert result.message == "Connection test timed out after 0.001 seconds."


def test_local_provider_credential_status_is_not_required(tmp_path: Path) -> None:
    assert key_status(ModelProvider.LLAMA.value, tmp_path) == "not required for the local provider"


@pytest.mark.asyncio
async def test_model_connection_threads_usage_ledger_only_when_set(tmp_path: Path) -> None:
    from kolega_code.llm.ledger import UsageLedger

    calls: list[dict] = []

    class FakeClient:
        async def generate(self, **kwargs):
            return Message(role="assistant", content=[TextBlock(text="OK")])

    def factory(**kwargs):
        calls.append(kwargs)
        return FakeClient()

    await _probe(client_factory=factory)
    assert "usage_ledger" not in calls[0]

    ledger = UsageLedger()
    await _probe(client_factory=factory, usage_ledger=ledger)
    assert calls[1]["usage_ledger"] is ledger


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["ok", "error", "timeout"])
async def test_model_connection_closes_the_client_it_built(outcome: str) -> None:
    close = AsyncMock()

    class ProbeClient:
        aclose = close

        async def generate(self, **_kwargs):
            if outcome == "error":
                raise LLMAuthenticationError("bad key", provider="anthropic")
            if outcome == "timeout":
                await asyncio.sleep(10)
            return Message(role="assistant", content=[TextBlock(text="OK")])

    result = await _probe(client_factory=lambda **_kwargs: ProbeClient(), timeout=0.001 if outcome == "timeout" else 5)

    assert result.ok is (outcome == "ok")
    close.assert_awaited_once_with()
