"""Vendor-client teardown: pooled connections are released when the owner closes
its client, on the loop that opened them (kolega-ai/kolega-code#1349).

Every request below goes to the keep-alive stub in ``_stub_llm_server.py``, which
counts its open connections.
"""

from __future__ import annotations

import asyncio
import gc
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from google.genai import Client as genai_client
from google.genai import types as genai_types
from openai import APIConnectionError

from kolega_code.auth.tokens import ChatGPTTokenManager, OAuthTokens
from kolega_code.llm.client import LLMClient, aclose_client
from kolega_code.llm.models import Message, MessageHistory, TextBlock
from kolega_code.llm.providers import tinker as tinker_provider
from kolega_code.llm.providers.anthropic import AnthropicProvider
from kolega_code.llm.providers.base import BaseLLMProvider
from kolega_code.llm.providers.bedrock import BedrockProvider
from kolega_code.llm.providers.chatgpt_oauth import ChatGPTOAuthProvider
from kolega_code.llm.providers.deepseek_responses import DeepSeekResponsesProvider
from kolega_code.llm.providers.google import GoogleProvider
from kolega_code.llm.providers.mistral import MistralProvider
from kolega_code.llm.providers.openai_responses import OpenAIResponsesProvider
from kolega_code.llm.providers.perplexity_responses import PerplexityResponsesProvider

from ._stub_llm_server import StubLLMServer, await_open_connections, collect_stranded_clients

SYSTEM = Message(role="system", content=[TextBlock(text="You are a helpful assistant.")])
CLOSED_CLIENT_ERROR = "client has been closed"
API_STYLES = [("openai_chat", "/chat/completions"), ("openai_responses", "/responses"), ("anthropic", "/messages")]


def _ping() -> MessageHistory:
    return MessageHistory([Message(role="user", content=[TextBlock(text="ping")])])


def _stub_client(api_style: str, server: StubLLMServer) -> LLMClient:
    return LLMClient(
        provider=f"custom:stub-{api_style}",
        api_key="stub-key",
        base_url=server.base_url,
        api_style=api_style,
        max_retries=0,
        model="stub-model",
    )


async def _generate(client: LLMClient) -> str:
    message = await client.generate(model="stub-model", system=SYSTEM, messages=_ping(), max_completion_tokens=16)
    return str(message.get_text_content())


@pytest.mark.parametrize(("api_style", "path"), API_STYLES)
@pytest.mark.asyncio
async def test_llm_client_releases_its_connection_when_closed(stub_llm, api_style: str, path: str) -> None:
    async with _stub_client(api_style, stub_llm) as client:
        assert await _generate(client) == "pong"

        assert len(stub_llm.requests) == 1
        assert stub_llm.requests[0].endswith(path)
        assert stub_llm.open_connections >= 1

    await await_open_connections(stub_llm, 0)


@pytest.mark.parametrize(
    ("provider_class", "provider_name"),
    [
        (OpenAIResponsesProvider, "openai"),
        (DeepSeekResponsesProvider, "deepseek"),
        (PerplexityResponsesProvider, "perplexity_agent"),
        (AnthropicProvider, "anthropic"),
    ],
)
@pytest.mark.asyncio
async def test_sdk_provider_releases_its_connection_when_closed(
    stub_llm, provider_class: Callable[..., BaseLLMProvider], provider_name: str
) -> None:
    provider = provider_class(
        api_key="stub-key", max_retries=0, base_url=stub_llm.base_url, provider_name=provider_name
    )

    message = await provider.generate(messages=_ping(), system=SYSTEM)

    assert message.get_text_content() == "pong"
    assert stub_llm.open_connections >= 1
    await provider.aclose()
    await await_open_connections(stub_llm, 0)
    await provider.aclose()


@pytest.mark.asyncio
async def test_mistral_provider_releases_its_raw_httpx_connection(stub_llm) -> None:
    provider = MistralProvider(api_key="stub-key", base_url=stub_llm.base_url)

    await provider.async_client.get("models")
    assert stub_llm.open_connections >= 1
    await provider.aclose()

    assert provider.async_client.is_closed
    await await_open_connections(stub_llm, 0)


@pytest.mark.asyncio
async def test_bedrock_provider_closes_only_a_client_it_created(stub_llm) -> None:
    provider = BedrockProvider(api_key="stub-key", max_retries=0, region="us-east-1")

    await provider.aclose()
    assert provider._client is None

    http = provider.async_client
    await http.get(f"{stub_llm.base_url}/models")
    assert stub_llm.open_connections >= 1
    await provider.aclose()

    assert http.is_closed
    await await_open_connections(stub_llm, 0)


@pytest.mark.filterwarnings("ignore:Inheritance class AiohttpClientSession:DeprecationWarning")
@pytest.mark.asyncio
async def test_google_provider_closes_the_session_its_async_client_opened(stub_llm) -> None:
    # google-genai opens one aiohttp session per loop, lazily, so only a session
    # that was used has anything to release.
    provider = GoogleProvider(api_key="stub-key")
    provider.async_client = genai_client(
        api_key="stub-key", http_options=genai_types.HttpOptions(base_url=stub_llm.base_url)
    )

    await provider.async_client.aio.models.list()
    assert stub_llm.open_connections >= 1
    await provider.aclose()

    await await_open_connections(stub_llm, 0)
    served = len(stub_llm.requests)
    with pytest.raises(Exception, match=CLOSED_CLIENT_ERROR):
        provider.async_client.models.list()
    assert len(stub_llm.requests) == served


@pytest.mark.asyncio
async def test_chatgpt_oauth_provider_closes_the_http_client_it_supplies(stub_llm) -> None:
    tokens = OAuthTokens(access_token="at", refresh_token="rt", expires_at=10**12, account_id="acct_1", plan_type="pro")
    provider = ChatGPTOAuthProvider(
        token_manager=ChatGPTTokenManager(tokens), max_retries=0, base_url=stub_llm.base_url
    )

    await provider.aclose()

    with pytest.raises(APIConnectionError) as refused:
        await provider.async_client.models.list()
    assert CLOSED_CLIENT_ERROR in str(refused.value.__cause__)


@pytest.mark.asyncio
async def test_tinker_provider_aclose_is_a_no_op() -> None:
    if not tinker_provider._NATIVE_STACK_AVAILABLE:
        pytest.skip("optional tinker extra is not installed")
    provider = tinker_provider.TinkerProvider(api_key="stub-key", model="Qwen/Qwen3-8B")

    await provider.aclose()
    await provider.aclose()

    assert provider.async_client is None


@pytest.mark.parametrize(
    "provider_factory",
    [
        lambda: OpenAIResponsesProvider(api_key="stub-key", base_url="http://127.0.0.1:9/v1", provider_name="openai"),
        lambda: DeepSeekResponsesProvider(
            api_key="stub-key", base_url="http://127.0.0.1:9/v1", provider_name="deepseek"
        ),
        lambda: AnthropicProvider(api_key="stub-key", base_url="http://127.0.0.1:9/v1", provider_name="anthropic"),
        lambda: MistralProvider(api_key="stub-key", base_url="http://127.0.0.1:9/v1"),
        lambda: BedrockProvider(api_key="stub-key", region="us-east-1"),
        lambda: GoogleProvider(api_key="stub-key"),
    ],
    ids=["openai_responses", "deepseek_responses", "anthropic", "mistral", "bedrock", "google"],
)
@pytest.mark.asyncio
async def test_aclose_is_idempotent_and_safe_before_first_use(provider_factory) -> None:
    provider = provider_factory()

    await provider.aclose()
    await provider.aclose()


@pytest.mark.asyncio
async def test_context_manager_closes_client_when_the_request_fails(stub_llm) -> None:
    with pytest.raises(Exception, match="turn failed"):
        async with _stub_client("openai_chat", stub_llm) as client:
            await _generate(client)
            raise RuntimeError("turn failed after a successful request")

    await await_open_connections(stub_llm, 0)


class _LeakyClient(LLMClient):
    """An ``LLMClient`` whose close always fails."""

    async def aclose(self) -> None:
        raise RuntimeError("close failed")


def _leaky_client(stub_llm: StubLLMServer) -> _LeakyClient:
    return _LeakyClient(
        provider="custom:stub-leaky",
        api_key="stub-key",
        base_url=stub_llm.base_url,
        api_style="openai_chat",
        max_retries=0,
        model="stub-model",
    )


@pytest.mark.asyncio
async def test_context_manager_does_not_mask_a_request_error_with_a_close_failure(stub_llm: StubLLMServer) -> None:
    with pytest.raises(RuntimeError, match="the request itself failed"):
        async with _leaky_client(stub_llm) as client:
            await _generate(client)
            raise RuntimeError("the request itself failed")

    # The leak is the point of the stand-in, not something to hand to a later test.
    await client.provider.aclose()


@pytest.mark.asyncio
async def test_context_manager_surfaces_a_close_failure_after_a_successful_request(stub_llm: StubLLMServer) -> None:
    with pytest.raises(RuntimeError, match="close failed"):
        async with _leaky_client(stub_llm) as client:
            await _generate(client)

    await client.provider.aclose()
    await await_open_connections(stub_llm, 0)


@pytest.mark.asyncio
async def test_aclose_client_leaves_stand_ins_without_aclose_alone() -> None:
    class Bare:
        pass

    await aclose_client(Bare())
    await aclose_client(None)

    plain_mock = Mock()
    await aclose_client(plain_mock)
    plain_mock.aclose.assert_not_called()

    async_mock = AsyncMock()
    await aclose_client(async_mock)
    async_mock.aclose.assert_awaited_once()


def _drop_on_a_later_loop(owner: Any) -> list[dict[str, Any]]:
    """Run ``owner``'s collection on a second loop and return what asyncio reports."""
    collect_stranded_clients()

    async def job_two() -> list[dict[str, Any]]:
        reported: list[dict[str, Any]] = []
        asyncio.get_running_loop().set_exception_handler(lambda _loop, context: reported.append(context))
        holder.pop("owner")
        for _ in range(5):
            gc.collect()
            await asyncio.sleep(0)
        return reported

    holder: dict[str, Any] = {"owner": owner}
    return asyncio.run(job_two())


@pytest.mark.parametrize("api_style", [style for style, _ in API_STYLES])
def test_client_dropped_on_a_later_loop_leaves_no_unretrieved_error(stub_llm, api_style: str) -> None:
    """A task worker runs each job on its own loop; the next job must not inherit a failure."""

    async def job_one() -> LLMClient:
        client = _stub_client(api_style, stub_llm)
        await _generate(client)
        await client.aclose()
        return client

    reported = _drop_on_a_later_loop(asyncio.run(job_one()))

    assert reported == []
    assert stub_llm.open_connections == 0


def test_deepseek_provider_dropped_on_a_later_loop_leaves_no_unretrieved_error(stub_llm) -> None:
    async def job_one() -> DeepSeekResponsesProvider:
        provider = DeepSeekResponsesProvider(
            api_key="stub-key", max_retries=0, base_url=stub_llm.base_url, provider_name="deepseek"
        )
        await provider.generate(messages=_ping(), system=SYSTEM)
        await provider.aclose()
        return provider

    reported = _drop_on_a_later_loop(asyncio.run(job_one()))

    assert reported == []
    assert stub_llm.open_connections == 0
