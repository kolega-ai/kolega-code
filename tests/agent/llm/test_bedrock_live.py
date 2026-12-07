"""Key-gated live probes for the Amazon Bedrock Converse provider.

These hit ``https://bedrock-runtime.<region>.amazonaws.com`` for real. Opt in with
``KOLEGA_TEST_LIVE_API=1``, an AWS region (``AWS_REGION`` / ``AWS_DEFAULT_REGION``) and
one of: a Bedrock API key (``AWS_BEARER_TOKEN_BEDROCK``), or AWS credentials
(``AWS_ACCESS_KEY_ID`` + ``AWS_SECRET_ACCESS_KEY``, or a static profile in
``AWS_SHARED_CREDENTIALS_FILE`` / ``~/.aws/credentials``). Read from the repo-root
``.env`` (loaded with python-dotenv — never ``source`` it):

    KOLEGA_TEST_LIVE_API=1 ./run_tests.sh --all tests/agent/llm/test_bedrock_live.py

The Identity Center sign-in path (/login bedrock) is exercised manually: its tokens
live in settings.json, which this harness deliberately does not read.

Each assertion mirrors a fact recorded in ``specs/catalog/bedrock.py`` (documented on
AWS's model cards). When the endpoint disagrees, these fail before the catalog misleads
an agent; a model the account cannot invoke (no model access, not in this region) is
skipped, not failed.
"""

from __future__ import annotations

import base64
import os
import struct
import zlib
from pathlib import Path
from typing import Any, cast

import pytest
from dotenv import load_dotenv

from kolega_code.llm import bedrock
from kolega_code.llm.client import LLMClient
from kolega_code.llm.exceptions import (
    LLMBillingError,
    LLMNotFoundError,
    LLMPermissionDeniedError,
    LLMRateLimitError,
)
from kolega_code.llm.models import (
    ContentBlock,
    ImageBlock,
    Message,
    MessageHistory,
    TextBlock,
    ToolDefinition,
    ToolResult,
)
from kolega_code.llm.specs import MODEL_SPECS, bedrock_catalog, thinking_effort_options

pytestmark = [pytest.mark.integration, pytest.mark.live_api]

DEFAULT_MODEL = bedrock_catalog.DEFAULT_MODEL
MAX_TOKENS = 512
# Errors that mean "this account cannot probe this model right now", not "kolega is wrong".
_UNAVAILABLE = (LLMRateLimitError, LLMBillingError, LLMPermissionDeniedError, LLMNotFoundError)


def _region() -> str:
    load_dotenv(Path(__file__).resolve().parents[3] / ".env", override=False)
    if os.getenv("KOLEGA_TEST_LIVE_API") != "1":
        pytest.skip("set KOLEGA_TEST_LIVE_API=1 to run Amazon Bedrock live tests")
    region = bedrock.normalize_region(os.getenv(bedrock.REGION_ENVS[0]) or os.getenv(bedrock.REGION_ENVS[1]))
    if region is None:
        pytest.skip("Amazon Bedrock live tests need AWS_REGION or AWS_DEFAULT_REGION")
    return region


def _client(region: str, **kwargs: Any) -> LLMClient:
    kind = bedrock.auth_kind(os.environ)
    if kind is None:
        pytest.skip("Amazon Bedrock live tests need AWS_BEARER_TOKEN_BEDROCK or AWS credentials")
    api_key = ""
    if kind == bedrock.AUTH_API_KEY:
        api_key = next(
            (os.environ[name] for name in (bedrock.API_KEY_ENV, *bedrock.API_KEY_ALIASES) if os.environ.get(name)),
            "",
        )
    return LLMClient(provider=bedrock.PROVIDER, api_key=api_key, region=region, max_retries=2, **kwargs)


def _messages(text: str = "Reply with exactly: OK") -> MessageHistory:
    return MessageHistory([Message(role="user", content=[TextBlock(text=text)])])


def _system(prefix_words: int = 0) -> Message:
    blocks: list[ContentBlock] = []
    if prefix_words:
        filler = " ".join(f" guideline{i}" for i in range(prefix_words))
        blocks.append(TextBlock(text=f"Reference material:{filler}.", cache_checkpoint=True, cache_ttl="1h"))
    blocks.append(TextBlock(text="You are a terse assistant."))
    return Message(role="system", content=blocks)


def _weather_tool() -> ToolDefinition:
    return ToolDefinition(
        name="get_weather",
        description="Look up the current weather for a city.",
        parameters=[],
        input_schema={
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    )


def _red_png_b64(size: int = 48) -> str:
    raw = b"".join(b"\x00" + bytes((220, 30, 30)) * size for _ in range(size))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode()


def _featured_models() -> list[str]:
    return [
        model
        for (provider, model), spec in MODEL_SPECS.items()
        if provider == bedrock.PROVIDER and spec.get("featured")
    ]


async def _open(client: LLMClient, **kwargs: Any) -> Any:
    return await cast(Any, client.stream(**kwargs))


@pytest.mark.asyncio
async def test_default_model_text_round_trip_streams_and_generates() -> None:
    region = _region()
    client = _client(region)
    async with await _open(
        client,
        messages=_messages(),
        system=_system(),
        model=DEFAULT_MODEL,
        temperature=1.0,
        max_completion_tokens=MAX_TOKENS,
    ) as stream:
        text_parts = [chunk.text async for chunk in stream if chunk.type == "text"]
        final = await stream.get_final_message()
    assert "".join(part for part in text_parts if part) == final.get_text_content()
    assert final.stop_reason == "end_turn"
    assert final.usage is not None and final.usage.input_tokens is not None and final.usage.input_tokens > 0

    message = await client.generate(
        _messages(), _system(), model=DEFAULT_MODEL, temperature=1.0, max_completion_tokens=MAX_TOKENS
    )
    assert message.stop_reason == "end_turn"
    assert message.usage is not None and message.usage.input_tokens is not None and message.usage.input_tokens > 0


@pytest.mark.asyncio
async def test_tool_round_trip_replays_thinking_signature() -> None:
    region = _region()
    client = _client(region)
    history = _messages("What is the weather in Paris? Use the tool.")
    first = await client.generate(
        history,
        _system(),
        model=DEFAULT_MODEL,
        temperature=1.0,
        max_completion_tokens=MAX_TOKENS,
        tools=[_weather_tool()],
    )
    assert first.stop_reason == "tool_use", first.get_text_content()
    assert first.tool_calls and first.tool_calls[0].name == "get_weather"
    history.append(first)
    history.append(
        Message(
            role="user",
            content=[
                ToolResult(tool_use_id=first.tool_calls[0].id, name="get_weather", is_error=False, content="18C, clear")
            ],
        )
    )
    second = await client.generate(
        history,
        _system(),
        model=DEFAULT_MODEL,
        temperature=1.0,
        max_completion_tokens=MAX_TOKENS,
        tools=[_weather_tool()],
    )
    assert second.stop_reason == "end_turn"


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
async def test_claude_effort_ladder_is_accepted(effort: str) -> None:
    region = _region()
    if effort not in thinking_effort_options(bedrock.PROVIDER, DEFAULT_MODEL):
        pytest.skip(f"{DEFAULT_MODEL} documents no '{effort}' effort")
    client = _client(region)
    message = await client.generate(
        _messages(),
        _system(),
        model=DEFAULT_MODEL,
        temperature=1.0,
        max_completion_tokens=MAX_TOKENS,
        thinking=effort,
    )
    assert message.stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_max_tokens_is_honored_honestly() -> None:
    region = _region()
    client = _client(region)
    message = await client.generate(
        _messages("Write a 2000-word essay on the history of computing."),
        _system(),
        model=DEFAULT_MODEL,
        temperature=1.0,
        max_completion_tokens=64,
    )
    assert message.stop_reason == "max_tokens"
    assert message.usage is not None
    assert message.usage.output_tokens is not None and message.usage.output_tokens <= 64


@pytest.mark.asyncio
async def test_cache_read_is_reported_on_a_repeated_prefix() -> None:
    region = _region()
    client = _client(region)
    system = _system(prefix_words=1500)
    first = await client.generate(
        _messages(), system, model=DEFAULT_MODEL, temperature=1.0, max_completion_tokens=MAX_TOKENS
    )
    second = await client.generate(
        _messages("Reply with exactly: OK again"),
        system,
        model=DEFAULT_MODEL,
        temperature=1.0,
        max_completion_tokens=MAX_TOKENS,
    )
    assert first.usage is not None and second.usage is not None
    written = (first.usage.cache_write_input_tokens or 0) + (second.usage.cache_write_input_tokens or 0)
    read = second.usage.cache_read_input_tokens or 0
    assert written > 0 or read > 0, (first.usage, second.usage)
    assert (second.usage.input_tokens or 0) >= read


@pytest.mark.asyncio
async def test_vision_is_accepted_for_a_vision_model() -> None:
    region = _region()
    if not MODEL_SPECS[(bedrock.PROVIDER, DEFAULT_MODEL)].get("supports_vision"):
        pytest.skip(f"{DEFAULT_MODEL} does not document image input")
    client = _client(region)
    history = MessageHistory(
        [
            Message(
                role="user",
                content=[
                    TextBlock(text="What color is this image? One word."),
                    ImageBlock(image_type="base64", media_type="image/png", data=_red_png_b64()),
                ],
            )
        ]
    )
    message = await client.generate(
        history, _system(), model=DEFAULT_MODEL, temperature=1.0, max_completion_tokens=MAX_TOKENS
    )
    assert message.stop_reason == "end_turn"
    assert "red" in message.get_text_content().lower()


@pytest.mark.asyncio
async def test_stream_usage_is_cache_inclusive() -> None:
    region = _region()
    client = _client(region)
    async with await _open(
        client,
        messages=_messages(),
        system=_system(),
        model=DEFAULT_MODEL,
        temperature=1.0,
        max_completion_tokens=MAX_TOKENS,
    ) as stream:
        async for _chunk in stream:
            pass
        final = await stream.get_final_message()
        observation = stream.get_usage_observation()
    assert observation.complete is True
    assert final.usage is not None and final.usage.input_tokens is not None
    raw = final.usage_metadata
    assert final.usage.input_tokens == raw.get("input_tokens", 0) + raw.get("cache_read_input_tokens", 0) + raw.get(
        "cache_write_input_tokens", 0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("model", _featured_models())
async def test_featured_model_answers_a_tiny_prompt(model: str) -> None:
    """Exercise every featured model with the real agent-loop wire shape (stream + tools + cache checkpoints)."""
    region = _region()
    client = _client(region)
    tool = _weather_tool()
    tool.cache_checkpoint = True
    tool.cache_ttl = "1h"
    system = Message(
        role="system",
        content=[TextBlock(text="You are a terse assistant.", cache_checkpoint=True, cache_ttl="1h")],
    )
    messages = MessageHistory(
        [Message(role="user", content=[TextBlock(text="Reply with exactly: OK", cache_checkpoint=True)])]
    )
    try:
        async with await _open(
            client,
            messages=messages,
            system=system,
            model=model,
            temperature=1.0,
            max_completion_tokens=MAX_TOKENS,
            tools=[tool],
        ) as stream:
            async for _chunk in stream:
                pass
            message = await stream.get_final_message()
    except _UNAVAILABLE as exc:
        pytest.skip(f"{model} is not invokable for this account/region: {exc}")
    assert message.stop_reason in ("end_turn", "max_tokens", "tool_use")
    assert message.usage is not None
    assert message.usage.input_tokens is not None and message.usage.input_tokens > 0
    # Fail loudly if the catalog's bedrock_cache_points had to be saved by the runtime fallback.
    assert not getattr(client.provider, "_cache_points_disabled", set()), (
        f"{model} triggered the runtime cachePoint fallback; update bedrock_cache_points in bedrock_catalog.py"
    )
