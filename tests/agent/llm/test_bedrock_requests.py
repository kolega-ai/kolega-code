"""Amazon Bedrock Converse request shaping, credentials, transport, and streaming (no network)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Callable, Optional, cast

import httpx
import pytest

from kolega_code.auth.aws_sso import AwsCredentials
from kolega_code.llm import bedrock
from kolega_code.llm.client import LLMClient
from kolega_code.llm.exceptions import (
    LLMAuthenticationError,
    LLMContextWindowExceededError,
    LLMError,
    LLMInternalServerError,
    LLMInvalidRequestError,
    LLMNotFoundError,
    LLMRateLimitError,
)
from kolega_code.llm.models import (
    ImageBlock,
    Message,
    MessageHistory,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    ToolDefinition,
    ToolResult,
)
from kolega_code.llm.providers import bedrock as bedrock_module
from kolega_code.llm.providers.bedrock import (
    FALLBACK_MAX_TOKENS,
    BedrockProvider,
    converse_url,
    render_messages,
    render_system,
    render_tools,
)
from kolega_code.llm.providers.models import GenerationParams
from kolega_code.llm.specs import MODEL_SPECS
from kolega_code.llm.specs.types import ThinkingEffortSpec

from ._bedrock_stream_helpers import (
    converse_response,
    converse_stream_events,
    encode_events,
    encode_frame,
    unknown_route_envelope,
)

PROVIDER = bedrock.PROVIDER
REGION = "us-east-1"
BASE_URL = f"https://bedrock-runtime.{REGION}.amazonaws.com"
MODEL = "anthropic.claude-sonnet-5"
FAKE_KEY = "fake-bedrock-bearer-key-for-tests"
MESSAGES = MessageHistory([Message(role="user", content=[TextBlock(text="hi")])])
SYSTEM = Message(role="system", content=[TextBlock(text="be brief")])

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture(autouse=True)
def _no_ambient_aws_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        bedrock.API_KEY_ENV,
        *bedrock.API_KEY_ALIASES,
        *bedrock.REGION_ENVS,
        bedrock.ACCESS_KEY_ENV,
        bedrock.SECRET_KEY_ENV,
        bedrock.SESSION_TOKEN_ENV,
        bedrock.PROFILE_ENV,
        bedrock.SHARED_CREDENTIALS_FILE_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(bedrock.SHARED_CREDENTIALS_FILE_ENV, "/nonexistent/aws-credentials")


@pytest.fixture(autouse=True)
def _fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(bedrock_module.asyncio, "sleep", _no_sleep)


def _catalog(monkeypatch: pytest.MonkeyPatch, model: str = MODEL, **overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "context_length": 200_000,
        "max_completion_tokens": 64_000,
        "input_budget": "window_minus_output",
        "default_temperature": 1.0,
        "supports_vision": True,
        "bedrock_family": "anthropic",
        "bedrock_profiles": {
            "global": f"global.{model}",
            "geo": [f"us.{model}", f"eu.{model}"],
        },
        "cache_ttl_1h": True,
    }
    spec.update(overrides)
    monkeypatch.setitem(MODEL_SPECS, (PROVIDER, model), spec)
    return spec


def _provider(handler: Handler, **kwargs: Any) -> BedrockProvider:
    kwargs.setdefault("api_key", FAKE_KEY)
    kwargs.setdefault("region", REGION)
    kwargs.setdefault("max_retries", 2)
    provider = BedrockProvider(**kwargs)
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return provider


def _json_response(payload: dict[str, Any], status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload)


def _capture(response: httpx.Response) -> tuple[list[httpx.Request], Handler]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return response

    return seen, handler


def _stream_response(events: Optional[list[tuple[str, Any]]] = None) -> httpx.Response:
    body = encode_events(converse_stream_events() if events is None else events)
    return httpx.Response(200, headers={"content-type": "application/vnd.amazon.eventstream"}, content=body)


def _read_tool() -> ToolDefinition:
    return ToolDefinition(
        name="read",
        description="Read a file",
        parameters=[],
        input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
    )


# ---------------------------------------------------------------- client wiring


def test_client_uses_bedrock_provider_and_forwards_region_and_credentials() -> None:
    class _Manager:
        pass

    manager = _Manager()
    client = LLMClient(provider=PROVIDER, api_key=FAKE_KEY, region=REGION, token_manager=manager)

    assert isinstance(client.provider, BedrockProvider)
    assert client.provider.provider_name == PROVIDER
    assert client.provider.region == REGION
    assert client.provider.base_url_resolved == BASE_URL
    assert client.provider.credential_provider is manager


def test_client_without_region_falls_back_to_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(bedrock.REGION_ENVS[0], "eu-west-1")

    provider = LLMClient(provider=PROVIDER, api_key=FAKE_KEY).provider

    assert isinstance(provider, BedrockProvider)
    assert provider.region == "eu-west-1"
    assert provider.base_url_resolved == "https://bedrock-runtime.eu-west-1.amazonaws.com"


@pytest.mark.asyncio
@pytest.mark.parametrize("budgeted", [False, True])
async def test_client_stream_awaits_to_a_context_manager(monkeypatch: pytest.MonkeyPatch, budgeted: bool) -> None:
    """The agent loop awaits ``LLMClient.stream()`` to obtain the context manager."""
    _catalog(monkeypatch, context_length=200_000, max_completion_tokens=64_000)
    seen, handler = _capture(_stream_response())
    kwargs: dict[str, Any] = {"context_window_tokens": 100_000, "max_output_tokens": 10_000} if budgeted else {}
    client = LLMClient(provider=PROVIDER, api_key=FAKE_KEY, region=REGION, **kwargs)
    assert isinstance(client.provider, BedrockProvider)
    client.provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    stream = await cast(Any, client.stream(MESSAGES, SYSTEM, model=MODEL, max_completion_tokens=256))
    async with stream:
        async for _chunk in stream:
            pass
        final = await stream.get_final_message()

    assert final.get_text_content() == "Hello"
    assert json.loads(seen[0].content)["inferenceConfig"]["maxTokens"] == 256


# ---------------------------------------------------------------- rendering


def test_converse_url_keeps_model_id_characters_unencoded() -> None:
    url = converse_url(BASE_URL, "us.anthropic.claude-sonnet-4-5-20250929-v1:0", stream=True)

    assert url == f"{BASE_URL}/model/us.anthropic.claude-sonnet-4-5-20250929-v1:0/converse-stream"


def test_system_and_cache_points_follow_checkpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    system = Message(
        role="system",
        content=[TextBlock(text="tools intro", cache_checkpoint=True, cache_ttl="1h"), TextBlock(text="rest")],
    )

    assert render_system(system, allow_ttl_1h=True) == [
        {"text": "tools intro"},
        {"cachePoint": {"type": "default", "ttl": "1h"}},
        {"text": "rest"},
    ]
    assert render_system(system, allow_ttl_1h=False) == [
        {"text": "tools intro"},
        {"cachePoint": {"type": "default"}},
        {"text": "rest"},
    ]


def test_thinking_blocks_never_receive_cache_points() -> None:
    history = MessageHistory(
        [Message(role="assistant", content=[ThinkingBlock(thinking="hmm", signature="sig", cache_checkpoint=True)])]
    )

    assert render_messages(history, allow_ttl_1h=True) == [
        {
            "role": "assistant",
            "content": [{"reasoningContent": {"reasoningText": {"text": "hmm", "signature": "sig"}}}],
        }
    ]


def test_tool_round_trip_rendering_keeps_reasoning_before_tool_use() -> None:
    history = MessageHistory(
        [
            Message(
                role="assistant",
                content=[
                    TextBlock(text="let me look"),
                    ThinkingBlock(thinking="plan", signature="sig-1"),
                    ToolCall(id="toolu_1", name="read", input={"path": "a.txt"}, cache_checkpoint=True),
                ],
            ),
            Message(
                role="user",
                content=[
                    ToolResult(
                        tool_use_id="toolu_1",
                        name="read",
                        is_error=False,
                        content=[
                            TextBlock(text="contents"),
                            ImageBlock(image_type="base64", media_type="image/png", data="AAA="),
                        ],
                    ),
                    ToolResult(tool_use_id="toolu_2", name="shell", is_error=True, content=""),
                ],
            ),
        ]
    )

    rendered = render_messages(history, allow_ttl_1h=False)

    assert rendered[0]["content"] == [
        {"text": "let me look"},
        {"reasoningContent": {"reasoningText": {"text": "plan", "signature": "sig-1"}}},
        {"toolUse": {"toolUseId": "toolu_1", "name": "read", "input": {"path": "a.txt"}}},
        {"cachePoint": {"type": "default"}},
    ]
    assert rendered[1]["content"] == [
        {
            "toolResult": {
                "toolUseId": "toolu_1",
                "status": "success",
                "content": [{"text": "contents"}, {"image": {"format": "png", "source": {"bytes": "AAA="}}}],
            }
        },
        {"toolResult": {"toolUseId": "toolu_2", "status": "error", "content": [{"text": "Tool execution error"}]}},
    ]


def test_unsigned_and_redacted_thinking() -> None:
    unsigned = MessageHistory([Message(role="assistant", content=[ThinkingBlock(thinking="draft")])])
    redacted = MessageHistory([Message(role="assistant", content=[RedactedThinkingBlock(data="opaque")])])

    assert render_messages(unsigned, allow_ttl_1h=True) == []
    assert render_messages(redacted, allow_ttl_1h=True) == [
        {"role": "assistant", "content": [{"reasoningContent": {"redactedContent": "opaque"}}]}
    ]


@pytest.mark.asyncio
async def test_system_prompt_folds_into_the_first_user_turn_when_the_model_has_no_system_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _catalog(monkeypatch, supports_system=False)
    seen, handler = _capture(_json_response(converse_response()))
    provider = _provider(handler)
    history = MessageHistory(
        [
            Message(role="user", content=[TextBlock(text="first")]),
            Message(role="assistant", content=[TextBlock(text="reply")]),
            Message(role="user", content=[TextBlock(text="second")]),
        ]
    )

    await provider.generate(history, SYSTEM, None, model=MODEL)

    body = json.loads(seen[0].content)
    assert "system" not in body
    assert body["messages"][0]["content"] == [{"text": "be brief"}, {"text": "first"}]
    assert body["messages"][1]["content"] == [{"text": "reply"}]
    assert body["messages"][2]["content"] == [{"text": "second"}]


@pytest.mark.asyncio
async def test_system_prompt_stays_a_system_block_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _catalog(monkeypatch)
    seen, handler = _capture(_json_response(converse_response()))
    provider = _provider(handler)

    await provider.generate(MESSAGES, SYSTEM, None, model=MODEL)

    body = json.loads(seen[0].content)
    assert body["system"] == [{"text": "be brief"}]
    assert body["messages"] == [{"role": "user", "content": [{"text": "hi"}]}]


def test_tools_render_specs_with_a_sibling_cache_point() -> None:
    marked = ToolDefinition(
        name="grep", description="Search", parameters=[], input_schema={"type": "object"}, cache_checkpoint=True
    )

    tools = render_tools([_read_tool(), marked], allow_ttl_1h=True)

    assert tools[0] == {
        "toolSpec": {
            "name": "read",
            "description": "Read a file",
            "inputSchema": {"json": {"type": "object", "properties": {"path": {"type": "string"}}}},
        }
    }
    assert tools[1]["toolSpec"]["name"] == "grep"
    assert tools[2] == {"cachePoint": {"type": "default"}}
    assert len(render_tools([_read_tool(), marked], allow_ttl_1h=True, allow_cache_points=False)) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cache_points", "expect_system", "expect_messages", "expect_tools"),
    [
        (["system", "messages", "tools"], True, True, True),
        (["system", "messages"], True, True, False),
        ([], False, False, False),
    ],
)
async def test_generate_respects_bedrock_cache_points_per_field(
    monkeypatch: pytest.MonkeyPatch,
    cache_points: list[str],
    expect_system: bool,
    expect_messages: bool,
    expect_tools: bool,
) -> None:
    model = "vendor.test-cache-model"
    _catalog(monkeypatch, model=model, bedrock_family="amazon", cache_ttl_1h=False, bedrock_cache_points=cache_points)
    seen, handler = _capture(_json_response(converse_response()))
    provider = _provider(handler)
    system = Message(role="system", content=[TextBlock(text="sys", cache_checkpoint=True)])
    messages = MessageHistory([Message(role="user", content=[TextBlock(text="hi", cache_checkpoint=True)])])
    marked_tool = ToolDefinition(
        name="read",
        description="Read a file",
        parameters=[],
        input_schema={"type": "object", "properties": {}},
        cache_checkpoint=True,
    )

    await provider.generate(messages, system, GenerationParams(tools=[marked_tool]), model=model)

    body = json.loads(seen[0].content)
    assert any("cachePoint" in block for block in body["system"]) is expect_system
    assert any("cachePoint" in block for block in body["messages"][0]["content"]) is expect_messages
    assert any("cachePoint" in block for block in body["toolConfig"]["tools"]) is expect_tools


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "detail", "use_stream"),
    [
        (400, "This model doesn't support the cachePoint field. Remove cachePoint and try again.", False),
        (403, "You invoked an unsupported model or your request did not allow prompt caching.", True),
    ],
)
async def test_cache_point_rejection_retries_without_cache_points_and_remembers(
    monkeypatch: pytest.MonkeyPatch, status: int, detail: str, use_stream: bool
) -> None:
    model = "vendor.new-uncached-model"
    _catalog(
        monkeypatch,
        model=model,
        bedrock_family="anthropic",
        cache_ttl_1h=False,
        bedrock_cache_points=["system", "messages", "tools"],
    )
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(status, json={"message": detail})
        return _stream_response() if use_stream else _json_response(converse_response())

    provider = _provider(handler)
    system = Message(role="system", content=[TextBlock(text="sys", cache_checkpoint=True)])
    messages = MessageHistory([Message(role="user", content=[TextBlock(text="hi", cache_checkpoint=True)])])
    marked_tool = ToolDefinition(
        name="read",
        description="Read a file",
        parameters=[],
        input_schema={"type": "object", "properties": {}},
        cache_checkpoint=True,
    )
    params = GenerationParams(tools=[marked_tool])

    if use_stream:
        stream = await provider.stream(messages, system, params, model=model)
        async with stream:
            async for _ in stream:
                pass
            first = await stream.get_final_message()
        assert first.get_text_content() == "Hello"
    else:
        first = await provider.generate(messages, system, params, model=model)
        assert first.get_text_content() == "hi"

    assert len(seen) == 2
    first_body = json.loads(seen[0].content)
    retry_body = json.loads(seen[1].content)
    assert any("cachePoint" in b for b in first_body["toolConfig"]["tools"])
    assert not any("cachePoint" in b for b in retry_body["system"])
    assert not any("cachePoint" in b for b in retry_body["messages"][0]["content"])
    assert not any("cachePoint" in b for b in retry_body["toolConfig"]["tools"])

    # Subsequent calls skip cachePoint on the first attempt without an extra round-trip.
    if use_stream:
        stream2 = await provider.stream(messages, system, params, model=model)
        async with stream2:
            async for _ in stream2:
                pass
    else:
        await provider.generate(messages, system, params, model=model)
    assert len(seen) == 3
    third_body = json.loads(seen[2].content)
    assert not any("cachePoint" in b for b in third_body["system"])
    assert not any("cachePoint" in b for b in third_body["messages"][0]["content"])
    assert not any("cachePoint" in b for b in third_body["toolConfig"]["tools"])


@pytest.mark.asyncio
async def test_unrelated_400_without_cache_points_does_not_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    model = "vendor.plain-model"
    _catalog(monkeypatch, model=model, bedrock_family="deepseek", bedrock_cache_points=[])
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(400, json={"message": "This model doesn't support the cachePoint field."})

    provider = _provider(handler)
    with pytest.raises(LLMInvalidRequestError):
        await provider.generate(MESSAGES, SYSTEM, None, model=model)
    assert len(seen) == 1


# ---------------------------------------------------------------- generate


@pytest.mark.asyncio
async def test_generate_sends_bearer_request_with_documented_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    _catalog(monkeypatch)
    seen, handler = _capture(_json_response(converse_response()))
    provider = _provider(handler)

    message = await provider.generate(
        MESSAGES,
        SYSTEM,
        GenerationParams(temperature=0.5, max_completion_tokens=1024, tools=[_read_tool()]),
        model=MODEL,
    )

    request = seen[0]
    assert str(request.url) == f"{BASE_URL}/model/global.{MODEL}/converse"
    assert request.headers["authorization"] == f"Bearer {FAKE_KEY}"
    assert request.headers["content-type"] == "application/json"
    body = json.loads(request.content)
    assert body["inferenceConfig"] == {"maxTokens": 1024, "temperature": 0.5}
    assert body["system"] == [{"text": "be brief"}]
    assert body["messages"] == [{"role": "user", "content": [{"text": "hi"}]}]
    assert body["toolConfig"]["toolChoice"] == {"auto": {}}
    assert body["toolConfig"]["tools"][0]["toolSpec"]["name"] == "read"
    assert message.get_text_content() == "hi"
    assert message.stop_reason == "end_turn"
    assert message.usage is not None and message.usage.input_tokens == 3 and message.usage.output_tokens == 1


@pytest.mark.asyncio
async def test_generate_defaults_max_tokens_to_the_catalog_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    _catalog(monkeypatch, max_completion_tokens=64000, supports_temperature=False)
    seen, handler = _capture(_json_response(converse_response()))
    provider = _provider(handler)

    await provider.generate(MESSAGES, SYSTEM, GenerationParams(temperature=1.0), model=MODEL)

    assert json.loads(seen[0].content)["inferenceConfig"] == {"maxTokens": 64000}


@pytest.mark.asyncio
async def test_generate_uses_fallback_cap_for_an_unknown_model() -> None:
    seen, handler = _capture(_json_response(converse_response()))
    provider = _provider(handler)

    await provider.generate(MESSAGES, SYSTEM, None, model="unknown.vendor-model-v1:0")

    body = json.loads(seen[0].content)
    assert body["inferenceConfig"] == {"maxTokens": FALLBACK_MAX_TOKENS}
    assert seen[0].url.path == "/model/unknown.vendor-model-v1:0/converse"


@pytest.mark.asyncio
async def test_generate_emits_thinking_params_for_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    _catalog(
        monkeypatch,
        thinking_effort=ThinkingEffortSpec(
            options=("low", "medium", "high", "xhigh", "max"), default="medium", mode="bedrock_converse_effort"
        ),
    )
    seen, handler = _capture(_json_response(converse_response()))
    provider = _provider(handler)

    await provider.generate(MESSAGES, SYSTEM, GenerationParams(temperature=1.0, thinking="xhigh"), model=MODEL)
    _catalog(
        monkeypatch,
        thinking_effort=ThinkingEffortSpec(
            options=("none", "low", "medium", "high"), default="medium", mode="bedrock_converse_effort"
        ),
    )
    await provider.generate(MESSAGES, SYSTEM, GenerationParams(temperature=1.0, thinking="none"), model=MODEL)

    high = json.loads(seen[0].content)
    assert high["outputConfig"] == {"effort": "xhigh"}
    assert high["additionalModelRequestFields"] == {"thinking": {"type": "adaptive"}}
    off = json.loads(seen[1].content)
    assert "outputConfig" not in off
    assert off["additionalModelRequestFields"] == {"thinking": {"type": "disabled"}}


@pytest.mark.asyncio
async def test_generate_emits_effort_only_for_non_claude_families(monkeypatch: pytest.MonkeyPatch) -> None:
    model = "amazon.nova-2-lite-v1:0"
    _catalog(
        monkeypatch,
        model,
        bedrock_family="amazon",
        cache_ttl_1h=False,
        thinking_effort=ThinkingEffortSpec(
            options=("low", "medium", "high"), default="medium", mode="bedrock_converse_effort"
        ),
    )
    seen, handler = _capture(_json_response(converse_response()))
    provider = _provider(handler)

    await provider.generate(MESSAGES, SYSTEM, GenerationParams(temperature=1.0, thinking="high"), model=model)

    body = json.loads(seen[0].content)
    assert body["outputConfig"] == {"effort": "high"}
    assert "additionalModelRequestFields" not in body
    assert seen[0].url.path == "/model/global.amazon.nova-2-lite-v1:0/converse"


@pytest.mark.asyncio
async def test_generate_raises_for_context_window_and_missing_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _catalog(monkeypatch)
    seen, handler = _capture(_json_response(converse_response(stopReason="model_context_window_exceeded")))
    provider = _provider(handler)

    with pytest.raises(LLMContextWindowExceededError):
        await provider.generate(MESSAGES, SYSTEM, None, model=MODEL)
    with pytest.raises(LLMInvalidRequestError, match="model id is required"):
        await provider.generate(MESSAGES, SYSTEM, None)
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_generate_maps_tool_calls_with_execution_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    _catalog(monkeypatch)
    payload = converse_response(
        stopReason="tool_use",
        output={
            "message": {
                "role": "assistant",
                "content": [
                    {"reasoningContent": {"reasoningText": {"text": "plan", "signature": "sig"}}},
                    {"toolUse": {"toolUseId": "toolu_1", "name": "read", "input": {"path": "a.txt"}}},
                ],
            }
        },
    )
    seen, handler = _capture(_json_response(payload))
    provider = _provider(handler)

    message = await provider.generate(MESSAGES, SYSTEM, None, model=MODEL)

    assert [call.name for call in message.tool_calls] == ["read"]
    assert message.tool_calls[0].execution_id
    assert message.tool_calls[0].input == {"path": "a.txt"}
    assert isinstance(message.content[0], ThinkingBlock)
    assert message.content[0].signature == "sig"
    assert message.stop_reason == "tool_use"


# ---------------------------------------------------------------- credentials


@pytest.mark.asyncio
async def test_sigv4_signing_with_environment_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(bedrock.ACCESS_KEY_ENV, "AKIAFAKEACCESSKEY")
    monkeypatch.setenv(bedrock.SECRET_KEY_ENV, "fake-secret-access-key-for-tests")
    monkeypatch.setenv(bedrock.SESSION_TOKEN_ENV, "fake-session-token")
    seen, handler = _capture(_json_response(converse_response()))
    provider = _provider(handler, api_key="")

    await provider.generate(MESSAGES, SYSTEM, None, model=MODEL)

    headers = seen[0].headers
    authorization = headers["authorization"]
    assert (
        f"Credential=AKIAFAKEACCESSKEY/{datetime.now(timezone.utc):%Y%m%d}/{REGION}/bedrock/aws4_request,"
        in authorization
    )
    assert authorization.startswith("AWS4-HMAC-SHA256 ")
    assert authorization.endswith("Signature=" + authorization.rsplit("Signature=", 1)[1])
    assert "SignedHeaders=accept;content-type;host;x-amz-date;x-amz-security-token" in authorization
    assert len(authorization.rsplit("Signature=", 1)[1]) == 64
    assert headers["x-amz-security-token"] == "fake-session-token"
    assert len(headers["x-amz-content-sha256"]) == 64


@pytest.mark.asyncio
async def test_sigv4_signature_covers_the_exact_body_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(bedrock.ACCESS_KEY_ENV, "AKIAFAKEACCESSKEY")
    monkeypatch.setenv(bedrock.SECRET_KEY_ENV, "fake-secret-access-key-for-tests")
    seen, handler = _capture(_json_response(converse_response()))
    provider = _provider(handler, api_key="")

    await provider.generate(MESSAGES, SYSTEM, None, model=MODEL)

    request = seen[0]
    body_hash = hashlib.sha256(request.content).hexdigest()
    assert request.headers["x-amz-content-sha256"] == body_hash


@pytest.mark.asyncio
async def test_resolve_credentials_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(bedrock.ACCESS_KEY_ENV, "AKIAFAKEACCESSKEY")
    monkeypatch.setenv(bedrock.SECRET_KEY_ENV, "fake-secret-access-key-for-tests")

    class _FailingManager:
        async def credentials(self) -> AwsCredentials:
            raise AssertionError("the API key must win over the SSO manager")

    provider = _provider(lambda request: _json_response(converse_response()), api_key=FAKE_KEY)
    provider.credential_provider = _FailingManager()

    credentials, bearer = await provider._resolve_credentials()

    assert credentials is None and bearer


@pytest.mark.asyncio
async def test_resolve_credentials_uses_sso_manager_then_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(bedrock.ACCESS_KEY_ENV, "AKIAFAKEACCESSKEY")
    monkeypatch.setenv(bedrock.SECRET_KEY_ENV, "fake-secret-access-key-for-tests")

    class _Manager:
        async def credentials(self) -> AwsCredentials:
            return AwsCredentials("sso-key", "sso-secret", "sso-session", 1.0)

    provider = _provider(lambda request: _json_response(converse_response()), api_key="")
    provider.credential_provider = _Manager()

    credentials, bearer = await provider._resolve_credentials()

    assert bearer is False
    assert (
        credentials is not None and credentials.access_key == "sso-key" and credentials.session_token == "sso-session"
    )
    provider.credential_provider = None
    credentials, bearer = await provider._resolve_credentials()
    assert bearer is False and credentials is not None and credentials.access_key == "AKIAFAKEACCESSKEY"


@pytest.mark.asyncio
async def test_resolve_credentials_reads_a_static_shared_profile(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    path = tmp_path / "credentials"
    path.write_text(
        "[default]\naws_access_key_id = PROFILEKEY\naws_secret_access_key = profile-secret\n", encoding="utf-8"
    )
    monkeypatch.setenv(bedrock.SHARED_CREDENTIALS_FILE_ENV, str(path))
    provider = _provider(lambda request: _json_response(converse_response()), api_key="")

    credentials, bearer = await provider._resolve_credentials()

    assert bearer is False
    assert credentials is not None and credentials.access_key == "PROFILEKEY" and credentials.session_token is None


@pytest.mark.asyncio
async def test_resolve_credentials_rejects_unsupported_profile_mechanisms(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    path = tmp_path / "credentials"
    path.write_text("[default]\ncredential_process = /opt/bin/fetch-creds\n", encoding="utf-8")
    monkeypatch.setenv(bedrock.SHARED_CREDENTIALS_FILE_ENV, str(path))
    provider = _provider(lambda request: _json_response(converse_response()), api_key="")

    with pytest.raises(LLMAuthenticationError, match="/login bedrock"):
        await provider._resolve_credentials()


@pytest.mark.asyncio
async def test_resolve_credentials_without_any_source_names_the_options() -> None:
    provider = _provider(lambda request: _json_response(converse_response()), api_key="")

    with pytest.raises(LLMAuthenticationError, match="/login bedrock") as excinfo:
        await provider._resolve_credentials()

    assert bedrock.ACCESS_KEY_ENV in str(excinfo.value)


# ---------------------------------------------------------------- retries and HTTP errors


@pytest.mark.asyncio
async def test_generate_retries_retryable_statuses_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    _catalog(monkeypatch)
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return _json_response({"__type": "ThrottlingException", "message": "slow down"}, status=429)
        return _json_response(converse_response())

    provider = _provider(handler, max_retries=3)
    message = await provider.generate(MESSAGES, SYSTEM, None, model=MODEL)

    assert message.get_text_content() == "hi"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_generate_surfaces_the_last_retryable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _catalog(monkeypatch)
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _json_response({"__type": "ServiceUnavailableException", "message": "unavailable"}, status=503)

    provider = _provider(handler, max_retries=2)

    with pytest.raises(LLMInternalServerError, match="ServiceUnavailableException"):
        await provider.generate(MESSAGES, SYSTEM, None, model=MODEL)
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_generate_does_not_retry_client_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _catalog(monkeypatch)
    seen, handler = _capture(
        _json_response({"__type": "ResourceNotFoundException", "message": "model not found"}, status=404)
    )
    provider = _provider(handler, max_retries=3)

    with pytest.raises(LLMNotFoundError):
        await provider.generate(MESSAGES, SYSTEM, None, model=MODEL)
    assert len(seen) == 1


# ---------------------------------------------------------------- streaming


@pytest.mark.asyncio
async def test_stream_emits_chunks_and_assembles_the_final_message(monkeypatch: pytest.MonkeyPatch) -> None:
    _catalog(monkeypatch)
    seen, handler = _capture(_stream_response())
    provider = _provider(handler)

    async with await provider.stream(
        MESSAGES,
        SYSTEM,
        GenerationParams(temperature=1.0, max_completion_tokens=512, tools=[_read_tool()]),
        model=MODEL,
    ) as stream:
        chunks = [chunk async for chunk in stream]
        final = await stream.get_final_message()
        observation = stream.get_usage_observation()

    assert [chunk.type for chunk in chunks] == [
        "ignore",
        "text",
        "text",
        "tool_use_stop",
        "tool_use_start",
        "tool_use_delta",
        "tool_use_delta",
        "tool_use_stop",
    ]
    assert [chunk.text for chunk in chunks if chunk.type == "text"] == ["Hel", "lo"]
    start = next(chunk for chunk in chunks if chunk.type == "tool_use_start")
    assert start.tool_call_delta is not None
    assert start.tool_call_delta["id"] == "toolu_1" and start.tool_call_delta["name"] == "read"
    assert start.tool_call_delta["execution_id"] == final.tool_calls[0].execution_id
    deltas = [
        chunk.tool_call_delta["input_delta"]
        for chunk in chunks
        if chunk.type == "tool_use_delta" and chunk.tool_call_delta is not None
    ]
    assert deltas == ['{"path":', '"a.txt"}']
    assert final.get_text_content() == "Hello"
    assert final.tool_calls[0].input == {"path": "a.txt"}
    assert final.stop_reason == "tool_use"
    assert final.usage is not None and final.usage.input_tokens == 14 and final.usage.cache_read_input_tokens == 4
    assert observation.complete is True and observation.input_tokens == 14

    request = seen[0]
    assert str(request.url) == f"{BASE_URL}/model/global.{MODEL}/converse-stream"
    assert request.headers["accept"] == "application/vnd.amazon.eventstream"
    assert request.headers["authorization"] == f"Bearer {FAKE_KEY}"
    assert json.loads(request.content)["inferenceConfig"] == {"maxTokens": 512, "temperature": 1.0}


@pytest.mark.asyncio
async def test_stream_replays_reasoning_signature_in_the_final_message(monkeypatch: pytest.MonkeyPatch) -> None:
    _catalog(monkeypatch)
    events = [
        ("contentBlockStart", {"contentBlockStart": {"contentBlockIndex": 0}}),
        (
            "contentBlockDelta",
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "think"}}}},
        ),
        (
            "contentBlockDelta",
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "sig"}}}},
        ),
        ("contentBlockStop", {"contentBlockStop": {"contentBlockIndex": 0}}),
        ("messageStop", {"messageStop": {"stopReason": "end_turn"}}),
        ("metadata", {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 2, "totalTokens": 3}}}),
    ]
    provider = _provider(lambda request: _stream_response(events))

    async with await provider.stream(MESSAGES, SYSTEM, None, model=MODEL) as stream:
        thinking = [chunk.thinking async for chunk in stream if chunk.type == "thinking"]
        final = await stream.get_final_message()

    assert thinking == ["think"]
    assert isinstance(final.content[0], ThinkingBlock)
    assert final.content[0].thinking == "think" and final.content[0].signature == "sig"


@pytest.mark.asyncio
async def test_stream_rejects_a_truncated_frame() -> None:
    body = encode_events(converse_stream_events())
    truncated = body[: len(body) - 3]
    provider = _provider(
        lambda request: httpx.Response(
            200, headers={"content-type": "application/vnd.amazon.eventstream"}, content=truncated
        )
    )

    async with await provider.stream(MESSAGES, SYSTEM, None, model=MODEL) as stream:
        with pytest.raises(LLMInternalServerError, match="mid-frame|malformed"):
            async for _chunk in stream:
                pass


@pytest.mark.asyncio
async def test_stream_surfaces_exception_frames_as_mapped_errors() -> None:
    body = encode_events(converse_stream_events()[:2]) + encode_frame(
        None, {"message": "too many requests"}, exception_type="ThrottlingException", message_type="exception"
    )
    provider = _provider(
        lambda request: httpx.Response(
            200, headers={"content-type": "application/vnd.amazon.eventstream"}, content=body
        )
    )

    async with await provider.stream(MESSAGES, SYSTEM, None, model=MODEL) as stream:
        with pytest.raises(LLMRateLimitError, match="ThrottlingException"):
            async for _chunk in stream:
                pass


@pytest.mark.asyncio
async def test_stream_http_error_surfaces_on_enter_without_a_request_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    _catalog(monkeypatch)
    seen, handler = _capture(
        _json_response({"__type": "ResourceNotFoundException", "message": "unknown model"}, status=404)
    )
    provider = _provider(handler)

    with pytest.raises(LLMNotFoundError, match="unknown model"):
        async with await provider.stream(MESSAGES, SYSTEM, None, model=MODEL):
            raise AssertionError("the stream must not enter")


@pytest.mark.asyncio
async def test_stream_signs_with_sigv4_when_no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(bedrock.ACCESS_KEY_ENV, "AKIAFAKEACCESSKEY")
    monkeypatch.setenv(bedrock.SECRET_KEY_ENV, "fake-secret-access-key-for-tests")
    seen, handler = _capture(_stream_response())
    provider = _provider(handler, api_key="")

    async with await provider.stream(MESSAGES, SYSTEM, None, model=MODEL) as stream:
        async for _chunk in stream:
            pass

    authorization = seen[0].headers["authorization"]
    assert authorization.startswith("AWS4-HMAC-SHA256 Credential=AKIAFAKEACCESSKEY/")


@pytest.mark.asyncio
async def test_stream_accepts_sdk_shaped_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    _catalog(monkeypatch)
    provider = _provider(lambda request: _stream_response(converse_stream_events(sdk_shape=True)))

    async with await provider.stream(MESSAGES, SYSTEM, None, model=MODEL) as stream:
        async for _chunk in stream:
            pass
        final = await stream.get_final_message()

    assert final.get_text_content() == "Hello"
    assert final.tool_calls[0].input == {"path": "a.txt"}
    assert final.stop_reason == "tool_use"


@pytest.mark.asyncio
async def test_stream_maps_a_coral_envelope_answered_with_200() -> None:
    """An unknown route answers HTTP 200 with JSON instead of an event stream."""
    provider = _provider(lambda request: _json_response(unknown_route_envelope()))

    with pytest.raises(LLMError, match="UnknownOperationException"):
        async with await provider.stream(MESSAGES, SYSTEM, None, model=MODEL):
            raise AssertionError("the stream must not enter")


@pytest.mark.asyncio
async def test_stream_exception_frame_typed_only_by_event_type() -> None:
    body = encode_events(converse_stream_events()[:2]) + encode_frame(
        "throttlingException", {"message": "too many requests"}, message_type="exception"
    )
    provider = _provider(
        lambda request: httpx.Response(
            200, headers={"content-type": "application/vnd.amazon.eventstream"}, content=body
        )
    )

    async with await provider.stream(MESSAGES, SYSTEM, None, model=MODEL) as stream:
        with pytest.raises(LLMRateLimitError, match="ThrottlingException"):
            async for _chunk in stream:
                pass
