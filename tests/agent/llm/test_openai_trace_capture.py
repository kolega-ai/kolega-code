"""Opt-in token-ID and logprob RL trace capture for OpenAI-compatible providers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from kolega_code import TokenTraceRecord
from kolega_code.cli.settings import _coerce_custom_endpoints
from kolega_code.config import AgentConfig, CustomEndpointConfig, ModelConfig, ModelProvider
from kolega_code.llm.client import LLMClient
from kolega_code.llm.instrumented_client import InstrumentedLLMClient
from kolega_code.llm.ledger import HISTORY_ORIGIN, helper_origin, llm_call_origin
from kolega_code.llm.models import Message, MessageHistory, TextBlock, ThinkingBlock, ToolResult
from kolega_code.llm.providers.models import GenerationParams
from kolega_code.llm.providers.openai import OpenAIProvider
from kolega_code.llm.specs import sync_custom_endpoint_specs
from kolega_code.llm.specs.thinking import reasoning_replay_field


@pytest.fixture(autouse=True)
def _clean_custom_specs():
    yield
    sync_custom_endpoint_specs({})


class _FakeAsyncStream:
    def __init__(self, chunks: List[Any], *, fail_after: Optional[int] = None) -> None:
        self._chunks = list(chunks)
        self._index = 0
        self._fail_after = fail_after
        self.closed = False

    def __aiter__(self) -> "_FakeAsyncStream":
        return self

    async def __anext__(self) -> Any:
        if self._fail_after is not None and self._index >= self._fail_after:
            raise RuntimeError("stream interrupted")
        if self._index >= len(self._chunks):
            raise StopAsyncIteration
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk

    async def aclose(self) -> None:
        self.closed = True


def _lp_entry(token: str, logprob: Optional[float], *, token_id: Optional[int] = None) -> SimpleNamespace:
    entry = SimpleNamespace(token=token, logprob=logprob, bytes=None, top_logprobs=[])
    if token_id is not None:
        entry.token_id = token_id
    return entry


def _usage(prompt: int, completion: int, *, cached: Optional[int] = None) -> SimpleNamespace:
    details = SimpleNamespace(cached_tokens=cached) if cached is not None else None
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=details,
    )


def _patch_completions_create(provider: OpenAIProvider, handler: Any) -> List[Dict[str, Any]]:
    captured: List[Dict[str, Any]] = []

    async def _create(**kwargs: Any) -> Any:
        captured.append(dict(kwargs))
        return handler(kwargs)

    provider.async_client.chat.completions.create = _create  # type: ignore[method-assign]
    return captured


# --- zero overhead when trace_sink is None --------------------------------


@pytest.mark.asyncio
async def test_no_trace_sink_leaves_generate_and_stream_requests_unchanged() -> None:
    provider = OpenAIProvider(api_key="local", base_url="http://localhost:8000/v1", provider_name="custom:vllm")

    def _handler(req: Dict[str, Any]) -> Any:
        if req.get("stream"):
            return _FakeAsyncStream(
                [
                    SimpleNamespace(
                        model="qwen3-8b",
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="hi"), finish_reason="stop")],
                        usage=_usage(5, 1),
                    )
                ]
            )
        return SimpleNamespace(
            model="qwen3-8b",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="hi", tool_calls=None),
                    finish_reason="stop",
                )
            ],
            usage=_usage(5, 1),
        )

    captured = _patch_completions_create(provider, _handler)
    msgs = MessageHistory([Message(role="user", content=[TextBlock(text="hello")])])

    await provider.generate(msgs, None, GenerationParams(temperature=0.6, max_completion_tokens=64), model="qwen3-8b")
    async with await provider.stream(
        msgs, None, GenerationParams(temperature=0.6, max_completion_tokens=64), model="qwen3-8b"
    ) as stream:
        async for _ in stream:
            pass
        await stream.get_final_message()

    assert len(captured) == 2
    for req in captured:
        assert "logprobs" not in req
        assert "extra_body" not in req


# --- non-streaming vLLM and SGLang payloads -------------------------------


@pytest.mark.asyncio
async def test_generate_vllm_token_ids_and_logprobs_emits_trace_record() -> None:
    records: List[TokenTraceRecord] = []
    provider = OpenAIProvider(
        api_key="local",
        base_url="http://localhost:8000/v1",
        provider_name="custom:vllm",
        trace_sink=records.append,
    )
    response = SimpleNamespace(
        model="Qwen/Qwen3-8B-resolved",
        prompt_token_ids=[10, 20, 30, 40],
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="ok!", tool_calls=None),
                finish_reason="stop",
                token_ids=[101, 102],
                logprobs=SimpleNamespace(content=[_lp_entry("ok", -0.15), _lp_entry("!", -0.05)]),
            )
        ],
        usage=_usage(4, 2, cached=3),
    )
    captured = _patch_completions_create(provider, lambda _req: response)
    msgs = MessageHistory([Message(role="user", content=[TextBlock(text="ping")])])

    with llm_call_origin(helper_origin("unit_test")):
        msg = await provider.generate(
            msgs, None, GenerationParams(temperature=0.7, max_completion_tokens=128), model="qwen3-8b"
        )

    assert msg.stop_reason == "end_turn"
    assert captured[0]["logprobs"] is True
    assert captured[0]["extra_body"] == {"return_token_ids": True}

    assert len(records) == 1
    rec = records[0]
    assert isinstance(rec, TokenTraceRecord)
    assert rec.provider == "custom:vllm"
    assert rec.model == "qwen3-8b"
    assert rec.base_model == "Qwen/Qwen3-8B-resolved"
    assert rec.request_role == {"kind": "helper", "helper": "unit_test"}
    assert rec.prompt_tokens == [10, 20, 30, 40]
    assert rec.sampled_tokens == [101, 102]
    assert rec.logprobs == [-0.15, -0.05]
    assert len(rec.sampled_tokens) == len(rec.logprobs)
    assert rec.sampled_text == "ok!"
    assert rec.stop_reason == "stop"
    assert rec.termination == "stop"
    assert rec.cache_hit_tokens == 3
    assert rec.temperature == 0.7
    assert rec.max_tokens == 128


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["choice_response_token_ids", "sglext"])
async def test_generate_sglang_payload_variants(shape: str) -> None:
    records: List[TokenTraceRecord] = []
    provider = OpenAIProvider(
        api_key="local",
        base_url="http://localhost:30000/v1",
        provider_name="custom:sglang",
        trace_sink=records.append,
    )
    if shape == "choice_response_token_ids":
        response = SimpleNamespace(
            model="qwen3-8b",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="42", tool_calls=None),
                    finish_reason="stop",
                    prompt_token_ids=[1, 2, 3],
                    response_token_ids=[9, 10],
                    logprobs=SimpleNamespace(content=[_lp_entry("4", -0.2), _lp_entry("2", -0.1)]),
                )
            ],
            usage=_usage(3, 2, cached=2),
        )
    else:
        response = SimpleNamespace(
            model="qwen3-8b",
            sglext={"input_ids": [1, 2, 3], "output_ids": [[9, 10]]},
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="42", tool_calls=None),
                    finish_reason="stop",
                    logprobs=SimpleNamespace(content=[_lp_entry("4", -0.2), _lp_entry("2", -0.1)]),
                )
            ],
            usage=_usage(3, 2, cached=2),
        )

    _patch_completions_create(provider, lambda _req: response)
    msgs = MessageHistory([Message(role="user", content=[TextBlock(text="answer?")])])

    await provider.generate(msgs, None, GenerationParams(max_completion_tokens=32), model="qwen3-8b")

    assert len(records) == 1
    assert records[0].prompt_tokens == [1, 2, 3]
    assert records[0].sampled_tokens == [9, 10]
    assert records[0].logprobs == [-0.2, -0.1]
    assert len(records[0].sampled_tokens) == len(records[0].logprobs)
    assert records[0].sampled_text == "42"
    assert records[0].cache_hit_tokens == 2


# --- streaming vLLM and SGLang payloads -----------------------------------


@pytest.mark.asyncio
async def test_stream_vllm_accumulates_delta_tokens_logprobs_and_empty_deltas() -> None:
    records: List[TokenTraceRecord] = []
    provider = OpenAIProvider(
        api_key="local",
        base_url="http://localhost:8000/v1",
        provider_name="custom:vllm",
        trace_sink=records.append,
    )
    tool_delta = SimpleNamespace(
        index=0,
        id="call_1",
        function=SimpleNamespace(name="read_file", arguments='{"path":"a.py"}'),
    )
    # Mirrors real vLLM streaming:
    # 1. initial role chunk carries prompt_token_ids
    # 2. reasoning token chunk
    # 3. empty-delta chunk while parser buffers tool-call syntax (still carries token_ids + logprobs!)
    # 4. tool-call delta chunk + finish_reason="tool_calls"
    # 5. usage-only trailing chunk with choices=[]
    chunks = [
        SimpleNamespace(
            model="Qwen/Qwen3-8B",
            prompt_token_ids=[11, 12, 13],
            choices=[SimpleNamespace(delta=SimpleNamespace(role="assistant", content=""), finish_reason=None)],
            usage=None,
        ),
        SimpleNamespace(
            model="Qwen/Qwen3-8B",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(reasoning_content="check"),
                    finish_reason=None,
                    token_ids=[201],
                    logprobs=SimpleNamespace(content=[_lp_entry("check", -0.3)]),
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            model="Qwen/Qwen3-8B",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None),
                    finish_reason=None,
                    token_ids=[202, 203],
                    logprobs=SimpleNamespace(content=[_lp_entry("<tool>", -0.05), _lp_entry("read", -0.1)]),
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            model="Qwen/Qwen3-8B",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(tool_calls=[tool_delta]),
                    finish_reason="tool_calls",
                    token_ids=[204],
                    logprobs=SimpleNamespace(content=[_lp_entry("</tool>", -0.02)]),
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            model="Qwen/Qwen3-8B",
            choices=[],
            usage=_usage(3, 4, cached=2),
        ),
    ]
    captured = _patch_completions_create(provider, lambda _req: _FakeAsyncStream(chunks))
    msgs = MessageHistory([Message(role="user", content=[TextBlock(text="open a.py")])])

    stream_cm = await provider.stream(
        msgs, None, GenerationParams(temperature=0.4, max_completion_tokens=256), model="qwen3-8b"
    )
    with llm_call_origin(HISTORY_ORIGIN):
        async with stream_cm as stream:
            async for _ in stream:
                pass
            final = await stream.get_final_message()

    assert captured[0]["logprobs"] is True
    assert captured[0]["extra_body"] == {"return_token_ids": True}
    assert final.usage_metadata["reasoning_field"] == "reasoning_content"

    # Exactly one emission even though iteration finished and get_final_message() ran.
    assert len(records) == 1
    rec = records[0]
    assert rec.provider == "custom:vllm"
    assert rec.model == "qwen3-8b"
    assert rec.base_model == "Qwen/Qwen3-8B"
    assert rec.request_role == {"kind": "history"}
    assert rec.prompt_tokens == [11, 12, 13]
    assert rec.sampled_tokens == [201, 202, 203, 204]
    assert rec.logprobs == [-0.3, -0.05, -0.1, -0.02]
    assert len(rec.sampled_tokens) == len(rec.logprobs)
    assert rec.sampled_text == "check<tool>read</tool>"
    assert rec.stop_reason == "tool_calls"
    assert rec.cache_hit_tokens == 2
    assert rec.temperature == 0.4
    assert rec.max_tokens == 256


@pytest.mark.asyncio
async def test_stream_sglang_sglext_final_chunk_and_custom_extra_body() -> None:
    records: List[TokenTraceRecord] = []
    sglext_flags = {"return_input_ids_in_sglext": True, "return_output_ids_in_sglext": True}
    provider = OpenAIProvider(
        api_key="local",
        base_url="http://localhost:30000/v1",
        provider_name="custom:sglang",
        trace_sink=records.append,
        trace_extra_body=sglext_flags,
    )
    chunks = [
        SimpleNamespace(
            model="qwen3-8b",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="hel"),
                    finish_reason=None,
                    logprobs=SimpleNamespace(content=[_lp_entry("hel", -0.25)]),
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            model="qwen3-8b",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="lo"),
                    finish_reason="stop",
                    logprobs=SimpleNamespace(content=[_lp_entry("lo", -0.12)]),
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            model="qwen3-8b",
            choices=[],
            usage=_usage(5, 2, cached=4),
            sglext={"input_ids": [1, 2, 3, 4, 5], "output_ids": [[301, 302]]},
        ),
    ]
    captured = _patch_completions_create(provider, lambda _req: _FakeAsyncStream(chunks))
    msgs = MessageHistory([Message(role="user", content=[TextBlock(text="hi")])])

    async with await provider.stream(msgs, None, GenerationParams(), model="qwen3-8b") as stream:
        async for _ in stream:
            pass

    assert captured[0]["logprobs"] is True
    assert captured[0]["extra_body"] == sglext_flags
    assert len(records) == 1
    assert records[0].prompt_tokens == [1, 2, 3, 4, 5]
    assert records[0].sampled_tokens == [301, 302]
    assert records[0].logprobs == [-0.25, -0.12]
    assert len(records[0].sampled_tokens) == len(records[0].logprobs)
    assert records[0].sampled_text == "hello"
    assert records[0].cache_hit_tokens == 4


# --- configurable trace params & composition with thinking extra_body -----


@pytest.mark.asyncio
async def test_trace_params_compose_with_thinking_and_can_be_disabled() -> None:
    sync_custom_endpoint_specs(
        {
            "qwen": {
                "api_style": "openai_chat",
                "base_url": "http://localhost:8000/v1",
                "thinking": {"mode": "thinking_toggle"},
            }
        }
    )
    msgs = MessageHistory([Message(role="user", content=[TextBlock(text="hi")])])
    ok_resp = SimpleNamespace(
        model="qwen3",
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")],
        usage=_usage(2, 1),
    )

    p1 = OpenAIProvider(
        api_key="local",
        base_url="http://localhost:8000/v1",
        provider_name="custom:qwen",
        trace_sink=lambda _r: None,
    )
    cap1 = _patch_completions_create(p1, lambda _req: ok_resp)
    await p1.generate(msgs, None, GenerationParams(thinking="enabled"), model="qwen3")
    assert cap1[0]["logprobs"] is True
    assert cap1[0]["extra_body"] == {"thinking": {"type": "enabled"}, "return_token_ids": True}

    p2 = OpenAIProvider(
        api_key="local",
        base_url="http://localhost:8000/v1",
        provider_name="custom:qwen",
        trace_sink=lambda _r: None,
        trace_logprobs=False,
        trace_extra_body={},
    )
    cap2 = _patch_completions_create(p2, lambda _req: ok_resp)
    await p2.generate(msgs, None, GenerationParams(), model="qwen3")
    assert "logprobs" not in cap2[0]
    assert "extra_body" not in cap2[0]


# --- error isolation ------------------------------------------------------


@pytest.mark.asyncio
async def test_sink_exception_never_breaks_generate_or_stream() -> None:
    def _boom(_rec: TokenTraceRecord) -> None:
        raise RuntimeError("disk full")

    provider = OpenAIProvider(
        api_key="local",
        base_url="http://localhost:8000/v1",
        provider_name="custom:vllm",
        trace_sink=_boom,
    )
    response = SimpleNamespace(
        model="m",
        prompt_token_ids=[1],
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="still ok", tool_calls=None),
                finish_reason="stop",
                token_ids=[2],
                logprobs=SimpleNamespace(content=[_lp_entry("still ok", -0.1)]),
            )
        ],
        usage=_usage(1, 1),
    )
    _patch_completions_create(provider, lambda _req: response)
    msgs = MessageHistory([Message(role="user", content=[TextBlock(text="hi")])])

    msg = await provider.generate(msgs, None, GenerationParams(), model="m")
    assert any(isinstance(b, TextBlock) and b.text == "still ok" for b in msg.content)


@pytest.mark.asyncio
async def test_mid_stream_error_does_not_emit_partial_trace() -> None:
    records: List[TokenTraceRecord] = []
    provider = OpenAIProvider(
        api_key="local",
        base_url="http://localhost:8000/v1",
        provider_name="custom:vllm",
        trace_sink=records.append,
    )
    chunks = [
        SimpleNamespace(
            model="m",
            prompt_token_ids=[1, 2],
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="part"),
                    finish_reason=None,
                    token_ids=[9],
                    logprobs=SimpleNamespace(content=[_lp_entry("part", -0.2)]),
                )
            ],
            usage=None,
        )
    ]
    _patch_completions_create(provider, lambda _req: _FakeAsyncStream(chunks, fail_after=1))
    msgs = MessageHistory([Message(role="user", content=[TextBlock(text="hi")])])

    with pytest.raises(RuntimeError, match="stream interrupted"):
        async with await provider.stream(msgs, None, GenerationParams(), model="m") as stream:
            async for _ in stream:
                pass

    assert records == []


# --- client routing, scoping, and config round-trip -----------------------


def test_llm_client_forwards_trace_sink_to_custom_chat_and_llama_only() -> None:
    sink = lambda _r: None  # noqa: E731

    custom_chat = LLMClient(
        provider="custom:vllm",
        api_key="",
        base_url="http://localhost:8000/v1",
        api_style="openai_chat",
        trace_sink=sink,
        trace_logprobs=False,
        trace_extra_body={"return_input_ids_in_sglext": True},
    )
    assert isinstance(custom_chat.provider, OpenAIProvider)
    assert custom_chat.provider.trace_sink is sink
    assert custom_chat.provider._trace_logprobs is False
    assert custom_chat.provider._trace_extra_body == {"return_input_ids_in_sglext": True}

    llama = LLMClient(provider="llama", api_key="", trace_sink=sink)
    assert isinstance(llama.provider, OpenAIProvider)
    assert llama.provider.trace_sink is sink

    cloud = LLMClient(provider="groq", api_key="sk-test", trace_sink=sink)
    assert isinstance(cloud.provider, OpenAIProvider)
    assert cloud.provider.trace_sink is None

    custom_responses = LLMClient(
        provider="custom:resp",
        api_key="",
        base_url="http://localhost:8000/v1",
        api_style="openai_responses",
        trace_sink=sink,
    )
    assert getattr(custom_responses.provider, "trace_sink", None) is None

    inst = InstrumentedLLMClient(
        provider="custom:vllm",
        api_key="",
        base_url="http://localhost:8000/v1",
        api_style="openai_chat",
        trace_sink=sink,
        trace_extra_body={},
    )
    assert isinstance(inst.provider, OpenAIProvider)
    assert inst.provider.trace_sink is sink
    assert inst.provider._trace_extra_body == {}


def test_agent_config_and_settings_round_trip_trace_endpoint_options() -> None:
    coerced = _coerce_custom_endpoints(
        {
            "sglang": {
                "api_style": "openai_chat",
                "base_url": "http://localhost:30000/v1",
                "trace_logprobs": False,
                "trace_extra_body": {"return_input_ids_in_sglext": True},
            },
            "bad": {
                "api_style": "openai_chat",
                "base_url": "http://localhost:30001/v1",
                "trace_logprobs": "yes",
                "trace_extra_body": ["not", "a", "dict"],
            },
        }
    )
    assert coerced["sglang"]["trace_logprobs"] is False
    assert coerced["sglang"]["trace_extra_body"] == {"return_input_ids_in_sglext": True}
    assert "trace_logprobs" not in coerced["bad"]
    assert "trace_extra_body" not in coerced["bad"]

    config = AgentConfig(
        anthropic_api_key="sk-test",
        long_context_config=ModelConfig(provider=ModelProvider("custom:sglang"), model="qwen3"),
        custom_endpoints={
            "sglang": CustomEndpointConfig.model_validate(coerced["sglang"]),
            "default_vllm": CustomEndpointConfig(api_style="openai_chat", base_url="http://localhost:8000/v1"),
        },
    )
    assert config.llm_client_kwargs(config.long_context_config) == {
        "base_url": "http://localhost:30000/v1",
        "api_style": "openai_chat",
        "trace_logprobs": False,
        "trace_extra_body": {"return_input_ids_in_sglext": True},
    }
    assert config.llm_client_kwargs(ModelConfig(provider=ModelProvider("custom:default_vllm"), model="m")) == {
        "base_url": "http://localhost:8000/v1",
        "api_style": "openai_chat",
    }


# --- multi-turn thinking replay & prefix extension ------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_name", ["custom:unregistered_vllm", "llama"])
async def test_multi_turn_thinking_replay_and_prefix_extension(provider_name: str) -> None:
    """Both unregistered custom:* chat providers and llama must replay prior
    reasoning via the server's native reasoning_content field (not *Thinking:*)
    so turn t+1 prompt tokens extend turn t's prompt + sampled tokens."""
    records: List[TokenTraceRecord] = []
    provider = OpenAIProvider(
        api_key="local",
        base_url="http://localhost:8000/v1",
        provider_name=provider_name,
        trace_sink=records.append,
    )

    turn = 0

    def _handler(req: Dict[str, Any]) -> Any:
        nonlocal turn
        turn += 1
        if turn == 1:
            tc = SimpleNamespace(
                index=0,
                id="call_1",
                function=SimpleNamespace(name="read_file", arguments='{"path":"a.py"}'),
            )
            return _FakeAsyncStream(
                [
                    SimpleNamespace(
                        model="qwen3-8b",
                        prompt_token_ids=[1, 2, 3],
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(reasoning_content="inspect a.py"),
                                finish_reason=None,
                                token_ids=[10, 11],
                                logprobs=SimpleNamespace(
                                    content=[_lp_entry("inspect", -0.2), _lp_entry(" a.py", -0.1)]
                                ),
                            )
                        ],
                        usage=None,
                    ),
                    SimpleNamespace(
                        model="qwen3-8b",
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(tool_calls=[tc]),
                                finish_reason="tool_calls",
                                token_ids=[12],
                                logprobs=SimpleNamespace(content=[_lp_entry("<call>", -0.05)]),
                            )
                        ],
                        usage=_usage(3, 3),
                    ),
                ]
            )
        # Turn 2: verify Turn 1's reasoning arrived in native reasoning_content,
        # never as visible *Thinking:* text, and return prefix-extending token IDs.
        assistant_msg = next(m for m in req["messages"] if m["role"] == "assistant")
        assert assistant_msg["reasoning_content"] == "inspect a.py"
        assert "*Thinking:*" not in str(assistant_msg["content"])
        return _FakeAsyncStream(
            [
                SimpleNamespace(
                    model="qwen3-8b",
                    prompt_token_ids=[1, 2, 3, 10, 11, 12, 50, 51],
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(reasoning_content="done", content="fixed"),
                            finish_reason="stop",
                            token_ids=[20, 21],
                            logprobs=SimpleNamespace(content=[_lp_entry("done", -0.1), _lp_entry("fixed", -0.05)]),
                        )
                    ],
                    usage=_usage(8, 2, cached=6),
                )
            ]
        )

    _patch_completions_create(provider, _handler)

    history = MessageHistory([Message(role="user", content=[TextBlock(text="fix a.py")])])
    async with await provider.stream(history, None, GenerationParams(), model="qwen3-8b") as s1:
        async for _ in s1:
            pass
        m1 = await s1.get_final_message()

    assert any(isinstance(b, ThinkingBlock) and b.thinking == "inspect a.py" for b in m1.content)
    assert m1.usage_metadata["reasoning_field"] == "reasoning_content"

    history.append(m1)
    history.append(
        Message(
            role="user",
            content=[ToolResult(tool_use_id="call_1", name="read_file", content="x = 1", is_error=False)],
        )
    )
    async with await provider.stream(history, None, GenerationParams(), model="qwen3-8b") as s2:
        async for _ in s2:
            pass
        await s2.get_final_message()

    assert len(records) == 2
    t1_full = records[0].prompt_tokens + records[0].sampled_tokens
    assert records[1].prompt_tokens[: len(t1_full)] == t1_full
    assert records[1].cache_hit_tokens == 6


def test_llama_reasoning_replay_field_is_auto() -> None:
    assert reasoning_replay_field("llama", "Qwen/Qwen3-8B") == "auto"
