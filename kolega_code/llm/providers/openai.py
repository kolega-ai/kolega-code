from typing import Any, AsyncContextManager, Callable, Dict, List, Mapping, Optional
from weakref import WeakKeyDictionary
import asyncio
import json
import logging
import os
import threading
import uuid

from openai import AsyncOpenAI

from .. import cloudflare_workers_ai
from ..ledger import LlmCallOrigin, current_llm_call_origin
from ..models import (
    ImageBlock,
    Message,
    MessageChunk,
    MessageHistory,
    RedactedThinkingBlock,
    ResponsesReasoningBlock,
    ThinkingBlock,
    ToolCall,
    ToolDefinition,
    ToolResult,
    WebSearchCallBlock,
)
from ..specs import (
    MODEL_SPECS,
    build_thinking_request_params,
    deepseek_output_token_cap,
    get_model_specs,
    is_deepseek_model,
)
from ..specs.custom_endpoints import is_custom_provider
from ..timeouts import streaming_timeout
from ..tool_execution_ids import ToolExecutionIdRegistry
from ..accounting import UsageObservation, publish_observation, read_wire
from ..usage import attach_normalized_usage, observation_from_metadata, read_detail_int
from ._token_encoding import estimate_image_tokens, get_counting_encoding
from .base import BaseLLMProvider
from .models import GenerationParams, TokenCount
from .token_trace import TokenTraceRecord

# tiktoken caches Encoding objects in a module-level registry after the first
# (BPE-table-loading) call, but we also hold our own reference so the hot
# count_tokens path never does even a registry dict lookup. cl100k_base is the
# de-facto encoding for every OpenAI-compatible provider (DeepSeek, xAI, Fireworks,
# ... have no native tiktoken table); the count is an estimate for context
# management, not billing.
#
# CountingEncoding treats special-token literals (e.g. ``<|endoftext|>`` in a
# tokenizer file) as ordinary text instead of raising, so counting never crashes
# on such content — see _token_encoding for the rationale.
_ENCODING_NAME = "cl100k_base"
_encoding = None

# The OpenRouter gateway needs request/response handling the direct OpenAI-compatible
# providers do not (see _apply_openrouter_request_rules and _capture_usage_details).
OPENROUTER_PROVIDER = "openrouter"
VERCEL_AI_GATEWAY_PROVIDER = "vercel_ai_gateway"

# Workers AI silently caps a request without an explicit output limit at 256
# tokens, so uncatalogued models still get a usable cap.
CLOUDFLARE_FALLBACK_MAX_TOKENS = 8192

DEFAULT_TRACE_EXTRA_BODY: Dict[str, Any] = {"return_token_ids": True}

logger = logging.getLogger(__name__)


def _get_encoding():
    global _encoding
    if _encoding is None:
        _encoding = get_counting_encoding(_ENCODING_NAME)
    return _encoding


def _csv_env(name: str) -> List[str]:
    """Read a comma-separated list from the environment, dropping blanks."""
    raw = os.environ.get(name)
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _openrouter_routing_preferences() -> Dict[str, Any]:
    """Build the optional OpenRouter ``provider`` routing object.

    Deliberately empty unless an operator opts in: any value here narrows which
    upstreams may serve the request, which changes availability and price. A
    gateway default that alters routing is exactly what we do not want to ship.
    """
    preferences: Dict[str, Any] = {}
    order = _csv_env("KOLEGA_CODE_OPENROUTER_PROVIDER_ORDER")
    if order:
        preferences["order"] = order
    only = _csv_env("KOLEGA_CODE_OPENROUTER_PROVIDER_ONLY")
    if only:
        preferences["only"] = only
    return preferences


def _vercel_ai_gateway_options() -> Dict[str, Any]:
    """Build Vercel AI Gateway ``providerOptions.gateway`` settings."""
    options: Dict[str, Any] = {"caching": "auto"}
    order = _csv_env("KOLEGA_CODE_VERCEL_AI_GATEWAY_PROVIDER_ORDER")
    if order:
        options["order"] = order
    sort = (os.environ.get("KOLEGA_CODE_VERCEL_AI_GATEWAY_SORT") or "").strip().lower()
    if sort:
        options["sort"] = sort
    return options


def _capture_usage_details(usage: Any, target: Dict[str, Any]) -> None:
    """Record cache-read/cache-write token detail from an OpenAI-shaped usage object.

    OpenRouter reports cache writes separately and bills them at a premium, while
    counting them inside ``prompt_tokens``. Anthropic-shaped providers report
    ``input_tokens`` exclusive of cache creation, so the write count is subtracted
    here to keep one meaning of "input tokens" across providers.
    """
    completion_details = read_wire(usage, "completion_tokens_details")
    reasoning = read_detail_int(completion_details, "reasoning_tokens")
    if reasoning is not None:
        target["reasoning_output_tokens"] = reasoning

    details = read_wire(usage, "prompt_tokens_details")
    if details is not None:
        cached = read_detail_int(details, "cached_tokens")
        if cached is not None:
            target["cache_read_input_tokens"] = cached

    cache_write = read_detail_int(details, "cache_write_tokens") if details is not None else None
    if cache_write is None:
        # Vercel AI Gateway emits cache writes at the top level of usage, counted inside prompt_tokens.
        cache_write = read_detail_int(usage, "cache_creation_input_tokens")
    if cache_write is not None:
        target["cache_write_input_tokens"] = cache_write
        prompt_tokens = target.get("prompt_tokens")
        if type(prompt_tokens) is int:
            target["prompt_tokens"] = prompt_tokens - cache_write


def _usage_metadata(usage: Any) -> dict[str, Any]:
    result = {
        key: read_wire(usage, key)
        for key in (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "cost",
            "cost_details",
            "market_cost",
            "gateway_cost",
            "is_byok",
            "cost_in_usd_ticks",
            "service_tier",
            "pricing_tier_input_tokens",
        )
        if read_wire(usage, key) is not None
    }
    _capture_usage_details(usage, result)
    for key in ("prompt_tokens_details", "completion_tokens_details", "server_tool_use", "tool_calls_details"):
        details = read_wire(usage, key)
        dump = getattr(details, "model_dump", None)
        if isinstance(details, dict):
            result[key] = details
        elif callable(dump):
            result[key] = dump(exclude_none=True)
    return result


def _int_token_list(value: Any) -> Optional[List[int]]:
    if not isinstance(value, (list, tuple)):
        return None
    if not all(type(item) is int for item in value):
        return None
    return list(value)


def _extract_sglext_output_ids(sglext: Any) -> Optional[List[int]]:
    if sglext is None:
        return None
    raw_output = read_wire(sglext, "output_ids")
    if isinstance(raw_output, (list, tuple)):
        # SGLang SglExt.output_ids is nested per choice (list[list[int]]).
        if raw_output and isinstance(raw_output[0], (list, tuple)):
            return _int_token_list(raw_output[0])
        return _int_token_list(raw_output)
    return _int_token_list(read_wire(sglext, "completion_token_ids"))


def _extract_prompt_token_ids(container: Any, choice: Any = None) -> Optional[List[int]]:
    prompt_ids = _int_token_list(read_wire(container, "prompt_token_ids"))
    if prompt_ids is not None:
        return prompt_ids
    if choice is not None:
        prompt_ids = _int_token_list(read_wire(choice, "prompt_token_ids"))
        if prompt_ids is not None:
            return prompt_ids
    sglext = read_wire(container, "sglext")
    if sglext is not None:
        prompt_ids = _int_token_list(read_wire(sglext, "input_ids"))
        if prompt_ids is not None:
            return prompt_ids
        return _int_token_list(read_wire(sglext, "prompt_token_ids"))
    return None


def _extract_choice_logprobs(choice: Any) -> tuple[List[Optional[float]], List[str], List[int]]:
    logprobs_obj = read_wire(choice, "logprobs")
    entries = read_wire(logprobs_obj, "content") if logprobs_obj is not None else None
    if not isinstance(entries, (list, tuple)):
        return [], [], []
    logprobs: List[Optional[float]] = []
    texts: List[str] = []
    fallback_ids: List[int] = []
    for entry in entries:
        raw_lp = read_wire(entry, "logprob")
        if isinstance(raw_lp, (int, float)) and not isinstance(raw_lp, bool):
            logprobs.append(float(raw_lp))
        else:
            logprobs.append(None)
        token_text = read_wire(entry, "token")
        if isinstance(token_text, str):
            texts.append(token_text)
        token_id = read_wire(entry, "token_id")
        if type(token_id) is int:
            fallback_ids.append(token_id)
    return logprobs, texts, fallback_ids


def _extract_non_stream_sampled_tokens(response: Any, choice: Any, fallback_ids: List[int]) -> List[int]:
    for candidate in (
        _int_token_list(read_wire(choice, "token_ids")),
        _int_token_list(read_wire(choice, "response_token_ids")),
        _extract_sglext_output_ids(read_wire(response, "sglext")),
    ):
        if candidate is not None:
            return candidate
    return list(fallback_ids)


def _emit_trace_record(sink: Callable[[TokenTraceRecord], None], record: TokenTraceRecord) -> None:
    if record.sampled_tokens and record.logprobs and len(record.sampled_tokens) != len(record.logprobs):
        logger.warning(
            "OpenAI trace record length mismatch: sampled_tokens=%d logprobs=%d (provider=%s model=%s)",
            len(record.sampled_tokens),
            len(record.logprobs),
            record.provider,
            record.model,
        )
    try:
        sink(record)
    except Exception:  # noqa: BLE001 - a sink failure must never break the loop
        logger.warning("openai trace sink raised", exc_info=True)


class OpenAIStreamWrapper:
    def __init__(
        self,
        openai_stream,
        requested_include_usage: bool = False,
        provider_name: str = "openai",
        model: Optional[str] = None,
        trace_sink: Optional[Callable[[TokenTraceRecord], None]] = None,
        trace_temperature: Optional[float] = None,
        trace_max_tokens: Optional[int] = None,
    ):
        self.openai_stream = openai_stream
        self.model = model
        # Accumulate streamed deltas into lists and ''.join once at finalize. A
        # running ``str += delta`` is O(n^2) here because the buffer is an instance
        # attribute (CPython's in-place concat optimization only fires for locals
        # with refcount 1), and DeepSeek max-effort reasoning streams build enormous
        # buffers over thousands of tiny chunks. Lists make accumulation O(n).
        self._content_parts: List[str] = []
        self._reasoning_parts: List[str] = []
        # Which delta field carried reasoning ("reasoning_content" | "reasoning"),
        # recorded for auto replay on custom endpoints.
        self._reasoning_field: Optional[str] = None
        # Per-index tool-call: the first delta's object (kept for id/name/index) plus
        # its argument fragments collected separately so the JSON arg string (which can
        # be large, e.g. a file-writing tool) is also joined once instead of grown.
        self.final_tool_calls = {}
        self._tool_call_arg_parts: Dict[int, List[str]] = {}
        self.stop_reason = None
        self.usage_data = None
        self.tool_execution_ids = ToolExecutionIdRegistry()
        self.provider_name = provider_name
        self._ready_chunks: List[MessageChunk] = []

        self._closed = False
        self._requested_include_usage = requested_include_usage
        self._usage_complete = False
        self._wire_finished = False

        self._trace_sink = trace_sink
        self._trace_temperature = trace_temperature
        self._trace_max_tokens = trace_max_tokens
        self._trace_origin: Optional[LlmCallOrigin] = None
        self._trace_emitted = False
        self._resolved_model: Optional[str] = None
        self._trace_prompt_tokens: Optional[List[int]] = None
        self._trace_sampled_tokens: List[int] = []
        self._trace_final_sampled_tokens: Optional[List[int]] = None
        self._trace_logprobs: List[Optional[float]] = []
        self._trace_token_text_parts: List[str] = []
        self._trace_logprob_token_ids: List[int] = []

    @property
    def final_content(self) -> str:
        return "".join(self._content_parts)

    @property
    def final_reasoning_content(self) -> str:
        return "".join(self._reasoning_parts)

    def _capture_trace_chunk(self, chunk: Any, choice0: Any) -> None:
        if self._trace_prompt_tokens is None:
            prompt_ids = _extract_prompt_token_ids(chunk, choice0)
            if prompt_ids is not None:
                self._trace_prompt_tokens = prompt_ids

        sglext_output = _extract_sglext_output_ids(read_wire(chunk, "sglext"))
        if sglext_output is not None:
            self._trace_final_sampled_tokens = sglext_output

        if choice0 is None:
            return

        # vLLM streams per-chunk delta token_ids on every output chunk (including empty-delta chunks).
        delta_token_ids = _int_token_list(read_wire(choice0, "token_ids"))
        if delta_token_ids:
            self._trace_sampled_tokens.extend(delta_token_ids)

        full_response_ids = _int_token_list(read_wire(choice0, "response_token_ids"))
        if full_response_ids is not None:
            self._trace_final_sampled_tokens = full_response_ids

        chunk_logprobs, chunk_texts, chunk_fallback_ids = _extract_choice_logprobs(choice0)
        if chunk_logprobs:
            self._trace_logprobs.extend(chunk_logprobs)
        if chunk_texts:
            self._trace_token_text_parts.extend(chunk_texts)
        if chunk_fallback_ids:
            self._trace_logprob_token_ids.extend(chunk_fallback_ids)

    def _emit_trace(self) -> None:
        if self._trace_sink is None or self._trace_emitted:
            return
        self._trace_emitted = True
        origin = current_llm_call_origin() or self._trace_origin
        if self._trace_final_sampled_tokens is not None:
            sampled_tokens = list(self._trace_final_sampled_tokens)
        elif self._trace_sampled_tokens:
            sampled_tokens = list(self._trace_sampled_tokens)
        else:
            sampled_tokens = list(self._trace_logprob_token_ids)
        sampled_text = (
            "".join(self._trace_token_text_parts)
            if self._trace_token_text_parts
            else (self.final_reasoning_content + self.final_content)
        )
        requested_model = self.model or ""
        raw_stop = str(self.stop_reason or "")
        record = TokenTraceRecord(
            model=requested_model,
            base_model=self._resolved_model or requested_model,
            request_role=origin.to_payload() if origin is not None else None,
            prompt_tokens=list(self._trace_prompt_tokens) if self._trace_prompt_tokens is not None else [],
            sampled_tokens=sampled_tokens,
            sampled_text=sampled_text,
            logprobs=list(self._trace_logprobs),
            stop_reason=raw_stop,
            termination=raw_stop,
            cache_hit_tokens=int((self.usage_data or {}).get("cache_read_input_tokens") or 0),
            temperature=self._trace_temperature,
            max_tokens=self._trace_max_tokens,
            provider=self.provider_name,
        )
        _emit_trace_record(self._trace_sink, record)

    async def __aenter__(self):
        if self._trace_sink is not None:
            self._trace_origin = current_llm_call_origin()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._closed:
            return False
        try:
            if hasattr(self.openai_stream, "aclose"):
                await self.openai_stream.aclose()
            elif hasattr(self.openai_stream, "close"):
                await self.openai_stream.close()
        except Exception:
            if exc_type is None:
                raise
            logging.getLogger(__name__).debug("Stream cleanup failed while handling an exception", exc_info=True)
        finally:
            self._closed = True
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._closed:
            raise StopAsyncIteration
        if self._ready_chunks:
            return self._ready_chunks.pop(0)

        try:
            chunk = await self.openai_stream.__anext__()
            chunk_model = getattr(chunk, "model", None)
            if isinstance(chunk_model, str) and chunk_model:
                self._resolved_model = chunk_model
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                incoming = _usage_metadata(usage)
                if isinstance(chunk_model, str):
                    incoming["resolved_model"] = chunk_model
                choices = getattr(chunk, "choices", None)
                final = not choices or any(getattr(choice, "finish_reason", None) is not None for choice in choices)
                if self.provider_name == "cloudflare_workers_ai" and not (not choices or final and self._wire_finished):
                    previous = self.usage_data or {}
                    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        value = incoming.get(name)
                        prior = previous.get(name)
                        if type(value) is int and value >= 0 and type(prior) is int and prior >= 0:
                            incoming[name] = prior + value
                    self._usage_complete = final and not choices
                else:
                    self._usage_complete = final
                self.usage_data = incoming
                self._wire_finished = self._wire_finished or final

            choice0 = chunk.choices[0] if (hasattr(chunk, "choices") and chunk.choices) else None
            # Capture trace tokens/logprobs before early-returning on empty deltas.
            if self._trace_sink is not None:
                self._capture_trace_chunk(chunk, choice0)

            # A reasoning→answer transition delta can carry both fields; each becomes a chunk.
            chunks: List[MessageChunk] = []
            # Some providers emit usage-only events with no choices; guard accesses
            if choice0 is not None:
                delta = getattr(choice0, "delta", None)
                if delta is not None:
                    reasoning_content = read_wire(delta, "reasoning_content")
                    reasoning = read_wire(delta, "reasoning")
                    if reasoning_content:
                        self._reasoning_field = "reasoning_content"
                    elif reasoning:
                        self._reasoning_field = "reasoning"
                    thinking = reasoning_content or reasoning
                    if thinking:
                        self._reasoning_parts.append(thinking)
                        chunks.append(MessageChunk(type="thinking", thinking=thinking))

                    content = getattr(delta, "content", None)
                    if content:
                        self._content_parts.append(content)
                        chunks.append(MessageChunk(type="text", text=content))

                    for tool_call in getattr(delta, "tool_calls", []) or []:
                        index = tool_call.index

                        if index not in self.final_tool_calls:
                            # Keep the first delta's object for id/name/index; seed its
                            # argument fragments and clear the live attribute (the joined
                            # value is written back in get_final_message).
                            self.final_tool_calls[index] = tool_call
                            self._tool_call_arg_parts[index] = [tool_call.function.arguments or ""]
                        else:
                            fragment = tool_call.function.arguments
                            if fragment:
                                self._tool_call_arg_parts[index].append(fragment)

                # Capture stop reason if present
                finish_reason = getattr(choice0, "finish_reason", None)
                if finish_reason is not None:
                    self.stop_reason = finish_reason

            if not chunks:
                return MessageChunk(type="ignore", text="")
            self._ready_chunks.extend(chunks[1:])
            return chunks[0]

        except StopAsyncIteration:
            if self.provider_name != "cloudflare_workers_ai":
                self._usage_complete = True
            self._emit_trace()
            raise
        except Exception as error:
            # The SDK closes in finally, which can replace its read error or cancellation.
            primary = error.__context__
            response = getattr(self.openai_stream, "response", None)
            traceback = error.__traceback__
            while primary is not None and response is not None and traceback is not None:
                frame = traceback.tb_frame
                if frame.f_code.co_name == "aclose" and frame.f_locals.get("self") is response:
                    logging.getLogger(__name__).debug("SDK response cleanup masked a stream error", exc_info=True)
                    raise primary from None
                traceback = traceback.tb_next
            raise

    def get_usage_observation(self) -> UsageObservation:
        return observation_from_metadata(self.usage_data, self.provider_name, self.model, complete=self._usage_complete)

    async def get_final_message(self):
        # Materialize the accumulated tool-call argument fragments into each delta
        # object exactly once (the O(n) join the per-chunk path deliberately avoided).
        for index, parts in self._tool_call_arg_parts.items():
            tool_call = self.final_tool_calls.get(index)
            if tool_call is not None:
                tool_call.function.arguments = "".join(parts)

        message = Message.from_openai_stream(
            role="assistant",
            content=self.final_content,
            reasoning_content=self.final_reasoning_content,
            tool_calls=self.final_tool_calls,
            stop_reason=self.stop_reason,
            tool_execution_ids=self.tool_execution_ids,
        )

        if self._reasoning_field is not None:
            message.usage_metadata["reasoning_field"] = self._reasoning_field

        # Add usage data if available
        if self.usage_data:
            message.usage_metadata.update(self.usage_data)
        message.usage_metadata["provider"] = self.provider_name
        if not self.usage_data:
            logger = logging.getLogger(__name__)
            if self._requested_include_usage:
                logger.warning(
                    "OpenAIStreamWrapper: include_usage requested but provider emitted no usage; billing may be skipped"
                )
            else:
                logger.warning(
                    "OpenAIStreamWrapper: no usage metadata captured from streaming response; billing may be skipped"
                )

        self._emit_trace()
        return attach_normalized_usage(message, self.provider_name, self.model, complete=self._usage_complete)


class OpenAIProvider(BaseLLMProvider):
    models_max_completion_tokens = ["gpt-5.5", "gpt-5.4", "gpt-5.4-mini", "gpt-5.2"]
    trace_sink: Optional[Callable[[TokenTraceRecord], None]] = None
    _trace_logprobs: bool = True
    _trace_extra_body: Dict[str, Any] = DEFAULT_TRACE_EXTRA_BODY

    def __init__(
        self,
        api_key: str,
        max_retries: int = 3,
        requests_per_minute: Optional[int] = None,
        tokens_per_minute: Optional[int] = None,
        base_url: Optional[str] = None,
        provider_name: str = "openai",
        default_headers: Optional[Mapping[str, str]] = None,
        trace_sink: Optional[Callable[[TokenTraceRecord], None]] = None,
        trace_logprobs: bool = True,
        trace_extra_body: Optional[Mapping[str, Any]] = None,
    ):
        super().__init__(api_key, max_retries, requests_per_minute, tokens_per_minute, base_url)
        # OpenAI-compatible providers (xai, together, fireworks, dashscope, ...) reuse this
        # provider; provider_name is used to look up the model's thinking-effort spec.
        self.provider_name = provider_name
        self.trace_sink = trace_sink
        self._trace_logprobs = trace_logprobs
        self._trace_extra_body: Dict[str, Any] = (
            dict(DEFAULT_TRACE_EXTRA_BODY) if trace_extra_body is None else dict(trace_extra_body)
        )
        # Sticky conversation id for providers that pin requests to a cache-warm server.
        # xAI documents this as the Chat Completions header ``x-grok-conv-id`` (Responses
        # API uses body ``prompt_cache_key`` on the dedicated Responses providers).
        self._session_id = str(uuid.uuid4())
        client_kwargs: Dict[str, Any] = {
            "api_key": api_key,
            "base_url": base_url,
            "max_retries": max_retries,
        }
        if self.provider_name == "xai":
            client_kwargs["default_headers"] = {"x-grok-conv-id": self._session_id}
        elif self.provider_name == OPENROUTER_PROVIDER:
            # Attribution headers identify the app on openrouter.ai; x-session-id
            # asks OpenRouter to keep a conversation on one upstream so its prompt
            # caches actually hit.
            client_kwargs["default_headers"] = {
                "HTTP-Referer": "https://github.com/kolega-ai/kolega-code",
                "X-Title": "Kolega Code",
                "X-OpenRouter-Categories": "programming",
                "x-session-id": self._session_id,
            }
        elif self.provider_name == cloudflare_workers_ai.PROVIDER:
            # Routes a conversation to one model instance so prefix caching hits.
            client_kwargs["default_headers"] = {cloudflare_workers_ai.SESSION_AFFINITY_HEADER: self._session_id}
        if default_headers:
            client_kwargs["default_headers"] = {**client_kwargs.get("default_headers", {}), **default_headers}
        # Forward max_retries so the SDK's built-in exponential backoff + jitter (which
        # honors retry-after and retries 429/5xx + connection errors) is actually used.
        self.async_client = AsyncOpenAI(**client_kwargs)
        # Per-message / per-tool token-count memos. count_tokens runs every agent-loop
        # iteration over the whole history; without this it re-encodes the entire
        # conversation each time (O(history) on the event loop, the streaming-turn
        # freeze on slow machines). Keyed by object identity so unchanged messages are
        # counted once; a cheap length fingerprint catches in-place edits (e.g. an
        # oversized tool result being truncated). Compaction/adaptation/repair produce
        # new objects, which miss naturally.
        self._message_token_memo: "WeakKeyDictionary[Message, tuple]" = WeakKeyDictionary()
        self._tool_token_memo: "WeakKeyDictionary[ToolDefinition, int]" = WeakKeyDictionary()
        # Guards the memos when count_tokens is offloaded to a worker thread.
        self._token_memo_lock = threading.Lock()

    @property
    def retry_decorator(self):
        """Get retry decorator with configured max retries"""
        return self.get_retry_decorator()

    def _prepare_generation_params(self, params: Optional[GenerationParams] = None) -> Dict[str, Any]:
        """Convert common parameters to provider-specific format"""
        generation_params: Dict[str, Any] = {
            "model": "gpt-5.5",
        }

        if params:
            if params.temperature is not None:
                generation_params["temperature"] = params.temperature
            if params.max_completion_tokens is not None:
                generation_params["max_tokens"] = params.max_completion_tokens
            if params.tools:
                generation_params["tools"] = [t.to_openai() for t in params.tools]

        return generation_params

    @staticmethod
    def _merge_request_params(generation_params: Dict[str, Any], extra: Dict[str, Any]) -> None:
        """Merge provider-specific request params, combining ``extra_body`` instead of replacing it.

        Several contributors (thinking effort, gateway caching, usage accounting,
        routing preferences) each need keys under ``extra_body``. A plain update
        would let whichever ran last silently drop the others.
        """
        for key, value in extra.items():
            if key == "extra_body" and isinstance(value, dict):
                existing = generation_params.get("extra_body")
                if isinstance(existing, dict):
                    existing.update(value)
                    continue
                generation_params["extra_body"] = dict(value)
                continue
            generation_params[key] = value

    def _apply_thinking_params(self, generation_params: Dict[str, Any], params: Optional[GenerationParams]) -> None:
        if not params or not params.thinking:
            return
        self._merge_request_params(
            generation_params,
            build_thinking_request_params(
                self.provider_name,
                str(generation_params["model"]),
                params.thinking,
            ),
        )

    def _apply_model_request_rules(self, generation_params: Dict[str, Any]) -> None:
        """Apply catalog- and gateway-specific request shaping for one model.

        Kept in one place so ``stream`` and ``generate`` cannot diverge.
        """
        model = str(generation_params.get("model") or "")

        # Reasoning models (gpt-5.x, etc.) use max_completion_tokens and only accept the
        # default temperature (1); sending any other value is a 400, so drop it.
        if model in self.models_max_completion_tokens:
            if "max_tokens" in generation_params:
                generation_params["max_completion_tokens"] = generation_params.pop("max_tokens")
            generation_params.pop("temperature", None)

        # Catalog-driven: a model that documents no temperature support rejects the
        # field outright. Unknown models keep the previous behavior of sending it.
        specs = MODEL_SPECS.get((self.provider_name, model))
        if specs is not None and specs.get("supports_temperature", True) is False:
            generation_params.pop("temperature", None)

        if self.provider_name == OPENROUTER_PROVIDER:
            self._apply_openrouter_request_rules(generation_params)
        elif self.provider_name == VERCEL_AI_GATEWAY_PROVIDER:
            self._apply_vercel_ai_gateway_request_rules(generation_params)

        # Refuseless has independent endpoint limits, not the inherited DeepSeek cap.
        if self.provider_name != "refuseless" and is_deepseek_model(model):
            self._apply_deepseek_request_rules(generation_params)

        # Last, so it renames whatever cap the earlier rules settled on.
        if self.provider_name == cloudflare_workers_ai.PROVIDER:
            self._apply_cloudflare_request_rules(generation_params)

    def _apply_cloudflare_request_rules(self, generation_params: Dict[str, Any]) -> None:
        """Always send an explicit cap, under Workers AI's non-deprecated ``max_completion_tokens`` name."""
        cap = generation_params.pop("max_tokens", None)
        if cap is None:
            cap = generation_params.get("max_completion_tokens")
        if cap is None:
            specs = MODEL_SPECS.get((self.provider_name, str(generation_params.get("model") or "")))
            cap = specs["max_completion_tokens"] if specs else CLOUDFLARE_FALLBACK_MAX_TOKENS
        generation_params["max_completion_tokens"] = cap

    def _apply_deepseek_request_rules(self, generation_params: Dict[str, Any]) -> None:
        """Always send a clamped output cap on DeepSeek-model requests.

        DeepSeek truncates output at its real ~64k ceiling but reports a
        SERVER-enforced cutoff as a clean finish, while an explicit client cap is
        reported honestly (finish_reason "length") — see DEEPSEEK_WIRE_OUTPUT_CAP
        in specs/accessors.py for the probe record. On OpenRouter the cap doubles
        as a deliberate routing filter: it selects upstreams that can honor the
        cap and report truncation honestly.
        """
        model = str(generation_params.get("model") or "")
        generation_params["max_tokens"] = deepseek_output_token_cap(
            self.provider_name, model, generation_params.get("max_tokens")
        )

    def _apply_openrouter_request_rules(self, generation_params: Dict[str, Any]) -> None:
        """Shape a request for the OpenRouter gateway.

        OpenRouter picks an upstream provider per request, and optional fields act
        as routing hints: "if you set a max_tokens, then OpenRouter will only
        route to providers that support a response of that length" (their docs,
        verified 2026-08-03). Catalog max_completion_tokens values are largely
        context-window-sized fiction, so sending them would exclude most upstreams
        for no benefit — non-DeepSeek caps are dropped here. DeepSeek caller caps
        are retained for _apply_deepseek_request_rules to clamp, never increase. The
        catalog's max_completion_tokens is still used for Kolega Code's own
        context budgeting.
        """
        if not is_deepseek_model(str(generation_params.get("model") or "")):
            generation_params.pop("max_tokens", None)

        extra: Dict[str, Any] = {
            # Automatic prompt caching: OpenRouter applies this breakpoint to the
            # last cacheable block and advances it as the conversation grows, so
            # Anthropic/Vertex/Bedrock caching works without per-block markers.
            "cache_control": {"type": "ephemeral"},
            # Ask for the token detail that carries cache reads and cache writes.
            "usage": {"include": True},
        }
        routing = _openrouter_routing_preferences()
        if routing:
            extra["provider"] = routing
        self._merge_request_params(generation_params, {"extra_body": extra})

    def _apply_vercel_ai_gateway_request_rules(self, generation_params: Dict[str, Any]) -> None:
        """Apply automatic prompt caching and opt-in gateway routing for Vercel AI Gateway."""
        self._merge_request_params(
            generation_params,
            {"extra_body": {"providerOptions": {"gateway": _vercel_ai_gateway_options()}}},
        )

    async def count_tokens(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        model: Optional[str] = None,
        tools: Optional[List[ToolDefinition]] = None,
        **kwargs,
    ) -> TokenCount:
        """Count tokens for a list of messages using tiktoken.

        Provides comprehensive token counting including:
        - System prompts and messages with formatting overhead
        - Images with estimation based on base64 data size
        - Tool definitions with JSON serialization
        - Tool calls and tool results in message content

        Args:
            messages: List of messages to count tokens for
            system: Optional system message
            model: Optional model name to use for counting (defaults to gpt-4)
            tools: Optional tool definitions

        Returns:
            TokenCount object with input token count
        """
        # Combine system message with messages if provided
        all_messages = ([system] + list(messages)) if system else list(messages)

        # tiktoken encoding is pure-CPU work. The agent loop runs on the Textual/asyncio
        # event loop, so encoding inline freezes the UI — worst on memo-cold passes
        # (compaction, /model switch) that re-encode the whole history at once. Offload
        # to a worker thread so a count never blocks rendering. The per-instance lock
        # keeps the (non-thread-safe) WeakKeyDictionary memos consistent if two agents
        # share this provider and count concurrently from different threads.
        num_tokens = await asyncio.to_thread(self._count_tokens_sync, all_messages, tools)
        return TokenCount(input_tokens=num_tokens)

    def _count_tokens_sync(self, all_messages: List[Message], tools: Optional[List[ToolDefinition]]) -> int:
        encoding = _get_encoding()
        self._ensure_token_memos()
        with self._token_memo_lock:
            # Sum memoized per-message counts: only new or changed messages are re-encoded.
            num_tokens = sum(self._memoized_message_tokens(encoding, message) for message in all_messages)
            # Tool definitions don't mutate within a session, so memoize per definition by identity.
            if tools:
                num_tokens += sum(self._memoized_tool_tokens(encoding, tool) for tool in tools)
        return num_tokens

    def _ensure_token_memos(self) -> None:
        # Instances built via __new__ (benchmarks/tests) skip __init__, so create lazily.
        if getattr(self, "_message_token_memo", None) is None:
            self._message_token_memo = WeakKeyDictionary()
        if getattr(self, "_tool_token_memo", None) is None:
            self._tool_token_memo = WeakKeyDictionary()
        if getattr(self, "_token_memo_lock", None) is None:
            self._token_memo_lock = threading.Lock()

    def _memoized_message_tokens(self, encoding, message) -> int:
        fingerprint = self._message_fingerprint(message)
        try:
            cached = self._message_token_memo.get(message)
        except TypeError:  # message not weak-referenceable / hashable
            cached = None
        if cached is not None and cached[0] == fingerprint:
            return cached[1]
        value = self._count_message_tokens(encoding, message)
        try:
            self._message_token_memo[message] = (fingerprint, value)
        except TypeError:
            pass
        return value

    def _memoized_tool_tokens(self, encoding, tool) -> int:
        try:
            cached = self._tool_token_memo.get(tool)
        except TypeError:
            cached = None
        if cached is not None:
            return cached
        # OpenAI uses a highly optimized internal format (not JSON); empirically their
        # token count is ~79% of the raw JSON token count.
        value = int(len(encoding.encode(json.dumps(tool.to_openai()))) * 0.79)
        try:
            self._tool_token_memo[tool] = value
        except TypeError:
            pass
        return value

    def _count_message_tokens(self, encoding, message) -> int:
        """Token count for one message (role + content blocks). Memoized by the caller."""
        num_tokens = 4  # Every message follows <im_start>{role/name}\n{content}<im_end>\n format
        if hasattr(message, "role") and message.role:
            num_tokens += len(encoding.encode(message.role))
        if hasattr(message, "content"):
            if isinstance(message.content, str):
                num_tokens += len(encoding.encode(message.content))
            elif isinstance(message.content, list):
                for item in message.content:
                    # Handle text blocks
                    if hasattr(item, "text") and item.text:
                        num_tokens += len(encoding.encode(item.text))
                    elif isinstance(item, dict):
                        # Raw dict content block (e.g. serialized shape). Only the
                        # text payload contributes tokens; a dict without a "text"
                        # key adds nothing, matching the prior fall-through behavior.
                        if "text" in item:
                            num_tokens += len(encoding.encode(item["text"]))
                    # Handle image blocks
                    elif isinstance(item, ImageBlock):
                        num_tokens += self._estimate_image_tokens(len(item.data))
                    elif hasattr(item, "data") and hasattr(item, "media_type"):
                        # ImageBlock - estimate tokens based on base64 data size
                        num_tokens += self._estimate_image_tokens(len(item.data))
                    # Handle reasoning blocks. DeepSeek (and other reasoning models)
                    # replay prior reasoning back to the same provider, so it counts
                    # toward the input budget. Without these branches ThinkingBlocks
                    # (.thinking, not .text) scored 0, the gauge undercounted, and
                    # auto-compaction fired late while payloads stayed large.
                    elif isinstance(item, ThinkingBlock):
                        num_tokens += len(encoding.encode(item.thinking or ""))
                        if item.signature:
                            num_tokens += len(encoding.encode(str(item.signature)))
                    elif isinstance(item, RedactedThinkingBlock):
                        num_tokens += len(encoding.encode(str(item.data)))
                    elif isinstance(item, ResponsesReasoningBlock):
                        num_tokens += len(encoding.encode(str(item.encrypted_content or "")))
                        for part in item.summary:
                            num_tokens += len(encoding.encode(str(part)))
                        for part in item.content:
                            num_tokens += len(encoding.encode(str(part)))
                    # Hosted web_search_call items replay their id/status/action
                    # triple. Only that metadata is counted here — the searched
                    # content itself lives server-side and is accounted for by
                    # the agent's hosted-search residual, not the history count.
                    elif isinstance(item, WebSearchCallBlock) and item.item_type == "web_search_call":
                        num_tokens += len(encoding.encode(str(item.item_id or "")))
                        num_tokens += len(encoding.encode(str(item.status or "")))
                        num_tokens += len(encoding.encode(json.dumps(item.action, sort_keys=True)))
                        num_tokens += 2  # Compact formatting overhead
                    # Handle tool calls. OpenAI's prompt accounting uses a compact
                    # internal representation for assistant tool calls rather than
                    # charging the full Chat Completions JSON wrapper. Counting the
                    # stable fields (id, function name, serialized arguments) tracks
                    # the API much more closely for resumed/provider-shaped history.
                    elif isinstance(item, ToolCall):
                        tool_call_payload = item.to_openai()
                        function_payload = tool_call_payload.get("function", {})
                        arguments = str(function_payload.get("arguments") or "")
                        num_tokens += len(encoding.encode(str(tool_call_payload.get("id") or "")))
                        num_tokens += len(encoding.encode(str(function_payload.get("name") or item.name)))
                        num_tokens += len(encoding.encode(arguments))
                        num_tokens += 1  # Compact formatting overhead for tool calls
                    # Handle tool results
                    elif isinstance(item, ToolResult):
                        # Tool results contain content that needs to be counted.
                        # OpenAI tool messages are text-only, but image-bearing
                        # tool results are serialized as a follow-up user image
                        # message, so nested images contribute image tokens.
                        if isinstance(item.content, str):
                            num_tokens += len(encoding.encode(item.content))
                        elif isinstance(item.content, list):
                            for result_item in item.content:
                                if isinstance(result_item, ImageBlock):
                                    num_tokens += self._estimate_image_tokens(len(result_item.data))
                                elif hasattr(result_item, "data") and hasattr(result_item, "media_type"):
                                    num_tokens += self._estimate_image_tokens(len(getattr(result_item, "data", "")))
                                elif hasattr(result_item, "text") and getattr(result_item, "text", None):
                                    num_tokens += len(encoding.encode(getattr(result_item, "text", "")))
                        num_tokens += 2  # Minimal formatting overhead for tool results
        return num_tokens

    def _message_fingerprint(self, message):
        """Cheap (lengths-only) signature mirroring _count_message_tokens' inputs.

        The token count for a fixed message structure changes only when an encoded
        length changes, so a change in this fingerprint is necessary and sufficient to
        invalidate a memoized count for the same object (e.g. in-place truncation of an
        oversized tool result). Structural/type changes arrive as new objects (identity
        miss), so they need not be captured here."""
        role = getattr(message, "role", "") or ""
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return (role, len(content))
        if isinstance(content, list):
            return (role, tuple(self._block_fingerprint(item) for item in content))
        return (role, None)

    def _block_fingerprint(self, item):
        # Branch order mirrors _count_message_tokens so classification stays aligned.
        if hasattr(item, "text") and getattr(item, "text", None):
            return ("txt", len(item.text))
        if isinstance(item, dict):
            # Raw dict content block. A dict with a "text" key fingerprints like a
            # text block; a dict without one has no encoded payload, mirroring the
            # prior fall-through to the catch-all ("?",) return.
            return ("dtxt", len(item.get("text") or "")) if "text" in item else ("?",)
        if isinstance(item, ImageBlock):
            return ("img", len(item.data))
        if hasattr(item, "data") and hasattr(item, "media_type"):
            return ("img", len(item.data))
        if isinstance(item, ThinkingBlock):
            return ("think", len(item.thinking or ""), len(str(item.signature or "")))
        if isinstance(item, RedactedThinkingBlock):
            return ("rthink", len(str(item.data)))
        if isinstance(item, ResponsesReasoningBlock):
            return (
                "rreason",
                len(str(item.encrypted_content or "")),
                tuple(len(str(p)) for p in item.summary),
                tuple(len(str(p)) for p in item.content),
            )
        if isinstance(item, WebSearchCallBlock):
            if item.item_type != "web_search_call":
                return ("wsc-foreign",)
            return (
                "wsc",
                len(str(item.item_id or "")),
                len(str(item.status or "")),
                len(json.dumps(item.action, sort_keys=True)),
            )
        if isinstance(item, ToolCall):
            payload = item.to_openai()
            function_payload = payload.get("function", {})
            return (
                "tc",
                len(str(payload.get("id") or "")),
                len(str(function_payload.get("name") or item.name)),
                len(str(function_payload.get("arguments") or "")),
            )
        if isinstance(item, ToolResult):
            if isinstance(item.content, str):
                return ("tr", len(item.content))
            if isinstance(item.content, list):
                return ("tr", tuple(self._block_fingerprint(ri) for ri in item.content))
            return ("tr", None)
        return ("?",)

    def _estimate_image_tokens(self, base64_data_length: int) -> int:
        return estimate_image_tokens(base64_data_length)

    def _apply_trace_params(self, generation_params: Dict[str, Any]) -> None:
        if self.trace_sink is None:
            return
        if self._trace_logprobs:
            generation_params.setdefault("logprobs", True)
        if self._trace_extra_body:
            self._merge_request_params(generation_params, {"extra_body": dict(self._trace_extra_body)})

    def _default_reasoning_replay(self, model: str) -> Optional[str]:
        if not is_custom_provider(self.provider_name):
            return None
        try:
            get_model_specs(self.provider_name, model)
        except ValueError:
            return "auto"
        return None

    async def stream(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        params: Optional[GenerationParams] = None,
        **kwargs,
    ) -> AsyncContextManager:
        """Generate a streaming response from OpenAI

        Returns a coroutine that resolves to an async iterator.
        """
        generation_params = self._prepare_generation_params(params)
        generation_params.update(kwargs)
        self._apply_thinking_params(generation_params, params)
        generation_params["stream"] = True
        # Ask provider to include usage in the final stream chunk when supported
        try:
            existing_stream_options = generation_params.get("stream_options") or {}
            existing_stream_options["include_usage"] = True
            generation_params["stream_options"] = existing_stream_options
        except Exception:
            # Best-effort; some providers may not support stream_options
            pass

        self._apply_model_request_rules(generation_params)
        self._apply_trace_params(generation_params)

        # Combine system message with messages if provided
        if system:
            messages = MessageHistory([system] + messages)

        await self.rate_limiter.acquire()

        # Per-request streaming timeout bounds the inter-chunk read wait (see
        # kolega_code/llm/timeouts.py): a stalled connection fails in minutes and is
        # retried, instead of hanging on the SDK's 600s default.
        # Only our own payload construction can leave the loop here: the SDK's
        # `chat.completions.create()` is async, so its parameter transform (which walks
        # every node of the request body) runs inline on the loop. See the Anthropic
        # provider, whose `messages.stream()` is synchronous and can be built off-loop.
        model_name = str(generation_params["model"])
        payload = await asyncio.to_thread(
            messages.to_openai,
            provider=self.provider_name,
            model=model_name,
            default_reasoning_replay=self._default_reasoning_replay(model_name),
        )
        eff_temp = generation_params.get("temperature")
        eff_max_tokens = (
            generation_params.get("max_tokens")
            if "max_tokens" in generation_params
            else generation_params.get("max_completion_tokens")
        )
        return OpenAIStreamWrapper(
            await self.async_client.chat.completions.create(
                messages=payload,
                timeout=streaming_timeout(),
                **generation_params,
            ),
            requested_include_usage=True,
            provider_name=self.provider_name,
            model=model_name,
            trace_sink=self.trace_sink,
            trace_temperature=float(eff_temp) if isinstance(eff_temp, (int, float)) else None,
            trace_max_tokens=int(eff_max_tokens) if type(eff_max_tokens) is int else None,
        )

    async def generate(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        params: Optional[GenerationParams] = None,
        **kwargs,
    ) -> Message:
        generation_params = self._prepare_generation_params(params)
        generation_params.update(kwargs)
        self._apply_thinking_params(generation_params, params)
        self._apply_model_request_rules(generation_params)
        self._apply_trace_params(generation_params)

        # Combine system message with messages if provided
        if system:
            messages = MessageHistory([system] + messages)

        await self.rate_limiter.acquire()
        model_name = str(generation_params["model"])
        payload = await asyncio.to_thread(
            messages.to_openai,
            provider=self.provider_name,
            model=model_name,
            default_reasoning_replay=self._default_reasoning_replay(model_name),
        )
        response = await self.async_client.chat.completions.create(
            messages=payload,
            **generation_params,
        )

        usage_data = _usage_metadata(getattr(response, "usage", None))
        resolved = getattr(response, "model", None)
        if isinstance(resolved, str):
            usage_data["resolved_model"] = resolved
        publish_observation(observation_from_metadata(usage_data, self.provider_name, model_name, complete=True))
        # Extract message and add usage data. finish_reason lives on the choice,
        # not the message — pass it through or stop_reason is silently None.
        choice0 = response.choices[0]
        response_message = choice0.message
        raw_finish_reason = getattr(choice0, "finish_reason", None)
        message = Message.from_openai(
            response_message,
            finish_reason=raw_finish_reason,
        )
        message.usage_metadata["provider"] = self.provider_name
        reasoning_content = read_wire(response_message, "reasoning_content")
        reasoning = read_wire(response_message, "reasoning")
        if reasoning_content:
            message.usage_metadata["reasoning_field"] = "reasoning_content"
        elif reasoning:
            message.usage_metadata["reasoning_field"] = "reasoning"

        # Add usage data from the response
        if hasattr(response, "usage") and response.usage:
            message.usage_metadata.update(usage_data)
        else:
            logging.getLogger(__name__).warning(
                "OpenAIProvider.generate: response contains no usage metadata; billing may be skipped"
            )

        if self.trace_sink is not None:
            prompt_tokens = _extract_prompt_token_ids(response, choice0) or []
            logprobs, token_texts, fallback_ids = _extract_choice_logprobs(choice0)
            sampled_tokens = _extract_non_stream_sampled_tokens(response, choice0, fallback_ids)
            sampled_text = (
                "".join(token_texts)
                if token_texts
                else f"{reasoning_content or reasoning or ''}{getattr(response_message, 'content', None) or ''}"
            )
            origin = current_llm_call_origin()
            eff_temp = generation_params.get("temperature")
            eff_max_tokens = (
                generation_params.get("max_tokens")
                if "max_tokens" in generation_params
                else generation_params.get("max_completion_tokens")
            )
            raw_stop = str(raw_finish_reason or "")
            _emit_trace_record(
                self.trace_sink,
                TokenTraceRecord(
                    model=model_name,
                    base_model=resolved if isinstance(resolved, str) and resolved else model_name,
                    request_role=origin.to_payload() if origin is not None else None,
                    prompt_tokens=prompt_tokens,
                    sampled_tokens=sampled_tokens,
                    sampled_text=sampled_text,
                    logprobs=logprobs,
                    stop_reason=raw_stop,
                    termination=raw_stop,
                    cache_hit_tokens=int(usage_data.get("cache_read_input_tokens") or 0),
                    temperature=float(eff_temp) if isinstance(eff_temp, (int, float)) else None,
                    max_tokens=int(eff_max_tokens) if type(eff_max_tokens) is int else None,
                    provider=self.provider_name,
                ),
            )

        return attach_normalized_usage(message, self.provider_name, model_name)
