import asyncio
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import httpx

from kolega_code.auth.aws_sso import AwsSsoError

from .. import bedrock as connection
from ..accounting import UsageObservation, publish_observation, read_wire
from ..exceptions import (
    LLMAuthenticationError,
    LLMContextWindowExceededError,
    LLMError,
    LLMInternalServerError,
    LLMInvalidRequestError,
    map_bedrock_error,
)
from ..models import (
    ContentBlock,
    ImageBlock,
    Message,
    MessageChunk,
    MessageHistory,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    ToolDefinition,
    ToolResult,
)
from ..specs import build_thinking_request_params, get_model_specs
from ..timeouts import STREAM_CONNECT_TIMEOUT, STREAM_POOL_TIMEOUT, STREAM_WRITE_TIMEOUT, streaming_timeout
from ..tool_execution_ids import ToolExecutionIdRegistry
from ..usage import attach_normalized_usage, bedrock_usage_metadata, observation_from_metadata
from ._event_stream import Event, EventStreamDecodeError, EventStreamDecoder
from ._local_token_counting import LocalTokenCounter
from ._sigv4 import sign_request
from .base import BaseLLMProvider
from .models import GenerationParams, TokenCount

logger = logging.getLogger(__name__)

PROVIDER_NAME = connection.PROVIDER
SERVICE = "bedrock"
EVENT_STREAM_CONTENT_TYPE = "application/vnd.amazon.eventstream"
# Bedrock's default output ceiling is model-dependent, so a cap always goes on the wire.
FALLBACK_MAX_TOKENS = 8192
NON_STREAM_READ_TIMEOUT = 600.0
_IMAGE_FORMATS = {"image/jpeg": "jpeg", "image/png": "png", "image/gif": "gif", "image/webp": "webp"}
_PASSTHROUGH_FIELDS = (
    "additionalModelRequestFields",
    "additionalModelResponseFieldPaths",
    "guardrailConfig",
    "outputConfig",
    "performanceConfig",
    "requestMetadata",
    "serviceTier",
)
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
_STREAM_EXCEPTION_HEADER = "x-amzn-errortype"


def _cache_point(
    block: ContentBlock, allow_ttl_1h: bool, *, allow_cache_points: bool = True
) -> Optional[Dict[str, Any]]:
    if not allow_cache_points or not block.cache_checkpoint or not block.SUPPORTS_CACHE_CONTROL:
        return None
    point: Dict[str, Any] = {"type": "default"}
    if allow_ttl_1h and block.cache_ttl == "1h":
        point["ttl"] = "1h"
    return {"cachePoint": point}


def _render_image(block: ImageBlock) -> Optional[Dict[str, Any]]:
    image_format = _IMAGE_FORMATS.get(block.media_type)
    if image_format is None or block.image_type != "base64":
        return None
    return {"image": {"format": image_format, "source": {"bytes": block.data}}}


def _render_block(block: Any, allow_ttl_1h: bool, *, allow_cache_points: bool = True) -> List[Dict[str, Any]]:
    rendered: List[Dict[str, Any]]
    if isinstance(block, TextBlock):
        rendered = [{"text": block.text}]
    elif isinstance(block, ImageBlock):
        image = _render_image(block)
        rendered = [image] if image is not None else []
    elif isinstance(block, ToolCall):
        tool_input = {"input": block.input} if block.input_kind == "freeform" else block.input
        rendered = [{"toolUse": {"toolUseId": block.id, "name": block.name, "input": tool_input}}]
    elif isinstance(block, ToolResult):
        rendered = [{"toolResult": _render_tool_result(block, allow_ttl_1h, allow_cache_points=allow_cache_points)}]
    elif isinstance(block, ThinkingBlock):
        # Converse only accepts reasoning it can verify, so unsigned text is dropped.
        rendered = (
            [{"reasoningContent": {"reasoningText": {"text": block.thinking, "signature": block.signature}}}]
            if block.signature
            else []
        )
    elif isinstance(block, RedactedThinkingBlock):
        rendered = [{"reasoningContent": {"redactedContent": block.data}}]
    elif hasattr(block, "to_anthropic"):
        rendered = [{"text": str(block.to_anthropic().get("text", ""))}]
    else:
        rendered = []
    checkpoint = _cache_point(block, allow_ttl_1h, allow_cache_points=allow_cache_points)
    if checkpoint is not None:
        rendered.append(checkpoint)
    return rendered


def _render_tool_result(result: ToolResult, allow_ttl_1h: bool, *, allow_cache_points: bool = True) -> Dict[str, Any]:
    if isinstance(result.content, str):
        content: List[Dict[str, Any]] = [{"text": result.content}] if result.content else []
    else:
        content = [
            item
            for block in result.content
            for item in _render_block(block, allow_ttl_1h, allow_cache_points=allow_cache_points)
        ]
    if not content:
        content = [{"text": "Tool execution error" if result.is_error else "(empty result)"}]
    return {
        "toolUseId": result.tool_use_id,
        "content": content,
        "status": "error" if result.is_error else "success",
    }


def render_system(system: Message, allow_ttl_1h: bool, *, allow_cache_points: bool = True) -> List[Dict[str, Any]]:
    content = [TextBlock(text=system.content)] if isinstance(system.content, str) else system.content
    return [
        item for block in content for item in _render_block(block, allow_ttl_1h, allow_cache_points=allow_cache_points)
    ]


def render_messages(
    messages: MessageHistory, allow_ttl_1h: bool, *, allow_cache_points: bool = True
) -> List[Dict[str, Any]]:
    rendered: List[Dict[str, Any]] = []
    for message in messages:
        if message.role not in ("user", "assistant"):
            continue
        content = [TextBlock(text=message.content)] if isinstance(message.content, str) else message.content
        blocks = [
            item
            for block in content
            for item in _render_block(block, allow_ttl_1h, allow_cache_points=allow_cache_points)
        ]
        if blocks:
            rendered.append({"role": message.role, "content": blocks})
    return rendered


def render_tools(
    tools: List[ToolDefinition], allow_ttl_1h: bool, *, allow_cache_points: bool = True
) -> List[Dict[str, Any]]:
    rendered: List[Dict[str, Any]] = []
    for tool in tools:
        rendered.append(
            {
                "toolSpec": {
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": {"json": tool._fallback_object_schema()},
                }
            }
        )
        checkpoint = _cache_point(tool, allow_ttl_1h, allow_cache_points=allow_cache_points)
        if checkpoint is not None:
            rendered.append(checkpoint)
    return rendered


def _fold_system(
    rendered: List[Dict[str, Any]], system: Message, allow_ttl_1h: bool, *, allow_cache_points: bool = True
) -> List[Dict[str, Any]]:
    """Prepend the system prompt to the first user turn for models without a system block."""
    prompt = [
        block for block in render_system(system, allow_ttl_1h, allow_cache_points=allow_cache_points) if "text" in block
    ]
    folded = [dict(message) for message in rendered]
    for message in folded:
        if message.get("role") == "user":
            message["content"] = [*prompt, *message.get("content", [])]
            return folded
    return [*folded, {"role": "user", "content": prompt}] if folded else [{"role": "user", "content": prompt}]


def _has_cache_point_in_blocks(blocks: List[Dict[str, Any]]) -> bool:
    for block in blocks:
        if "cachePoint" in block:
            return True
        tool_result = block.get("toolResult")
        if isinstance(tool_result, dict) and _has_cache_point_in_blocks(tool_result.get("content") or []):
            return True
    return False


def _strip_cache_points_from_blocks(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cleaned: List[Dict[str, Any]] = []
    for block in blocks:
        if "cachePoint" in block:
            continue
        tool_result = block.get("toolResult")
        if isinstance(tool_result, dict) and "content" in tool_result:
            cleaned.append(
                {
                    **block,
                    "toolResult": {
                        **tool_result,
                        "content": _strip_cache_points_from_blocks(tool_result["content"]),
                    },
                }
            )
        else:
            cleaned.append(block)
    return cleaned


def _body_has_cache_points(body: Dict[str, Any]) -> bool:
    if _has_cache_point_in_blocks(body.get("system") or []):
        return True
    if any(_has_cache_point_in_blocks(message.get("content") or []) for message in body.get("messages") or []):
        return True
    tool_config = body.get("toolConfig")
    return isinstance(tool_config, dict) and any("cachePoint" in tool for tool in tool_config.get("tools") or [])


def _strip_cache_points(body: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = dict(body)
    if "system" in cleaned:
        cleaned["system"] = _strip_cache_points_from_blocks(cleaned["system"])
    if "messages" in cleaned:
        cleaned["messages"] = [
            {**msg, "content": _strip_cache_points_from_blocks(msg.get("content") or [])} for msg in cleaned["messages"]
        ]
    tool_config = cleaned.get("toolConfig")
    if isinstance(tool_config, dict) and "tools" in tool_config:
        cleaned["toolConfig"] = {
            **tool_config,
            "tools": [tool for tool in tool_config["tools"] if "cachePoint" not in tool],
        }
    return cleaned


def _is_cache_point_rejection(status_code: int, error: LLMError) -> bool:
    if status_code not in (400, 403):
        return False
    text = str(error).lower()
    return "cachepoint" in text or "prompt caching" in text


def converse_url(base_url: str, model_id: str, *, stream: bool) -> str:
    suffix = "converse-stream" if stream else "converse"
    return f"{base_url.rstrip('/')}/model/{quote(model_id, safe=':.-_')}/{suffix}"


def _decode_json(payload: bytes) -> Dict[str, Any]:
    if not payload:
        return {}
    try:
        decoded = json.loads(payload)
    except ValueError:
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _parse_tool_input(text: str, model: str) -> Dict[str, Any]:
    try:
        parsed = json.loads(text) if text else {}
    except ValueError:
        logger.warning("Bedrock %s: streamed tool input was not valid JSON; using an empty object", model)
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _raise_for_stop_reason(stop_reason: Optional[str], provider: str) -> None:
    if stop_reason == "model_context_window_exceeded":
        raise LLMContextWindowExceededError(
            message="BedrockError: ModelContextWindowExceededException: the request exceeded the model's context window",
            provider=provider,
        )
    if stop_reason in ("malformed_tool_use", "malformed_model_output"):
        logger.warning("Bedrock response stopped with %s", stop_reason)


class BedrockStreamWrapper:
    """Async context manager over one ``ConverseStream`` response.

    The HTTP request is sent on ``__aenter__`` (the Anthropic-wrapper contract the
    agent loop's stall guard expects); every frame is decoded incrementally.
    """

    def __init__(
        self,
        provider: "BedrockProvider",
        messages: MessageHistory,
        system: Optional[Message],
        params: Optional[GenerationParams],
        kwargs: Dict[str, Any],
    ) -> None:
        self.provider_name = provider.provider_name
        self.model = str(kwargs.get("model") or "")
        self._provider = provider
        self._messages = messages
        self._system = system
        self._params = params
        self._kwargs = kwargs
        self._context: Any = None
        self._iterator: Any = None
        self._decoder = EventStreamDecoder()
        self._pending: List[Dict[str, Any]] = []
        self._closed = False
        self._usage_metadata: Dict[str, Any] = {}
        self._usage_complete = False
        self._stop_reason: Optional[str] = None
        self._blocks: Dict[int, Dict[str, Any]] = {}
        # Response-scoped provider-tool-id -> app execution-id map, shared with the final message.
        self.tool_execution_ids = ToolExecutionIdRegistry()

    async def __aenter__(self) -> "BedrockStreamWrapper":
        wire_model, body = await asyncio.to_thread(
            self._provider._build_request, self._messages, self._system, self._params, self._kwargs
        )
        await self._provider.rate_limiter.acquire()
        model = str(self._kwargs.get("model") or "")
        self._context, response = await self._provider._send_with_cache_fallback(
            converse_url(self._provider.base_url_resolved, wire_model, stream=True), body, model=model, stream=True
        )
        # An unknown route answers 200 with a JSON coral envelope instead of an event
        # stream; decoding it as frames only yields a misleading CRC error.
        content_type = response.headers.get("content-type", "").lower()
        if "application/json" in content_type:
            error = await self._provider._http_error(response)
            await self._release()
            raise error
        self._iterator = response.aiter_bytes()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self._release()

    async def _release(self) -> None:
        self._closed = True
        context, self._context = self._context, None
        if context is not None:
            await context.__aexit__(None, None, None)

    def __aiter__(self) -> "BedrockStreamWrapper":
        return self

    async def __anext__(self) -> MessageChunk:
        if self._closed:
            raise StopAsyncIteration
        while not self._pending:
            try:
                chunk = await self._iterator.__anext__()
            except StopAsyncIteration:
                if self._decoder.incomplete:
                    raise LLMInternalServerError(
                        message="BedrockError: the ConverseStream response ended mid-frame",
                        provider=self.provider_name,
                    ) from None
                raise
            try:
                events = self._decoder.feed(chunk)
            except EventStreamDecodeError as exc:
                raise LLMInternalServerError(
                    message=f"BedrockError: malformed ConverseStream frame: {exc}", provider=self.provider_name
                ) from exc
            for event in events:
                data = self._consume(event)
                if data is not None:
                    self._pending.append(data)
        chunk = MessageChunk.from_bedrock(self._pending.pop(0))
        if chunk.type == "tool_use_start" and chunk.tool_call_delta:
            chunk.tool_call_delta["execution_id"] = self.tool_execution_ids.get_or_create(
                str(chunk.tool_call_delta.get("id") or "")
            )
        return chunk

    def _block(self, index: Any) -> Dict[str, Any]:
        key = index if isinstance(index, int) and not isinstance(index, bool) else -1
        return self._blocks.setdefault(key, {"kind": "text", "parts": [], "signatures": []})

    def _consume(self, event: Event) -> Optional[Dict[str, Any]]:
        """Record ``event``; return ``{event_type: payload}`` when the event maps to a streamed chunk."""
        data = _decode_json(event.payload)
        kind = event.event_type or ""
        if event.message_type == "exception" or event.exception_type:
            # Exception frames carry the type in :exception-type or, for ConverseStream's
            # own union members (throttlingException, …), in :event-type.
            raise map_bedrock_error(
                None,
                data,
                {_STREAM_EXCEPTION_HEADER: event.exception_type or kind},
                provider=self.provider_name,
            )
        # On the wire the payload is the named member's value; only SDK bodies nest it
        # under the event name, so accept both.
        nested = data.get(kind)
        payload: Dict[str, Any] = nested if isinstance(nested, dict) else data
        if kind == "metadata":
            self._usage_metadata.update(bedrock_usage_metadata(read_wire(payload, "usage")))
            self._usage_complete = True
            return None
        if kind == "messageStop":
            self._stop_reason = read_wire(payload, "stopReason")
            return None
        if kind == "contentBlockStart":
            block = self._block(payload.get("contentBlockIndex"))
            start_value = payload.get("start")
            start: Dict[str, Any] = start_value if isinstance(start_value, dict) else payload
            if isinstance(start.get("toolUse"), dict):
                tool_use = start["toolUse"]
                block.update(kind="tool", toolUseId=tool_use.get("toolUseId"), name=tool_use.get("name"))
            reasoning = start.get("reasoningContent")
            if isinstance(reasoning, dict):
                block["kind"] = "reasoning"
                if isinstance(reasoning.get("signature"), str):
                    block["signatures"].append(reasoning["signature"])
                if reasoning.get("redactedContent") is not None:
                    block["redacted"] = reasoning["redactedContent"]
        elif kind == "contentBlockDelta":
            block = self._block(payload.get("contentBlockIndex"))
            delta = payload.get("delta") or {}
            if isinstance(delta.get("text"), str):
                block.setdefault("kind", "text")
                block["parts"].append(delta["text"])
            reasoning = delta.get("reasoningContent")
            if isinstance(reasoning, dict):
                block["kind"] = "reasoning"
                if isinstance(reasoning.get("text"), str):
                    block["parts"].append(reasoning["text"])
                if isinstance(reasoning.get("signature"), str):
                    block["signatures"].append(reasoning["signature"])
            tool_use = delta.get("toolUse")
            if isinstance(tool_use, dict) and isinstance(tool_use.get("input"), str):
                block["kind"] = "tool"
                block["parts"].append(tool_use["input"])
        return {kind: payload}

    def get_usage_observation(self) -> UsageObservation:
        return observation_from_metadata(
            self._usage_metadata, self.provider_name, self.model, complete=self._usage_complete
        )

    async def get_final_message(self) -> Message:
        content: List[Dict[str, Any]] = []
        for index in sorted(self._blocks):
            block = self._blocks[index]
            text = "".join(block["parts"])
            if block.get("kind") == "tool":
                content.append(
                    {
                        "toolUse": {
                            "toolUseId": block.get("toolUseId") or "",
                            "name": block.get("name") or "",
                            "input": _parse_tool_input(text, self.model),
                        }
                    }
                )
            elif block.get("kind") == "reasoning":
                if block.get("redacted") is not None:
                    content.append({"reasoningContent": {"redactedContent": block["redacted"]}})
                elif text or block["signatures"]:
                    content.append(
                        {
                            "reasoningContent": {
                                "reasoningText": {"text": text, "signature": "".join(block["signatures"])}
                            }
                        }
                    )
            elif text:
                content.append({"text": text})
        response = {"stopReason": self._stop_reason, "output": {"message": {"role": "assistant", "content": content}}}
        _raise_for_stop_reason(self._stop_reason, self.provider_name)
        publish_observation(self.get_usage_observation())
        message = Message.from_bedrock(response, tool_execution_ids=self.tool_execution_ids)
        message.usage_metadata = dict(self._usage_metadata)
        if message.usage_metadata:
            message.usage_metadata["provider"] = self.provider_name
        return attach_normalized_usage(message, self.provider_name, self.model)


class BedrockProvider(BaseLLMProvider):
    def __init__(
        self,
        api_key: str,
        max_retries: int = 3,
        requests_per_minute: Optional[int] = None,
        tokens_per_minute: Optional[int] = None,
        base_url: Optional[str] = None,
        region: Optional[str] = None,
        provider_name: str = PROVIDER_NAME,
        credential_provider: Any = None,
    ) -> None:
        normalized_region = connection.normalize_region(region)
        if normalized_region is None:
            env_kwargs = connection.env_connection_kwargs(os.environ)
            normalized_region = str(env_kwargs["region"])
            base_url = base_url or str(env_kwargs["base_url"])
        super().__init__(api_key or "", max_retries, requests_per_minute, tokens_per_minute, base_url)
        self.provider_name = provider_name
        self.region = normalized_region
        self.credential_provider = credential_provider
        self._token_counter = LocalTokenCounter()
        self._client: Optional[httpx.AsyncClient] = None
        self._cache_points_disabled: set[str] = set()

    @property
    def base_url_resolved(self) -> str:
        return self.base_url or connection.runtime_base_url(self.region)

    @property
    def retry_decorator(self):
        return self.get_retry_decorator()

    @property
    def async_client(self) -> httpx.AsyncClient:
        return self._http()

    def _new_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=STREAM_CONNECT_TIMEOUT,
                read=NON_STREAM_READ_TIMEOUT,
                write=STREAM_WRITE_TIMEOUT,
                pool=STREAM_POOL_TIMEOUT,
            )
        )

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = self._new_client()
        return self._client

    async def aclose(self) -> None:
        # ``async_client`` builds on access; closing must not create one.
        if self._client is not None:
            await self._client.aclose()

    def _catalog(self, model: str) -> Dict[str, Any]:
        try:
            return get_model_specs(self.provider_name, model)
        except ValueError:
            return {}

    async def count_tokens(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        model: Optional[str] = None,
        tools: Optional[List[ToolDefinition]] = None,
        **kwargs: Any,
    ) -> TokenCount:
        return await asyncio.to_thread(self._token_counter.count, messages, system, tools or [])

    def _bearer_key(self) -> str:
        return (self.api_key or os.environ.get(connection.API_KEY_ENV) or "").strip()

    async def _resolve_credentials(self) -> Tuple[Optional[connection.BedrockCredentials], bool]:
        """Return ``(credentials, use_bearer)``: API key, then Identity Center, then AWS credentials."""
        if self._bearer_key():
            return None, True
        if self.credential_provider is not None:
            try:
                credentials = await self.credential_provider.credentials()
            except AwsSsoError as exc:
                raise LLMAuthenticationError(message=str(exc), provider=self.provider_name) from exc
            return (
                connection.BedrockCredentials(
                    access_key=credentials.access_key,
                    secret_key=credentials.secret_key,
                    session_token=credentials.session_token,
                    expiration=credentials.expiration,
                ),
                False,
            )
        env = connection.environment_credentials(os.environ)
        if env is not None:
            return env, False
        try:
            shared = connection.load_shared_credentials(os.environ)
        except connection.UnsupportedCredentialMethodError as exc:
            raise LLMAuthenticationError(message=str(exc), provider=self.provider_name) from exc
        if shared is not None:
            return shared, False
        raise LLMAuthenticationError(
            message=(
                f"Amazon Bedrock has no credentials to use. Run /login bedrock, set {connection.API_KEY_ENV}, or "
                f"export {connection.ACCESS_KEY_ENV} and {connection.SECRET_KEY_ENV}."
            ),
            provider=self.provider_name,
        )

    def _build_request(
        self,
        messages: MessageHistory,
        system: Optional[Message],
        params: Optional[GenerationParams],
        kwargs: Dict[str, Any],
    ) -> Tuple[str, Dict[str, Any]]:
        model = str(kwargs.get("model") or "")
        if not model:
            raise LLMInvalidRequestError(message="BedrockError: a model id is required", provider=self.provider_name)
        catalog = self._catalog(model)
        allow_ttl_1h = bool(catalog.get("cache_ttl_1h", False))
        raw_cache_points = catalog.get("bedrock_cache_points")
        if model in self._cache_points_disabled:
            allowed_cache_fields: set[str] = set()
        elif raw_cache_points is None:
            allowed_cache_fields = (
                {"system", "messages", "tools"} if catalog.get("bedrock_family") == "anthropic" else set()
            )
        else:
            allowed_cache_fields = set(raw_cache_points)
        requested = params.max_completion_tokens if params else None
        inference: Dict[str, Any] = {
            "maxTokens": requested or catalog.get("max_completion_tokens") or FALLBACK_MAX_TOKENS
        }
        if params is not None and params.temperature is not None and catalog.get("supports_temperature", True):
            inference["temperature"] = params.temperature
        rendered_messages = render_messages(
            messages, allow_ttl_1h, allow_cache_points="messages" in allowed_cache_fields
        )
        if system is not None:
            if catalog.get("supports_system", True):
                body = {
                    "messages": rendered_messages,
                    "inferenceConfig": inference,
                    "system": render_system(system, allow_ttl_1h, allow_cache_points="system" in allowed_cache_fields),
                }
            else:
                body = {
                    "messages": _fold_system(
                        rendered_messages, system, allow_ttl_1h, allow_cache_points="messages" in allowed_cache_fields
                    ),
                    "inferenceConfig": inference,
                }
        else:
            body = {"messages": rendered_messages, "inferenceConfig": inference}
        tools = list(params.tools or []) if params else []
        if tools:
            body["toolConfig"] = {
                "tools": render_tools(tools, allow_ttl_1h, allow_cache_points="tools" in allowed_cache_fields),
                "toolChoice": {"auto": {}},
            }
        if params is not None and params.thinking:
            body.update(build_thinking_request_params(self.provider_name, model, params.thinking))
        for field in _PASSTHROUGH_FIELDS:
            if field in kwargs:
                extra = kwargs[field]
                if isinstance(extra, dict) and isinstance(body.get(field), dict):
                    body[field] = {**body[field], **extra}
                else:
                    body[field] = extra
        return connection.resolve_model_id(self.region, model), body

    def _signed_headers(
        self, url: str, payload: bytes, credentials: Optional[connection.BedrockCredentials], bearer: bool, accept: str
    ) -> Dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": accept}
        if bearer:
            headers["Authorization"] = f"Bearer {self._bearer_key()}"
            return headers
        assert credentials is not None
        return sign_request(
            "POST",
            url,
            headers,
            payload,
            service=SERVICE,
            region=self.region,
            access_key=credentials.access_key,
            secret_key=credentials.secret_key,
            session_token=credentials.session_token,
        )

    async def _send(self, url: str, body: Dict[str, Any], *, stream: bool) -> Tuple[Any, httpx.Response]:
        payload = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        accept = EVENT_STREAM_CONTENT_TYPE if stream else "application/json"
        attempt = 0
        while True:
            attempt += 1
            credentials, bearer = await self._resolve_credentials()
            headers = self._signed_headers(url, payload, credentials, bearer, accept)
            retryable = False
            try:
                if not stream:
                    response = await self._http().post(url, content=payload, headers=headers)
                    retryable = response.status_code in _RETRYABLE_STATUSES
                    if not retryable or attempt >= self.max_retries:
                        return None, response
                    await response.aclose()
                else:
                    context = self._http().stream(
                        "POST", url, content=payload, headers=headers, timeout=streaming_timeout()
                    )
                    response = await context.__aenter__()
                    retryable = response.status_code in _RETRYABLE_STATUSES
                    if not retryable or attempt >= self.max_retries:
                        return context, response
                    await context.__aexit__(None, None, None)
            except httpx.TransportError as exc:
                if attempt >= self.max_retries:
                    raise LLMError(
                        message=f"BedrockError: could not reach Amazon Bedrock: {exc}", provider=self.provider_name
                    ) from exc
            await asyncio.sleep(min(4.0 * attempt, 10.0))

    async def _http_error(self, response: httpx.Response) -> LLMError:
        await response.aread()
        try:
            body: Any = response.json()
        except ValueError:
            body = {"message": response.text}
        return map_bedrock_error(response.status_code, body, response.headers, provider=self.provider_name)

    async def _send_with_cache_fallback(
        self, url: str, body: Dict[str, Any], *, model: str, stream: bool
    ) -> Tuple[Any, httpx.Response]:
        context, response = await self._send(url, body, stream=stream)
        if response.status_code < 400:
            return context, response
        error = await self._http_error(response)
        if context is not None:
            await context.__aexit__(None, None, None)
        else:
            await response.aclose()
        if _is_cache_point_rejection(response.status_code, error) and _body_has_cache_points(body):
            self._cache_points_disabled.add(model)
            logger.warning(
                "Bedrock %s rejected cachePoint (%s); retrying without prompt cache checkpoints",
                model,
                error,
            )
            cleaned = _strip_cache_points(body)
            context, response = await self._send(url, cleaned, stream=stream)
            if response.status_code < 400:
                return context, response
            error = await self._http_error(response)
            if context is not None:
                await context.__aexit__(None, None, None)
            else:
                await response.aclose()
        raise error

    async def generate(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        params: Optional[GenerationParams] = None,
        **kwargs: Any,
    ) -> Message:
        wire_model, body = await asyncio.to_thread(self._build_request, messages, system, params, kwargs)
        await self.rate_limiter.acquire()
        model = str(kwargs.get("model") or "")
        _context, response = await self._send_with_cache_fallback(
            converse_url(self.base_url_resolved, wire_model, stream=False), body, model=model, stream=False
        )
        try:
            payload = response.json()
        finally:
            await response.aclose()
        _raise_for_stop_reason(read_wire(payload, "stopReason"), self.provider_name)
        metadata = bedrock_usage_metadata(read_wire(payload, "usage"))
        publish_observation(observation_from_metadata(metadata, self.provider_name, model, complete=True))
        message = Message.from_bedrock(payload, tool_execution_ids=ToolExecutionIdRegistry())
        message.usage_metadata = dict(metadata)
        if message.usage_metadata:
            message.usage_metadata["provider"] = self.provider_name
        return attach_normalized_usage(message, self.provider_name, model)

    # A coroutine, like every other provider's ``stream``: the agent loop awaits the
    # call to obtain the context manager, then sends the request in ``__aenter__``.
    async def stream(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        params: Optional[GenerationParams] = None,
        **kwargs: Any,
    ) -> BedrockStreamWrapper:
        return BedrockStreamWrapper(self, messages, system, params, kwargs)
