# Annotations are lazy strings (PEP 563) so the genai_types references in
# to_google()/from_google() signatures don't trigger the heavy google.genai
# import at module load. These classes do no runtime annotation introspection.
from __future__ import annotations

import base64
import importlib
import json
import logging
from functools import cache
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Union, cast

from kolega_code.utils.images import ascii_thumbnail_from_base64

from .specs.accessors import _provider_value
from .specs.thinking import reasoning_replay_field
from .tool_execution_ids import ToolExecutionIdRegistry, new_tool_execution_id
from .accounting import UsageObservation, read_wire
from .usage import (
    NormalizedUsage,
    anthropic_usage_metadata,
    bedrock_usage_metadata,
    google_usage_metadata,
    read_detail_int,
)


class _LazyModule:
    """Proxy that imports the wrapped module on first attribute access.

    google.genai is a heavy (~45-75MB) optional dependency that is only needed
    when (de)serializing the Google provider format. Routing all ``genai_types``
    references through this proxy keeps google.genai out of sessions that never
    use the Google provider, while leaving every call site unchanged.
    """

    def __init__(self, module_name: str):
        self._module_name = module_name
        self._module = None

    def __getattr__(self, name):
        if self._module is None:
            self._module = importlib.import_module(self._module_name)
        return getattr(self._module, name)


if TYPE_CHECKING:
    # Static analyzers see the real module so genai_types.X annotations resolve.
    from google.genai import types as genai_types
else:
    # At runtime genai_types is the lazy proxy; combined with PEP 563 (the
    # __future__ import above) the annotations are strings and never trigger it.
    genai_types = _LazyModule("google.genai.types")

# Mapping from type string to class
CONTENT_BLOCK_CLASSES = {}
logger = logging.getLogger(__name__)

ToolInputKind = Literal["json", "freeform"]


@cache
def _google_function_declaration_type() -> type[Any]:
    """Return the declaration adapter used at google-genai's wire boundary.

    google-genai 2.12.1 normalizes tools while retaining their declaration
    instances, then serializes each declaration with ``model_dump()`` without
    ``by_alias=True``. For nested ``Schema`` models that emits Python field
    names such as ``additional_properties`` instead of REST field aliases.

    Define the subclass lazily to preserve this module's optional Google import.
    This adapter can be removed only after a future SDK serializes nested
    declarations by alias and the mldev regression test passes without it.
    """

    class _AliasFunctionDeclaration(genai_types.FunctionDeclaration):
        def model_dump(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            kwargs["by_alias"] = True
            return super().model_dump(*args, **kwargs)

    return _AliasFunctionDeclaration


def _remove_trailing_commas(payload: str) -> str:
    """Remove trailing commas before } or ] which frequently cause JSON errors."""
    # Simple, conservative fixes
    payload = payload.replace(",}\n", "}\n").replace(", }", " }")
    payload = payload.replace(",]\n", "]\n").replace(", ]", " ]")
    # Handle edge cases without newlines
    payload = payload.replace(",}", "}")
    payload = payload.replace(",]", "]")
    return payload


def _balance_brackets(payload: str) -> str:
    """If there is an off-by-one bracket mismatch, try to balance it by appending the closing bracket."""
    opens = payload.count("{")
    closes = payload.count("}")
    if opens == closes:
        return payload
    if opens == closes + 1:
        return payload + "}"
    return payload


def safe_parse_tool_arguments(raw: str) -> Dict[str, Any]:
    """Parse OpenAI tool function.arguments into a dict safely.

    - Tries strict json.loads first
    - Accepts raw control characters inside strings (a literal tab or newline)
    - Applies minimal, conservative repairs (trim, remove trailing commas, balance one missing brace)
    - Returns a fallback dict with _raw_arguments and _parse_error on failure
    """
    try:
        if not raw:
            return {}
        return json.loads(raw)
    except Exception as first_err:
        # Models sometimes leave a raw tab or newline inside a string.
        try:
            return json.loads(raw, strict=False)
        except Exception:
            pass
        repaired = raw.strip()
        repaired = _remove_trailing_commas(repaired)
        repaired = _balance_brackets(repaired)
        try:
            return json.loads(repaired, strict=False)
        except Exception as second_err:
            # Last resort: do not crash; surface raw args for downstream handling
            snippet = raw if len(raw) <= 200 else raw[:200] + "..."
            logger.warning(
                f"Failed to parse tool arguments as JSON. Using fallback. error1={first_err} error2={second_err} raw_snippet={snippet}"
            )
            return {"_raw_arguments": raw, "_parse_error": "json_decode_error"}


def register_content_block(cls):
    CONTENT_BLOCK_CLASSES[cls.TYPE_NAME] = cls
    return cls


class ContentBlock:
    """Base class for content blocks in messages"""

    TYPE_NAME = "base"  # Should be overridden by subclasses

    # Anthropic accepts a cache breakpoint on text, image, document, tool_use and tool_result
    # blocks, and rejects one on a thinking/reasoning block. This flag is the single source of
    # truth: it gates emission here, and ``Conversation._last_cacheable_block`` reads it when
    # choosing where to place a marker, so the two cannot drift apart.
    SUPPORTS_CACHE_CONTROL = False

    def __init__(self, type: str, cache_checkpoint: bool = False, cache_ttl: Optional[str] = None):
        self.type = type
        # Request-shaping state, deliberately absent from to_dict/from_dict: breakpoints are
        # recomputed from scratch on every turn by ``Conversation.mark_cache_checkpoint``, and
        # caches are per-model and short-lived, so a marker persisted from an earlier session is
        # meaningless by the time it is read back. ``from_dict`` ignores the key if an older
        # session file still carries it.
        self._cache_checkpoint = cache_checkpoint
        # Anthropic accepts "5m" (the default when omitted) or "1h". The longer TTL costs more to
        # write and is worth it only for a breakpoint on content that stays byte-identical for the
        # whole session — the tool list and the system prompt — where an interactive session that
        # idles past five minutes would otherwise re-bill the entire prefix.
        self.cache_ttl = cache_ttl

    @property
    def cache_checkpoint(self) -> bool:
        return self._cache_checkpoint

    @cache_checkpoint.setter
    def cache_checkpoint(self, value: bool):
        self._cache_checkpoint = value

    def _cache_control(self) -> Optional[Dict[str, str]]:
        """The ``cache_control`` value for this block, or ``None`` if it is not a breakpoint."""
        if not self._cache_checkpoint or not self.SUPPORTS_CACHE_CONTROL:
            return None
        control: Dict[str, str] = {"type": "ephemeral"}
        if self.cache_ttl:
            control["ttl"] = self.cache_ttl
        return control

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the content block to a dictionary."""
        raise NotImplementedError("Subclasses must implement to_dict")

    def to_anthropic(self) -> Dict[str, Any]:
        """Convert this block to the provider-native Anthropic payload.

        The base class has no canonical Anthropic shape; concrete blocks override
        this. Declared here so call sites that hold a generic ``ContentBlock`` type
        check against a known interface.
        """
        raise NotImplementedError("Subclasses must implement to_anthropic")

    def to_openai(self) -> Dict[str, Any]:
        """Convert this block to the OpenAI Chat Completions payload shape."""
        raise NotImplementedError("Subclasses must implement to_openai")

    def to_google(self) -> genai_types.Part:
        """Convert this block to a Google genai ``Part``."""
        raise NotImplementedError("Subclasses must implement to_google")

    def to_markdown(self) -> str:
        """Convert this block to a markdown string for history display."""
        raise NotImplementedError("Subclasses must implement to_markdown")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ContentBlock":
        """Deserializes a content block from a dictionary."""
        block_type = data.get("type")
        if not block_type or block_type not in CONTENT_BLOCK_CLASSES:
            raise ValueError(f"Unknown or missing content block type: {block_type}")
        target_class = CONTENT_BLOCK_CLASSES[block_type]
        # We assume the target class's from_dict knows how to handle the data
        return target_class.from_dict(data)


@register_content_block
class TextBlock(ContentBlock):
    """Text content block for messages"""

    TYPE_NAME = "text"

    SUPPORTS_CACHE_CONTROL = True

    def __init__(self, text: str, cache_checkpoint: bool = False, cache_ttl: Optional[str] = None):
        super().__init__(type=self.TYPE_NAME, cache_checkpoint=cache_checkpoint, cache_ttl=cache_ttl)
        self.text = text

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TextBlock":
        return cls(text=data["text"])

    def to_anthropic(self) -> Dict[str, Any]:
        """
        Converts the text block into the Anthropic format.

        Returns:
            Dict[str, Any]: A dictionary with the structure expected by Anthropic API
        """
        result: Dict[str, Any] = {"type": "text", "text": self.text}

        cache_control = self._cache_control()
        if cache_control is not None:
            result["cache_control"] = cache_control

        return result

    def to_openai(self) -> Dict[str, Any]:
        """
        Converts the text block into the OpenAI format.

        Returns:
            Dict[str, Any]: A dictionary with the structure expected by OpenAI API
        """
        return {"type": "text", "text": self.text}

    def to_google(self) -> genai_types.Part:
        return genai_types.Part.from_text(text=self.text)

    def to_markdown(self) -> str:
        """
        Converts the text block into a markdown string.

        Returns:
            str: The text content formatted as markdown
        """
        return self.text


@register_content_block
class ImageBlock(ContentBlock):
    TYPE_NAME = "image_url"  # Consistent with OpenAI type for simplicity

    SUPPORTS_CACHE_CONTROL = True

    def __init__(self, image_type: str, media_type: str, data: str, cache_checkpoint: bool = False):
        super().__init__(type=self.TYPE_NAME, cache_checkpoint=cache_checkpoint)

        self.image_type = image_type  # e.g., 'base64' or 'url'
        self.media_type = media_type  # e.g., 'image/jpeg'
        self.data = data

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "image_type": self.image_type,
            "media_type": self.media_type,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ImageBlock":
        return cls(
            image_type=data["image_type"],
            media_type=data["media_type"],
            data=data["data"],
        )

    def to_anthropic(self) -> Dict[str, Any]:
        """
        Converts the image block into the Anthropic format.

        The method formats the image data according to Anthropic's API requirements,
        including the image type (base64 or url), media type (MIME type), and the
        actual image data.

        Returns:
            Dict[str, Any]: A dictionary with the structure expected by Anthropic API
        """
        result: Dict[str, Any] = {
            "type": "image",
            "source": {"type": self.image_type, "media_type": self.media_type, "data": self.data},
        }

        cache_control = self._cache_control()
        if cache_control is not None:
            result["cache_control"] = cache_control

        return result

    def to_openai(self) -> Dict[str, Any]:
        """
        Converts the image block into the OpenAI format.

        The method formats the image data according to OpenAI's API requirements,
        including the image type (base64 or url), media type (MIME type), and the
        actual image data.

        Returns:
            Dict[str, Any]: A dictionary with the structure expected by OpenAI API
        """
        return {
            "type": "image_url",
            "image_url": {
                "url": f"data:{self.media_type};base64,{self.data}" if self.image_type == "base64" else self.data
            },
        }

    def to_google(self) -> genai_types.Part:
        return genai_types.Part.from_bytes(data=base64.b64decode(self.data), mime_type=self.media_type)

    def to_markdown(self) -> str:
        """Display-only representation of the image for tool output / history.

        Returns a small ASCII-art thumbnail (via Pillow) for base64 images, or
        a short placeholder if the image cannot be decoded. Provider
        serialization uses ``to_anthropic``/``to_openai``/``to_google`` instead,
        so the full base64 data is never sent to the UI.

        Returns:
            str: The ASCII-art thumbnail or placeholder string.
        """
        if self.image_type == "base64":
            return ascii_thumbnail_from_base64(self.data, self.media_type)
        # URL-style image: don't dump a potentially huge URL.
        return f"[Image URL — {self.media_type}]"


@register_content_block
class ThinkingBlock(ContentBlock):
    """Thinking content block for messages"""

    TYPE_NAME = "thinking"

    def __init__(
        self,
        thinking: str,
        cache_checkpoint: bool = False,
        signature: Optional[str] = None,
        provider_metadata: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(type=self.TYPE_NAME, cache_checkpoint=cache_checkpoint)
        self.thinking = thinking
        self.signature = signature
        # Preserve replay-critical native structure without changing how other
        # providers serialize this block (e.g. Mistral nested chunks/closed).
        self.provider_metadata = provider_metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "type": self.type,
            "thinking": self.thinking,
        }
        if self.signature or "signature" in self.provider_metadata:
            result["signature"] = self.signature
        if self.provider_metadata:
            result["provider_metadata"] = self.provider_metadata
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ThinkingBlock":
        return cls(
            thinking=data["thinking"],
            signature=data.get("signature"),
            provider_metadata=data.get("provider_metadata"),
        )

    def to_anthropic(self) -> Dict[str, Any]:
        """
        Converts the thinking block into the Anthropic format.

        No ``cache_control`` is emitted even if this block is marked: ``SUPPORTS_CACHE_CONTROL``
        is False for thinking blocks, which Anthropic rejects a breakpoint on.

        Returns:
            Dict[str, Any]: A dictionary with the structure expected by Anthropic API
        """
        result: Dict[str, Any] = {"type": "thinking", "thinking": self.thinking}
        if self.signature:
            result["signature"] = self.signature

        cache_control = self._cache_control()
        if cache_control is not None:
            result["cache_control"] = cache_control

        return result

    def to_openai(self) -> Dict[str, Any]:
        """
        Converts the thinking block into the OpenAI format.

        Returns:
            Dict[str, Any]: A dictionary with the structure expected by OpenAI API
        """
        # OpenAI doesn't have a direct equivalent for thinking blocks
        # Convert to a text block with formatting to indicate it's thinking
        return {"type": "text", "text": f"*Thinking:*\n{self.thinking}"}

    def to_google(self) -> genai_types.Part:
        return genai_types.Part.from_text(text=f"*Thinking:*\n{self.thinking}")

    def to_markdown(self) -> str:
        """
        Converts the thinking block into a markdown string.

        Returns:
            str: The thinking content formatted as markdown with code block
        """
        return f"*Thinking:*\n\n```\n{self.thinking}\n```"


@register_content_block
class RedactedThinkingBlock(ContentBlock):
    """Redacted thinking content block for provider-managed encrypted reasoning."""

    TYPE_NAME = "redacted_thinking"

    def __init__(self, data: str, cache_checkpoint: bool = False):
        super().__init__(type=self.TYPE_NAME, cache_checkpoint=cache_checkpoint)
        self.data = data

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RedactedThinkingBlock":
        return cls(data=data["data"])

    def to_anthropic(self) -> Dict[str, Any]:
        return {"type": "redacted_thinking", "data": self.data}

    def to_openai(self) -> Dict[str, Any]:
        return {"type": "text", "text": "[Redacted thinking]"}

    def to_google(self) -> genai_types.Part:
        return genai_types.Part.from_text(text="[Redacted thinking]")

    def to_markdown(self) -> str:
        return "*Redacted thinking*"


@register_content_block
class ResponsesReasoningBlock(ContentBlock):
    """OpenAI Responses-API reasoning item, kept so it can be resent next turn.

    Two variants, matching what the backend exposes:

    - **Encrypted** (OpenAI / ChatGPT backends): raw chain-of-thought is hidden,
      but with ``include=["reasoning.encrypted_content"]`` each reasoning item
      returns an opaque ``encrypted_content`` blob. Resending it lets the model
      *continue* its prior reasoning instead of re-deriving it every tool-call
      round — exactly what Codex does at high effort.
    - **Plain-text** (DeepSeek flash): the raw chain-of-thought itself arrives as
      ``content`` parts (``{"type": "reasoning_text", "text": ...}``) and no
      encrypted blob exists. Retaining and resending the text mirrors Codex
      against the same backend and keeps continuity independent of the server's
      own call_id-keyed reasoning restore (which dedupes explicit copies, so the
      resend is never double-billed).

    The block is specific to Responses-API providers. It is serialized back via
    :meth:`to_responses_item`; the ``to_anthropic`` / ``to_google`` conversions
    return a harmless placeholder, and ``Message.to_openai`` (Chat Completions)
    omits the block entirely — anything model-visible gets echoed (see
    ``_ECHOED_REASONING_PLACEHOLDER`` in agent/conversation.py).
    """

    TYPE_NAME = "responses_reasoning"

    def __init__(
        self,
        encrypted_content: Optional[str] = None,
        summary: Optional[List[str]] = None,
        item_id: Optional[str] = None,
        cache_checkpoint: bool = False,
        content: Optional[List[str]] = None,
    ):
        super().__init__(type=self.TYPE_NAME, cache_checkpoint=cache_checkpoint)
        self.encrypted_content = encrypted_content
        self.summary = list(summary or [])
        self.item_id = item_id
        # Raw reasoning texts for backends that expose them (DeepSeek flash).
        self.content = list(content or [])

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "type": self.type,
            "encrypted_content": self.encrypted_content,
            "summary": list(self.summary),
        }
        if self.content:
            result["content"] = list(self.content)
        if self.item_id:
            result["item_id"] = self.item_id
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResponsesReasoningBlock":
        return cls(
            encrypted_content=data.get("encrypted_content"),
            summary=data.get("summary") or [],
            item_id=data.get("item_id"),
            content=data.get("content") or [],
        )

    def to_responses_item(self) -> Dict[str, Any]:
        """Serialize back to a Responses API ``input`` reasoning item.

        Mirrors what Codex sends to the same backend: a ``reasoning`` item with
        its ``summary`` parts plus the opaque ``encrypted_content`` (OpenAI) or
        the plain ``reasoning_text`` content parts (DeepSeek flash). For the
        encrypted variant the server item id is intentionally omitted — with
        ``store=false`` it is not a valid server reference and Codex clears it
        too. For the plain-text variant the id IS sent when known: it is part of
        the item shape Codex replays to DeepSeek, whose dedupe against the
        server-side restore was verified on that exact shape.
        """
        item: Dict[str, Any] = {
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": text} for text in self.summary],
        }
        if self.encrypted_content:
            item["encrypted_content"] = self.encrypted_content
        if self.content:
            item["content"] = [{"type": "reasoning_text", "text": text} for text in self.content]
            if self.item_id:
                item["id"] = self.item_id
        return item

    def to_anthropic(self) -> Dict[str, Any]:
        return {"type": "text", "text": "[Reasoning]"}

    def to_openai(self) -> Dict[str, Any]:
        return {"type": "text", "text": "[Reasoning]"}

    def to_google(self) -> genai_types.Part:
        return genai_types.Part.from_text(text="[Reasoning]")

    def to_markdown(self) -> str:
        return "*Reasoning*"


@register_content_block
class WebSearchCallBlock(ContentBlock):
    """Hosted/server-side tool item from a Responses-API backend.

    Emitted when the provider executes a server-side tool itself. For the
    OpenAI/DeepSeek ``web_search`` tool (``search`` / ``open_page`` actions)
    the searched content never reaches the client — the server injects it into
    the model's context and bills it as input tokens; the item carries only
    action metadata, and replaying it via :meth:`to_responses_item` keys the
    server-side restore of that content on later turns (live-verified for
    DeepSeek flash and api.openai.com; see
    findings/no-web-tools-claim-verification.md, Phase-0 probes).

    The Perplexity Agent API's server-side tools instead return ``search_results``
    / ``fetch_url_results`` items whose results DO reach the client; those are
    captured with ``item_type`` set to the original wire type and ``payload``
    holding the verbatim item for the transcript. They are OUTPUT-ONLY on that
    backend — replaying one fails with ``unknown item type "search_results"``
    (live-probed 2026-08-14) — so ``to_responses_input`` drops them from the
    transport copy and the model re-searches when it needs the content again.

    The ``action`` payload is stored verbatim so unknown future action types
    replay untouched. Like ``ResponsesReasoningBlock``, the block is specific
    to Responses-API providers: ``Message.to_openai`` (Chat Completions) omits
    it, and cross-provider adaptation drops it for foreign targets.
    """

    TYPE_NAME = "web_search_call"
    # Display name for transcript rows; the live stream (BaseAgent) and
    # restored sessions (TUI) must render hosted calls under the same tool name.
    TOOL_LABEL = "web_search (hosted)"
    # search_results is shared by web/finance/people search, so the label stays generic.
    _ITEM_TYPE_TOOL_LABELS = {
        "search_results": "search (hosted)",
        "fetch_url_results": "fetch_url (hosted)",
    }

    def __init__(
        self,
        item_id: Optional[str] = None,
        status: Optional[str] = None,
        action: Optional[Dict[str, Any]] = None,
        cache_checkpoint: bool = False,
        item_type: str = "web_search_call",
        payload: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(type=self.TYPE_NAME, cache_checkpoint=cache_checkpoint)
        self.item_id = item_id
        self.status = status
        self.action = dict(action or {})
        self.item_type = item_type
        self.payload = dict(payload) if payload is not None else None

    @property
    def action_type(self) -> Optional[str]:
        return self.action.get("type")

    @property
    def queries(self) -> List[str]:
        queries = self.action.get("queries")
        return [str(q) for q in queries] if isinstance(queries, list) else []

    @property
    def url(self) -> Optional[str]:
        url = self.action.get("url")
        return str(url) if url else None

    @property
    def urls(self) -> List[str]:
        """URLs carried by a multi-result item (Perplexity fetch_url_results)."""
        urls = self.action.get("urls")
        return [str(u) for u in urls] if isinstance(urls, list) else []

    @property
    def tool_label(self) -> str:
        """Transcript label for this item's originating server-side tool."""
        return self._ITEM_TYPE_TOOL_LABELS.get(self.item_type, self.TOOL_LABEL)

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "type": self.type,
            "status": self.status,
            "action": dict(self.action),
        }
        if self.item_id:
            result["item_id"] = self.item_id
        if self.item_type != "web_search_call":
            result["item_type"] = self.item_type
            if self.payload is not None:
                result["payload"] = dict(self.payload)
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WebSearchCallBlock":
        return cls(
            item_id=data.get("item_id"),
            status=data.get("status"),
            action=data.get("action") or {},
            item_type=str(data.get("item_type") or "web_search_call"),
            payload=data.get("payload"),
        )

    def to_responses_item(self) -> Dict[str, Any]:
        """Serialize back to a Responses API input item.

        OpenAI/DeepSeek ``web_search_call`` items replay the id/status/action
        triple — the exact shape both backends accepted in the Phase-0 replay
        probes; the id keys the server-side restore of the searched content.
        Foreign item types (Perplexity ``search_results`` /
        ``fetch_url_results``) are output-only and never replayed via
        ``to_responses_input``; this method still reconstructs the verbatim
        item for callers that need the original wire shape.
        """
        if self.item_type != "web_search_call":
            if self.payload is not None:
                item = dict(self.payload)
            else:
                item = {"type": self.item_type, **dict(self.action)}
            if self.item_id and "id" not in item:
                item["id"] = self.item_id
            return item
        item: Dict[str, Any] = {
            "type": "web_search_call",
            "status": self.status,
            "action": dict(self.action),
        }
        if self.item_id:
            item["id"] = self.item_id
        return item

    def label(self) -> str:
        if self.queries:
            return "search: " + ", ".join(repr(q) for q in self.queries)
        if self.url:
            return f"open_page: {self.url}"
        if self.urls:
            return "fetch_url: " + ", ".join(self.urls)
        return self.action_type or self.item_type

    def result_summary(self) -> str:
        """One-line outcome for transcript tool rows.

        OpenAI/DeepSeek searched content never reaches the client, so the row
        can only describe the action; Perplexity result items carry their
        results client-side (counted here from the verbatim payload).
        """
        if self.item_type != "web_search_call":
            count = self._result_count()
            outcome = (
                f"{count} result{'s' if count != 1 else ''} returned" if count is not None else "executed server-side"
            )
            return f"{self.label()} — {self.status or 'completed'} ({outcome})"
        if self.queries:
            outcome = "results injected server-side"
        elif self.url:
            outcome = "content injected server-side"
        else:
            outcome = "executed server-side"
        return f"{self.label()} — {self.status or 'completed'} ({outcome})"

    def _result_count(self) -> Optional[int]:
        if self.payload is None:
            return None
        for key in ("results", "contents"):
            value = self.payload.get(key)
            if isinstance(value, list):
                return len(value)
        return None

    def to_anthropic(self) -> Dict[str, Any]:
        return {"type": "text", "text": "[Web search]"}

    def to_openai(self) -> Dict[str, Any]:
        return {"type": "text", "text": "[Web search]"}

    def to_google(self) -> genai_types.Part:
        return genai_types.Part.from_text(text="[Web search]")

    def to_markdown(self) -> str:
        return f"*Web search — {self.label()}*"


class ToolParameter:
    """Parameter definition for a tool"""

    def __init__(self, name: str, type: str, description: str, required: bool = False):
        self.name = name
        self.type = type
        self.description = description
        self.required = required


class ToolDefinition(ContentBlock):
    """Unified representation of a tool definition across providers"""

    SUPPORTS_CACHE_CONTROL = True

    def __init__(
        self,
        name: str,
        description: str,
        parameters: List[ToolParameter],
        cache_checkpoint: bool = False,
        input_schema: Optional[Dict[str, Any]] = None,
        input_kind: ToolInputKind = "json",
        freeform_format: Optional[Dict[str, str]] = None,
        cache_ttl: Optional[str] = None,
        strict: bool = False,
    ):
        super().__init__(type="tool_definition", cache_checkpoint=cache_checkpoint, cache_ttl=cache_ttl)
        self.name = name
        self.description = description
        self.parameters = parameters
        # When set, this explicit JSON schema (an "object" schema dict) is used
        # verbatim instead of the flat per-parameter schema. Declared tool
        # definitions always set it; the flat ``parameters`` form remains for
        # callers that build simple definitions by hand.
        self.input_schema = input_schema
        self.input_kind: ToolInputKind = input_kind
        # Provider-native constraint for a freeform tool. OpenAI Responses accepts
        # {type: "grammar", syntax: "lark"|"regex", definition: "..."}.
        self.freeform_format = freeform_format
        # Sent by the Responses providers; the schema must meet the provider's strict rules.
        self.strict = strict

    def _object_schema(self) -> Dict[str, Any]:
        """The JSON-schema object describing this tool's input."""
        if self.input_schema is not None:
            return self.input_schema

        properties = {}
        required = []
        for param in self.parameters:
            properties[param.name] = {"type": param.type, "description": param.description}
            if param.required:
                required.append(param.name)
        return {"type": "object", "properties": properties, "required": required}

    def _fallback_object_schema(self) -> Dict[str, Any]:
        """JSON envelope used by providers without native freeform tools."""
        if self.input_kind == "freeform":
            return {
                "type": "object",
                "properties": {
                    "input": {
                        "type": "string",
                        "description": "Raw freeform tool input. Do not JSON-encode the value itself.",
                    }
                },
                "required": ["input"],
            }
        return self._object_schema()

    def to_public_dict(self) -> Dict[str, Any]:
        """Provider-neutral public shape for journaling and trajectory export."""
        public: Dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "input_schema": self._object_schema(),
        }
        if self.input_kind != "json":
            public["input_kind"] = self.input_kind
        if self.freeform_format:
            public["freeform_format"] = dict(self.freeform_format)
        if self.strict:
            public["strict"] = True
        return public

    @classmethod
    def _dict_to_google_schema(cls, schema: Dict[str, Any]) -> genai_types.Schema:
        """Recursively convert a JSON-schema dict to a google.genai Schema."""
        kwargs: Dict[str, Any] = {}
        schema_type = schema.get("type")
        if schema_type == "null":
            # Google represents a nullable union as nullable non-null branches,
            # rather than a standalone NULL schema.
            kwargs["type"] = "STRING"
            kwargs["nullable"] = True
        elif schema_type is not None:
            kwargs["type"] = str(schema_type).upper()
        elif "anyOf" not in schema:
            kwargs["type"] = "STRING"
        if schema.get("description"):
            kwargs["description"] = schema["description"]
        if "anyOf" in schema:
            branches = [branch for branch in schema["anyOf"] if branch.get("type") != "null"]
            kwargs["any_of"] = [cls._dict_to_google_schema(branch) for branch in branches]
            if len(branches) != len(schema["anyOf"]):
                kwargs["nullable"] = True
        if "properties" in schema:
            kwargs["properties"] = {
                key: cls._dict_to_google_schema(value) for key, value in schema["properties"].items()
            }
        if "items" in schema:
            kwargs["items"] = cls._dict_to_google_schema(schema["items"])
        if schema.get("required"):
            kwargs["required"] = schema["required"]
        if schema.get("enum"):
            kwargs["enum"] = schema["enum"]
        for json_name, google_name in (
            ("minItems", "min_items"),
            ("maxItems", "max_items"),
            ("minLength", "min_length"),
            ("maxLength", "max_length"),
        ):
            if json_name in schema:
                kwargs[google_name] = schema[json_name]
        # ``additionalProperties`` is deliberately NOT forwarded. Gemini's
        # function-declaration parameters use an OpenAPI 3.0 schema subset whose
        # proto has no such field, so the live API rejects it in either spelling
        # with 400 INVALID_ARGUMENT "Unknown name ... Cannot find field"
        # (verified against gemini-3.5/3.6/3.7-flash, 2026-08-14). Dropping the
        # key matches the pre-Jul-10 behavior and only loses the "no extra
        # properties" hint, which most function-calling backends ignore anyway.
        return genai_types.Schema(**kwargs)

    def to_anthropic(self) -> Dict[str, Any]:
        """
        Converts the tool definition into the Anthropic format.

        Returns:
            Dict[str, Any]: A dictionary with the structure expected by Anthropic API
        """
        result = {
            "name": self.name,
            "description": self.description,
            "input_schema": self._fallback_object_schema(),
        }

        cache_control = self._cache_control()
        if cache_control is not None:
            result["cache_control"] = cache_control

        return result

    def to_openai(self) -> Dict[str, Any]:
        """
        Converts the tool definition into the OpenAI format.

        Returns:
            Dict[str, Any]: A dictionary with the structure expected by OpenAI API
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self._fallback_object_schema(),
            },
        }

    def to_google(self) -> genai_types.Tool:
        if self.input_kind == "freeform":
            parameters = self._dict_to_google_schema(self._fallback_object_schema())
        elif self.input_schema is not None:
            parameters = self._dict_to_google_schema(self.input_schema)
        else:
            properties = {}
            required = []
            for parameter in self.parameters:
                properties[parameter.name] = genai_types.Schema(
                    type=cast(Any, parameter.type.upper()), description=parameter.description
                )
                if parameter.required:
                    required.append(parameter.name)
            parameters = genai_types.Schema(type=cast(Any, "OBJECT"), properties=properties, required=required)

        function_declaration = _google_function_declaration_type()(
            name=self.name,
            description=self.description,
            parameters=parameters,
        )

        return genai_types.Tool(function_declarations=[function_declaration])


@register_content_block
class ToolCall(ContentBlock):
    """Unified representation of a tool call across providers"""

    TYPE_NAME = "tool_call"  # Changed from 'tool_use' (Anthropic specific)

    SUPPORTS_CACHE_CONTROL = True

    def __init__(
        self,
        id: str,
        name: str,
        input: Union[Dict[str, Any], str],
        cache_checkpoint: bool = False,
        execution_id: Optional[str] = None,
        thought_signature: Optional[bytes] = None,
        input_kind: ToolInputKind = "json",
    ):
        super().__init__(type=self.TYPE_NAME, cache_checkpoint=cache_checkpoint)
        self.id = id
        self.name = name
        self.input = input
        self.input_kind: ToolInputKind = input_kind
        self.execution_id = execution_id or new_tool_execution_id()
        # Google (Gemini 3.x) returns an encrypted thought_signature on each function-call
        # part that must be echoed back verbatim when the history is resent, or the API 400s.
        self.thought_signature = thought_signature

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "type": self.type,
            "id": self.id,
            "name": self.name,
            "input": self.input,
            "execution_id": self.execution_id,
            "input_kind": self.input_kind,
        }
        if self.thought_signature is not None:
            # bytes aren't JSON-serializable; base64-encode for the session store.
            data["thought_signature"] = base64.b64encode(self.thought_signature).decode("ascii")
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolCall":
        encoded_signature = data.get("thought_signature")
        return cls(
            id=data["id"],
            name=data["name"],
            input=data["input"],
            execution_id=data.get("execution_id"),
            thought_signature=base64.b64decode(encoded_signature) if encoded_signature else None,
            input_kind=data.get("input_kind", "json"),
        )

    def to_anthropic(self) -> Dict[str, Any]:
        """
        Converts the tool call into the Anthropic format.

        Returns:
            Dict[str, Any]: A dictionary with the structure expected by Anthropic API
        """
        provider_input = {"input": self.input} if self.input_kind == "freeform" else self.input
        result = {"type": "tool_use", "id": self.id, "name": self.name, "input": provider_input}

        cache_control = self._cache_control()
        if cache_control is not None:
            result["cache_control"] = cache_control

        return result

    def to_openai(self) -> Dict[str, Any]:
        """
        Converts the tool call into the OpenAI format.

        Returns:
            Dict[str, Any]: A dictionary with the structure expected by OpenAI API
        """
        provider_input = {"input": self.input} if self.input_kind == "freeform" else self.input
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": json.dumps(provider_input)},
        }

    def to_google(self) -> genai_types.Part:
        provider_input = {"input": self.input} if self.input_kind == "freeform" else cast(Dict[str, Any], self.input)
        return genai_types.Part(
            function_call=genai_types.FunctionCall(id=self.id, name=self.name, args=provider_input),
            thought_signature=self.thought_signature,
        )

    def to_markdown(self) -> str:
        """
        Formats the tool call as a markdown string for conversation history display.

        Returns:
            str: A markdown formatted representation of the tool call
        """
        if self.input_kind == "freeform":
            formatted_input = str(self.input)
            fence = "text"
        else:
            formatted_input = json.dumps(self.input, indent=2)
            fence = "json"
        return (
            f"**{self.type.replace('_', ' ').capitalize()}**: `{self.name}`\n\n"
            f"```{fence}\n{formatted_input}\n```\n\n*Tool ID: {self.id}*"
        )


@register_content_block
class ToolResult(ContentBlock):
    """Unified representation of a tool result across providers"""

    TYPE_NAME = "tool_result"

    SUPPORTS_CACHE_CONTROL = True

    def __init__(
        self,
        tool_use_id: str,
        content: Union[str, List[ContentBlock]],
        name: str,
        is_error: bool,
        cache_checkpoint: bool = False,
        execution_id: Optional[str] = None,
        input_kind: ToolInputKind = "json",
        error_kind: Optional[str] = None,
    ):
        super().__init__(type=self.TYPE_NAME, cache_checkpoint=cache_checkpoint)

        self.tool_use_id = tool_use_id
        self.content = content  # Can be str or list of ContentBlocks
        self.name = name
        self.is_error = bool(is_error)
        self.execution_id = execution_id
        self.input_kind: ToolInputKind = input_kind
        self.error_kind = error_kind

    def to_dict(self) -> Dict[str, Any]:
        serialized_content: Union[str, List[Dict[str, Any]]]
        if isinstance(self.content, str):
            serialized_content = self.content
        elif isinstance(self.content, list):
            serialized_content = [block.to_dict() for block in self.content]
        else:
            # Handle unexpected type, maybe log a warning or error
            serialized_content = str(self.content)

        result = {
            "type": self.type,
            "tool_use_id": self.tool_use_id,
            "content": serialized_content,
            "name": self.name,
            "is_error": self.is_error,
            "input_kind": self.input_kind,
        }
        if self.execution_id:
            result["execution_id"] = self.execution_id
        if self.error_kind:
            result["error_kind"] = self.error_kind
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolResult":
        deserialized_content: Union[str, List[ContentBlock]]
        raw_content = data["content"]

        if isinstance(raw_content, str):
            deserialized_content = raw_content
        elif isinstance(raw_content, list):
            # Recursively deserialize nested content blocks
            deserialized_content = [ContentBlock.from_dict(item) for item in raw_content]
        else:
            # Handle unexpected type
            raise ValueError(f"Unexpected content type during ToolResult deserialization: {type(raw_content)}")

        return cls(
            tool_use_id=data["tool_use_id"],
            content=deserialized_content,
            name=data["name"],
            is_error=data["is_error"],
            execution_id=data.get("execution_id"),
            input_kind=data.get("input_kind", "json"),
            error_kind=data.get("error_kind"),
        )

    def to_anthropic(self) -> Dict[str, Any]:
        """
        Converts the tool result into the Anthropic format.

        Returns:
            Dict[str, Any]: A dictionary with the structure expected by Anthropic API
        """
        # Handle case where content is a list
        anthropic_content = self.content
        if isinstance(self.content, list):
            anthropic_content = [item.to_anthropic() for item in self.content]

        # Ensure error results have non-empty content - Anthropic API fails if content is empty
        if self.is_error and not anthropic_content:
            anthropic_content = "Tool execution error"

        result = {
            "type": "tool_result",
            "tool_use_id": self.tool_use_id,
            "content": anthropic_content,
            "is_error": self.is_error,
        }

        cache_control = self._cache_control()
        if cache_control is not None:
            result["cache_control"] = cache_control

        return result

    def to_openai(self) -> Dict[str, Any]:
        """
        Converts the tool result into the OpenAI format.

        OpenAI Chat Completions tool messages only accept string content or text
        parts. Image-bearing tool results are split by ``MessageHistory.to_openai``
        into a text-only tool message plus a follow-up user image message. This
        method returns only the valid text-only tool message for the result.

        Returns:
            Dict[str, Any]: A dictionary with the structure expected by OpenAI API
        """
        return _openai_tool_result_message(self)

    def to_google(self) -> genai_types.Part:
        google_content = self.content
        if isinstance(self.content, list):
            google_content = [item.to_google() for item in self.content]

        response = {}

        if self.is_error:
            response["error"] = google_content
        else:
            response["output"] = google_content

        return genai_types.Part(
            function_response=genai_types.FunctionResponse(id=self.tool_use_id, name=self.name, response=response)
        )

    def to_markdown(self) -> str:
        """
        Formats the tool result as a markdown string for conversation history display.

        Returns:
            str: A markdown formatted representation of the tool result
        """
        status = "**Error**" if self.is_error else "**Result**"

        markdown_content = self.content
        if isinstance(self.content, list):
            markdown_content = "\n\n".join([item.to_markdown() for item in self.content])

        return f"{status} from tool call (ID: {self.tool_use_id}):\n\n```\n{markdown_content}\n```"


ToolExecutionBlock = Union[ToolCall, ToolResult]


def provider_tool_call_id(block: ToolExecutionBlock) -> str:
    """Return the provider-owned identifier used on the model wire."""
    return block.id if isinstance(block, ToolCall) else block.tool_use_id


def same_tool_execution(left: ToolExecutionBlock, right: ToolExecutionBlock) -> bool:
    """Whether two call/result blocks describe one app-level execution.

    Modern records carry the globally unique app ``execution_id`` on both
    sides. Legacy records may lack it on the result (while restoring the call
    generates one), so provider-ID matching remains the compatibility fallback
    whenever either side has no durable execution ID.
    """
    if left.execution_id is not None and right.execution_id is not None:
        return left.execution_id == right.execution_id
    return provider_tool_call_id(left) == provider_tool_call_id(right)


def tool_result_identity(result: ToolResult) -> tuple[str, str]:
    """Stable de-duplication key for one result, with legacy fallback."""
    if result.execution_id is not None:
        return ("execution", result.execution_id)
    return ("provider", result.tool_use_id)


def _tool_result_blocks(tool_result: "ToolResult") -> List[ContentBlock]:
    if isinstance(tool_result.content, list):
        return tool_result.content
    return []


def _openai_tool_result_text(tool_result: "ToolResult") -> str:
    """Return text-only content for an OpenAI tool message.

    Chat Completions ``role=tool`` messages cannot carry image parts. If a tool
    returned images, acknowledge them in text; ``MessageHistory.to_openai`` emits
    the actual images in a following user message.
    """
    if isinstance(tool_result.content, str):
        text = tool_result.content
    else:
        text_parts: List[str] = []
        image_count = 0
        for block in tool_result.content or []:
            if isinstance(block, TextBlock):
                if block.text:
                    text_parts.append(block.text)
            elif isinstance(block, ImageBlock):
                image_count += 1
            else:
                block_text = getattr(block, "text", None)
                if block_text:
                    text_parts.append(str(block_text))
        text = "\n".join(text_parts).strip()
        if image_count:
            marker = (
                f"[{tool_result.name} returned {image_count} image"
                f"{'s' if image_count != 1 else ''}; attached in the following user message.]"
            )
            text = f"{text}\n{marker}".strip() if text else marker

    if tool_result.is_error and not text:
        return "Tool execution error"
    return text


def _openai_tool_result_images(tool_result: "ToolResult") -> List[ImageBlock]:
    return [block for block in _tool_result_blocks(tool_result) if isinstance(block, ImageBlock)]


def _openai_tool_result_message(tool_result: "ToolResult") -> Dict[str, Any]:
    return {
        "role": "tool",
        "content": _openai_tool_result_text(tool_result),
        "tool_call_id": tool_result.tool_use_id,
    }


def _openai_tool_result_image_followup(tool_result: "ToolResult") -> Optional[Dict[str, Any]]:
    images = _openai_tool_result_images(tool_result)
    if not images:
        return None
    content: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": f"Image returned by tool {tool_result.name} for tool call {tool_result.tool_use_id}.",
        }
    ]
    content.extend(image.to_openai() for image in images)
    return {"role": "user", "content": content}


class MessageChunk:
    """Unified representation of a message chunk during streaming"""

    def __init__(
        self,
        type: str,  # "text", "tool_use", "thinking", "tool_use_start", "tool_use_delta", etc.
        text: Optional[str] = None,
        tool_call: Optional[ToolCall] = None,
        thinking: Optional[str] = None,
        tool_call_delta: Optional[Dict[str, Any]] = None,
    ):
        self.type = type
        self.text = text
        self.tool_call = tool_call
        self.thinking = thinking
        self.tool_call_delta = tool_call_delta

    @classmethod
    def from_anthropic(cls, chunk):
        """
        Converts an Anthropic message chunk to a MessageChunk instance.

        Args:
            chunk: The Anthropic message chunk from the streaming response

        Returns:
            MessageChunk: A unified message chunk representation
        """
        if chunk.type == "text":
            return cls(type="text", text=chunk.text)

        # Handle thinking chunks
        elif chunk.type == "thinking":
            return cls(type="thinking", thinking=chunk.thinking)

        # Handle tool use start events
        elif chunk.type == "content_block_start" and hasattr(chunk, "content_block"):
            if chunk.content_block.type == "tool_use":
                return cls(
                    type="tool_use_start",
                    tool_call_delta={"id": chunk.content_block.id, "name": chunk.content_block.name, "input": ""},
                )

        # Handle tool use delta events (streaming JSON input)
        elif chunk.type == "content_block_delta" and hasattr(chunk, "delta"):
            if chunk.delta.type == "input_json_delta":
                return cls(type="tool_use_delta", tool_call_delta={"input_delta": chunk.delta.partial_json})
            # The Anthropic SDK emits a synthetic `thinking` event for each
            # raw `thinking_delta`; handling both duplicates streamed thinking.

        # Handle tool use stop events
        elif chunk.type == "content_block_stop":
            return cls(type="tool_use_stop")

        # Also check for thinking attribute directly (some chunks may have it)
        elif hasattr(chunk, "thinking") and chunk.thinking:
            return cls(type="thinking", thinking=chunk.thinking)

        # Default empty chunk for other types
        return cls(type="ignore", text="")

    @classmethod
    def from_bedrock(cls, event: Dict[str, Any]) -> "MessageChunk":
        """Convert one decoded ConverseStream event to a MessageChunk."""
        if "contentBlockDelta" in event:
            delta = event["contentBlockDelta"].get("delta") or {}
            if isinstance(delta.get("text"), str):
                return cls(type="text", text=delta["text"])
            reasoning = delta.get("reasoningContent")
            if isinstance(reasoning, dict) and isinstance(reasoning.get("text"), str):
                return cls(type="thinking", thinking=reasoning["text"])
            tool_use = delta.get("toolUse")
            if isinstance(tool_use, dict) and isinstance(tool_use.get("input"), str):
                return cls(type="tool_use_delta", tool_call_delta={"input_delta": tool_use["input"]})
        elif "contentBlockStart" in event:
            content_start = event["contentBlockStart"]
            nested_start = content_start.get("start")
            tool_use = (nested_start if isinstance(nested_start, dict) else content_start).get("toolUse")
            if isinstance(tool_use, dict):
                return cls(
                    type="tool_use_start",
                    tool_call_delta={"id": tool_use.get("toolUseId"), "name": tool_use.get("name"), "input": ""},
                )
        elif "contentBlockStop" in event:
            return cls(type="tool_use_stop")

        # Default empty chunk for other events
        return cls(type="ignore", text="")

    @classmethod
    def from_google(cls, chunk):
        if chunk.text:
            return cls(type="text", text=chunk.text)

        # Default empty chunk for other types
        return cls(type="ignore", text="")


_OPENAI_STOP_REASON_MAP = {
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "stop": "end_turn",
    # DeepSeek-documented finish reasons; both end the turn without tool calls.
    "content_filter": "end_turn",
    "insufficient_system_resource": "end_turn",
}


def _normalize_openai_finish_reason(finish_reason: Optional[str]) -> Optional[str]:
    """Map an OpenAI-compatible finish_reason to the unified stop reason.

    Unknown values normalize to "end_turn" with a warning rather than raising or
    returning None: a None stop_reason would keep BaseAgent's turn loop spinning,
    and crashing during stream finalization is strictly worse than ending the
    turn with the warning visible.
    """
    if not finish_reason:
        return None
    normalized = _OPENAI_STOP_REASON_MAP.get(finish_reason)
    if normalized is None:
        logger.warning("Unmapped finish_reason %r; treating as end_turn", finish_reason)
        return "end_turn"
    return normalized


class Message:
    """Unified representation of a full message"""

    def __init__(
        self,
        role: str,  # "system", "user", or "assistant"
        content: Union[str, List["ContentBlock"]],
        stop_reason: Optional[str] = None,
        tool_calls: Optional[List[ToolCall]] = None,
        usage_metadata: Optional[Dict[str, Any]] = None,
        usage: Optional[NormalizedUsage] = None,
        usage_observation: Optional[UsageObservation] = None,
    ):
        self.role = role
        self.content = content
        self.stop_reason = stop_reason
        self.tool_calls = tool_calls or []
        self.usage_metadata = usage_metadata or {}
        # Provider-independent view of usage_metadata, attached by the provider
        # layer on every completed response (kolega_code/llm/usage.py). None on
        # user/system messages and on messages restored from pre-usage sessions.
        self.usage = usage
        self.usage_observation = usage_observation

    def get_text_content(self) -> str:
        """
        Returns the concatenated text content from all content blocks.

        If content is a string, returns it directly.
        If content is a list of ContentBlock objects, extracts and concatenates their text values.

        Returns:
            str: The concatenated text content
        """
        if isinstance(self.content, str):
            return self.content
        elif isinstance(self.content, list):
            # Extract text from each content block and join them
            return "\n".join(getattr(block, "text", "") for block in self.content if hasattr(block, "text"))

        return ""

    def to_anthropic(self) -> Dict[str, Any]:
        """
        Converts the Message instance to an Anthropic-compatible dictionary format.

        Returns:
            Dict[str, Any]: A dictionary in Anthropic's expected format
        """
        if isinstance(self.content, str):
            # If content is a string, wrap it in a text block
            content = [{"type": "text", "text": self.content}]
        elif isinstance(self.content, list):
            # If content is a list, convert each item using its to_anthropic method
            content = [item.to_anthropic() for item in self.content]
        else:
            # Fallback for unexpected content type
            content = []

        return {"role": self.role, "content": content}

    def to_openai(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        *,
        default_reasoning_replay: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Converts the Message instance to an OpenAI-compatible dictionary format.

        When ``provider``/``model`` identify a Chat-Completions reasoning model
        (see ``reasoning_replay_field``), prior ThinkingBlocks on a same-provider
        assistant message are replayed via the provider-native reasoning field
        (e.g. ``reasoning_content``) instead of being rendered as visible
        ``*Thinking:*`` text. With no provider/model (the default), behavior is
        unchanged.

        Returns:
            Dict[str, Any]: A dictionary in OpenAI's expected format
        """
        # Native reasoning replay applies only when the target is a configured
        # reasoning model AND this assistant message was produced by that same
        # provider. adapt_history_for_provider already drops foreign reasoning
        # upstream; this source==target check is defense-in-depth so foreign
        # reasoning can never serialize as native replay metadata.
        reasoning_field: Optional[str] = None
        source_provider = (self.usage_metadata or {}).get("provider")
        if (
            provider
            and model
            and self.role == "assistant"
            and source_provider is not None
            and _provider_value(source_provider) == _provider_value(provider)
        ):
            reasoning_field = reasoning_replay_field(provider, model)
            if reasoning_field is None and default_reasoning_replay is not None:
                reasoning_field = default_reasoning_replay
        if reasoning_field == "auto":
            # Custom endpoints default to "auto": echo reasoning back in the field
            # the source server emitted it in, falling back to "reasoning".
            reasoning_field = (self.usage_metadata or {}).get("reasoning_field") or "reasoning"

        reasoning_text: Optional[str] = None
        if isinstance(self.content, str):
            content = self.content
        elif isinstance(self.content, list):
            # Exclude tool call and tool result blocks from assistant content (handled
            # separately) and Responses-API-only blocks (reasoning, hosted web-search
            # calls): those only serialize on the Responses path (to_responses_item).
            # Rendering them as placeholder text here gets echoed by the model — see
            # _ECHOED_REASONING_PLACEHOLDER in agent/conversation.py. Reachable when a
            # session moves between two models of one provider that span both API
            # surfaces (flash -> pro).
            non_tool_blocks = [
                item
                for item in self.content
                if not isinstance(item, (ToolCall, ToolResult, ResponsesReasoningBlock, WebSearchCallBlock))
            ]
            if reasoning_field is not None:
                thinking_blocks = [b for b in non_tool_blocks if isinstance(b, ThinkingBlock)]
                rest_blocks = [b for b in non_tool_blocks if not isinstance(b, ThinkingBlock)]
                has_tool_calls = any(isinstance(item, ToolCall) for item in self.content)
                # Only replay reasoning natively if the message still has answer
                # content or tool calls afterwards; otherwise keep the visible-text
                # fallback so a reasoning-only message isn't dropped by the
                # empty-content guard in MessageHistory.to_openai.
                if thinking_blocks and (rest_blocks or has_tool_calls):
                    reasoning_text = "\n\n".join(b.thinking for b in thinking_blocks)
                    non_tool_blocks = rest_blocks
            if provider and _provider_value(provider) == "mistral":
                content = []
                for item in non_tool_blocks:
                    if isinstance(item, ThinkingBlock):
                        if (
                            self.role != "assistant"
                            or source_provider is None
                            or _provider_value(source_provider) != "mistral"
                        ):
                            continue
                        native = item.provider_metadata
                        thinking_chunk: Dict[str, Any] = {
                            "type": "thinking",
                            "thinking": native.get("thinking", [{"type": "text", "text": item.thinking}]),
                        }
                        if "closed" in native:
                            thinking_chunk["closed"] = native["closed"]
                        if "signature" in native:
                            thinking_chunk["signature"] = native["signature"]
                        if item.signature is not None:
                            thinking_chunk["signature"] = item.signature
                        content.append(thinking_chunk)
                    elif not isinstance(item, RedactedThinkingBlock):
                        content.append(item.to_openai())
            else:
                content = [item.to_openai() for item in non_tool_blocks]
            # Strict OpenAI-compatible servers (e.g. DeepSeek) prefer an empty
            # string over an empty list when an assistant message carries only
            # tool_calls and/or native reasoning.
            if not content:
                content = ""
        else:
            # Fallback for unexpected content type
            content = ""

        # Handle tool calls if present
        result: Dict[str, Any] = {"role": self.role, "content": content}

        if reasoning_field is not None and reasoning_text is not None:
            result[reasoning_field] = reasoning_text

        # Extract tool calls from content if they exist
        tool_calls = (
            [item for item in self.content if isinstance(item, ToolCall)] if isinstance(self.content, list) else []
        )

        if tool_calls:
            result["tool_calls"] = [tool_call.to_openai() for tool_call in tool_calls]

        return result

    def to_google(self) -> genai_types.Content:
        if isinstance(self.content, str):
            parts = [genai_types.Part.from_text(text=self.content)]
        else:
            parts = [c.to_google() for c in self.content]
        return genai_types.Content(role=self.role if self.role == "user" else "model", parts=parts)

    @classmethod
    def from_anthropic(cls, message, tool_execution_ids: Optional[ToolExecutionIdRegistry] = None):
        """
        Converts an Anthropic message to a Message instance.

        Args:
            message: The Anthropic message from the response

        Returns:
            Message: A unified message representation
        """
        tool_execution_ids = tool_execution_ids or ToolExecutionIdRegistry()
        tool_use_blocks = []
        content_blocks = []

        if hasattr(message, "content"):
            if isinstance(message.content, str):
                # Handle string content by creating a TextBlock
                content_blocks.append(TextBlock(text=message.content))
            elif isinstance(message.content, list):
                # Process structured content
                for block in message.content:
                    if hasattr(block, "type"):
                        if block.type == "text":
                            content_blocks.append(TextBlock(text=block.text))
                        elif block.type == "tool_use":
                            tool_call = ToolCall(
                                id=block.id,
                                name=block.name,
                                input=block.input,
                                execution_id=tool_execution_ids.get_or_create(block.id),
                            )
                            tool_use_blocks.append(tool_call)
                            content_blocks.append(tool_call)
                        elif block.type == "thinking":
                            content_blocks.append(
                                ThinkingBlock(thinking=block.thinking, signature=getattr(block, "signature", None))
                            )
                        elif block.type == "redacted_thinking":
                            content_blocks.append(RedactedThinkingBlock(data=block.data))

        # Extract usage metadata
        usage_metadata = {}
        if hasattr(message, "usage"):
            usage = message.usage
            usage_metadata = anthropic_usage_metadata(usage)
            usage_metadata["provider"] = "anthropic"
            # Moonshot extends the Anthropic usage shape with a thinking-token
            # subset of output_tokens (non-streaming responses only).
            thinking = read_detail_int(getattr(usage, "output_tokens_details", None), "thinking_tokens")
            if thinking is not None:
                usage_metadata["reasoning_output_tokens"] = thinking

        return cls(
            role=message.role,
            content=content_blocks,
            tool_calls=tool_use_blocks if tool_use_blocks else None,
            stop_reason=message.stop_reason if hasattr(message, "stop_reason") else None,
            usage_metadata=usage_metadata,
        )

    @classmethod
    def from_openai(
        cls,
        message,
        tool_execution_ids: Optional[ToolExecutionIdRegistry] = None,
        finish_reason: Optional[str] = None,
    ):
        """
        Converts an OpenAI message to a Message instance.

        Args:
            message: The OpenAI message from the response
            finish_reason: The choice's finish_reason. It lives on the choice,
                not the message, so callers must pass it explicitly — without it
                the produced Message has stop_reason None.

        Returns:
            Message: A unified message representation
        """
        tool_execution_ids = tool_execution_ids or ToolExecutionIdRegistry()
        content_blocks = []
        tool_use_blocks = []

        # OpenAI-compatible reasoning models (including Fireworks via Chat
        # Completions) may return reasoning separately from answer text. Ollama
        # Cloud uses the OpenAI-compatible non-standard "reasoning" field.
        reasoning_content = read_wire(message, "reasoning_content") or read_wire(message, "reasoning")
        if reasoning_content:
            content_blocks.append(ThinkingBlock(thinking=reasoning_content))

        # Handle content
        if hasattr(message, "content") and message.content:
            content_blocks.append(TextBlock(text=message.content))

        # Handle tool calls
        if hasattr(message, "tool_calls") and message.tool_calls:
            for tool_call in message.tool_calls:
                parsed_args = safe_parse_tool_arguments(tool_call.function.arguments)
                tool_call_obj = ToolCall(
                    id=tool_call.id,
                    name=tool_call.function.name,
                    input=parsed_args,
                    execution_id=tool_execution_ids.get_or_create(tool_call.id),
                )
                tool_use_blocks.append(tool_call_obj)
                content_blocks.append(tool_call_obj)

        # Extract usage metadata - OpenAI provides this on the response, not the message
        # This will need to be set separately after creation
        usage_metadata = {"provider": "openai"}

        return cls(
            role="assistant",
            content=content_blocks,
            tool_calls=tool_use_blocks if tool_use_blocks else None,
            stop_reason=_normalize_openai_finish_reason(
                finish_reason if finish_reason is not None else getattr(message, "finish_reason", None)
            ),
            usage_metadata=usage_metadata,
        )

    @classmethod
    def from_bedrock(
        cls,
        response: Any,
        tool_execution_ids: Optional[ToolExecutionIdRegistry] = None,
        role: str = "assistant",
    ) -> "Message":
        """Convert a Converse response (or an assembled ConverseStream message) to a Message."""
        tool_execution_ids = tool_execution_ids or ToolExecutionIdRegistry()
        tool_use_blocks = []
        content_blocks = []

        message = read_wire(read_wire(response, "output"), "message")
        blocks = (read_wire(message, "content") if message is not None else None) or []
        for block in blocks:
            if not isinstance(block, dict):
                continue
            if isinstance(block.get("text"), str):
                content_blocks.append(TextBlock(text=block["text"]))
            elif isinstance(block.get("toolUse"), dict):
                tool_use = block["toolUse"]
                tool_call = ToolCall(
                    id=str(tool_use.get("toolUseId") or ""),
                    name=str(tool_use.get("name") or ""),
                    input=tool_use.get("input") if isinstance(tool_use.get("input"), dict) else {},
                    execution_id=tool_execution_ids.get_or_create(str(tool_use.get("toolUseId") or "")),
                )
                tool_use_blocks.append(tool_call)
                content_blocks.append(tool_call)
            elif isinstance(block.get("reasoningContent"), dict):
                reasoning = block["reasoningContent"]
                if isinstance(reasoning.get("reasoningText"), dict):
                    text = reasoning["reasoningText"].get("text")
                    signature = reasoning["reasoningText"].get("signature")
                    content_blocks.append(
                        ThinkingBlock(
                            thinking=text if isinstance(text, str) else "",
                            signature=signature if isinstance(signature, str) else None,
                        )
                    )
                elif reasoning.get("redactedContent") is not None:
                    redacted = reasoning["redactedContent"]
                    data = redacted.get("data") if isinstance(redacted, dict) else redacted
                    content_blocks.append(RedactedThinkingBlock(data=str(data) if data is not None else ""))

        usage = read_wire(response, "usage")
        usage_metadata = bedrock_usage_metadata(usage) if usage is not None else {}
        if usage_metadata:
            usage_metadata["provider"] = "bedrock"

        return cls(
            role=str(read_wire(message, "role") or role),
            content=content_blocks,
            tool_calls=tool_use_blocks if tool_use_blocks else None,
            stop_reason=read_wire(response, "stopReason"),
            usage_metadata=usage_metadata,
        )

    @classmethod
    def from_google(
        cls,
        message: genai_types.GenerateContentResponse,
        tool_execution_ids: Optional[ToolExecutionIdRegistry] = None,
    ):
        stop_reason_map = {
            "MAX_TOKENS": "max_tokens",
            "STOP": "end_turn",
        }

        tool_execution_ids = tool_execution_ids or ToolExecutionIdRegistry()
        content_blocks = []
        tool_use_blocks = []

        # ``candidates`` and its ``content`` are optional in the genai stubs; bind to
        # locals with a None guard so the subscript/attribute access below type-checks.
        candidate = message.candidates[0] if message.candidates else None
        candidate_content = candidate.content if candidate else None
        if candidate_content and candidate_content.parts:
            for part in candidate_content.parts:
                if part.function_call:
                    function_call = part.function_call
                    # Capture the part-level thought_signature (Gemini 3.x requires it echoed back).
                    tool_call = ToolCall(
                        id=cast(str, function_call.id),
                        name=cast(str, function_call.name),
                        input=cast(Dict[str, Any], function_call.args),
                        execution_id=tool_execution_ids.get_or_create(cast(str, function_call.id)),
                        thought_signature=part.thought_signature,
                    )
                    tool_use_blocks.append(tool_call)
                    content_blocks.append(tool_call)
                elif part.thought:
                    content_blocks.append(ThinkingBlock(thinking=cast(str, part.text)))
                elif part.text:
                    content_blocks.append(TextBlock(text=cast(str, part.text)))

        finish_reason = getattr(message, "finish_reason", None)
        mapped_stop_reason = stop_reason_map[finish_reason] if finish_reason else None
        if tool_use_blocks:
            mapped_stop_reason = "tool_use"

        # Extract usage metadata. A response without a usage object must yield an
        # empty dict, not fabricated zero counts (zeros read as authoritative).
        usage_metadata = {}
        usage = getattr(message, "usage_metadata", None)
        if usage is not None:
            usage_metadata = google_usage_metadata(usage)
            usage_metadata["provider"] = "google"
            for optional_key in (
                "cached_content_token_count",
                "thoughts_token_count",
                "tool_use_prompt_token_count",
            ):
                value = getattr(usage, optional_key, None)
                if value is not None:
                    usage_metadata[optional_key] = value

        return cls(
            role="assistant",
            content=content_blocks,
            tool_calls=tool_use_blocks if tool_use_blocks else None,
            stop_reason=mapped_stop_reason,
            usage_metadata=usage_metadata,
        )

    @classmethod
    def from_openai_stream(
        cls,
        role: str,
        content: str,
        reasoning_content: str = "",
        tool_calls: Optional[Dict[str, Any]] = None,
        stop_reason: Optional[str] = None,
        tool_execution_ids: Optional[ToolExecutionIdRegistry] = None,
    ):
        """
        Converts OpenAI message components to a Message instance.

        Args:
            content: The content text from the OpenAI message
            reasoning_content: Reasoning text from OpenAI-compatible reasoning models, if any
            tool_calls: List of tool calls from the OpenAI message, if any
            stop_reason: The reason why the generation stopped

        Returns:
            Message: A unified message representation
        """
        tool_execution_ids = tool_execution_ids or ToolExecutionIdRegistry()
        content_blocks = []
        tool_use_blocks = []

        # Handle reasoning content before answer text, matching Anthropic's
        # thinking-then-text block order.
        if reasoning_content:
            content_blocks.append(ThinkingBlock(thinking=reasoning_content))

        # Handle content
        if content:
            content_blocks.append(TextBlock(text=content))

        # Handle tool calls
        if tool_calls:
            for tool_call in tool_calls.values():
                parsed_args = safe_parse_tool_arguments(tool_call.function.arguments)
                tool_call_obj = ToolCall(
                    id=tool_call.id,
                    name=tool_call.function.name,
                    input=parsed_args,
                    execution_id=tool_execution_ids.get_or_create(tool_call.id),
                )
                tool_use_blocks.append(tool_call_obj)
                content_blocks.append(tool_call_obj)

        return cls(
            role=role,
            content=content_blocks,
            tool_calls=tool_use_blocks if tool_use_blocks else None,
            stop_reason=_normalize_openai_finish_reason(stop_reason),
            usage_metadata={},
        )

    @classmethod
    def from_google_stream(
        cls,
        role: str,
        content: str,
        tool_calls: Optional[Dict[str, Any]] = None,
        stop_reason: Optional[str] = None,
        tool_execution_ids: Optional[ToolExecutionIdRegistry] = None,
    ):
        stop_reason_map = {
            "MAX_TOKENS": "max_tokens",
            "STOP": "end_turn",
        }

        tool_execution_ids = tool_execution_ids or ToolExecutionIdRegistry()
        content_blocks = []
        tool_use_blocks = []

        # Handle content
        if content:
            content_blocks.append(TextBlock(text=content))

        # Handle tool calls. Values are (FunctionCall, thought_signature) pairs collected by
        # GoogleStreamWrapper so the Gemini 3.x signature is preserved for the next turn.
        if tool_calls:
            for function_call, thought_signature in tool_calls.values():
                tool_call_obj = ToolCall(
                    id=function_call.id,
                    name=function_call.name,
                    input=function_call.args,
                    execution_id=tool_execution_ids.get_or_create(function_call.id),
                    thought_signature=thought_signature,
                )
                tool_use_blocks.append(tool_call_obj)
                content_blocks.append(tool_call_obj)

        mapped_stop_reason = stop_reason_map[stop_reason] if stop_reason else None
        if tool_use_blocks:
            mapped_stop_reason = "tool_use"

        return cls(
            role=role,
            content=content_blocks,
            tool_calls=tool_use_blocks if tool_use_blocks else None,
            stop_reason=mapped_stop_reason,
            usage_metadata={"provider": "google"},
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the Message object to a dictionary."""
        serialized_content: Union[str, List[Dict[str, Any]]]
        if isinstance(self.content, str):
            serialized_content = self.content
        elif isinstance(self.content, list):
            # Use the ContentBlock's to_dict method
            serialized_content = [block.to_dict() for block in self.content]
        else:
            # Or handle error/unexpected type
            serialized_content = []

        # Note: Tool calls are part of content list now, no separate field needed for dump
        result = {
            "role": self.role,
            "content": serialized_content,
            "stop_reason": self.stop_reason,
            "usage_metadata": self.usage_metadata,
            # 'tool_calls' is implicitly handled within the 'content' list
        }
        if self.usage is not None:
            result["usage"] = self.usage.to_dict()
        if self.usage_observation is not None:
            result["usage_observation"] = self.usage_observation.to_dict()
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """Deserializes a Message object from a dictionary."""
        deserialized_content: Union[str, List[ContentBlock]]
        raw_content = data.get("content")
        tool_calls = []

        if isinstance(raw_content, str):
            deserialized_content = raw_content
        elif isinstance(raw_content, list):
            # Use the base ContentBlock.from_dict to handle different block types
            deserialized_content = [ContentBlock.from_dict(item) for item in raw_content]
            # Extract tool calls specifically for the Message attribute
            tool_calls = [block for block in deserialized_content if isinstance(block, ToolCall)]
        else:
            # Handle missing or unexpected content type
            deserialized_content = []  # Or raise error

        return cls(
            role=data["role"],
            content=deserialized_content,
            stop_reason=data.get("stop_reason"),
            tool_calls=tool_calls,  # Populate from deserialized content
            usage_metadata=data.get("usage_metadata", {}),
            usage=NormalizedUsage.from_dict(data.get("usage")),
            usage_observation=UsageObservation.from_dict(data.get("usage_observation")),
        )

    def to_markdown(self) -> str:
        """
        Converts the message to a markdown representation for conversation history display.

        Returns:
            str: A markdown formatted representation of the message
        """
        # Start with the role as a header
        role_display = self.role.capitalize()
        markdown = f"## {role_display}:\n\n"

        # Process content blocks
        if isinstance(self.content, str):
            markdown += self.content + "\n\n"
        else:
            for block in self.content:
                if isinstance(block, ToolResult) and any([isinstance(c, ImageBlock) for c in block.content]):
                    markdown += "**image removed to reduce length**\n\n"
                else:
                    if hasattr(block, "to_markdown"):
                        markdown += block.to_markdown() + "\n\n"
                    elif hasattr(block, "text"):
                        markdown += getattr(block, "text", "") + "\n\n"
                    elif hasattr(block, "thinking"):
                        markdown += f"*Thinking:*\n\n```\n{getattr(block, 'thinking', '')}\n```\n\n"

        # Add stop reason if present
        if self.stop_reason:
            markdown += f"*Stop reason: {self.stop_reason}*\n\n"

        return markdown.strip()


class MessageHistory(list):
    def __init__(self, initial_items=None):

        # Validate initial items if provided
        if initial_items:
            for item in initial_items:
                self._validate_item(item)
            super().__init__(initial_items)
        else:
            super().__init__()

    def _validate_item(self, item):
        if not isinstance(item, Message):
            raise TypeError(f"Item must be of type {Message.__name__}, got {type(item).__name__}")

    # Override methods that add or replace items
    def append(self, item):
        self._validate_item(item)
        super().append(item)

    def extend(self, iterable):
        for item in iterable:
            self._validate_item(item)
        super().extend(iterable)

    def insert(self, index, item):
        self._validate_item(item)
        super().insert(index, item)

    def __setitem__(self, index, item):
        self._validate_item(item)
        super().__setitem__(index, item)

    def to_anthropic(self) -> list:
        return [m.to_anthropic() for m in self]

    def to_openai(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        *,
        default_reasoning_replay: Optional[str] = None,
    ) -> list:
        processed_messages = []
        # A provider tool-call ID need not be globally unique (native Tinker
        # emits call_0 in each response). Track their execution identities
        # instead of treating wire IDs as conversation-global IDs.
        consumed_tool_results: set[tuple[str, str]] = set()
        messages = list(self)

        def payload_has_content(payload: Dict[str, Any]) -> bool:
            content = payload.get("content")
            return (isinstance(content, str) and bool(content)) or (isinstance(content, list) and bool(content))

        def unmatched_tool_calls(calls: List[ToolCall], results: List[ToolResult]) -> List[ToolCall]:
            unmatched = list(calls)
            for result in results:
                matching_index = next(
                    (index for index, call in enumerate(unmatched) if same_tool_execution(call, result)),
                    None,
                )
                if matching_index is not None:
                    unmatched.pop(matching_index)
            return unmatched

        def collect_lookahead_tool_results(start_index: int, needed_calls: List[ToolCall]) -> List[ToolResult]:
            found: List[ToolResult] = []
            unmatched = list(needed_calls)
            if not unmatched:
                return found
            for look_ahead in messages[start_index + 1 :]:
                if not isinstance(look_ahead.content, list):
                    continue
                for item in look_ahead.content:
                    if not isinstance(item, ToolResult) or tool_result_identity(item) in consumed_tool_results:
                        continue
                    matching_index = next(
                        (index for index, call in enumerate(unmatched) if same_tool_execution(call, item)),
                        None,
                    )
                    if matching_index is not None:
                        found.append(item)
                        unmatched.pop(matching_index)
                if not unmatched:
                    break
            return found

        for index, message in enumerate(messages):
            # No list content: pass through
            if not isinstance(message.content, list):
                processed_messages.append(
                    message.to_openai(provider, model, default_reasoning_replay=default_reasoning_replay)
                )
                continue

            # Partition ToolResult blocks so they become separate 'tool' messages
            non_tool_result_blocks = [item for item in message.content if not isinstance(item, ToolResult)]
            tool_result_blocks = [
                item
                for item in message.content
                if isinstance(item, ToolResult) and tool_result_identity(item) not in consumed_tool_results
            ]

            if tool_result_blocks:
                # Emit the primary message without tool results
                temp_message = Message(
                    role=message.role,
                    content=non_tool_result_blocks,
                    stop_reason=message.stop_reason,
                    tool_calls=message.tool_calls,
                    usage_metadata=message.usage_metadata,
                )
                temp_payload = temp_message.to_openai(
                    provider, model, default_reasoning_replay=default_reasoning_replay
                )

                # Avoid emitting empty assistant/user messages with neither content nor tool_calls
                if payload_has_content(temp_payload) or temp_payload.get("tool_calls"):
                    processed_messages.append(temp_payload)

                # If this same message included tool_calls, pull any missing tool
                # results forward so all role=tool messages stay contiguous.
                tool_calls = [item for item in message.content if isinstance(item, ToolCall)]
                missing_calls = unmatched_tool_calls(tool_calls, tool_result_blocks)
                lookahead_results = collect_lookahead_tool_results(index, missing_calls)
                batch_tool_results = tool_result_blocks + lookahead_results

                processed_messages.extend(_openai_tool_result_message(tr) for tr in batch_tool_results)
                for tr in batch_tool_results:
                    consumed_tool_results.add(tool_result_identity(tr))

                # If still missing, emit placeholder tool messages to satisfy API requirements.
                # These must come before any image follow-up user messages so all required
                # role=tool responses stay contiguous after the assistant tool calls.
                remaining_calls = unmatched_tool_calls(missing_calls, lookahead_results)
                for missing_call in remaining_calls:
                    processed_messages.append({"role": "tool", "content": "", "tool_call_id": missing_call.id})
                for tr in batch_tool_results:
                    followup = _openai_tool_result_image_followup(tr)
                    if followup is not None:
                        processed_messages.append(followup)
            else:
                # If this message only contained tool results that were already
                # emitted next to their assistant tool calls, skip it.
                if not non_tool_result_blocks and any(isinstance(item, ToolResult) for item in message.content):
                    continue

                # No ToolResult in this message. If it has tool_calls, ensure immediate tool responses.
                temp_payload = message.to_openai(provider, model, default_reasoning_replay=default_reasoning_replay)
                if payload_has_content(temp_payload) or temp_payload.get("tool_calls"):
                    processed_messages.append(temp_payload)

                tool_calls = temp_payload.get("tool_calls") or []
                if tool_calls:
                    content_tool_calls = [item for item in message.content if isinstance(item, ToolCall)]
                    lookahead_results = collect_lookahead_tool_results(index, content_tool_calls)

                    processed_messages.extend(_openai_tool_result_message(tr) for tr in lookahead_results)
                    for tr in lookahead_results:
                        consumed_tool_results.add(tool_result_identity(tr))

                    # If any are still missing, emit placeholder tool messages to satisfy API ordering.
                    # Placeholders also come before image follow-up user messages to keep all role=tool
                    # responses contiguous after the assistant tool-call message.
                    remaining_calls = unmatched_tool_calls(content_tool_calls, lookahead_results)
                    for missing_call in remaining_calls:
                        processed_messages.append({"role": "tool", "content": "", "tool_call_id": missing_call.id})
                    for tr in lookahead_results:
                        followup = _openai_tool_result_image_followup(tr)
                        if followup is not None:
                            processed_messages.append(followup)

        return processed_messages

    def to_google(self) -> list:
        processed_messages = []

        for message in self:
            # If the message content is not a list of ToolResult objects, add it directly
            if not isinstance(message.content, list) or not all(
                isinstance(item, ToolResult) for item in message.content
            ):
                processed_messages.append(message.to_google())
            else:
                tool_response_message = genai_types.Content(
                    role="user", parts=[item.to_google() for item in message.content]
                )

                processed_messages.append(tool_response_message)

        return processed_messages

    def get_markdown_conversation(self) -> str:
        markdown_output = []
        markdown_output.append("# Conversation\n")

        for message in self:
            markdown_output.append(message.to_markdown())

        conversation = "\n".join(markdown_output)

        return conversation
