import json
import threading
from typing import Any, List, Optional
from weakref import WeakKeyDictionary

from ..models import Message, MessageHistory, ToolDefinition
from ._token_encoding import get_counting_encoding
from .models import TokenCount


class LocalTokenCounter:
    """tiktoken-based token estimate (p50k_base) for providers without a count endpoint."""

    SYSTEM_OVERHEAD = 4
    MESSAGE_OVERHEAD = 3
    TOOL_DEFINITION_OVERHEAD = 65

    def __init__(self) -> None:
        # Per-message / per-tool memos. count() runs every agent-loop iteration over the
        # whole history; without this it re-encodes the entire conversation each time
        # (O(history) on the event loop). Keyed by object identity so unchanged messages
        # are counted once; a recursive length fingerprint catches in-place edits (an
        # oversized tool result being truncated). Compaction / adaptation / repair produce
        # new objects, which miss naturally.
        self._message_memo: "WeakKeyDictionary[Message, tuple]" = WeakKeyDictionary()
        self._tool_memo: "WeakKeyDictionary[ToolDefinition, int]" = WeakKeyDictionary()
        # Guards the memos when counting is offloaded to a worker thread.
        self._lock = threading.Lock()

    def count(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        tools: Optional[List[ToolDefinition]] = None,
    ) -> TokenCount:
        # CountingEncoding so special-token literals (e.g. <|endoftext|>) in the
        # content are counted as text instead of raising — see _token_encoding.
        encoding = get_counting_encoding("p50k_base")
        tools = tools or []

        with self._lock:
            # Sum memoized per-message content counts: only new or changed messages are
            # re-encoded each iteration (system is a Message too).
            num_tokens = 0
            if system:
                num_tokens += self.SYSTEM_OVERHEAD + self._memoized_content_tokens(encoding, system)
            for message in messages:
                num_tokens += self.MESSAGE_OVERHEAD + self._memoized_content_tokens(encoding, message)
            for tool in tools:
                num_tokens += self._memoized_tool_tokens(encoding, tool)

        return TokenCount(input_tokens=num_tokens, output_tokens=None)

    def _memoized_content_tokens(self, encoding, message) -> int:
        fingerprint = self._content_fingerprint(message.content)
        try:
            cached = self._message_memo.get(message)
        except TypeError:  # message not weak-referenceable / hashable
            cached = None
        if cached is not None and cached[0] == fingerprint:
            return cached[1]
        value = self._count_message_content_tokens(encoding, message.content)
        try:
            self._message_memo[message] = (fingerprint, value)
        except TypeError:
            pass
        return value

    def _memoized_tool_tokens(self, encoding, tool) -> int:
        try:
            cached = self._tool_memo.get(tool)
        except TypeError:
            cached = None
        if cached is not None:
            return cached
        value = self._count_value_tokens(encoding, tool.to_anthropic()) + self.TOOL_DEFINITION_OVERHEAD
        try:
            self._tool_memo[tool] = value
        except TypeError:
            pass
        return value

    # Cheap (lengths-only) signatures mirroring _count_*_tokens branch-for-branch. The
    # count for a fixed message structure changes only when an encoded length changes, so
    # a fingerprint change is necessary and sufficient to invalidate a memoized count for
    # the same object (e.g. in-place truncation of an oversized tool result). Structural /
    # type changes arrive as new objects (identity miss), so need not be captured here.
    def _content_fingerprint(self, content: Any):
        if isinstance(content, str):
            return len(content)
        if isinstance(content, list):
            return tuple(self._block_fingerprint(block) for block in content)
        return self._value_fingerprint(content)

    def _block_fingerprint(self, block: Any):
        if hasattr(block, "text"):
            return ("text", len(block.text))
        if getattr(block, "type", None) == "image_url":
            data = getattr(block, "data", None)
            return ("image_url", len(data) if isinstance(data, str) else None)
        if getattr(block, "type", None) == "tool_result":
            return ("tool_result", self._content_fingerprint(getattr(block, "content", "")))
        if hasattr(block, "thinking"):
            return ("thinking", len(block.thinking))
        if hasattr(block, "data"):
            return ("data", len(str(block.data)))
        if hasattr(block, "to_anthropic"):
            return ("to_anthropic", self._value_fingerprint(block.to_anthropic()))
        return ("value", self._value_fingerprint(block))

    def _value_fingerprint(self, value: Any):
        if value is None:
            return None
        if isinstance(value, str):
            return len(value)
        if isinstance(value, (int, float, bool)):
            return ("scalar", str(value))
        if isinstance(value, list):
            return tuple(self._value_fingerprint(item) for item in value)
        if isinstance(value, dict):
            if value.get("type") == "image":
                source = value.get("source") or {}
                data = source.get("data")
                if isinstance(data, str):
                    return ("image", len(data))
            return tuple((str(key), self._value_fingerprint(item)) for key, item in value.items())
        return ("other",)

    def _count_message_content_tokens(self, encoding, content: Any) -> int:
        if isinstance(content, str):
            return len(encoding.encode(content))

        if isinstance(content, list):
            return sum(self._count_content_block_tokens(encoding, block) for block in content)

        return self._count_value_tokens(encoding, content)

    def _count_content_block_tokens(self, encoding, block: Any) -> int:
        if hasattr(block, "text"):
            return len(encoding.encode(block.text))

        if getattr(block, "type", None) == "image_url":
            data = getattr(block, "data", None)
            if isinstance(data, str):
                return self._estimate_image_tokens(len(data))

        if getattr(block, "type", None) == "tool_result":
            content = getattr(block, "content", "")
            return self._count_message_content_tokens(encoding, content)

        if hasattr(block, "thinking"):
            return len(encoding.encode(block.thinking))

        if hasattr(block, "data"):
            return len(encoding.encode(str(block.data)))

        if hasattr(block, "to_anthropic"):
            return self._count_value_tokens(encoding, block.to_anthropic())

        return self._count_value_tokens(encoding, block)

    def _count_value_tokens(self, encoding, value: Any) -> int:
        if value is None:
            return 0

        if isinstance(value, str):
            return len(encoding.encode(value))

        if isinstance(value, (int, float, bool)):
            return len(encoding.encode(str(value)))

        if isinstance(value, list):
            return 2 + sum(self._count_value_tokens(encoding, item) for item in value)

        if isinstance(value, dict):
            if value.get("type") == "image":
                source = value.get("source") or {}
                data = source.get("data")
                if isinstance(data, str):
                    return self._estimate_image_tokens(len(data))

            total = 2
            for key, item in value.items():
                total += len(encoding.encode(str(key)))
                total += self._count_value_tokens(encoding, item)
            return total

        return len(encoding.encode(json.dumps(value, ensure_ascii=False, default=str)))

    def _estimate_image_tokens(self, base64_data_length: int) -> int:
        """Estimate image token cost from base64 length: tokens ~= 20 + sqrt(6 * length).

        Empirically observed: 96 chars (1x1 px) ~25 tokens; ~50 KB ~200-800; ~200 KB
        ~800-2000; ~800 KB ~2000-4000. Images are billed by post-resize dimensions, which
        would require decoding them, so the data size stands in.
        """
        import math

        return 20 + int(math.sqrt(base64_data_length * 6))
