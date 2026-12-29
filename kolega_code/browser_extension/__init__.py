"""Chrome Native Messaging browser backend."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .framing import (
        MAX_NATIVE_INBOUND_MESSAGE_BYTES,
        MAX_NATIVE_MESSAGE_BYTES,
        FramingError,
        MessageTooLargeError,
        TruncatedMessageError,
        read_message,
        read_message_async,
        write_message,
        write_message_async,
    )
    from .manager import (
        CHROME_EXTENSION_CAPABILITIES,
        CHROME_EXTENSION_SUPPORTED_TOOLS,
        ChromeExtensionBrowserManager,
        ChromeExtensionProtocolError,
        ChromeExtensionUnavailableError,
    )
    from .multiplex import (
        ConnectionClosedError,
        MultiplexedPeer,
        PendingRequestLimitError,
        RemoteRequestError,
        RequestTimeoutError,
    )
    from .protocol import (
        ALLOWED_OPERATIONS,
        PROTOCOL_VERSION,
        Envelope,
        MessageDirection,
        MessageType,
        ProtocolValidationError,
    )
    from .registry import RuntimeDescriptor, RuntimeDescriptorRegistry
    from .runtime import (
        RuntimeAuthenticationError,
        RuntimeChannel,
        RuntimeServer,
        UnsupportedRuntimeTransportError,
        connect_runtime_channel,
        selected_runtime_transport,
    )

_LAZY_EXPORTS: dict[str, str] = {
    "MAX_NATIVE_INBOUND_MESSAGE_BYTES": ".framing",
    "MAX_NATIVE_MESSAGE_BYTES": ".framing",
    "FramingError": ".framing",
    "MessageTooLargeError": ".framing",
    "TruncatedMessageError": ".framing",
    "read_message": ".framing",
    "read_message_async": ".framing",
    "write_message": ".framing",
    "write_message_async": ".framing",
    "CHROME_EXTENSION_CAPABILITIES": ".manager",
    "CHROME_EXTENSION_SUPPORTED_TOOLS": ".manager",
    "ChromeExtensionBrowserManager": ".manager",
    "ChromeExtensionProtocolError": ".manager",
    "ChromeExtensionUnavailableError": ".manager",
    "ConnectionClosedError": ".multiplex",
    "MultiplexedPeer": ".multiplex",
    "PendingRequestLimitError": ".multiplex",
    "RemoteRequestError": ".multiplex",
    "RequestTimeoutError": ".multiplex",
    "ALLOWED_OPERATIONS": ".protocol",
    "PROTOCOL_VERSION": ".protocol",
    "Envelope": ".protocol",
    "MessageDirection": ".protocol",
    "MessageType": ".protocol",
    "ProtocolValidationError": ".protocol",
    "RuntimeDescriptor": ".registry",
    "RuntimeDescriptorRegistry": ".registry",
    "RuntimeAuthenticationError": ".runtime",
    "RuntimeChannel": ".runtime",
    "RuntimeServer": ".runtime",
    "UnsupportedRuntimeTransportError": ".runtime",
    "connect_runtime_channel": ".runtime",
    "selected_runtime_transport": ".runtime",
}

__all__ = [
    "ALLOWED_OPERATIONS",
    "CHROME_EXTENSION_CAPABILITIES",
    "CHROME_EXTENSION_SUPPORTED_TOOLS",
    "MAX_NATIVE_INBOUND_MESSAGE_BYTES",
    "MAX_NATIVE_MESSAGE_BYTES",
    "PROTOCOL_VERSION",
    "ChromeExtensionBrowserManager",
    "ChromeExtensionProtocolError",
    "ChromeExtensionUnavailableError",
    "ConnectionClosedError",
    "Envelope",
    "FramingError",
    "MessageDirection",
    "MessageTooLargeError",
    "MessageType",
    "MultiplexedPeer",
    "PendingRequestLimitError",
    "ProtocolValidationError",
    "RemoteRequestError",
    "RequestTimeoutError",
    "RuntimeAuthenticationError",
    "RuntimeChannel",
    "RuntimeDescriptor",
    "RuntimeDescriptorRegistry",
    "RuntimeServer",
    "TruncatedMessageError",
    "UnsupportedRuntimeTransportError",
    "connect_runtime_channel",
    "read_message",
    "read_message_async",
    "selected_runtime_transport",
    "write_message",
    "write_message_async",
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
