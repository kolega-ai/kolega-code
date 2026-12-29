"""The Telegram platform adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kolega_code.gateway.adapters.telegram.formatting import chunk_text, telegram_html

if TYPE_CHECKING:
    from kolega_code.gateway.adapters.telegram.adapter import TelegramAdapter

__all__ = ["TelegramAdapter", "chunk_text", "telegram_html"]


def __getattr__(name: str) -> object:
    if name == "TelegramAdapter":
        from kolega_code.gateway.adapters.telegram.adapter import TelegramAdapter

        return TelegramAdapter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
