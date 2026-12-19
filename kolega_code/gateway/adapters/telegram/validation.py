"""BotFather token validation without importing the Telegram SDK."""

from __future__ import annotations

import re

#: BotFather issues tokens as "<bot-id>:<secret>" (digits, colon, 35 chars of
#: base64url-ish alphabet). Accept a generous window so future token shapes
#: don't break, but catch obviously wrong values (userbot session strings,
#: pasted commands) before the first poll.
_BOT_TOKEN_RE = re.compile(r"^\d{1,15}:[A-Za-z0-9_-]{20,64}$")


def validate_bot_token(token: str) -> str:
    """Return the token if it looks like a BotFather bot token, else raise.

    The gateway only talks to bots created with @BotFather on the official
    Bot API — never to user accounts.
    """
    if not _BOT_TOKEN_RE.match(token):
        raise ValueError(
            "This does not look like a BotFather bot token (expected <bot-id>:<secret>). "
            "Create a bot with @BotFather and save its token with `kolega-code gateway telegram setup`."
        )
    return token
