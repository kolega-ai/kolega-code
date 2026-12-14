"""Browser manager implementation for sandbox environments."""

import inspect
import ipaddress
import urllib.parse
from typing import Any

from ..services.browser import PlaywrightBrowserManager


def _is_local_host(host: str) -> bool:
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


class SandboxBrowserManager(PlaywrightBrowserManager):
    """Browserless browser for a cloud sandbox.

    The browser runs at Browserless, not in the sandbox, so ``localhost`` there is Browserless's own machine
    (which refuses private addresses). Local URLs are sent to the sandbox's public address for the same port.
    """

    def __init__(self, sandbox: Any = None):
        super().__init__(browser_backend="browserless")
        self.sandbox = sandbox

    @property
    def maps_local_urls(self) -> bool:
        return callable(getattr(self.sandbox, "get_host", None))

    async def _navigation_url(self, url: str) -> str:
        normalized = self._normalize_url(url)
        parts = urllib.parse.urlsplit(normalized)
        if not self.maps_local_urls or not _is_local_host((parts.hostname or "").lower()):
            return normalized
        port = parts.port or (443 if parts.scheme == "https" else 80)
        assert self.sandbox is not None
        host = self.sandbox.get_host(port)
        if inspect.isawaitable(host):
            host = await host
        return urllib.parse.urlunsplit(("https", str(host), parts.path, parts.query, parts.fragment))
