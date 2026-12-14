"""The sandbox browser runs at Browserless, so local URLs must reach the sandbox through its public host."""

from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from kolega_code.agent.baseagent import _browser_location
from kolega_code.sandbox.browser import SandboxBrowserManager
from kolega_code.services.browser import PlaywrightBrowserManager


class _Sandbox:
    def get_host(self, port: int) -> str:
        return f"{port}-sbx123.sandbox.example.test"


@pytest.fixture
def browserless_env(monkeypatch):
    monkeypatch.setenv("BROWSERLESS_API_KEY", "test-token")
    monkeypatch.delenv("BROWSERLESS_WS_ENDPOINT", raising=False)
    monkeypatch.delenv("BROWSERLESS_ENDPOINT", raising=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url, expected",
    [
        (
            "http://localhost:9001/learn/real-model?step=2#top",
            "https://9001-sbx123.sandbox.example.test/learn/real-model?step=2#top",
        ),
        ("localhost:5173", "https://5173-sbx123.sandbox.example.test"),
        ("http://127.0.0.1:9001/", "https://9001-sbx123.sandbox.example.test/"),
        ("http://[::1]:9001/", "https://9001-sbx123.sandbox.example.test/"),
        ("http://0.0.0.0:9001/", "https://9001-sbx123.sandbox.example.test/"),
        ("http://app.localhost:9001/", "https://9001-sbx123.sandbox.example.test/"),
        ("http://localhost/", "https://80-sbx123.sandbox.example.test/"),
        ("https://example.com/page", "https://example.com/page"),
        ("http://10.0.0.5:9001/", "http://10.0.0.5:9001/"),
        ("http://127.1:9001/", "http://127.1:9001/"),
    ],
)
async def test_local_urls_go_to_the_sandbox_public_host(browserless_env, url, expected):
    manager = SandboxBrowserManager(_Sandbox())

    assert await manager._navigation_url(url) == expected


@pytest.mark.asyncio
async def test_async_get_host_is_awaited(browserless_env):
    sandbox = SimpleNamespace(get_host=AsyncMock(return_value="9001-sbx.example.test"))
    manager = SandboxBrowserManager(sandbox)

    assert await manager._navigation_url("http://localhost:9001/x") == "https://9001-sbx.example.test/x"


@pytest.mark.asyncio
async def test_without_a_sandbox_urls_are_left_alone(browserless_env):
    manager = SandboxBrowserManager()

    assert manager.runs_remotely is True
    assert manager.maps_local_urls is False
    assert await manager._navigation_url("http://localhost:9001/") == "http://localhost:9001/"


@pytest.mark.asyncio
async def test_navigate_and_new_tab_load_the_translated_url(browserless_env):
    manager = SandboxBrowserManager(_Sandbox())
    page = MagicMock()
    page.goto = AsyncMock()
    session = MagicMock()
    session.context.new_page = AsyncMock(return_value=page)
    manager._ensure_session = AsyncMock(return_value=session)
    manager._assert_no_modal = Mock()
    manager._current_page = Mock(return_value=page)
    manager._attach_page = Mock()
    manager._open_pages = Mock(return_value=[page])
    manager._page_state = Mock(return_value=MagicMock(console_recent=deque(), network=deque()))
    manager._state_result = AsyncMock(return_value={})

    await manager.navigate("http://localhost:9001/a")
    await manager.tabs("new", url="http://127.0.0.1:9002/b")

    loaded = [call.args[0] for call in page.goto.await_args_list]
    assert loaded == ["https://9001-sbx123.sandbox.example.test/a", "https://9002-sbx123.sandbox.example.test/b"]


def test_browser_location_for_the_prompt(browserless_env):
    assert _browser_location(None) == "local"
    assert _browser_location(MagicMock()) == "local"
    assert _browser_location(PlaywrightBrowserManager("local")) == "local"
    assert _browser_location(PlaywrightBrowserManager("browserless")) == "remote"
    assert _browser_location(SandboxBrowserManager()) == "remote"
    assert _browser_location(SandboxBrowserManager(_Sandbox())) == "remote_mapped"
