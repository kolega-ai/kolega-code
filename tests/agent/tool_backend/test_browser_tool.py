import base64
import uuid
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from kolega_code.agent.tool_backend.browser_tool import BROWSER_TOOL_SCHEMAS, MAX_FAILED_NAVIGATIONS, BrowserTool
from kolega_code.agent.tools import ToolCollection, ToolCollectionConfig
from kolega_code.config import AgentConfig
from kolega_code.llm.models import ImageBlock, TextBlock, ToolDefinition
from kolega_code.sandbox.async_filesystem import AsyncSandboxFileSystem
from kolega_code.sandbox.filesystem import SandboxFileSystem
from kolega_code.services.file_system import LocalFileSystem


@pytest.fixture
def browser_manager():
    manager = MagicMock()
    manager.session_id = None
    manager.supported_tools = None
    manager.navigate = AsyncMock(
        return_value={
            "session_id": "session-1",
            "url": "https://example.com",
            "title": "Example",
            "snapshot": '- heading "Example" [ref=e2]',
        }
    )
    manager.click = AsyncMock()
    manager.screenshot = AsyncMock()
    manager.close = AsyncMock()
    manager.cleanup_all_browsers = AsyncMock()
    return manager


@pytest.fixture
def browser_tool(tmp_path, browser_manager):
    caller = MagicMock()
    caller.agent_name = "test-agent"
    return BrowserTool(
        project_path=tmp_path,
        workspace_id="workspace",
        thread_id=str(uuid.uuid4()),
        connection_manager=AsyncMock(),
        config=MagicMock(spec=AgentConfig),
        caller=caller,
        filesystem=LocalFileSystem(root_path=tmp_path),
        browser_manager=browser_manager,
    )


@pytest.mark.asyncio
async def test_navigate_formats_snapshot_and_broadcasts_launch(browser_tool, browser_manager):
    result = await browser_tool.browser_navigate("https://example.com")

    browser_manager.navigate.assert_awaited_once_with("https://example.com")
    assert result == "\n".join(
        [
            "## Page",
            "- URL: https://example.com",
            "- Title: Example",
            "",
            "## Snapshot",
            "```yaml",
            '- heading "Example" [ref=e2]',
            "```",
        ]
    )
    browser_tool.connection_manager.broadcast_event.assert_awaited_once()


@pytest.mark.asyncio
async def test_click_forwards_snake_case_options(browser_tool, browser_manager):
    browser_manager.click.return_value = {
        "session_id": "session-1",
        "url": "https://example.com",
        "title": "Example",
        "snapshot": '- button "Saved" [ref=e3]',
    }

    await browser_tool.browser_click("e2", double_click=True, button="right", modifiers=["Shift"])

    browser_manager.click.assert_awaited_once_with("e2", double_click=True, button="right", modifiers=["Shift"])


@pytest.mark.asyncio
async def test_scroll_forwards_one_movement_and_reports_the_new_position(browser_tool, browser_manager):
    browser_manager.scroll = AsyncMock(
        return_value={
            "session_id": "session-1",
            "url": "https://example.com",
            "title": "Example",
            "snapshot": '- heading "Example" [ref=e2]',
            "scroll_x": 0,
            "scroll_y": 4_800,
            "content_height": 20_176,
            "viewport_height": 767,
        }
    )

    result = await browser_tool.browser_scroll(by_pages=3)

    browser_manager.scroll.assert_awaited_once_with(target=None, x=None, y=None, by_pages=3)
    # Reporting where the viewport landed is what lets a scroll-then-snapshot
    # loop tell progress from having reached the end of the page.
    assert "- Scroll position: y=4800 of 20176 px" in result
    assert '- heading "Example" [ref=e2]' in result


@pytest.mark.asyncio
async def test_page_format_omits_scroll_position_when_absent(browser_tool, browser_manager):
    result = await browser_tool.browser_navigate("https://example.com")

    assert "Scroll position" not in result


def _coverage(**overrides):
    coverage = {
        "candidates": 39_501,
        "complete": False,
        "content_height": 20_176,
        "emitted": 639,
        "reason": "char_cap",
        "scroll_y": 588,
        "viewport_height": 767,
        "visited": 39_501,
    }
    coverage.update(overrides)
    return coverage


@pytest.mark.asyncio
async def test_incomplete_coverage_is_reported_with_a_remedy(browser_tool, browser_manager):
    browser_manager.navigate.return_value = {
        "session_id": "session-1",
        "url": "https://example.com",
        "title": "Example",
        "snapshot": '- heading "Example" [ref=e2]',
        "coverage": _coverage(),
    }

    result = await browser_tool.browser_navigate("https://example.com")

    assert "Coverage: Showing 639 of 39501 page nodes (char_cap), at y=588 of 20176 px" in result
    assert "browser_scroll and snapshot again" in result


@pytest.mark.asyncio
async def test_complete_coverage_is_not_reported_at_all(browser_tool, browser_manager):
    browser_manager.navigate.return_value = {
        "session_id": "session-1",
        "url": "https://example.com",
        "title": "Example",
        "snapshot": '- heading "Example" [ref=e2]',
        "coverage": _coverage(complete=True, reason=None),
    }

    result = await browser_tool.browser_navigate("https://example.com")

    assert "Coverage:" not in result


@pytest.mark.asyncio
async def test_find_distinguishes_absence_from_incomplete_coverage(browser_tool, browser_manager):
    """A bounded search must never render as a flat absence.

    Reporting "No matches found" for text plainly on the page is the wrong answer,
    and it cost an earlier session most of its tool calls.
    """
    browser_manager.find = AsyncMock()

    browser_manager.find.return_value = {
        "query": "See more",
        "match_count": 0,
        "matches": [],
        "page_text_match": True,
        "snapshot_coverage": _coverage(),
    }
    outside = await browser_tool.browser_find(text="See more")
    assert "outside the region this snapshot covered" in outside
    assert "Coverage:" in outside

    browser_manager.find.return_value = {
        "query": "Nowhere",
        "match_count": 0,
        "matches": [],
        "page_text_match": False,
        "snapshot_coverage": _coverage(complete=True, reason=None),
    }
    absent = await browser_tool.browser_find(text="Nowhere")
    assert "does not contain it either" in absent
    assert "Coverage:" not in absent

    browser_manager.find.return_value = {
        "query": "Unknown",
        "match_count": 0,
        "matches": [],
        "page_text_match": None,
        "snapshot_coverage": _coverage(),
    }
    undetermined = await browser_tool.browser_find(text="Unknown")
    assert "not a reliable absence" in undetermined

    browser_manager.find.return_value = {
        "query": "Save",
        "match_count": 2,
        "matches": ['- button "Save" [ref=e4]'],
        "page_text_match": None,
        "snapshot_coverage": _coverage(),
    }
    hit = await browser_tool.browser_find(text="Save")
    assert "Found 2 matches" in hit
    # A hit under partial coverage still warns, because there may be more.
    assert "Coverage:" in hit


@pytest.mark.asyncio
async def test_file_upload_reads_only_through_workspace_filesystem(browser_tool, browser_manager, tmp_path):
    upload = tmp_path / "avatar.txt"
    upload.write_text("hello", encoding="utf-8")
    browser_manager.file_upload = AsyncMock(
        return_value={
            "session_id": "session-1",
            "url": "about:blank",
            "title": "",
            "snapshot": "- document",
        }
    )

    await browser_tool.browser_file_upload(["avatar.txt"])

    call = browser_manager.file_upload.await_args
    assert call is not None
    payload = call.args[0][0]
    assert payload["name"] == "avatar.txt"
    assert payload["buffer"] == b"hello"


@pytest.mark.asyncio
async def test_file_upload_rejects_path_outside_workspace(browser_tool, browser_manager, tmp_path):
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    with pytest.raises(ValueError, match="outside the allowed root"):
        await browser_tool.browser_file_upload([str(outside)])

    browser_manager.file_upload.assert_not_called()


@pytest.mark.asyncio
async def test_close_is_idempotent_and_broadcasts_only_for_live_session(browser_tool, browser_manager):
    browser_manager.close.return_value = None
    assert await browser_tool.browser_close() == "No browser session is running."
    browser_tool.connection_manager.broadcast_event.assert_not_awaited()

    browser_manager.close.return_value = "session-1"
    assert await browser_tool.browser_close() == "Browser session closed."
    browser_tool.connection_manager.broadcast_event.assert_awaited_once()


def test_browser_tool_schemas_use_snake_case_and_exclude_legacy_contract():
    assert "double_click" in BROWSER_TOOL_SCHEMAS["browser_click"]["properties"]
    assert "full_page" in BROWSER_TOOL_SCHEMAS["browser_take_screenshot"]["properties"]
    assert "text_gone" in BROWSER_TOOL_SCHEMAS["browser_wait_for"]["properties"]
    assert "doubleClick" not in BROWSER_TOOL_SCHEMAS["browser_click"]["properties"]


class TestLoopbackRefusedHint:
    """Loopback connection refusals get guidance instead of a bare net error."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "url",
        [
            "http://localhost:9999/",
            "http://127.0.0.1:9999/",
            "http://[::1]:9999/",
            "http://app.localhost:9999/",
            "localhost:9999",
        ],
    )
    async def test_refused_loopback_navigate_includes_hint(self, browser_tool, browser_manager, url):
        browser_manager.navigate = AsyncMock(
            side_effect=RuntimeError(f"Page.goto: net::ERR_CONNECTION_REFUSED at {url}")
        )

        with pytest.raises(RuntimeError) as exc_info:
            await browser_tool.browser_navigate(url)

        message = str(exc_info.value)
        assert "ERR_CONNECTION_REFUSED" in message
        assert "no server is listening on that port" in message
        assert "same machine as the terminal" in message

    @pytest.mark.asyncio
    async def test_refused_remote_navigate_passes_through(self, browser_tool, browser_manager):
        error = RuntimeError("Page.goto: net::ERR_CONNECTION_REFUSED at https://example.com/")
        browser_manager.navigate = AsyncMock(side_effect=error)

        with pytest.raises(RuntimeError) as exc_info:
            await browser_tool.browser_navigate("https://example.com/")

        assert exc_info.value is error
        assert "no server is listening" not in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_loopback_other_errors_pass_through(self, browser_tool, browser_manager):
        error = RuntimeError("Page.goto: Timeout 30000ms exceeded")
        browser_manager.navigate = AsyncMock(side_effect=error)

        with pytest.raises(RuntimeError) as exc_info:
            await browser_tool.browser_navigate("http://localhost:9999/")

        assert exc_info.value is error
        assert "no server is listening" not in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_refused_loopback_new_tab_includes_hint(self, browser_tool, browser_manager):
        browser_manager.tabs = AsyncMock(
            side_effect=RuntimeError("Page.goto: net::ERR_CONNECTION_REFUSED at http://127.0.0.1:9999/")
        )

        with pytest.raises(RuntimeError, match="no server is listening on that port"):
            await browser_tool.browser_tabs("new", url="http://127.0.0.1:9999/")

    legacy = {
        "launch_browser",
        "list_browsers",
        "get_browser_content",
        "get_browser_interactive_elements",
        "interact_with_browser",
        "set_browser_select_value",
        "close_browser",
    }
    assert legacy.isdisjoint(BROWSER_TOOL_SCHEMAS)


def test_browser_schema_enums_serialize_for_google():
    definition = ToolDefinition(
        name="browser_click",
        description="Click",
        parameters=[],
        input_schema=BROWSER_TOOL_SCHEMAS["browser_click"],
    )

    declarations = definition.to_google().function_declarations
    assert declarations is not None
    parameters = declarations[0].parameters
    assert parameters is not None
    assert parameters.properties is not None
    button = parameters.properties["button"]
    modifiers = parameters.properties["modifiers"]
    assert modifiers.items is not None

    assert button.enum == ["left", "right", "middle"]
    assert modifiers.items.enum == [
        "Alt",
        "Control",
        "ControlOrMeta",
        "Meta",
        "Shift",
    ]


@pytest.mark.asyncio
async def test_network_requests_report_resource_type(browser_tool, browser_manager):
    """The Chrome and Playwright backends both supply resource_type; the shared
    formatter used to drop it, so callers could not tell a fetch from a stylesheet."""
    browser_manager.network_requests = AsyncMock(
        return_value={
            "requests": [
                {
                    "index": 1,
                    "method": "GET",
                    "url": "http://127.0.0.1:8931/api/ping",
                    "status": 200,
                    "failure": None,
                    "resource_type": "xmlhttprequest",
                },
                {
                    "index": 2,
                    "method": "GET",
                    "url": "http://127.0.0.1:8931/fixture.css",
                    "status": 200,
                    "failure": None,
                    "resource_type": "stylesheet",
                },
            ]
        }
    )

    output = await browser_tool.browser_network_requests(include_static=True)

    assert "1: GET http://127.0.0.1:8931/api/ping [xmlhttprequest] => 200" in output
    assert "2: GET http://127.0.0.1:8931/fixture.css [stylesheet] => 200" in output


@pytest.mark.asyncio
async def test_network_requests_omit_missing_resource_type(browser_tool, browser_manager):
    """A backend that omits the field must still produce a clean line."""
    browser_manager.network_requests = AsyncMock(
        return_value={
            "requests": [
                {"index": 1, "method": "POST", "url": "https://example.com/x", "status": None, "failure": "blocked"}
            ]
        }
    )

    output = await browser_tool.browser_network_requests()

    assert "1: POST https://example.com/x => blocked" in output
    assert "[" not in output.split("\n")[-1]


def test_regex_schema_documents_its_constraints():
    find_regex = BROWSER_TOOL_SCHEMAS["browser_find"]["properties"]["regex"]["description"]
    assert "alternation" in find_regex
    assert "{n,m}" in find_regex


class TestPaddedArgumentsAreTreatedAsOmissions:
    """Models that fill in every declared property must still be able to work.

    Documenting "pass null, never 0 or an empty string" was tried and did not work:
    a model that pads has no way to stop, so it retries the identical rejected call
    until it gives up. One run lost its whole first phase to thirteen consecutive
    `browser_tabs {"action":"list","index":0,"url":""}` calls answered with "url is
    invalid". Padding that cannot express a request is therefore treated as the
    omission it was meant to be, here at the agent-facing boundary; the wire
    protocol stays exact.
    """

    @pytest.mark.asyncio
    async def test_listing_tabs_ignores_padded_index_and_url(self, browser_tool, browser_manager):
        browser_manager.tabs = AsyncMock(return_value={"tabs": []})

        await browser_tool.browser_tabs("list", index=0, url="")

        browser_manager.tabs.assert_awaited_once_with("list", index=None, url=None)

    @pytest.mark.asyncio
    async def test_a_new_tab_ignores_padded_index_and_reads_an_empty_url_as_blank(self, browser_tool, browser_manager):
        browser_manager.tabs = AsyncMock(return_value={"tabs": []})

        await browser_tool.browser_tabs("new", index=0, url="   ")

        browser_manager.tabs.assert_awaited_once_with("new", index=None, url=None)

    @pytest.mark.asyncio
    async def test_selecting_a_tab_keeps_index_zero_and_drops_the_inapplicable_url(self, browser_tool, browser_manager):
        """0 is a real tab index, so only url is inapplicable to select."""
        browser_manager.tabs = AsyncMock(return_value={"tabs": []})

        await browser_tool.browser_tabs("select", index=0, url="")

        browser_manager.tabs.assert_awaited_once_with("select", index=0, url=None)

    @pytest.mark.asyncio
    async def test_scroll_by_pages_ignores_padded_offsets(self, browser_tool, browser_manager):
        browser_manager.scroll = AsyncMock(return_value={"url": "https://example.com", "title": "Example"})

        await browser_tool.browser_scroll(target="", x=0, y=0, by_pages=2)

        browser_manager.scroll.assert_awaited_once_with(target=None, x=None, y=None, by_pages=2)

    @pytest.mark.asyncio
    async def test_scroll_to_a_target_ignores_padded_offsets_and_page_count(self, browser_tool, browser_manager):
        browser_manager.scroll = AsyncMock(return_value={"url": "https://example.com", "title": "Example"})

        await browser_tool.browser_scroll(target="#footer", x=0, y=0, by_pages=0)

        browser_manager.scroll.assert_awaited_once_with(target="#footer", x=None, y=None, by_pages=None)

    @pytest.mark.asyncio
    async def test_scrolling_to_the_top_stays_a_real_request(self, browser_tool, browser_manager):
        """x/y of 0 alone means the top of the page, so it must not be dropped."""
        browser_manager.scroll = AsyncMock(return_value={"url": "https://example.com", "title": "Example"})

        await browser_tool.browser_scroll(x=0, y=0)

        browser_manager.scroll.assert_awaited_once_with(target=None, x=0, y=0, by_pages=None)

    @pytest.mark.asyncio
    async def test_two_real_movements_are_still_rejected_and_named(self, browser_tool, browser_manager):
        browser_manager.scroll = AsyncMock()

        with pytest.raises(ValueError, match=r"received target='#footer', by_pages=2"):
            await browser_tool.browser_scroll(target="#footer", by_pages=2)
        browser_manager.scroll.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_movement_at_all_explains_the_three_shapes(self, browser_tool, browser_manager):
        browser_manager.scroll = AsyncMock()

        with pytest.raises(ValueError, match="Provide exactly one of target, by_pages, or x/y"):
            await browser_tool.browser_scroll(target="")
        browser_manager.scroll.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_find_and_snapshot_drop_padded_strings_and_zero_depth(self, browser_tool, browser_manager):
        browser_manager.find = AsyncMock(return_value={"query": "Sign in", "matches": [], "match_count": 0})
        browser_manager.snapshot = AsyncMock(return_value={"url": "https://example.com", "title": "Example"})

        await browser_tool.browser_find(text="Sign in", regex="")
        await browser_tool.browser_snapshot(target="", depth=0)

        browser_manager.find.assert_awaited_once_with(text="Sign in", regex=None)
        browser_manager.snapshot.assert_awaited_once_with(target=None, depth=None)

    @pytest.mark.asyncio
    async def test_wait_for_drops_a_zero_timeout_beside_a_real_condition(self, browser_tool, browser_manager):
        browser_manager.wait_for = AsyncMock(return_value={"url": "https://example.com", "title": "Example"})

        await browser_tool.browser_wait_for(time=0, text="Ready", text_gone="")
        browser_manager.wait_for.assert_awaited_once_with(time=None, text="Ready", text_gone=None)

        # On its own a zero wait is a legitimate no-op and stays a request.
        browser_manager.wait_for.reset_mock()
        await browser_tool.browser_wait_for(time=0)
        browser_manager.wait_for.assert_awaited_once_with(time=0, text=None, text_gone=None)

    @pytest.mark.asyncio
    async def test_screenshot_and_click_fall_back_to_documented_defaults(self, browser_tool, browser_manager):
        browser_manager.click = AsyncMock(return_value={"url": "https://example.com", "title": "Example"})

        await browser_tool.browser_take_screenshot(target="", image_type="", scale="")
        await browser_tool.browser_click("e2", button="")

        browser_manager.screenshot.assert_awaited_once_with(target=None, image_type="png", full_page=False, scale="css")
        browser_manager.click.assert_awaited_once_with("e2", double_click=False, button="left", modifiers=None)


class TestBrowserTakeScreenshotFilename:
    @staticmethod
    def _payload(raw: bytes = b"\x89PNG\r\n\x1a\nfake-png-bytes", media_type: str = "image/png") -> dict[str, str]:
        return {
            "url": "https://example.com",
            "title": "Example",
            "image": base64.b64encode(raw).decode("ascii"),
            "media_type": media_type,
        }

    def test_schema_declares_filename_and_recommends_outside_project_path(self):
        props = BROWSER_TOOL_SCHEMAS["browser_take_screenshot"]["properties"]
        assert "filename" in props
        assert "/tmp/" in props["filename"]["description"]

    @pytest.mark.asyncio
    async def test_saves_relative_and_absolute_paths_locally_and_returns_image(self, tmp_path, browser_manager):
        project = tmp_path / "project"
        project.mkdir()
        outside = tmp_path / "outside" / "shots" / "home-1440.png"
        png_bytes = b"\x89PNG\r\n\x1a\nlocal-screenshot"
        browser_manager.screenshot.return_value = self._payload(png_bytes)

        caller = MagicMock()
        caller.agent_name = "browser-agent"
        caller.scratchpad_dir = None
        collection = ToolCollection(
            project_path=project,
            workspace_id="workspace",
            thread_id=str(uuid.uuid4()),
            connection_manager=AsyncMock(),
            config=MagicMock(spec=AgentConfig),
            caller=caller,
            tool_config=ToolCollectionConfig(browser_only=True),
            filesystem=LocalFileSystem(root_path=project),
            browser_manager=browser_manager,
        )

        # Without filename: image only.
        plain = await collection.call("browser_take_screenshot")
        assert len(plain) == 1
        assert isinstance(plain[0], ImageBlock)

        # Project-relative path creates nested directories and returns Saved to + image.
        rel_blocks = await collection.call("browser_take_screenshot", filename="review/nested/home.png")
        assert [type(b) for b in rel_blocks] == [TextBlock, ImageBlock]
        assert isinstance(rel_blocks[0], TextBlock)
        assert rel_blocks[0].text == "Saved to review/nested/home.png"
        assert (project / "review" / "nested" / "home.png").read_bytes() == png_bytes

        # Absolute path outside the project works too.
        abs_blocks = await collection.call("browser_take_screenshot", filename=str(outside))
        assert [type(b) for b in abs_blocks] == [TextBlock, ImageBlock]
        assert isinstance(abs_blocks[0], TextBlock)
        assert abs_blocks[0].text == f"Saved to {outside}"
        assert outside.read_bytes() == png_bytes

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("filename", "image_type"),
        [
            ("shot.jpg", "png"),
            ("shot.jpeg", "png"),
            ("shot.png", "jpeg"),
            ("shot.webp", "png"),
            ("shot", "png"),
            ("/tmp/screenshots/", "png"),
        ],
    )
    async def test_rejects_mismatched_extension_before_capturing(
        self, browser_tool, browser_manager, filename, image_type
    ):
        with pytest.raises(ValueError, match="does not match image_type"):
            await browser_tool.browser_take_screenshot(image_type=image_type, filename=filename)
        browser_manager.screenshot.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("filename", "image_type", "media_type"),
        [
            ("shot.PNG", "png", "image/png"),
            ("shot.jpg", "jpeg", "image/jpeg"),
            ("shot.JPEG", "jpeg", "image/jpeg"),
        ],
    )
    async def test_accepts_matching_extensions_case_insensitively(
        self, browser_tool, browser_manager, tmp_path, filename, image_type, media_type
    ):
        raw = b"image-bytes"
        browser_manager.screenshot.return_value = self._payload(raw, media_type=media_type)
        result = await browser_tool.browser_take_screenshot(image_type=image_type, filename=filename)
        assert result["saved_to"] == filename
        assert (tmp_path / filename).read_bytes() == raw

    @pytest.mark.asyncio
    async def test_rejects_existing_directory_as_filename(self, browser_tool, browser_manager, tmp_path):
        dir_path = tmp_path / "existing.png"
        dir_path.mkdir()
        browser_manager.screenshot.return_value = self._payload()
        with pytest.raises(ValueError, match="directory"):
            await browser_tool.browser_take_screenshot(filename="existing.png")

    @pytest.mark.asyncio
    async def test_saves_large_binary_screenshot_through_sync_sandbox_filesystem(self, tmp_path, browser_manager):
        large_png = b"\x89PNG\r\n\x1a\n" + (b"\xab" * 200_000)
        browser_manager.screenshot.return_value = self._payload(large_png)

        written: dict[str, bytes] = {}
        commands: list[str] = []
        sandbox = Mock()

        def run(command: str) -> Mock:
            commands.append(command)
            res = Mock()
            res.exit_code = 1 if command.startswith("test -") else 0
            res.stdout = ""
            res.stderr = ""
            return res

        sandbox.commands.run.side_effect = run
        sandbox.files.write.side_effect = lambda path, data: written.__setitem__(path, data)
        sandbox.files.read.side_effect = lambda path, format="text": bytearray(written[path])

        fs = SandboxFileSystem(sandbox, "/home/user/workspace")
        tool = BrowserTool(
            project_path=tmp_path,
            workspace_id="workspace",
            thread_id=str(uuid.uuid4()),
            connection_manager=AsyncMock(),
            config=MagicMock(spec=AgentConfig),
            caller=MagicMock(agent_name="browser-agent"),
            filesystem=fs,
            browser_manager=browser_manager,
        )

        result = await tool.browser_take_screenshot(filename="/tmp/my shots/home-1440.png")

        assert result["saved_to"] == "/tmp/my shots/home-1440.png"
        assert written["/tmp/my shots/home-1440.png"] == large_png
        assert not any("base64" in cmd for cmd in commands)
        assert any("mkdir -p '/tmp/my shots'" in cmd for cmd in commands)
        assert fs.read_bytes("/tmp/my shots/home-1440.png") == large_png

    @pytest.mark.asyncio
    async def test_saves_large_binary_screenshot_through_async_sandbox_filesystem(
        self, tmp_path, browser_manager, monkeypatch
    ):
        # Applying nest_asyncio patches asyncio.run/asyncio.timeout process-wide,
        # which breaks later async tests in the same worker (Python 3.14 raises
        # "Timeout should be used inside a task"; 3.12 hangs asyncio.run in a
        # thread). Refuse the patch so the filesystem takes its loop-isolated
        # fallback path instead.
        def refuse_nest_asyncio(*args, **kwargs):
            raise RuntimeError("simulated uvloop: nest_asyncio unavailable")

        monkeypatch.setattr("kolega_code.sandbox.async_filesystem.nest_asyncio.apply", refuse_nest_asyncio)

        large_png = b"\x89PNG\r\n\x1a\n" + (b"\xcd" * 200_000)
        browser_manager.screenshot.return_value = self._payload(large_png)

        written: dict[str, bytes] = {}
        commands: list[str] = []
        sandbox = Mock()

        async def run(command: str) -> Mock:
            commands.append(command)
            res = Mock()
            res.exit_code = 1 if command.startswith("test -") else 0
            res.stdout = ""
            res.stderr = ""
            return res

        async def write(path: str, data: bytes) -> None:
            written[path] = data

        async def read(path: str, format: str = "text") -> bytearray:
            return bytearray(written[path])

        sandbox.commands.run = AsyncMock(side_effect=run)
        sandbox.files.write = AsyncMock(side_effect=write)
        sandbox.files.read = AsyncMock(side_effect=read)

        fs = AsyncSandboxFileSystem(sandbox, "/home/user/workspace")
        tool = BrowserTool(
            project_path=tmp_path,
            workspace_id="workspace",
            thread_id=str(uuid.uuid4()),
            connection_manager=AsyncMock(),
            config=MagicMock(spec=AgentConfig),
            caller=MagicMock(agent_name="browser-agent"),
            filesystem=fs,
            browser_manager=browser_manager,
        )

        result = await tool.browser_take_screenshot(filename="review/page.png")

        assert result["saved_to"] == "review/page.png"
        assert written["/home/user/workspace/review/page.png"] == large_png
        assert not any("base64" in cmd for cmd in commands)
        assert fs.read_bytes("review/page.png") == large_png

    @pytest.mark.asyncio
    async def test_expands_tilde_and_scratchpad_locally_but_not_tilde_in_sandbox(
        self, tmp_path, browser_manager, monkeypatch
    ):
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        project = tmp_path / "project"
        project.mkdir()
        monkeypatch.setenv("HOME", str(fake_home))

        png_bytes = b"\x89PNG\r\n\x1a\nexpanded"
        browser_manager.screenshot.return_value = self._payload(png_bytes)

        caller = MagicMock(agent_name="browser-agent", scratchpad_dir=scratch)
        local_collection = ToolCollection(
            project_path=project,
            workspace_id="workspace",
            thread_id=str(uuid.uuid4()),
            connection_manager=AsyncMock(),
            config=MagicMock(spec=AgentConfig),
            caller=caller,
            tool_config=ToolCollectionConfig(browser_only=True),
            filesystem=LocalFileSystem(root_path=project),
            browser_manager=browser_manager,
        )

        home_blocks = await local_collection.call("browser_take_screenshot", filename="~/shots/home.png")
        assert isinstance(home_blocks[0], TextBlock)
        assert home_blocks[0].text == f"Saved to {fake_home / 'shots' / 'home.png'}"
        assert (fake_home / "shots" / "home.png").read_bytes() == png_bytes

        scratch_blocks = await local_collection.call("browser_take_screenshot", filename="$KOLEGA_SCRATCHPAD/card.png")
        assert isinstance(scratch_blocks[0], TextBlock)
        assert scratch_blocks[0].text == f"Saved to {scratch / 'card.png'}"
        assert (scratch / "card.png").read_bytes() == png_bytes

        # Sandbox filesystem: host ~ must NOT be injected.
        written: dict[str, bytes] = {}
        sandbox = Mock()
        sandbox.commands.run.side_effect = lambda cmd: Mock(
            exit_code=1 if cmd.startswith("test -") else 0, stdout="", stderr=""
        )
        sandbox.files.write.side_effect = lambda path, data: written.__setitem__(path, data)
        sandbox_collection = ToolCollection(
            project_path=project,
            workspace_id="workspace",
            thread_id=str(uuid.uuid4()),
            connection_manager=AsyncMock(),
            config=MagicMock(spec=AgentConfig),
            caller=MagicMock(agent_name="browser-agent", scratchpad_dir=None),
            tool_config=ToolCollectionConfig(browser_only=True),
            filesystem=SandboxFileSystem(sandbox, "/home/user/workspace"),
            browser_manager=browser_manager,
        )
        sbx_blocks = await sandbox_collection.call("browser_take_screenshot", filename="~/shots/home.png")
        assert isinstance(sbx_blocks[0], TextBlock)
        assert sbx_blocks[0].text == "Saved to ~/shots/home.png"
        assert str(fake_home) not in next(iter(written))


def _limited_tool(tmp_path, browser_manager, limit):
    caller = MagicMock()
    caller.agent_name = "browser-agent"
    return BrowserTool(
        project_path=tmp_path,
        workspace_id="workspace",
        thread_id=str(uuid.uuid4()),
        connection_manager=AsyncMock(),
        config=MagicMock(spec=AgentConfig),
        caller=caller,
        filesystem=LocalFileSystem(root_path=tmp_path),
        browser_manager=browser_manager,
        max_failed_navigations=limit,
    )


class TestFailedNavigationLimit:
    """A browser sub-agent that cannot load a page is stopped instead of trying address after address."""

    @pytest.mark.asyncio
    async def test_navigation_is_refused_once_the_limit_is_reached(self, tmp_path, browser_manager):
        browser_manager.navigate = AsyncMock(side_effect=RuntimeError("Page.goto: Target page has been closed"))
        tool = _limited_tool(tmp_path, browser_manager, 2)

        for url in ("http://localhost:9001/", "http://127.0.0.1:9001/"):
            with pytest.raises(RuntimeError, match="Target page"):
                await tool.browser_navigate(url)
        with pytest.raises(RuntimeError, match="Navigation is disabled .* after 2 failed page loads"):
            await tool.browser_navigate("http://127.1:9001/")

        assert browser_manager.navigate.await_count == 2

    @pytest.mark.asyncio
    async def test_loads_in_between_do_not_reset_the_count(self, tmp_path, browser_manager):
        loaded = {"session_id": "s", "url": "https://example.com/", "title": "Example", "snapshot": ""}
        browser_manager.navigate = AsyncMock(side_effect=[RuntimeError("blocked"), loaded, RuntimeError("blocked")])
        tool = _limited_tool(tmp_path, browser_manager, 2)

        with pytest.raises(RuntimeError, match="blocked"):
            await tool.browser_navigate("http://localhost:9001/")
        await tool.browser_navigate("https://example.com/")
        with pytest.raises(RuntimeError, match="blocked"):
            await tool.browser_navigate("http://0.0.0.0:9001/")
        with pytest.raises(RuntimeError, match="Navigation is disabled"):
            await tool.browser_navigate("https://example.com/")

    @pytest.mark.asyncio
    async def test_new_tabs_with_a_url_count_and_other_tab_actions_do_not(self, tmp_path, browser_manager):
        browser_manager.tabs = AsyncMock(side_effect=RuntimeError("Target page has been closed"))
        tool = _limited_tool(tmp_path, browser_manager, 1)

        with pytest.raises(RuntimeError, match="Target page"):
            await tool.browser_tabs("list")
        with pytest.raises(RuntimeError, match="Target page"):
            await tool.browser_tabs("new", url="http://localhost:9001/")
        with pytest.raises(RuntimeError, match="Navigation is disabled"):
            await tool.browser_tabs("new", url="http://[::1]:9001/")
        with pytest.raises(RuntimeError, match="Target page"):
            await tool.browser_tabs("list")

    @pytest.mark.asyncio
    async def test_no_limit_unless_one_is_set(self, browser_tool, browser_manager):
        browser_manager.navigate = AsyncMock(side_effect=RuntimeError("Page.goto: Timeout 30000ms exceeded"))

        for _ in range(MAX_FAILED_NAVIGATIONS + 2):
            with pytest.raises(RuntimeError, match="Timeout"):
                await browser_tool.browser_navigate("https://example.com/")

    def test_only_browser_only_collections_set_the_limit(self, tmp_path, browser_manager):
        def collection(config):
            caller = MagicMock()
            caller.agent_name = "agent"
            return ToolCollection(
                project_path=tmp_path,
                workspace_id="workspace",
                thread_id=str(uuid.uuid4()),
                connection_manager=AsyncMock(),
                config=MagicMock(spec=AgentConfig),
                caller=caller,
                tool_config=config,
                filesystem=LocalFileSystem(root_path=tmp_path),
                browser_manager=browser_manager,
            )

        assert collection(ToolCollectionConfig(browser_only=True)).browser_tool.max_failed_navigations == (
            MAX_FAILED_NAVIGATIONS
        )
        assert collection(ToolCollectionConfig()).browser_tool.max_failed_navigations is None

    @pytest.mark.asyncio
    async def test_remote_browser_refusal_gets_no_same_machine_hint(self, browser_tool, browser_manager):
        browser_manager.runs_remotely = True
        error = RuntimeError("Page.goto: net::ERR_CONNECTION_REFUSED at http://localhost:9001/")
        browser_manager.navigate = AsyncMock(side_effect=error)

        with pytest.raises(RuntimeError) as exc_info:
            await browser_tool.browser_navigate("http://localhost:9001/")

        assert exc_info.value is error
