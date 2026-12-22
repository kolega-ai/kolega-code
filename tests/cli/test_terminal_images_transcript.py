"""Transcript and TUI integration tests for terminal image previews."""

from __future__ import annotations

import base64
import io
import time

import pytest
from PIL import Image
from rich.cells import cell_len
from rich.console import Group

from kolega_code.cli.tui.terminal_graphics import PLACEHOLDER, TerminalGraphicsSupport
from kolega_code.cli.tui.terminal_images import (
    NativeImageRenderable,
    TerminalImageService,
    image_blocks_from_attachments,
)
from kolega_code.events import AgentEvent, ArtifactPurpose, KnownEventType
from kolega_code.llm.models import ImageBlock, Message, TextBlock, ToolResult

from ._app_test_utils import _build_sub_agent_test_app, renderable_text, wait_for_layout


def _png_block(width: int = 64, height: int = 32) -> ImageBlock:
    encoded = io.BytesIO()
    Image.new("RGB", (width, height), (20, 120, 220)).save(encoded, format="PNG")
    return ImageBlock(
        image_type="base64", media_type="image/png", data=base64.b64encode(encoded.getvalue()).decode("ascii")
    )


def _has_native_image(renderable) -> bool:
    if isinstance(renderable, NativeImageRenderable):
        return True
    if isinstance(renderable, Group):
        return any(_has_native_image(item) for item in renderable._renderables)
    inner = getattr(renderable, "renderable", None)
    if inner is not None:
        return _has_native_image(inner)
    return False


def _native_image(renderable) -> NativeImageRenderable | None:
    if isinstance(renderable, NativeImageRenderable):
        return renderable
    if isinstance(renderable, Group):
        for item in renderable._renderables:
            found = _native_image(item)
            if found is not None:
                return found
    inner = getattr(renderable, "renderable", None)
    if inner is not None:
        return _native_image(inner)
    return None


def _has_placeholder_cell(widget) -> bool:
    region = widget.content_region
    if region.width <= 0 or region.height <= 0:
        return False
    for y in range(region.height):
        strip = widget.render_line(y)
        if PLACEHOLDER in strip.text:
            return True
    return False


def _placeholder_click_position(widget, image_id: int | None = None) -> tuple[int, int]:
    region = widget.content_region
    for y in range(region.height):
        strip = widget.render_line(y)
        cell_x = 0
        for segment in strip:
            if segment.control:
                continue
            width = cell_len(segment.text)
            if PLACEHOLDER in segment.text and segment.style is not None:
                rendered_id = segment.style.meta.get("terminal_image_id")
                if isinstance(rendered_id, int) and (image_id is None or rendered_id == image_id):
                    return region.x + cell_x, region.y + y
            cell_x += width
    raise AssertionError("no placeholder cell found")


def _install_image_service(app, writes: list[str]) -> TerminalImageService:
    def refresh(owner_id: str) -> None:
        app._refresh_entry_images(owner_id)

    return TerminalImageService(
        support=TerminalGraphicsSupport(True, "test", 9, 18),
        write=writes.append,
        refresh=refresh,
        schedule=lambda callback: callback(),
        id_allocator=lambda used: len(used) + 1,
    )


async def _wait_for_preview_screen(pilot, app, present: bool = True, timeout: float = 10.0) -> None:
    from kolega_code.cli.tui.image_preview_screen import ImagePreviewScreen

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if isinstance(app.screen, ImagePreviewScreen) is present:
            return
        await pilot.pause(0.01)
    raise AssertionError("Timed out waiting for the image preview screen")


@pytest.mark.asyncio
async def test_history_extracts_user_and_tool_images_without_ascii(tmp_path, monkeypatch) -> None:
    pytest.importorskip("textual")
    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    image = _png_block()
    tool_result = ToolResult(
        tool_use_id="c1",
        name="read_image",
        content=[TextBlock(text="summary"), image],
        is_error=False,
    )
    history = [
        Message(role="user", content=[TextBlock(text="look"), image]).to_dict(),
        Message(role="user", content=[tool_result]).to_dict(),
        Message(role="user", content=[image]).to_dict(),
        Message(
            role="user",
            content=[TextBlock(text="url"), ImageBlock(image_type="url", media_type="image/png", data="https://x")],
        ).to_dict(),
    ]
    entries = app._conversation_entries_from_history_items(history)

    assert entries[0].kind == "user"
    assert entries[0].content == "look"
    assert [block.data for block in entries[0].ui_images] == [image.data]
    tool_entry = next(entry for entry in entries if entry.kind == "tool_result")
    assert tool_entry.content == "summary"
    assert [block.data for block in tool_entry.ui_images] == [image.data]
    assert image.to_markdown() not in tool_entry.full_content
    image_only = next(entry for entry in entries if entry.kind == "user" and not entry.content)
    assert [block.data for block in image_only.ui_images] == [image.data]
    url_entry = next(entry for entry in entries if "Image URL" in entry.content)
    assert url_entry.ui_images == ()


@pytest.mark.asyncio
async def test_live_tool_images_are_attached_and_ascii_is_stripped(tmp_path, monkeypatch) -> None:
    pytest.importorskip("textual")
    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    image = _png_block()
    async with app.run_test() as pilot:
        await pilot.pause()
        app._add_tool_message(
            "tool_result",
            {
                "tool_description": "browser_take_screenshot",
                "tool_call_id": "tool-1",
                "text": "Saved to shot.png\n\n" + image.to_markdown(),
                "images": [{"media_type": image.media_type, "data": image.data}],
            },
        )
        await pilot.pause()
        entry = next(entry for entry in app.conversation_entries if entry.tool_call_id == "tool-1")
        assert entry.ui_images and entry.ui_images[0].media_type == "image/png"
        assert entry.content == "Saved to shot.png"
        assert image.to_markdown() not in entry.full_content


@pytest.mark.asyncio
async def test_recorded_tool_image_artifact_becomes_live_ui_image(tmp_path, monkeypatch) -> None:
    pytest.importorskip("textual")
    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    image = _png_block()
    fallback = image.to_markdown()
    artifact_store = app.recording_connection_manager.artifact_store
    assert artifact_store is not None
    ref = await artifact_store.put(
        base64.b64decode(image.data),
        media_type=image.media_type,
        purpose=ArtifactPurpose.IMAGE,
        encoding="base64",
    )
    event = AgentEvent(
        sender="coder",
        event_type=KnownEventType.CHAT_MESSAGE,
        content={
            "message_type": "tool_result",
            "tool_description": "eval",
            "tool_call_id": "tool-artifact-1",
            "text": "smoke header\n\n" + fallback,
        },
        artifacts=[ref],
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        app._render_chat_message(event)
        entry = None
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            await pilot.pause(0.01)
            entry = next(
                (item for item in app.conversation_entries if item.tool_call_id == "tool-artifact-1"),
                None,
            )
            if entry is not None and entry.ui_images:
                break
        assert entry is not None
        assert [block.data for block in entry.ui_images] == [image.data]
        assert entry.content == "smoke header"
        assert fallback not in entry.full_content


@pytest.mark.asyncio
async def test_queued_user_entry_keeps_image_attachments(tmp_path, monkeypatch) -> None:
    pytest.importorskip("textual")
    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    image = _png_block()
    attachment = {"type": "image", "media_type": "image/png", "data": image.data, "path": "shot.png"}
    assert image_blocks_from_attachments([attachment])[0].data == image.data
    async with app.run_test() as pilot:
        await pilot.pause()
        app._queue_user_message("look", [attachment])
        await pilot.pause()
        queued = app._queued_messages
        assert queued
        assert queued[-1].entry.ui_images[0].data == image.data


@pytest.mark.asyncio
async def test_native_placeholders_upload_then_render_and_clean_up(tmp_path, monkeypatch) -> None:
    pytest.importorskip("textual")
    from kolega_code.cli.tui.widgets import ConversationEntryWidget
    from kolega_code.cli.tui.state import ConversationEntry

    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    image = _png_block()
    async with app.run_test() as pilot:
        writes: list[str] = []
        refreshes: list[tuple[str, int]] = []

        def refresh(owner_id: str) -> None:
            refreshes.append((owner_id, len(writes)))
            app._refresh_entry_images(owner_id)

        service = TerminalImageService(
            support=TerminalGraphicsSupport(True, "test", 9, 18),
            write=writes.append,
            refresh=refresh,
            schedule=lambda callback: callback(),
            id_allocator=lambda used: 0x010203,
        )
        app._terminal_images = service
        app.conversation_entries = [
            ConversationEntry(kind="user", content="look", ui_images=(image,), entry_id="image-entry")
        ]
        app._render_conversation()
        await pilot.pause()
        widget = app.query_one(ConversationEntryWidget)
        deadline = time.monotonic() + 10
        rendered = ""
        while time.monotonic() < deadline:
            await pilot.pause(0.01)
            rendered = renderable_text(widget._formatted)
            if PLACEHOLDER in rendered:
                break
        assert PLACEHOLDER in rendered
        assert "image/png · 64×32" in rendered
        assert writes and writes[0].startswith("\x1b_Ga=t,f=100,i=66051,")
        assert refreshes and refreshes[0][1] >= 1
        assert _has_native_image(widget._formatted)
        await wait_for_layout(pilot, lambda: widget.size.height >= 9)
        strips = [widget.render_line(y) for y in range(widget.size.height)]
        native_rows = [strip for strip in strips if PLACEHOLDER in strip.text]
        assert len(native_rows) >= 8
        assert all(strip.cell_length <= widget.size.width for strip in native_rows)

    assert any("a=d,d=I,i=66051" in write for write in writes)


@pytest.mark.asyncio
async def test_clicking_conversation_image_opens_expanded_preview_and_escape_closes(tmp_path, monkeypatch) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Static

    from kolega_code.cli.tui.image_preview_screen import ImagePreviewScreen
    from kolega_code.cli.tui.state import ConversationEntry
    from kolega_code.cli.tui.widgets import ConversationEntryWidget

    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    image = _png_block(320, 200)
    async with app.run_test() as pilot:
        writes: list[str] = []
        service = _install_image_service(app, writes)
        app._terminal_images = service
        app.conversation_entries = [
            ConversationEntry(kind="user", content="look", ui_images=(image,), entry_id="image-entry")
        ]
        app._render_conversation()
        await pilot.pause()
        widget = app.query_one(ConversationEntryWidget)
        await wait_for_layout(pilot, lambda: _has_native_image(widget._formatted))
        await wait_for_layout(pilot, lambda: _has_placeholder_cell(widget))
        screen_x, screen_y = _placeholder_click_position(widget)
        assert await pilot.click(offset=(screen_x, screen_y))
        await _wait_for_preview_screen(pilot, app)
        screen = app.screen
        assert isinstance(screen, ImagePreviewScreen)
        content = screen.query_one("#image-preview-content", Static)
        await wait_for_layout(pilot, lambda: _has_native_image(content.content))
        preview_image = _native_image(content.content)
        assert preview_image is not None
        assert preview_image.columns > 32
        assert preview_image.image_id == 2
        assert service.image_id_for_block(image) == 1
        assert any("a=t,f=100,i=2," in write for write in writes)
        card = screen.query_one("#image-preview-card")
        await wait_for_layout(pilot, lambda: card.region.width > 0 and content.region.width > 0)
        assert card.region.x >= 0 and card.region.y >= 0
        assert card.region.right <= screen.size.width
        assert card.region.bottom <= screen.size.height
        assert content.region.width >= preview_image.columns
        assert content.region.height >= preview_image.rows + 1

        await pilot.press("escape")
        await _wait_for_preview_screen(pilot, app, present=False)
        assert app._image_preview_screen is None
        assert any("a=d,d=I,i=2" in write for write in writes)
        assert service.image_id_for_block(image) == 1


@pytest.mark.asyncio
async def test_clicking_tool_image_opens_preview_and_backdrop_click_closes(tmp_path, monkeypatch) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Static

    from kolega_code.cli.tui.image_preview_screen import ImagePreviewScreen
    from kolega_code.cli.tui.state import ConversationEntry
    from kolega_code.cli.tui.widgets import ToolEntryWidget

    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    first_image = _png_block(320, 100)
    second_image = _png_block(640, 200)
    async with app.run_test() as pilot:
        writes: list[str] = []
        service = _install_image_service(app, writes)
        app._terminal_images = service
        app.conversation_entries = [
            ConversationEntry(
                kind="tool_result",
                content="",
                tool_name="read_image",
                tool_call_id="tool-image",
                ui_images=(first_image, second_image),
                entry_id="tool-image-entry",
            )
        ]
        app._render_conversation()
        await pilot.pause()
        tool = app.query_one(ToolEntryWidget)
        await wait_for_layout(
            pilot,
            lambda: (
                tool._preview is not None
                and service.image_id_for_block(first_image) == 1
                and service.image_id_for_block(second_image) == 2
                and _has_placeholder_cell(tool._preview)
            ),
        )
        assert tool._preview is not None
        screen_x, screen_y = _placeholder_click_position(tool._preview, image_id=2)
        assert await pilot.click(offset=(screen_x, screen_y))
        await _wait_for_preview_screen(pilot, app)
        screen = app.screen
        assert isinstance(screen, ImagePreviewScreen)
        content = screen.query_one("#image-preview-content", Static)
        await wait_for_layout(pilot, lambda: _has_native_image(content.content))
        preview_image = _native_image(content.content)
        assert preview_image is not None
        assert preview_image.image_id == 3
        assert screen._grid_key is not None
        assert service._key(second_image, *screen._grid_key) in service._records
        assert service._key(first_image, *screen._grid_key) not in service._records
        preview_region = content.content_region
        assert await pilot.click(offset=(preview_region.x, preview_region.y))
        await pilot.pause()
        assert isinstance(app.screen, ImagePreviewScreen)

        assert await pilot.click(offset=(0, 0))
        await _wait_for_preview_screen(pilot, app, present=False)
        assert app._image_preview_screen is None
        assert service.image_id_for_block(first_image) == 1
        assert service.image_id_for_block(second_image) == 2


@pytest.mark.asyncio
async def test_disabled_terminal_falls_back_to_ascii(tmp_path, monkeypatch) -> None:
    pytest.importorskip("textual")
    from kolega_code.cli.tui.state import ConversationEntry
    from kolega_code.cli.tui.widgets import ConversationEntryWidget

    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    image = _png_block()
    expected = image.to_markdown()
    async with app.run_test() as pilot:
        app.conversation_entries = [ConversationEntry(kind="user", content="look", ui_images=(image,))]
        app._render_conversation()
        await pilot.pause()
        widget = app.query_one(ConversationEntryWidget)
        deadline = time.monotonic() + 10
        rendered = ""
        while time.monotonic() < deadline:
            await pilot.pause(0.01)
            rendered = renderable_text(widget._formatted)
            if expected.splitlines()[0] in rendered:
                break
        assert expected.splitlines()[0] in rendered
        assert PLACEHOLDER not in rendered
        assert not any(
            PLACEHOLDER in renderable_text(getattr(child, "_formatted", ""))
            for child in app.query(ConversationEntryWidget)
        )
        tool_entry = ConversationEntry(kind="tool_result", content="", ui_images=(image,), tool_name="read_image")
        preview = app._tool_preview_renderable(tool_entry)
        assert preview is not None
        assert expected.splitlines()[0] in renderable_text(preview)


def test_truecolor_gate_and_driver_adapter(tmp_path, monkeypatch) -> None:
    pytest.importorskip("textual")
    from types import SimpleNamespace

    from kolega_code.cli import theme
    from kolega_code.cli.tui.terminal_graphics import TerminalGraphicsSupport

    monkeypatch.setattr(theme, "supports_truecolor", lambda _console: False)
    app = _build_sub_agent_test_app(
        tmp_path, monkeypatch, terminal_graphics=TerminalGraphicsSupport(True, "test", 9, 18)
    )
    assert not app._terminal_images.support.enabled

    monkeypatch.setattr(theme, "supports_truecolor", lambda _console: True)
    second_root = tmp_path / "second"
    second_root.mkdir()
    enabled_app = _build_sub_agent_test_app(
        second_root, monkeypatch, terminal_graphics=TerminalGraphicsSupport(True, "test", 9, 18)
    )
    assert enabled_app._terminal_images.support.enabled

    writes: list[str] = []
    monkeypatch.setattr(
        enabled_app,
        "_driver",
        SimpleNamespace(is_headless=False, is_web=False, is_inline=False, write=writes.append),
    )
    enabled_app._write_terminal_graphics("payload")
    assert writes == ["payload"]

    monkeypatch.setattr(
        enabled_app,
        "_driver",
        SimpleNamespace(is_headless=True, is_web=False, is_inline=False, write=writes.append),
    )
    with pytest.raises(RuntimeError):
        enabled_app._write_terminal_graphics("blocked")
