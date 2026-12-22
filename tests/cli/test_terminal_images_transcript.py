"""Transcript and TUI integration tests for terminal image previews."""

from __future__ import annotations

import base64
import io
import time

import pytest
from PIL import Image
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
