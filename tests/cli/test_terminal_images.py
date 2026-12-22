"""Terminal image preparation, rendering, and lifecycle tests."""

from __future__ import annotations

import asyncio
import base64
import io
import threading
from typing import Any

import pytest
from PIL import Image
from rich.console import Console, Group
from rich.text import Text

from kolega_code.cli.tui import terminal_images
from kolega_code.cli.tui.terminal_graphics import TerminalGraphicsSupport
from kolega_code.cli.tui.terminal_images import (
    NativeImageRenderable,
    TerminalImageService,
    grid_for_image,
    prepare_image_block,
)
from kolega_code.llm.models import ImageBlock


def _png_block(width: int = 64, height: int = 32, color: tuple[int, int, int] = (200, 10, 10)) -> ImageBlock:
    encoded = io.BytesIO()
    Image.new("RGB", (width, height), color).save(encoded, format="PNG")
    return ImageBlock(
        image_type="base64", media_type="image/png", data=base64.b64encode(encoded.getvalue()).decode("ascii")
    )


def _enabled() -> TerminalGraphicsSupport:
    return TerminalGraphicsSupport(True, "test", 9, 18)


def _first_renderable(group: Group):
    console = Console(width=120, color_system="truecolor", force_terminal=True)
    for item in group.__rich_console__(console, console.options):
        if isinstance(item, NativeImageRenderable):
            return item
    return None


def test_grid_preserves_aspect_and_caps_dimensions() -> None:
    assert grid_for_image(1600, 900, 9, 18) == (32, 9)
    assert grid_for_image(900, 1600, 9, 18) == (18, 16)
    assert grid_for_image(100, 100, 9, 18) == (32, 16)


def test_grid_fits_preview_bounds() -> None:
    assert grid_for_image(1000, 400, 9, 18, max_columns=90, max_rows=40) == (90, 18)
    assert grid_for_image(360, 640, 9, 18, max_columns=90, max_rows=40) == (45, 40)
    assert grid_for_image(500, 500, 9, 18, max_columns=90, max_rows=40) == (80, 40)


def test_prepare_image_encodes_bounded_png_and_ascii_fallback() -> None:
    block = _png_block(320, 200)
    prepared = prepare_image_block(block, 9, 18)
    assert prepared.png is not None
    assert prepared.width == 320 and prepared.height == 200
    assert 1 <= prepared.columns <= 32 and 1 <= prepared.rows <= 16
    assert prepared.ascii_preview == block.to_markdown()
    with Image.open(io.BytesIO(prepared.png)) as image:
        assert image.width <= prepared.columns * 9 * 2
        assert image.height <= prepared.rows * 18 * 2


def test_prepare_image_handles_corrupt_data() -> None:
    block = ImageBlock(image_type="base64", media_type="image/png", data="not-base64")
    prepared = prepare_image_block(block, 9, 18)
    assert prepared.png is None
    assert "could not render preview" in prepared.ascii_preview


@pytest.mark.asyncio
async def test_service_prepares_off_loop_and_uploads_before_refresh(monkeypatch) -> None:
    block = _png_block()
    main_thread = threading.get_ident()
    worker_threads: list[int] = []
    original_prepare = terminal_images.prepare_image_block

    def recording_prepare(block, cell_width, cell_height, **kwargs):
        worker_threads.append(threading.get_ident())
        return original_prepare(block, cell_width, cell_height, **kwargs)

    monkeypatch.setattr(terminal_images, "prepare_image_block", recording_prepare)
    writes: list[str] = []
    refreshed: list[str] = []
    service = TerminalImageService(
        support=_enabled(),
        write=writes.append,
        refresh=refreshed.append,
        id_allocator=lambda used: 0x010203,
    )
    first = service.render_block("entry-1", block)
    assert isinstance(first, Text)
    assert "[Image" in first.plain

    task = next(iter(service._tasks.values()))
    await task
    assert worker_threads and worker_threads[0] != main_thread
    assert refreshed == ["entry-1"]
    assert len(writes) == 1
    assert writes[0].startswith("\x1b_Ga=t,f=100,i=66051,q=2,m=0;")
    assert "\x1b_Ga=p,U=1,i=66051," in writes[0]

    second = service.render_block("entry-1", block)
    assert isinstance(second, Group)
    image = _first_renderable(second)
    assert image is not None
    assert image.image_id == 0x010203


@pytest.mark.asyncio
async def test_expanded_variant_uses_separate_upload_and_release_keeps_thumbnail() -> None:
    block = _png_block(320, 200)
    writes: list[str] = []
    scheduled: list[Any] = []
    ids = iter((101, 202))
    service = TerminalImageService(
        support=_enabled(),
        write=writes.append,
        refresh=lambda _owner: None,
        schedule=scheduled.append,
        id_allocator=lambda _used: next(ids),
    )
    service.render_block("entry-1", block)
    await asyncio.gather(*list(service._tasks.values()))
    thumbnail = service.render_block("entry-1", block)
    assert isinstance(thumbnail, Group)
    thumbnail_image = _first_renderable(thumbnail)
    assert thumbnail_image is not None
    assert thumbnail_image.image_id == 101
    assert (thumbnail_image.columns, thumbnail_image.rows) == (32, 10)

    service.render_block("preview-1", block, max_columns=80, max_rows=30)
    await asyncio.gather(*list(service._tasks.values()))
    preview = service.render_block("preview-1", block, max_columns=80, max_rows=30)
    assert isinstance(preview, Group)
    preview_image = _first_renderable(preview)
    assert preview_image is not None
    assert preview_image.image_id == 202
    assert (preview_image.columns, preview_image.rows) == (80, 25)
    assert "\x1b_Ga=p,U=1,i=202,c=80,r=25,q=2\x1b\\" in writes[-1]
    assert service.image_id_for_block(block) == 101

    service.release_owner("preview-1")
    assert scheduled
    scheduled[0]()
    assert writes[-1] == "\x1b_Ga=d,d=I,i=202,q=2\x1b\\"
    assert all("i=101" not in write or "a=d" not in write for write in writes)
    restored = service.render_block("entry-1", block)
    assert isinstance(restored, Group)
    service.close()


@pytest.mark.asyncio
async def test_disabled_service_returns_ascii_and_writes_nothing() -> None:
    block = _png_block()
    writes: list[str] = []
    service = TerminalImageService(
        support=TerminalGraphicsSupport(False, "disabled"), write=writes.append, refresh=lambda _owner: None
    )
    service.render_block("entry-1", block)
    await next(iter(service._tasks.values()))
    rendered = service.render_block("entry-1", block)
    assert isinstance(rendered, Text)
    assert rendered.plain == block.to_markdown()
    assert writes == []
    service.close()


@pytest.mark.asyncio
async def test_upload_failure_falls_back_to_ascii() -> None:
    block = _png_block()
    service = TerminalImageService(
        support=_enabled(),
        write=lambda _data: (_ for _ in ()).throw(RuntimeError("no driver")),
        refresh=lambda _owner: None,
    )
    service.render_block("entry-1", block)
    await next(iter(service._tasks.values()))
    rendered = service.render_block("entry-1", block)
    assert isinstance(rendered, Text)
    assert rendered.plain == block.to_markdown()
    service.close()


@pytest.mark.asyncio
async def test_release_deletes_after_scheduled_repaint_and_reupload_restores_image() -> None:
    block = _png_block()
    writes: list[str] = []
    scheduled: list[Any] = []
    service = TerminalImageService(
        support=_enabled(),
        write=writes.append,
        refresh=lambda _owner: None,
        schedule=scheduled.append,
        id_allocator=lambda used: 11,
    )
    service.render_block("entry-1", block)
    await next(iter(service._tasks.values()))
    assert len(writes) == 1

    service.release_owner("entry-1")
    assert len(scheduled) == 1
    assert len(writes) == 1
    scheduled[0]()
    assert writes[-1] == "\x1b_Ga=d,d=I,i=11,q=2\x1b\\"

    restored = service.render_block("entry-1", block)
    assert isinstance(restored, Group)
    assert writes[-1].startswith("\x1b_Ga=t,f=100,i=11,")
    service.close()
    assert writes[-1] == "\x1b_Ga=d,d=I,i=11,q=2\x1b\\"


@pytest.mark.asyncio
async def test_capacity_does_not_evict_owned_images(monkeypatch) -> None:
    monkeypatch.setattr(terminal_images, "MAX_TERMINAL_IMAGES", 1)
    first = _png_block(color=(255, 0, 0))
    second = _png_block(color=(0, 0, 255))
    writes: list[str] = []
    scheduled: list[Any] = []
    service = TerminalImageService(
        support=_enabled(),
        write=writes.append,
        refresh=lambda _owner: None,
        schedule=scheduled.append,
        id_allocator=lambda used: len(used) + 1,
    )
    service.render_block("entry-1", first)
    await next(iter(service._tasks.values()))
    service.render_block("entry-2", second)
    await next(iter(service._tasks.values()))
    assert sum("a=t,f=100" in write for write in writes) == 1
    second_rendered = service.render_block("entry-2", second)
    assert isinstance(second_rendered, Text)

    service.release_owner("entry-1")
    scheduled[0]()
    service.refresh_uploads()
    second_rendered = service.render_block("entry-2", second)
    assert isinstance(second_rendered, Group)
    assert sum("a=t,f=100" in write for write in writes) == 2
    service.close()


@pytest.mark.asyncio
async def test_suspend_deletes_and_resume_reuploads_active_images() -> None:
    block = _png_block()
    writes: list[str] = []
    refreshed: list[str] = []
    service = TerminalImageService(
        support=_enabled(),
        write=writes.append,
        refresh=refreshed.append,
        id_allocator=lambda used: 9,
    )
    service.render_block("entry-1", block)
    await next(iter(service._tasks.values()))
    assert writes[-1].startswith("\x1b_Ga=t,f=100,i=9,")
    service.suspend()
    assert writes[-1] == "\x1b_Ga=d,d=I,i=9,q=2\x1b\\"
    before = len(writes)
    service.resume()
    assert len(writes) == before + 1
    assert writes[-1].startswith("\x1b_Ga=t,f=100,i=9,")
    assert refreshed[-1] == "entry-1"
    service.close()


def test_native_renderable_clips_to_width_without_wrapping_and_keeps_exact_style() -> None:
    renderable = NativeImageRenderable(0x123456, columns=10, rows=3)
    console = Console(width=4, color_system="truecolor", force_terminal=True)
    options = console.options.update_width(4)
    rendered = list(renderable.__rich_console__(console, options))
    assert len(rendered) == 3
    rows: list[Text] = []
    for row in rendered:
        assert isinstance(row, Text)
        rows.append(row)
    assert all(row.cell_len == 4 for row in rows)
    assert all(row.no_wrap for row in rows)
    from rich.color import Color
    from rich.style import Style

    for row in rows:
        style = row.style
        assert isinstance(style, Style) and isinstance(style.color, Color)
        truecolor = style.color.get_truecolor()
        assert (truecolor.red, truecolor.green, truecolor.blue) == (0x12, 0x34, 0x56)
