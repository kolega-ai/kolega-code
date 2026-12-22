"""Terminal image preparation, storage, and placeholder rendering."""

from __future__ import annotations

import asyncio
import base64
import io
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Optional

from rich.console import Console, ConsoleOptions, RenderableType, RenderResult
from rich.measure import Measurement
from rich.style import Style
from rich.text import Text

from kolega_code.llm.models import ImageBlock
from kolega_code.utils.images import ascii_thumbnail_from_base64

from .terminal_graphics import (
    MAX_GRID_COLUMNS,
    MAX_GRID_ROWS,
    MAX_PREVIEW_GRID_COLUMNS,
    MAX_PREVIEW_GRID_ROWS,
    TerminalGraphicsSupport,
    allocate_image_id,
    encode_delete_image,
    encode_kitty_upload,
    image_id_color,
    placeholder_row,
)

MAX_CACHED_IMAGES = 64
MAX_CACHED_BYTES = 32 * 1024 * 1024
MAX_TERMINAL_IMAGES = 16
MAX_TERMINAL_BYTES = 32 * 1024 * 1024
MAX_PNG_BYTES = 2 * 1024 * 1024
_MAX_SOURCE_PIXELS = 64_000_000
_THUMBNAIL_SCALE = 2

ImageKey = tuple[str, int, int, int, int]


def _grid_limits(max_columns: int, max_rows: int) -> tuple[int, int]:
    return (
        max(1, min(int(max_columns), MAX_PREVIEW_GRID_COLUMNS)),
        max(1, min(int(max_rows), MAX_PREVIEW_GRID_ROWS)),
    )


def _image_key(
    block: ImageBlock,
    max_columns: int = MAX_GRID_COLUMNS,
    max_rows: int = MAX_GRID_ROWS,
) -> ImageKey:
    columns, rows = _grid_limits(max_columns, max_rows)
    return (block.media_type, len(block.data), hash(block.data), columns, rows)


@dataclass
class PreparedImage:
    key: ImageKey
    media_type: str
    columns: int
    rows: int
    width: int
    height: int
    png: Optional[bytes]
    ascii_preview: str
    image_id: Optional[int] = None
    uploaded: bool = False
    upload_failed: bool = False
    last_used: float = field(default_factory=time.monotonic)
    owners: set[str] = field(default_factory=set)

    @property
    def caption(self) -> str:
        return f"{self.media_type} · {self.width}×{self.height}"

    @property
    def byte_size(self) -> int:
        return len(self.png) if self.png is not None else 0


class NativeImageRenderable:
    """A grid of Kitty Unicode placeholder cells, clipped to the available width."""

    def __init__(self, image_id: int, columns: int, rows: int) -> None:
        self.image_id = image_id
        self.columns = columns
        self.rows = rows

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        del console
        visible = max(0, min(self.columns, options.max_width))
        if visible <= 0:
            return
        style = Style(
            color=image_id_color(self.image_id),
            bold=False,
            italic=False,
            underline=False,
            strike=False,
            meta={"terminal_image_id": self.image_id},
        )
        for row in range(self.rows):
            cells = placeholder_row(self.image_id, row, self.columns, visible_columns=visible)
            yield Text(cells, style=style, no_wrap=True, overflow="crop")

    def __rich_measure__(self, console: Console, options: ConsoleOptions) -> Measurement:
        del console
        return Measurement(1, max(1, min(self.columns, options.max_width)))


def grid_for_image(
    width: int,
    height: int,
    cell_width: int,
    cell_height: int,
    *,
    max_columns: int = MAX_GRID_COLUMNS,
    max_rows: int = MAX_GRID_ROWS,
) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    cell_width = max(1, cell_width)
    cell_height = max(1, cell_height)
    max_columns, max_rows = _grid_limits(max_columns, max_rows)
    columns_per_row = (width / height) * (cell_height / cell_width)
    columns = max_columns
    rows = max(1, int(round(columns / columns_per_row)))
    if rows > max_rows:
        rows = max_rows
        columns = max(1, min(max_columns, int(round(rows * columns_per_row))))
    return max(1, min(max_columns, columns)), max(1, min(max_rows, rows))


def _encode_thumbnail(image: Any, columns: int, rows: int, cell_width: int, cell_height: int) -> Optional[bytes]:
    from PIL import Image

    target = (
        max(1, columns * max(1, cell_width) * _THUMBNAIL_SCALE),
        max(1, rows * max(1, cell_height) * _THUMBNAIL_SCALE),
    )
    thumbnail = image.copy()
    thumbnail.thumbnail(target, Image.Resampling.LANCZOS)
    while True:
        buffer = io.BytesIO()
        thumbnail.save(buffer, format="PNG", optimize=True)
        data = buffer.getvalue()
        if len(data) <= MAX_PNG_BYTES or max(thumbnail.size) <= 16:
            return data if len(data) <= MAX_PNG_BYTES else None
        thumbnail = thumbnail.resize(
            (max(1, thumbnail.width * 7 // 10), max(1, thumbnail.height * 7 // 10)),
            Image.Resampling.LANCZOS,
        )


def prepare_image_block(
    block: ImageBlock,
    cell_width: int,
    cell_height: int,
    *,
    encode_native: bool = True,
    max_columns: int = MAX_GRID_COLUMNS,
    max_rows: int = MAX_GRID_ROWS,
) -> PreparedImage:
    key = _image_key(block, max_columns, max_rows)
    ascii_preview = ascii_thumbnail_from_base64(block.data, block.media_type)
    if not encode_native:
        return PreparedImage(
            key=key,
            media_type=block.media_type,
            columns=1,
            rows=1,
            width=0,
            height=0,
            png=None,
            ascii_preview=ascii_preview,
        )
    from PIL import Image, ImageOps

    try:
        raw = base64.b64decode(block.data, validate=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as opened:
                opened.seek(0)
                width, height = opened.size
                if width * height > _MAX_SOURCE_PIXELS:
                    raise ValueError("image exceeds preview pixel limit")
                image = ImageOps.exif_transpose(opened).convert("RGBA")
        columns, rows = grid_for_image(
            width,
            height,
            cell_width,
            cell_height,
            max_columns=max_columns,
            max_rows=max_rows,
        )
        png = _encode_thumbnail(image, columns, rows, cell_width, cell_height)
        if png is None:
            raise ValueError("preview exceeded encoded size limit")
        return PreparedImage(
            key=key,
            media_type=block.media_type,
            columns=columns,
            rows=rows,
            width=width,
            height=height,
            png=png,
            ascii_preview=ascii_preview,
        )
    except Exception:
        return PreparedImage(
            key=key,
            media_type=block.media_type,
            columns=1,
            rows=1,
            width=0,
            height=0,
            png=None,
            ascii_preview=ascii_preview,
        )


def image_blocks_from_attachments(attachments: object) -> tuple[ImageBlock, ...]:
    blocks: list[ImageBlock] = []
    if not isinstance(attachments, list):
        return ()
    for attachment in attachments:
        if not isinstance(attachment, dict) or attachment.get("type") != "image":
            continue
        data = attachment.get("data")
        if not isinstance(data, str) or not data:
            continue
        blocks.append(
            ImageBlock(
                image_type=str(attachment.get("image_type") or "base64"),
                media_type=str(attachment.get("media_type") or "image/png"),
                data=data,
            )
        )
    return tuple(blocks)


def image_blocks_from_payload(payload: object) -> tuple[ImageBlock, ...]:
    blocks: list[ImageBlock] = []
    if not isinstance(payload, list):
        return ()
    for item in payload:
        if not isinstance(item, dict):
            continue
        data = item.get("data")
        media_type = item.get("media_type")
        if not isinstance(data, str) or not data:
            continue
        blocks.append(
            ImageBlock(
                image_type="base64",
                media_type=str(media_type or "image/png"),
                data=data,
            )
        )
    return tuple(blocks)


class TerminalImageService:
    """Owns terminal image data for mounted transcript entries."""

    def __init__(
        self,
        *,
        support: TerminalGraphicsSupport,
        write: Optional[Callable[[str], None]] = None,
        refresh: Optional[Callable[[str], None]] = None,
        schedule: Optional[Callable[[Callable[[], None]], None]] = None,
        id_allocator: Callable[[set[int]], int] = allocate_image_id,
    ) -> None:
        self.support = support
        self._write = write
        self._refresh = refresh
        self._schedule = schedule or (lambda callback: callback())
        self._id_allocator = id_allocator
        self._records: OrderedDict[ImageKey, PreparedImage] = OrderedDict()
        self._tasks: dict[ImageKey, asyncio.Task[None]] = {}
        self._owners: dict[str, set[ImageKey]] = {}
        self._key_owners: dict[ImageKey, set[str]] = {}
        self._used_ids: set[int] = set()
        self._closed = False
        self._trim_scheduled = False

    @property
    def status(self) -> str:
        state = "enabled" if self.support.enabled else "disabled"
        return f"{state}: {self.support.reason}"

    def _key(
        self,
        block: ImageBlock,
        max_columns: int = MAX_GRID_COLUMNS,
        max_rows: int = MAX_GRID_ROWS,
    ) -> ImageKey:
        return _image_key(block, max_columns, max_rows)

    def image_id_for_block(self, block: ImageBlock) -> Optional[int]:
        if block.image_type != "base64" or not block.data:
            return None
        record = self._records.get(self._key(block))
        if record is None or not record.uploaded:
            return None
        return record.image_id

    def _attach_owner(self, owner_id: str, key: ImageKey) -> None:
        self._owners.setdefault(owner_id, set()).add(key)
        self._key_owners.setdefault(key, set()).add(owner_id)

    def release_owner(self, owner_id: str) -> None:
        keys = self._owners.pop(owner_id, set())
        for key in keys:
            owners = self._key_owners.get(key)
            if owners is not None:
                owners.discard(owner_id)
                if not owners:
                    self._key_owners.pop(key, None)
            record = self._records.get(key)
            if record is not None:
                record.owners.discard(owner_id)
            if not self._key_owners.get(key):
                task = self._tasks.get(key)
                if task is not None:
                    task.cancel()
        if keys:
            self._schedule_trim()

    def _schedule_trim(self) -> None:
        if self._trim_scheduled or self._closed:
            return
        self._trim_scheduled = True

        def trim() -> None:
            self._trim_scheduled = False
            if self._closed:
                return
            self._delete_unowned()

        try:
            self._schedule(trim)
        except Exception:
            self._trim_scheduled = False

    def _write_command(self, command: str) -> bool:
        if self._closed or self._write is None:
            return False
        try:
            self._write(command)
        except Exception:
            return False
        return True

    def _delete_image(self, record: PreparedImage) -> None:
        if record.image_id is not None and record.uploaded:
            self._write_command(encode_delete_image(record.image_id))
        record.uploaded = False

    def _delete_unowned(self) -> None:
        for record in list(self._records.values()):
            if record.uploaded and not record.owners:
                self._delete_image(record)

    def _uploaded_records(self) -> list[PreparedImage]:
        return [record for record in self._records.values() if record.uploaded]

    def _make_room(self) -> bool:
        uploaded = self._uploaded_records()
        count = len(uploaded)
        total_bytes = sum(record.byte_size for record in uploaded)
        if count < MAX_TERMINAL_IMAGES and total_bytes < MAX_TERMINAL_BYTES:
            return True
        for record in sorted(uploaded, key=lambda item: item.last_used):
            if record.owners:
                continue
            self._delete_image(record)
            uploaded = self._uploaded_records()
            total_bytes = sum(item.byte_size for item in uploaded)
            if len(uploaded) < MAX_TERMINAL_IMAGES and total_bytes < MAX_TERMINAL_BYTES:
                return True
        return (
            len(self._uploaded_records()) < MAX_TERMINAL_IMAGES
            and sum(item.byte_size for item in self._uploaded_records()) < MAX_TERMINAL_BYTES
        )

    def _upload_record(self, record: PreparedImage) -> bool:
        if not self.support.enabled or record.png is None or self._closed:
            return False
        if record.uploaded or record.upload_failed:
            return record.uploaded
        if not self._make_room():
            record.upload_failed = True
            return False
        if record.image_id is None:
            record.image_id = self._id_allocator(self._used_ids)
            self._used_ids.add(record.image_id)
        command = encode_kitty_upload(record.image_id, record.png, record.columns, record.rows)
        if not self._write_command(command):
            record.upload_failed = True
            return False
        record.uploaded = True
        record.upload_failed = False
        record.last_used = time.monotonic()
        return True

    def _notify(self, record: PreparedImage) -> None:
        if self._refresh is None:
            return
        for owner_id in list(self._key_owners.get(record.key, ())):
            try:
                self._refresh(owner_id)
            except Exception:
                continue

    def _native_group(self, record: PreparedImage) -> RenderableType:
        assert record.image_id is not None
        from rich.console import Group

        image = NativeImageRenderable(record.image_id, record.columns, record.rows)
        caption = Text(record.caption, style="dim", no_wrap=True, overflow="crop")
        return Group(image, caption)

    def _fallback(self, record: Optional[PreparedImage], media_type: str) -> RenderableType:
        if record is not None:
            return Text(record.ascii_preview)
        return Text(f"[Image — {media_type}]", style="dim")

    def render_block(
        self,
        owner_id: str,
        block: ImageBlock,
        *,
        max_columns: int = MAX_GRID_COLUMNS,
        max_rows: int = MAX_GRID_ROWS,
    ) -> RenderableType:
        if block.image_type != "base64" or not block.data:
            return Text(block.to_markdown(), style="dim")
        columns_limit, rows_limit = _grid_limits(max_columns, max_rows)
        key = self._key(block, columns_limit, rows_limit)
        self._attach_owner(owner_id, key)
        record = self._records.get(key)
        if record is not None:
            record.last_used = time.monotonic()
            record.owners.add(owner_id)
            if self.support.enabled and record.png is not None:
                if record.uploaded or (not record.upload_failed and self._upload_record(record)):
                    return self._native_group(record)
            return self._fallback(record, block.media_type)
        if key in self._tasks:
            return self._fallback(None, block.media_type)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            prepared = prepare_image_block(
                block,
                self.support.cell_width,
                self.support.cell_height,
                encode_native=self.support.enabled,
                max_columns=columns_limit,
                max_rows=rows_limit,
            )
            self._store_prepared(prepared)
            return self._fallback(prepared, block.media_type)
        task = loop.create_task(
            self._prepare(block, columns_limit, rows_limit),
            name="kolega-terminal-image",
        )
        self._tasks[key] = task
        task.add_done_callback(lambda done, image_key=key: self._task_done(image_key, done))
        return self._fallback(None, block.media_type)

    def _task_done(self, key: ImageKey, task: asyncio.Task[None]) -> None:
        if self._tasks.get(key) is task:
            self._tasks.pop(key, None)
        if task.cancelled():
            return
        try:
            task.exception()
        except Exception:
            pass

    async def _prepare(self, block: ImageBlock, max_columns: int, max_rows: int) -> None:
        key = self._key(block, max_columns, max_rows)
        try:
            prepared = await asyncio.to_thread(
                prepare_image_block,
                block,
                self.support.cell_width,
                self.support.cell_height,
                encode_native=self.support.enabled,
                max_columns=max_columns,
                max_rows=max_rows,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            prepared = PreparedImage(
                key=key,
                media_type=block.media_type,
                columns=1,
                rows=1,
                width=0,
                height=0,
                png=None,
                ascii_preview=f"[Image — {block.media_type} — could not render preview]",
            )
        if self._closed:
            return
        self._store_prepared(prepared)
        record = self._records.get(key)
        if record is None:
            return
        if self.support.enabled and record.png is not None and record.owners:
            self._upload_record(record)
        self._notify(record)

    def _store_prepared(self, prepared: PreparedImage) -> None:
        existing = self._records.get(prepared.key)
        if existing is not None:
            existing.png = prepared.png
            existing.columns = prepared.columns
            existing.rows = prepared.rows
            existing.width = prepared.width
            existing.height = prepared.height
            existing.ascii_preview = prepared.ascii_preview
            existing.last_used = time.monotonic()
            return
        prepared.owners.update(self._key_owners.get(prepared.key, set()))
        self._records[prepared.key] = prepared
        self._trim_cache()

    def _trim_cache(self) -> None:
        while (
            len(self._records) > MAX_CACHED_IMAGES
            or sum(record.byte_size for record in self._records.values()) > MAX_CACHED_BYTES
        ):
            victim = next(
                (record for record in self._records.values() if not record.owners and not record.uploaded),
                None,
            )
            if victim is None:
                return
            if victim.image_id is not None:
                self._used_ids.discard(victim.image_id)
            self._records.pop(victim.key, None)

    def refresh_uploads(self) -> None:
        if not self.support.enabled or self._closed:
            return
        for record in list(self._records.values()):
            if not record.owners or record.png is None:
                continue
            if record.uploaded and record.image_id is not None:
                if not self._write_command(
                    encode_kitty_upload(record.image_id, record.png, record.columns, record.rows)
                ):
                    record.uploaded = False
                    record.upload_failed = True
            else:
                record.upload_failed = False
                self._upload_record(record)
            self._notify(record)

    def suspend(self) -> None:
        if self._closed:
            return
        for record in list(self._records.values()):
            if record.uploaded:
                self._delete_image(record)

    def resume(self) -> None:
        if not self._closed:
            self.refresh_uploads()

    def close(self) -> None:
        if self._closed:
            return
        for task in list(self._tasks.values()):
            task.cancel()
        self._tasks.clear()
        for record in list(self._records.values()):
            if record.uploaded and record.image_id is not None and self._write is not None:
                try:
                    self._write(encode_delete_image(record.image_id))
                except Exception:
                    pass
                record.uploaded = False
        self._closed = True
        self._records.clear()
        self._owners.clear()
        self._key_owners.clear()
        self._used_ids.clear()

    async def aclose(self) -> None:
        tasks = list(self._tasks.values())
        self.close()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
