"""Full-screen expanded image preview modal."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.cells import cell_len
from rich.console import Group
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import Static

from kolega_code.llm.models import ImageBlock

from .terminal_graphics import MAX_PREVIEW_GRID_COLUMNS, MAX_PREVIEW_GRID_ROWS
from .terminal_images import NativeImageRenderable

if TYPE_CHECKING:
    from ..app import KolegaCodeApp

_HINT = "Esc or click outside to close"


def _renderable_extent(renderable: object) -> tuple[int, int]:
    if isinstance(renderable, Group):
        image = next((item for item in renderable._renderables if isinstance(item, NativeImageRenderable)), None)
        if image is not None:
            caption = next((item for item in renderable._renderables if isinstance(item, Text)), None)
            width = max(image.columns, cell_len(caption.plain) if caption is not None else 0)
            return width, image.rows + (1 if caption is not None else 0)
    if isinstance(renderable, Text):
        lines = renderable.plain.splitlines() or [""]
        return max(1, max(cell_len(line) for line in lines)), max(1, len(lines))
    return 32, 4


class ImagePreviewScreen(ModalScreen[None]):
    """Expanded view of a transcript image; Esc or a backdrop click closes it."""

    BINDINGS = [Binding("escape", "close", "Close", show=True, priority=True)]

    DEFAULT_CSS = """
    ImagePreviewScreen {
        align: center middle;
        background: $background 70%;
    }
    ImagePreviewScreen #image-preview-card {
        width: auto;
        height: auto;
        max-width: 100%;
        max-height: 100%;
        border: round $primary;
        padding: 1 2;
        background: $surface;
    }
    ImagePreviewScreen #image-preview-content {
        width: auto;
        height: auto;
    }
    ImagePreviewScreen #image-preview-hint {
        height: 1;
        color: $text-muted;
    }
    """

    def __init__(self, owner: "KolegaCodeApp", block: ImageBlock) -> None:
        super().__init__()
        self._owner = owner
        self._block = block
        self._owner_id = f"image-preview:{id(self)}"
        self._grid_key: tuple[int, int] | None = None

    @property
    def image_owner_id(self) -> str:
        return self._owner_id

    def compose(self) -> ComposeResult:
        with Vertical(id="image-preview-card"):
            yield Static("Loading image…", id="image-preview-content", markup=False)
            yield Static(_HINT, id="image-preview-hint", markup=False)

    def on_mount(self) -> None:
        self._owner._image_preview_screen = self
        self._render_image()

    def on_unmount(self) -> None:
        if self._owner._image_preview_screen is self:
            self._owner._image_preview_screen = None
        try:
            self._owner._terminal_images.release_owner(self._owner_id)
        except Exception:
            pass

    def on_resize(self, event: events.Resize) -> None:
        del event
        if self.is_attached:
            self._render_image()

    def _screen_size(self) -> tuple[int, int]:
        width = self.size.width or self.app.size.width or 80
        height = self.size.height or self.app.size.height or 24
        return width, height

    def _preview_limits(self) -> tuple[int, int]:
        width, height = self._screen_size()
        return (
            max(1, min(MAX_PREVIEW_GRID_COLUMNS, width - 8)),
            max(1, min(MAX_PREVIEW_GRID_ROWS, height - 9)),
        )

    def _fit_preview(self, content: Static, renderable: object) -> None:
        screen_width, screen_height = self._screen_size()
        content_width, content_height = _renderable_extent(renderable)
        max_width = max(1, screen_width - 8)
        max_height = max(1, screen_height - 8)
        display_width = min(max(content_width, cell_len(_HINT)), max_width)
        display_height = min(content_height, max_height)
        try:
            card = self.query_one("#image-preview-card", Vertical)
            hint = self.query_one("#image-preview-hint", Static)
        except NoMatches:
            return
        content.styles.width = display_width
        content.styles.height = display_height
        hint.styles.width = display_width
        hint.styles.height = 1
        card.styles.width = display_width + 6
        card.styles.height = display_height + 5

    def _render_image(self) -> None:
        limits = self._preview_limits()
        service = self._owner._terminal_images
        if self._grid_key != limits:
            if self._grid_key is not None:
                service.release_owner(self._owner_id)
            self._grid_key = limits
        renderable = service.render_block(
            self._owner_id,
            self._block,
            max_columns=limits[0],
            max_rows=limits[1],
        )
        try:
            content = self.query_one("#image-preview-content", Static)
        except NoMatches:
            return
        content.update(renderable)
        self._fit_preview(content, renderable)

    def refresh_image(self) -> None:
        if self.is_attached:
            self._render_image()

    def action_close(self) -> None:
        self.dismiss(None)

    def on_click(self, event: events.Click) -> None:
        try:
            widget, _ = self.get_widget_at(event.screen_x, event.screen_y)
        except Exception:
            return
        if widget is self:
            event.stop()
            self.dismiss(None)
