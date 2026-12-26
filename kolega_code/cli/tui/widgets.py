"""Reusable Textual widgets for the CLI TUI."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Optional, cast

from rich.cells import cell_len
from rich.markdown import Markdown as RichMarkdown
from rich.segment import Segment
from rich.style import Style
from rich.table import Table
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches
from textual.css.styles import RulesMap
from textual.geometry import Offset, Size, clamp
from textual.layout import DockArrangeResult
from textual.message import Message as TextualMessage
from textual.reactive import Reactive
from textual.scrollbar import ScrollBar
from textual.selection import Selection
from textual.strip import Strip
from textual.style import Style as VisualStyle
from textual.visual import RenderOptions, RichVisual
from textual.widget import Widget
from textual.widgets import Collapsible, OptionList, RichLog, Static, TextArea
from textual.widgets._collapsible import CollapsibleTitle
from textual.widgets.option_list import Option

from .. import theme as cli_theme
from ..file_index import IndexEntry
from ..prompt_history import PROMPT_HISTORY_MAX
from ..slash_commands import SlashCommandEntry
from .app_base import KolegaAppBase
from .state import ConversationEntry
from .task_list import TaskListMarkdown
from .terminal_graphics import sanitize_placeholder_text
from .tool_presentation import command_preview, entry_command, entry_paths, tool_title
from .transcript_scrollbar import TranscriptScrollBar

if TYPE_CHECKING:
    from kolega_code.llm.models import ImageBlock


class ImagePreviewRequested(TextualMessage):
    """Request the app to open an expanded preview for an image block."""

    def __init__(self, block: "ImageBlock") -> None:
        super().__init__()
        self.block = block


def _image_id_at_screen(widget: Widget, screen_x: int, screen_y: int) -> int | None:
    region = widget.content_region
    x = screen_x - region.x
    y = screen_y - region.y
    if x < 0 or y < 0 or x >= region.width or y >= region.height:
        return None
    try:
        strip = widget.render_line(y)
    except Exception:
        return None
    cell_x = 0
    for segment in strip:
        if segment.control:
            continue
        width = cell_len(segment.text)
        if cell_x <= x < cell_x + width:
            style = segment.style
            if style is None:
                return None
            image_id = style.meta.get("terminal_image_id")
            return image_id if isinstance(image_id, int) else None
        cell_x += width
    return None


def _image_block_at_screen(
    widget: Widget,
    images: Iterable["ImageBlock"],
    screen_x: int,
    screen_y: int,
) -> Optional["ImageBlock"]:
    image_id = _image_id_at_screen(widget, screen_x, screen_y)
    if image_id is None:
        return None
    service = getattr(getattr(widget, "app", None), "_terminal_images", None)
    lookup = getattr(service, "image_id_for_block", None)
    if not callable(lookup):
        return None
    for block in images:
        if lookup(block) == image_id:
            return block
    return None


def _release_entry_image_owner(widget: Widget) -> None:
    app = getattr(widget, "app", None)
    if app is None:
        return
    entry = getattr(widget, "entry", None)
    if entry is None:
        return
    try:
        current = app._entry_widgets.get(entry.entry_id)
    except Exception:
        current = None
    if current is not None and current is not widget:
        return
    service = getattr(app, "_terminal_images", None)
    if service is not None:
        service.release_owner(entry.entry_id)


class _CompletedReplyVisual(RichVisual):
    """Share the styled Markdown grid between layout and paint."""

    def __init__(self, widget: Widget, grid: Table) -> None:
        super().__init__(widget, grid)
        self._reply_widget = widget
        # One width/style per mounted reply; eviction drops the widget and its visual.
        self._layout: tuple[tuple[int, VisualStyle, Style | None], list[Strip]] | None = None

    def _lines(self, width: int, style: VisualStyle, options: RenderOptions) -> list[Strip]:
        widget = self._reply_widget
        key = (width, style, widget.link_style if widget.auto_links else None)
        if self._layout is None or self._layout[0] != key:
            self._layout = (key, super().render_strips(width, None, style, options))
        return self._layout[1]

    def get_height(self, rules: RulesMap, width: int) -> int:
        widget = self._reply_widget
        return len(self._lines(width, widget.visual_style, RenderOptions(widget._get_style, rules)))

    def render_strips(self, width: int, height: int | None, style: VisualStyle, options: RenderOptions) -> list[Strip]:
        lines = self._lines(width, style, options)
        return lines if height is None or height >= len(lines) else lines[:height]


class ConversationEntryWidget(Static):
    """Displays one ConversationEntry and is updated in place as the entry changes."""

    COMPONENT_CLASSES: ClassVar[set[str]] = {"conversation-entry--user"}

    def __init__(self, entry: ConversationEntry, format_entry: Callable[[ConversationEntry], Any]) -> None:
        super().__init__("", markup=False)
        self.entry = entry
        self._format_entry = format_entry
        self._kind_class = ""
        self._formatted: Any = None
        self._content_snapshot: tuple[object, ...] | None = None
        self.refresh_content()

    def refresh_content(self) -> None:
        # Join any streamed deltas into content once here (per flush) rather than on
        # every chunk, so growth stays O(n) instead of O(n^2) attribute concatenation.
        self.entry.materialize()

        kind_class = f"entry-{self.entry.kind}"
        if kind_class != self._kind_class:
            if self._kind_class:
                self.remove_class(self._kind_class)
            self.add_class(kind_class)
            self._kind_class = kind_class

        snapshot = self._entry_snapshot()
        if snapshot == self._content_snapshot and self._formatted is not None:
            return
        self._content_snapshot = snapshot
        self._formatted = self._format_entry(self.entry)
        if self.entry.kind == "assistant" and self.entry.complete and isinstance(self._formatted, Table):
            self.update(_CompletedReplyVisual(self, self._formatted))
        else:
            self.update(self._formatted)

    def _entry_snapshot(self) -> tuple[object, ...]:
        # Use content lengths, not the full strings: streaming only appends, so length
        # is a strictly-monotonic change signal and the comparison stays O(1) instead of
        # an O(n) string compare on every coalesced flush.
        return (
            self.entry.kind,
            len(self.entry.content),
            self.entry.complete,
            self.entry.tool_name,
            self.entry.tool_subject,
            repr(self.entry.tool_display),
            self.entry.tone,
            len(self.entry.full_content),
            repr(self.entry.edit_preview),
            tuple((block.media_type, len(block.data), id(block)) for block in self.entry.ui_images),
        )

    def refresh_images(self) -> None:
        self._content_snapshot = None
        self.refresh_content()

    def on_click(self, event: events.Click) -> None:
        if not self.entry.ui_images:
            return
        block = _image_block_at_screen(self, self.entry.ui_images, event.screen_x, event.screen_y)
        if block is not None:
            event.stop()
            self.post_message(ImagePreviewRequested(block))

    def on_unmount(self) -> None:
        _release_entry_image_owner(self)

    def render_line(self, y: int) -> Strip:
        strip = super().render_line(y)
        if self.entry.kind == "user":
            # Tint content only: padding stays on the transcript surface, and the
            # existing gap remains inside the widget for mouse-selection hit tests.
            background = self.get_component_rich_style("conversation-entry--user").bgcolor
            strip = strip.adjust_cell_length(self.size.width)
            strip = Strip(
                Segment.apply_style(strip, post_style=Style.from_color(bgcolor=background)),
                strip.cell_length,
            )
        strip = _with_selection_style(strip, self.text_selection, y, self.selection_style)
        return _with_selection_offsets(strip, y)

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        # Extract from the rendered lines so coordinates match what is on screen,
        # regardless of whether the entry is plain markup or a rich renderable.
        height = self.size.height
        if height <= 0:
            return None
        lines = [super(ConversationEntryWidget, self).render_line(y).text.rstrip() for y in range(height)]
        text = "\n".join(lines)
        if not text.strip():
            return None
        return sanitize_placeholder_text(selection.extract(text)), "\n"


def _with_selection_offsets(strip: Strip, y: int) -> Strip:
    """Tag rendered segments so Textual can map mouse positions to text offsets."""
    source_x = 0
    selectable_segments: list[Segment] = []
    for segment in strip:
        if segment.control:
            selectable_segments.append(segment)
            continue
        offset_style = Style.from_meta({"offset": (source_x, y)})
        style = segment.style + offset_style if segment.style is not None else offset_style
        selectable_segments.append(Segment(segment.text, style, segment.control))
        source_x += len(segment.text)
    return Strip(selectable_segments, strip.cell_length)


def _with_selection_style(strip: Strip, selection: Selection | None, y: int, selection_style: Style) -> Strip:
    """Apply the screen selection highlight to Rich renderables that Textual can't style natively.

    Only the selection *background* is applied; each segment keeps its own foreground
    color. The default ``$screen-selection-foreground`` is ``"transparent"``, so adding
    the full selection style would override every segment's foreground and render the
    selected glyphs invisible. Applying the background alone keeps selected text readable
    across every theme while preserving per-role colors (user/agent/code).
    """
    if selection is None:
        return strip

    span = selection.get_span(y)
    if span is None:
        return strip

    start, end = span
    line_length = sum(len(segment.text) for segment in strip if not segment.control)
    if end == -1:
        end = line_length
    start = max(0, min(start, line_length))
    end = max(start, min(end, line_length))
    if start == end:
        return strip

    # Background only: Style.from_color(bgcolor=None) is an empty style, so a missing
    # selection background degrades to "no highlight" rather than blanking the text.
    selection_background = Style.from_color(bgcolor=selection_style.bgcolor)

    selected_segments: list[Segment] = []
    source_x = 0
    for segment in strip:
        if segment.control:
            selected_segments.append(segment)
            continue

        text = segment.text
        segment_start = source_x
        segment_end = source_x + len(text)
        source_x = segment_end

        if segment_end <= start or segment_start >= end:
            selected_segments.append(segment)
            continue

        before_end = max(0, start - segment_start)
        selected_start = before_end
        selected_end = min(len(text), end - segment_start)

        if before_end:
            selected_segments.append(Segment(text[:before_end], segment.style, segment.control))

        selected_text = text[selected_start:selected_end]
        if selected_text:
            style = segment.style + selection_background if segment.style is not None else selection_background
            selected_segments.append(Segment(selected_text, style, segment.control))

        if selected_end < len(text):
            selected_segments.append(Segment(text[selected_end:], segment.style, segment.control))

    return Strip(selected_segments, strip.cell_length)


class PlanningMarkdown(Static):
    """Single-widget Markdown renderer for the Planning sidebar.

    Textual's ``Markdown`` widget parses a document into many child widgets. That is
    useful for rich document navigation, but expensive for the sidebar's long,
    read-only plan/task-list reference. This widget keeps the public ``source``
    property expected by tests and callers while rendering the document as one Rich
    renderable and skipping identical updates entirely.
    """

    COMPONENT_CLASSES: ClassVar[set[str]] = {"task-list--pending", "task-list--completed"}
    DEFAULT_CSS = """
    PlanningMarkdown .task-list--pending {
        color: $accent;
        text-style: bold;
    }
    PlanningMarkdown .task-list--completed {
        color: $text-muted;
    }
    """

    def __init__(
        self,
        markdown: str = "",
        *,
        empty_source: str | None = None,
        task_list: bool = False,
        **kwargs,
    ) -> None:
        classes = kwargs.pop("classes", None)
        combined_classes = "planning-markdown" if not classes else f"planning-markdown {classes}"
        self.source = ""
        self._empty_sources = {empty_source} if empty_source is not None else set()
        self._task_list = task_list
        super().__init__("", markup=False, classes=combined_classes, **kwargs)
        self.update(markdown)

    def update(self, markdown: str = "", *, layout: bool = True, force: bool = False) -> None:
        """Render ``markdown`` unless it is unchanged.

        Args:
            markdown: New source text for the sidebar section.
            layout: Passed through to ``Static.update`` when content changes.
            force: Re-render even if the source text is unchanged.
        """
        if not force and markdown == self.source:
            return
        self.source = markdown
        renderable: object
        if markdown in self._empty_sources or not markdown.strip():
            renderable = Text(markdown)
        elif self._task_list:
            renderable = TaskListMarkdown(markdown, code_theme=cli_theme.markdown_code_theme())
        else:
            renderable = RichMarkdown(markdown, code_theme=cli_theme.markdown_code_theme())
        super().update(renderable, layout=layout)

    def render_line(self, y: int) -> Strip:
        strip = super().render_line(y)
        if self._task_list:
            pending = self.get_component_rich_style("task-list--pending")
            completed = self.get_component_rich_style("task-list--completed")
            segments: list[Segment] = []
            for segment in strip:
                style = segment.style
                if style is not None and "task_checked" in style.meta:
                    marker = bool(style.meta.get("task_marker"))
                    if style.meta["task_checked"]:
                        style += completed + Style(bold=False, strike=not marker)
                    elif marker:
                        style += pending
                segments.append(Segment(segment.text, style, segment.control))
            strip = Strip(segments, strip.cell_length)
        strip = _with_selection_style(strip, self.text_selection, y, self.selection_style)
        return _with_selection_offsets(strip, y)

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        lines = [super(PlanningMarkdown, self).render_line(y).text.rstrip() for y in range(self.size.height)]
        text = "\n".join(lines)
        return (selection.extract(text), "\n") if text.strip() else None


class SelectableCollapsibleTitle(CollapsibleTitle):
    """Collapsible title that still participates in Textual text selection."""

    ALLOW_SELECT = True

    def render_line(self, y: int) -> Strip:
        return _with_selection_offsets(super().render_line(y), y)


class SelectableCollapsible(Collapsible):
    """Collapsible with a selectable Rich-markup title."""

    class Contents(Collapsible.Contents):
        """Selectable padding/content wrapper so drags can start in the expanded tool indent."""

        ALLOW_SELECT = True

        def render_line(self, y: int) -> Strip:
            return _with_selection_offsets(super().render_line(y), y)

        def get_selection(self, selection: Selection) -> tuple[str, str] | None:
            return "", ""

    def __init__(
        self,
        *children,
        title: str = "Toggle",
        collapsed: bool = True,
        collapsed_symbol: str = "▶",
        expanded_symbol: str = "▼",
        **kwargs,
    ) -> None:
        super().__init__(
            *children,
            # Rich and Textual markup have different escaping rules. Do not let
            # the base constructor parse our Rich-generated title as Textual.
            title="",
            collapsed=collapsed,
            collapsed_symbol=collapsed_symbol,
            expanded_symbol=expanded_symbol,
            **kwargs,
        )
        self._title = SelectableCollapsibleTitle(
            label=Content.from_rich_text(Text.from_markup(title, emoji=False)),
            collapsed_symbol=collapsed_symbol,
            expanded_symbol=expanded_symbol,
            collapsed=collapsed,
        )
        self.title = title

    def _watch_title(self, title: str) -> None:
        self._title.label = Content.from_rich_text(Text.from_markup(title, emoji=False))

    def _watch_collapsed(self, collapsed: bool) -> None:
        # Textual schedules scroll_visible for programmatic changes too, which
        # pulls the transcript back when restored or remounted disclosures expand.
        self._update_collapsed(collapsed)
        self.post_message(self.Collapsed(self) if collapsed else self.Expanded(self))

    def _ancestor_scroll_offsets(self) -> tuple[tuple[int, Offset], ...]:
        offsets = []
        node = self.parent
        while isinstance(node, Widget):
            offsets.append((id(node), node.scroll_offset))
            node = node.parent
        return tuple(offsets)

    def _on_collapsible_title_toggle(self, event: CollapsibleTitle.Toggle) -> None:
        event.prevent_default()
        offsets = self._ancestor_scroll_offsets()
        super()._on_collapsible_title_toggle(event)

        def scroll_if_unchanged() -> None:
            if self.is_attached and self._ancestor_scroll_offsets() == offsets:
                self.scroll_visible()

        self.call_after_refresh(scroll_if_unchanged)

    def compose(self) -> ComposeResult:
        yield self._title
        with self.Contents():
            yield from self._contents_list


class ToolEntryWidget(Vertical):
    """Tool entry rendered as a collapsed-by-default Collapsible with the full output inside."""

    def __init__(
        self,
        entry: ConversationEntry,
        title_factory: Callable[[ConversationEntry], str],
        preview_factory: Optional[Callable[[ConversationEntry], Any]] = None,
        *,
        title_for_width: Optional[Callable[[ConversationEntry, int], str]] = None,
        preview_for_width: Optional[Callable[[ConversationEntry, int], Any]] = None,
    ) -> None:
        if entry.kind in {"tool_call", "tool_result", "tool_error"}:
            classes: Optional[str] = "agent-activity"
        elif entry.kind == "thinking":
            classes = "agent-activity thinking-entry"
        else:
            classes = None
        super().__init__(classes=classes)
        self.entry = entry
        self._title_factory = title_factory
        self._title_for_width = title_for_width
        self._preview_for_width = preview_for_width
        self._preview_factory = preview_factory
        self._collapsible: Optional[Collapsible] = None
        self._body: Optional[Static] = None
        self._preview: Optional[Static] = None
        self._command_preview: Optional[Static] = None
        self._tool_details: Optional[Static] = None
        self._details_text: str = ""
        self._details_rendered: str | None = None
        self._command_key: tuple[str, int, bool] | None = None
        self._title_width: int | None = None
        self._title = ""
        self._body_content: str | None = None
        self._body_len = 0
        self._preview_key = ""
        self._preview_visible = False
        self.start_expanded = False

    @property
    def is_expanded(self) -> bool:
        return not self._collapsible.collapsed if self._collapsible is not None else self.start_expanded

    def compose(self) -> ComposeResult:
        contents: list[Widget] = []
        if self.start_expanded:
            self.entry.materialize()
            contents.append(self._make_body(self.entry.full_content or self.entry.content))
        self._collapsible = SelectableCollapsible(
            *contents,
            title=self._title_factory(self.entry),
            collapsed=not self.start_expanded,
        )
        yield self._collapsible

    def on_mount(self) -> None:
        self.refresh_content()

    def on_unmount(self) -> None:
        _release_entry_image_owner(self)

    def on_click(self, event: events.Click) -> None:
        if not self.entry.ui_images:
            return
        preview = self._preview
        if preview is None or not preview.display or not preview.is_attached:
            return
        block = _image_block_at_screen(preview, self.entry.ui_images, event.screen_x, event.screen_y)
        if block is not None:
            event.stop()
            self.post_message(ImagePreviewRequested(block))

    def refresh_images(self) -> None:
        self._preview_key = ""
        self.refresh_content()

    def on_resize(self, event: events.Resize) -> None:
        self.refresh_content()

    def _refresh_title(self) -> None:
        if self._collapsible is None or self._pruning or self._collapsible._pruning:
            return
        if self._title_for_width is not None and self.content_size.width:
            titles = self._collapsible.query(CollapsibleTitle)
            if not titles:
                # compose() builds the disclosure before Textual mounts its title.
                return
            title_widget = titles.first()
            # Use the parent's available width, not the auto-sized title's current
            # width: the latter would prevent a shortened title growing on resize.
            symbols = max(cell_len(title_widget.collapsed_symbol), cell_len(title_widget.expanded_symbol)) + 1
            width = max(
                0,
                self.content_size.width
                - self._collapsible.styles.gutter.width
                - title_widget.styles.gutter.width
                - symbols,
            )
            self._title_width = width
            title = self._title_for_width(self.entry, width)
        else:
            title = self._title_factory(self.entry)
        if title != self._title:
            self._collapsible.title = title
            self._title = title

    def on_collapsible_expanded(self, event: Collapsible.Expanded) -> None:
        self.refresh_content()

    def _make_body(self, content: str) -> Static:
        body = self._body = Static(content, markup=False, classes="tool-body")
        if self.entry.kind == "thinking":
            self._body_len = len(content)
        else:
            self._body_content = content
        return body

    def refresh_content(self) -> None:
        if self._collapsible is None or self._pruning or self._collapsible._pruning:
            return

        # Thinking entries stream through stream_parts; fold pending deltas into
        # content once per flush (no-op for tool entries, which never stream here).
        self.entry.materialize()

        self._refresh_title()
        self._refresh_details()

        if not self._collapsible.collapsed:
            body_content = self.entry.full_content or self.entry.content
            if self._body is None:
                contents = self._collapsible.query_one(SelectableCollapsible.Contents)
                contents.mount(self._make_body(body_content))
            elif self.entry.kind == "thinking":
                # Thinking only appends, so length catches changes without comparing the whole stream.
                if len(body_content) != self._body_len:
                    self._body.update(body_content)
                    self._body_len = len(body_content)
            elif body_content != self._body_content:
                self._body.update(body_content)
                self._body_content = body_content

        width = max(0, self.content_size.width - (4 if self.has_class("agent-activity") else 2))
        image_key = tuple((block.media_type, len(block.data), id(block)) for block in self.entry.ui_images)
        preview_key = repr((self.entry.edit_preview, self.entry.tool_display, width, image_key))
        if preview_key == self._preview_key:
            return
        self._preview_key = preview_key
        renderable = (
            self._preview_for_width(self.entry, width)
            if self._preview_for_width
            else self._preview_factory(self.entry)
            if self._preview_factory
            else None
        )
        if renderable is not None:
            if self._preview is None:
                self._preview = Static(renderable, markup=False, classes="tool-preview")
                contents = self._collapsible.query_one(SelectableCollapsible.Contents)
                self._collapsible.mount(self._preview, before=contents)
                self._preview_visible = True
            else:
                self._preview.update(renderable)
                if not self._preview_visible:
                    self._preview.display = True
                    self._preview_visible = True
                    self._preview.refresh(layout=True)
        elif self._preview is not None and self._preview_visible:
            self._preview.update("")
            self._preview.display = False
            self._preview_visible = False
            self._preview.refresh(layout=True)

    def _refresh_details(self) -> None:
        """Expanded literal details are separate from the untouched tool result."""
        if self._collapsible is None:
            return
        command = entry_command(self.entry)
        paths = entry_paths(self.entry)
        if not command and not paths and self._tool_details is None and self._command_preview is None:
            self._details_text = ""
            return
        separate = bool(command) and tool_title(self.entry, self._title_width)[1]
        width = max(0, self.content_size.width - (4 if self.has_class("agent-activity") else 2))
        title = Text.from_markup(self._title).plain
        # Do not repeat a complete short path/command already visible above.
        # Multi-file diff labels reserve room for their existing +/- counts.
        clipped_paths = (
            paths[0] not in title if len(paths) == 1 else any(cell_len(path) > max(0, width - 16) for path in paths)
        )
        details = command if separate else "\n".join(paths) if clipped_paths else ""
        self._details_text = details
        if details and not self._collapsible.collapsed:
            if self._tool_details is None:
                self._tool_details = Static(Content(details), markup=False, classes="tool-details")
                self._details_rendered = details
                contents = self._collapsible.query_one(SelectableCollapsible.Contents)
                contents.mount(self._tool_details, before=self._body)
            else:
                if details != self._details_rendered:
                    self._tool_details.update(Content(details))
                    self._details_rendered = details
                self._tool_details.display = True
        elif self._tool_details is not None:
            self._tool_details.display = False
        # Expansion replaces the clipped command with the complete safe command.
        visible = separate and self._collapsible.collapsed
        key = (command, width, visible)
        if key != self._command_key:
            self._command_key = key
            if visible:
                preview_content = Content.from_rich_text(command_preview(command, width))
                if self._command_preview is None:
                    self._command_preview = Static(preview_content, markup=False, classes="tool-command-preview")
                    before = self._preview or self._collapsible.query_one(SelectableCollapsible.Contents)
                    self._collapsible.mount(self._command_preview, before=before)
                else:
                    self._command_preview.display = True
                    self._command_preview.update(preview_content)
            elif self._command_preview is not None:
                self._command_preview.display = False

    def on_collapsible_collapsed(self, event: Collapsible.Collapsed) -> None:
        self._refresh_details()


_EXPAND_COMPENSATION_RETRIES = 3


class ScrollbackWindow:
    """Mounts a contiguous slice of an append-mostly list.

    Chat slides both edges while browsing; the inspector still expands a suffix.
    """

    def __init__(
        self,
        view: VerticalScroll,
        make_widget: Callable[[ConversationEntry], ConversationEntryWidget | ToolEntryWidget],
        *,
        max_mounted: int,
        trim_chunk: int,
        expand_chunk: int,
    ) -> None:
        self._view = view
        self._make_widget = make_widget
        self.max_mounted = max_mounted
        self.trim_chunk = trim_chunk
        self.expand_chunk = expand_chunk
        self.widgets: dict[str, ConversationEntryWidget | ToolEntryWidget] = {}
        self.mounted_start = 0
        self._expand_pending = False
        self._expanded_ids: set[str] = set()

    @property
    def mounted_end(self) -> int:
        return self.mounted_start + len(self.widgets)

    # ---- incremental maintenance --------------------------------------------

    @property
    def _can_render(self) -> bool:
        # is_attached remains true during Textual's child-first DOM teardown.
        # _pruning is set on the entire subtree before any child can disappear.
        return self._view.is_attached and not self._view._pruning

    def sync(self, entries: list[ConversationEntry], dirty_ids: set[str], *, follow_bottom: bool) -> None:
        """Refresh dirty widgets, mount appended entries, trim while following.

        Consumes ``dirty_ids`` (clears the caller's set). Falls back to a full
        rebuild when the mounted span no longer aligns with the entries list or
        when the unmounted tail grew implausibly large (defensive burst guard).
        """
        if not self._can_render:
            dirty_ids.clear()
            return
        unmounted_tail = len(entries) - self.mounted_end
        if not self._mounted_span_matches(entries):
            self.rebuild(entries)
            dirty_ids.clear()
            return
        if isinstance(self._view, ConversationView) and not follow_bottom:
            self._view.has_newer_entries = unmounted_tail > 0
            if unmounted_tail and self._view.show_vertical_scrollbar:
                self._view.vertical_scrollbar.refresh()
            self.refresh_dirty(dirty_ids)
            return
        if unmounted_tail > self.max_mounted:
            self.rebuild(entries)
            dirty_ids.clear()
            return
        self.refresh_dirty(dirty_ids)
        if unmounted_tail > 0:
            self._mount_entries(entries[len(entries) - unmounted_tail :])
        if follow_bottom:
            self._trim_above()
        if isinstance(self._view, ConversationView):
            self._view.has_newer_entries = False

    def rebuild(self, entries: list[ConversationEntry]) -> None:
        """Re-mount only the trailing window of ``entries`` (restore, reset, structural edits)."""
        if isinstance(self._view, ConversationView):
            self._view.invalidate_transcript_layout()
        self._mount_tail(entries)

    def _mount_tail(self, entries: list[ConversationEntry]) -> None:
        if not self._can_render:
            return
        if isinstance(self._view, ConversationView):
            self._view.cancel_navigation()
            self._view.has_newer_entries = False
            self._remember_disclosures(self.widgets.values())
            if self._expanded_ids:
                self._expanded_ids.intersection_update(entry.entry_id for entry in entries)
        self._view.remove_children()
        self.widgets = {}
        self.mounted_start = max(0, len(entries) - self.max_mounted)
        self._mount_entries(entries[self.mounted_start :])

    def show_tail(self, entries: list[ConversationEntry]) -> None:
        if not self._can_render:
            return
        if not self._mounted_span_matches(entries):
            self.rebuild(entries)
        elif self.mounted_end != len(entries):
            self._mount_tail(entries)
        else:
            self._trim_above(force=True)

    def refresh_dirty(self, dirty_ids: set[str]) -> None:
        """Re-render mounted widgets for ``dirty_ids`` (skipping unmounted) and consume the set."""
        if not self._can_render:
            dirty_ids.clear()
            return
        for entry_id in dirty_ids:
            widget = self.widgets.get(entry_id)
            if widget is not None:
                widget.refresh_content()
        dirty_ids.clear()

    # ---- history expansion ---------------------------------------------------

    def expand_up(self, entries: list[ConversationEntry]) -> bool:
        """Mount the previous ``expand_chunk`` entries above the window, keeping position.

        Chat compensates during layout so it never paints an unanchored frame.
        The inspector retains its deferred height compensation.
        Returns False when already fully expanded or an expansion is in flight.
        """
        view = self._view
        if isinstance(view, ConversationView):
            return self._page_chat(view, entries, older=True)
        if self._expand_pending or self.mounted_start <= 0 or not self.widgets or not self._can_render:
            return False
        new_start = max(0, self.mounted_start - self.expand_chunk)
        chunk = entries[new_start : self.mounted_start]
        if not chunk:
            return False
        first_widget = next(iter(self.widgets.values()))
        new_widgets: dict[str, ConversationEntryWidget | ToolEntryWidget] = {}
        for entry in chunk:
            new_widgets[entry.entry_id] = self._make_widget(entry)
        old_virtual_height = view.virtual_size.height
        old_widgets = self.widgets
        old_start = self.mounted_start
        self._expand_pending = True
        self.mounted_start = new_start
        self.widgets = {**new_widgets, **old_widgets}
        try:
            view.mount(*new_widgets.values(), before=first_widget)
        except Exception:
            # Mount failed (e.g. view mid-teardown): roll back to the pre-expand
            # state so a later attempt can retry cleanly.
            self.widgets = old_widgets
            self.mounted_start = old_start
            self._expand_pending = False
            return False
        self._schedule_expand_compensation(old_virtual_height)
        return True

    def expand_down(self, entries: list[ConversationEntry]) -> bool:
        view = self._view
        return isinstance(view, ConversationView) and self._page_chat(view, entries, older=False)

    def _page_chat(self, view: ConversationView, entries: list[ConversationEntry], *, older: bool) -> bool:
        if not self.widgets or not self._can_render or view._scrollback_anchor is not None:
            return False
        start, end = self.mounted_start, self.mounted_end
        cap = max(cli_theme.TRANSCRIPT_WINDOW_BROWSE_MAX, 2 * view.content_region.height + self.expand_chunk)
        # A fling may already span several pages. Size the refill from the
        # outstanding destination, but only consume lines actually measured.
        mean_height = max(1, view.virtual_size.height / len(self.widgets))
        count = max(self.expand_chunk, min(cap // 2, int(abs(view.wheel_offset) / mean_height)))
        if older:
            chunk = entries[max(0, start - count) : start]
        else:
            chunk = entries[end : end + count]
        if not chunk or not self._mounted_span_matches(entries):
            return False

        excess = max(0, len(self.widgets) + len(chunk) - cap)
        ids = list(self.widgets)
        dropped = ids[len(ids) - excess :] if older else ids[:excess]
        kept = ids[: len(ids) - excess] if older else ids[excess:]
        anchor = next(
            (self.widgets[key] for key in kept if self.widgets[key].virtual_region.bottom > view.scroll_y),
            self.widgets[kept[0]],
        )
        added = {entry.entry_id: self._build_widget(entry) for entry in chunk}
        removed = tuple(self.widgets[key] for key in dropped)
        with view.app.batch_update():
            view._scrollback_anchor = _ScrollbackAnchor(anchor, anchor.virtual_region.y, tuple(added.values()), removed)
            try:
                view.mount(*added.values(), before=self.widgets[ids[0]] if older else None)
            except Exception:
                view._scrollback_anchor = None
                return False
            self._remember_disclosures(removed)
            if removed:
                view.remove_children(removed)
            retained = {key: self.widgets[key] for key in kept}
            self.widgets = {**added, **retained} if older else {**retained, **added}
            self.mounted_start = start - len(chunk) if older else start + excess
            view.has_newer_entries = self.mounted_end < len(entries)
            view.set_auto_follow(False)
            view.anchor(False)
        return True

    def seek(self, view: ConversationView, entries: list[ConversationEntry], fraction: float) -> None:
        if not entries or not self._can_render:
            return
        point = fraction * len(entries)
        index = min(int(point), len(entries) - 1)
        height = max(1, view.content_region.height)
        needs_older = self.mounted_start > 0 and index - self.mounted_start < height
        needs_newer = self.mounted_end < len(entries) and self.mounted_end - index <= height
        if needs_older or needs_newer:
            count = max(2 * height + self.expand_chunk, min(self.max_mounted, 4 * height))
            start = max(0, min(len(entries) - count, index - count // 2))
            wanted = entries[start : start + count]
            old = self.widgets
            keep_ids = {entry.entry_id for entry in wanted}
            removed = tuple(widget for key, widget in old.items() if key not in keep_ids)
            self._remember_disclosures(removed)
            new = {entry.entry_id: old.get(entry.entry_id) or self._build_widget(entry) for entry in wanted}
            retained = next((widget for key, widget in new.items() if key in old), None)
            before = []
            after = []
            for i, entry in enumerate(wanted, start):
                if entry.entry_id not in old:
                    (before if i < self.mounted_start else after).append(new[entry.entry_id])
            with view.app.batch_update():
                if before:
                    view.mount(*before, before=retained)
                if after:
                    view.mount(*after)
                if removed:
                    view.remove_children(removed)
                self.widgets = new
                self.mounted_start = start
                view.has_newer_entries = self.mounted_end < len(entries)
        widget = self.widgets[entries[index].entry_id]
        view.set_auto_follow(False)
        view.anchor(False)
        view._scrollback_anchor = _ScrollbackAnchor(widget, 0, (widget,), (), (point - index, fraction))
        view.refresh(layout=True)

    def _schedule_expand_compensation(self, old_virtual_height: int) -> None:
        view = self._view

        def compensate(attempt: int = 0) -> None:
            try:
                if not self._can_render:
                    self._expand_pending = False
                    return
                added = view.virtual_size.height - old_virtual_height
                if added > 0:
                    view.scroll_to(y=view.scroll_y + added, animate=False)
                    self._expand_pending = False
                    return
                # The refresh callback can run on an idle pass before layout has
                # published the newly mounted rows, so growth reads as zero.
                # Retry after the next refresh: skipping the compensating scroll
                # would leave the viewport on the top row, where scrolling up
                # again is a no-op and no further expansion can be triggered.
                if attempt < _EXPAND_COMPENSATION_RETRIES and view.call_after_refresh(partial(compensate, attempt + 1)):
                    return
            except Exception:
                pass
            self._expand_pending = False

        try:
            if not view.call_after_refresh(compensate):
                self._expand_pending = False
        except Exception:
            self._expand_pending = False

    # ---- internals -------------------------------------------------------------

    def _mounted_span_matches(self, entries: list[ConversationEntry]) -> bool:
        """Mounted ids still align with ``entries[mounted_start : mounted_start + len(widgets)]``."""
        end = self.mounted_end
        if end > len(entries):
            return False
        return all(
            entry.entry_id == widget_id for entry, widget_id in zip(entries[self.mounted_start : end], self.widgets)
        )

    def matches_layout(self, arrangement: DockArrangeResult) -> bool:
        rows = arrangement.placements
        return len(rows) == len(self.widgets) and all(p.widget is w for p, w in zip(rows, self.widgets.values()))

    def _build_widget(self, entry: ConversationEntry) -> ConversationEntryWidget | ToolEntryWidget:
        widget = self._make_widget(entry)
        if isinstance(widget, ToolEntryWidget):
            widget.start_expanded = entry.entry_id in self._expanded_ids
        return widget

    def _remember_disclosures(self, widgets: Iterable[ConversationEntryWidget | ToolEntryWidget]) -> None:
        for widget in widgets:
            if isinstance(widget, ToolEntryWidget):
                if widget.is_expanded:
                    self._expanded_ids.add(widget.entry.entry_id)
                else:
                    self._expanded_ids.discard(widget.entry.entry_id)

    def _mount_entries(self, new_entries: list[ConversationEntry]) -> None:
        if not new_entries:
            return
        widgets = []
        for entry in new_entries:
            widget = self._build_widget(entry)
            self.widgets[entry.entry_id] = widget
            widgets.append(widget)
        self._view.mount(*widgets)

    def _trim_above(self, *, force: bool = False) -> None:
        """Remove the oldest entries once the window reaches max + trim_chunk (back to max)."""
        excess = len(self.widgets) - self.max_mounted
        if excess <= 0 or (not force and excess < self.trim_chunk):
            return
        oldest_ids = list(self.widgets)[:excess]
        oldest_widgets = [self.widgets.pop(entry_id) for entry_id in oldest_ids]
        self.mounted_start += excess
        if isinstance(self._view, ConversationView):
            self._remember_disclosures(oldest_widgets)
        self._view.remove_children(oldest_widgets)


@dataclass
class _ScrollbackAnchor:
    widget: Widget
    virtual_y: int
    new_widgets: tuple[Widget, ...]
    removed_widgets: tuple[Widget, ...]
    seek_alignment: tuple[float, float] | None = None


@dataclass(slots=True)
class _TranscriptLayout:
    start: int
    size: Size
    arrangement: DockArrangeResult


class ConversationView(VerticalScroll):
    """Scrollable list of per-entry widgets, anchored to the bottom while streaming."""

    bottom_tolerance = 1

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.auto_follow_bottom = True
        self.has_newer_entries = False
        self._scrollback_anchor: _ScrollbackAnchor | None = None
        self.wheel_offset: float = 0
        self._pending_seek: float | None = None
        self._laid_out_span: _TranscriptLayout | None = None
        self._thumb_estimate: tuple[tuple[int, int, Size, Size], int] | None = None

    @property
    def vertical_scrollbar(self) -> ScrollBar:
        if self._vertical_scrollbar is None:
            bar = TranscriptScrollBar(vertical=True, name="vertical", thickness=self.scrollbar_size_vertical)
            self._vertical_scrollbar = bar
            bar.display = False
            self.app._start_widget(self, bar)
        return self._vertical_scrollbar

    def transcript_scroll_metrics(self) -> tuple[float, float, float]:
        app = cast(KolegaAppBase, self.app)
        span = self._laid_out_span
        height = self.scrollable_content_region.height
        if span is None or not span.arrangement.placements:
            return self.scroll_y, self.virtual_size.height, height
        start = span.start
        rows = span.arrangement.placements
        total = len(app.conversation_entries)
        if start == 0 and len(rows) == total:
            return self.scroll_y, self.virtual_size.height, height

        def entry_at(y: float) -> float:
            i = max(0, bisect_right(rows, y, key=lambda p: p.region.y) - 1)
            region = rows[i].region
            return start + i + clamp((y - region.y) / max(1, region.height), 0, 1)

        top = entry_at(self.scroll_y)
        return top, total, entry_at(self.scroll_y + height) - top

    def invalidate_transcript_layout(self) -> None:
        self._laid_out_span = None
        self._thumb_estimate = None

    def transcript_thumb_rows(self, track_rows: int) -> int:
        app = cast(KolegaAppBase, self.app)
        entries = app.conversation_entries
        viewport = self.scrollable_content_region.size
        # The Jump bar borrows a row from the transcript; together they don't resize.
        parent = self.parent
        try:
            jump_height = parent.get_child_by_id("jump_to_bottom").region.height if isinstance(parent, Widget) else 0
        except NoMatches:
            jump_height = 0
        key = (id(entries), len(entries), app.size, Size(viewport.width, viewport.height + jump_height))
        cached = self._thumb_estimate
        if track_rows < 2:
            return 0
        if cached is not None and cached[0] == key:
            return min(track_rows - 1, cached[1])

        span = self._laid_out_span
        window = app._transcript_window
        if (
            span is None
            or window is None
            or not window.widgets
            or span.size != viewport
            or span.start != window.mounted_start
            or track_rows != viewport.height
            or not window.matches_layout(span.arrangement)
            or not window._mounted_span_matches(entries)
        ):
            return 0
        measured = span.arrangement.total_region.bottom
        if measured <= 0:
            return 0
        document_height = measured * len(entries) / len(window.widgets)
        thumb = max(1, min(track_rows - 1, round(track_rows * viewport.height / document_height)))
        self._thumb_estimate = key, thumb
        return thumb

    def seek_transcript(self, fraction: float) -> None:
        if self._pending_seek is None:
            self.call_after_refresh(self._apply_seek)
        self._pending_seek = clamp(fraction, 0, 1)
        self.wheel_offset = 0

    def _apply_seek(self) -> None:
        fraction, self._pending_seek = self._pending_seek, None
        if fraction is None or self._pruning or not self.is_attached:
            return
        app = cast(KolegaAppBase, self.app)
        window = app._transcript_window
        if window is None or app._modal_cover_active:
            return
        if fraction == 1:
            app._restore_transcript_tail()
        elif self._scrollback_anchor is None and len(window.widgets) == len(app.conversation_entries):
            self.scroll_to(y=round(fraction * self.max_scroll_y), animate=False, immediate=True)
        else:
            window.seek(self, app.conversation_entries, fraction)
            app._update_jump_button()

    def cancel_navigation(self) -> None:
        self._scrollback_anchor = None
        self._pending_seek = None
        self.wheel_offset = 0

    def is_at_bottom(self) -> bool:
        """Return whether the current scroll position is effectively at the end."""
        return (
            not self.has_newer_entries
            and self._scrollback_anchor is None
            and self.scroll_y >= self.max_scroll_y - self.bottom_tolerance
        )

    def set_auto_follow(self, enabled: bool) -> None:
        """Record whether transcript updates should keep the view pinned to the end."""
        self.auto_follow_bottom = enabled
        if enabled:
            self.cancel_navigation()

    def _record_transcript_layout(self, window: ScrollbackWindow, size: Size, arrangement: DockArrangeResult) -> None:
        previous = self._laid_out_span
        if previous is not None and previous.arrangement is arrangement and previous.start == window.mounted_start:
            return
        if not window.matches_layout(arrangement):
            return
        # A different slice is navigation; a height change in the same slice is reflow.
        if (
            previous is not None
            and previous.start == window.mounted_start
            and previous.arrangement.total_region.bottom != arrangement.total_region.bottom
            and previous.arrangement.widgets == arrangement.widgets
        ):
            self._thumb_estimate = None
        self._laid_out_span = _TranscriptLayout(window.mounted_start, size, arrangement)

    def arrange(self, size: Size, optimal: bool = False) -> DockArrangeResult:
        arrangement = super().arrange(size, optimal)
        anchor = self._scrollback_anchor
        if optimal or size.height <= 0:
            return arrangement
        window = getattr(self.app, "_transcript_window", None)
        if window is not None:
            self._record_transcript_layout(window, size, arrangement)
        if anchor is None:
            return arrangement
        if self._pruning or anchor.widget not in arrangement.widgets:
            self._scrollback_anchor = None
            return arrangement

        placement = next(p for p in arrangement.placements if p.widget is anchor.widget)
        virtual_y = placement.region.y
        maximum = max(0, arrangement.total_region.bottom - size.height)
        base = self.scroll_y + virtual_y - anchor.virtual_y
        if anchor.seek_alignment is not None:
            inside, screen_fraction = anchor.seek_alignment
            base = round(virtual_y + inside * placement.region.height - screen_fraction * size.height)
        target = base + self.wheel_offset
        scroll_y = clamp(target, 0, maximum)
        self.wheel_offset = target - scroll_y if anchor.seek_alignment is None else 0
        anchor.virtual_y = virtual_y
        if all(widget.is_mounted for widget in anchor.new_widgets) and all(
            widget not in arrangement.widgets for widget in anchor.removed_widgets
        ):
            self._scrollback_anchor = None
            if self.wheel_offset:
                self.call_after_refresh(self._continue_wheel)
            elif not self.has_newer_entries:
                self.call_after_refresh(self._resume_follow_after_paging)

        # Textual reads the scroll offset just after arrange(), before updating
        # virtual_size. Like its bottom anchor, bypass the stale scroll bounds
        # and watchers: placement and paint are already in progress.
        self.set_reactive(Widget.scroll_y, scroll_y)
        self.set_reactive(cast("Reactive[float]", Widget.scroll_target_y), scroll_y)
        if self.show_vertical_scrollbar:
            self.vertical_scrollbar.set_reactive(ScrollBar.position, scroll_y)
            self.vertical_scrollbar.refresh()
        return arrangement

    def _continue_wheel(self) -> None:
        if not self.wheel_offset or self._scrollback_anchor is not None or not self.is_attached or self._pruning:
            return
        app = cast(KolegaAppBase, self.app)
        if self.wheel_offset < 0:
            app._maybe_expand_transcript_window()
        else:
            app._maybe_expand_transcript_window_down()
        if self._scrollback_anchor is None:
            self.wheel_offset = 0
            self._resume_follow_after_paging()

    def _resume_follow_after_paging(self) -> None:
        # The layout write skipped watch_scroll_y; check the published bounds
        # without replaying its directional paging logic.
        if not self.is_attached or self._pruning or self.auto_follow_bottom or not self.is_at_bottom():
            return
        self.auto_follow_bottom = True
        restore_tail = getattr(self.app, "_restore_transcript_tail", None)
        if restore_tail is not None:
            restore_tail()

    def _queue_scrollback_wheel(self, event: events.MouseEvent, direction: int) -> None:
        if event.ctrl or event.shift:
            return
        self._pending_seek = None
        delta = direction * self.app.scroll_sensitivity_y
        if delta * self.wheel_offset < 0:
            self.wheel_offset = 0
        if self._scrollback_anchor is None:
            # A wheel at a clamped edge can't trigger the scroll watcher.
            if direction < 0 and self.scroll_y <= 0:
                expand = getattr(self.app, "_maybe_expand_transcript_window", None)
                if expand is not None:
                    expand()
            if direction > 0 and self.has_newer_entries and self.scroll_y >= self.max_scroll_y:
                expand = getattr(self.app, "_maybe_expand_transcript_window_down", None)
                if expand is not None:
                    expand()
        anchor = self._scrollback_anchor
        if anchor is not None:
            self.wheel_offset += delta
            event.stop()
            event.prevent_default()
        else:
            target = self.scroll_y + delta
            window = getattr(self.app, "_transcript_window", None)
            if target < 0 and window is not None and window.mounted_start:
                self.wheel_offset = target
            elif target > self.max_scroll_y and self.has_newer_entries:
                self.wheel_offset = target - self.max_scroll_y

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        self._queue_scrollback_wheel(event, -1)

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        self._queue_scrollback_wheel(event, 1)

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        was_following = self.auto_follow_bottom
        self.auto_follow_bottom = self.is_at_bottom()
        try:
            update = getattr(self.app, "_update_jump_button", None)
            expand = getattr(self.app, "_maybe_expand_transcript_window", None)
            expand_down = getattr(self.app, "_maybe_expand_transcript_window_down", None)
            restore_tail = getattr(self.app, "_restore_transcript_tail", None)
        except Exception:
            return
        if update is not None:
            update()
        threshold = max(1, 2 * self.outer_size.height)
        if new_value < old_value and new_value <= threshold and expand is not None:
            expand()
        elif new_value > old_value and self.max_scroll_y - new_value <= threshold:
            if self.has_newer_entries and expand_down is not None:
                expand_down()
            elif self.auto_follow_bottom and not was_following and restore_tail is not None:
                restore_tail()


class TrajectoryScrollView(VerticalScroll):
    """VerticalScroll that reports when the user scrolls near the top.

    Used by the sub-agent inspector to expand its mounted step window upward.
    """

    def __init__(self, *args, on_near_top: Optional[Callable[[], None]] = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._on_near_top = on_near_top

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if self._on_near_top is not None and new_value <= max(1.0, float(self.outer_size.height)):
            self._on_near_top()


class StickyRichLog(RichLog):
    """RichLog with sticky bottom-follow semantics.

    ``RichLog`` defaults to unconditional auto-scroll on every write. That is
    wrong for sidebar streams because manual scrollback snaps back to the newest
    output as soon as another line arrives. This widget keeps the view pinned
    only while the user is already at the bottom.
    """

    bottom_tolerance = 1

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["auto_scroll"] = False
        super().__init__(*args, **kwargs)
        self.auto_follow_bottom = True
        self._follow_bottom_pending = False
        self._follow_bottom_callback_scheduled = False

    def is_at_bottom(self) -> bool:
        """Return whether the current scroll position is effectively at the end."""
        return self.max_scroll_y <= 0 or self.scroll_y >= self.max_scroll_y - self.bottom_tolerance

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        at_bottom = self.is_at_bottom()
        self.auto_follow_bottom = at_bottom
        if not at_bottom:
            self._follow_bottom_pending = False

    def _schedule_follow_bottom(self) -> None:
        """Coalesce a guarded sticky-bottom update after the next refresh."""
        self._follow_bottom_pending = True
        if self._follow_bottom_callback_scheduled or not self._size_known or not self.is_attached:
            return
        self._follow_bottom_callback_scheduled = True
        self.call_after_refresh(self._apply_pending_follow_bottom)

    def _apply_pending_follow_bottom(self) -> None:
        self._follow_bottom_callback_scheduled = False
        if not self._follow_bottom_pending:
            return
        if not self.is_attached:
            self._follow_bottom_pending = False
            return
        if not self._size_known:
            return
        if not self.auto_follow_bottom:
            self._follow_bottom_pending = False
            return
        self._follow_bottom_pending = False
        super().scroll_end(animate=False, immediate=True, x_axis=False)

    def on_resize(self, event: events.Resize) -> None:
        super().on_resize(event)
        if self._follow_bottom_pending:
            self._schedule_follow_bottom()

    def write_sticky(self, content: object) -> None:
        """Append content, following only if the user was at the bottom."""
        should_follow = self.auto_follow_bottom or self.is_at_bottom()
        if should_follow:
            self.auto_follow_bottom = True
        else:
            self._follow_bottom_pending = False
        self.write(content, scroll_end=False)
        if should_follow:
            self._schedule_follow_bottom()

    def clear_output(self) -> None:
        """Clear rendered output and restore sticky-follow defaults."""
        self._follow_bottom_pending = False
        self.clear()
        self.auto_follow_bottom = True

    def render_line(self, y: int) -> Strip:
        # RichLog does not participate in Textual text selection: its strips carry no
        # "offset" meta, so drags never start a selection. Stamp content coordinates so
        # the compositor can map mouse positions back into `self.lines`, and overlay the
        # selection highlight. Both happen after super().render_line, i.e. outside
        # RichLog's _line_cache, so the base selection_updated() refresh is enough to
        # repaint highlight changes without cache invalidation.
        strip = super().render_line(y)
        content_y = self.scroll_offset.y + y
        # #logs/#terminal set `overflow-x: hidden`, so scroll_x stays 0 and x-offsets
        # may start at 0; y must still be translated by the vertical scroll offset.
        strip = _with_selection_style(strip, self.text_selection, content_y, self.selection_style)
        return _with_selection_offsets(strip, content_y)

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        # Extract from `self.lines` (one Strip per visual line, indexed by content y)
        # so coordinates match what is on screen. Strips are padded to render width,
        # so rstrip each line to keep copied text clean.
        if not self.lines:
            return None
        start, end = selection
        if start is not None and end is not None and 0 <= start.y <= end.y < len(self.lines):
            text = "\n".join(strip.text.rstrip() for strip in self.lines[start.y : end.y + 1])
            if text.strip():
                # Keep an interior blank end row visible to Selection.extract's splitlines().
                if end.y < len(self.lines) - 1:
                    text += "\n"
                local_selection = Selection(Offset(start.x, 0), Offset(end.x, end.y - start.y))
                return local_selection.extract(text), "\n"

        # A blank range alone can't tell us whether the whole buffer is blank.
        text = "\n".join(strip.text.rstrip() for strip in self.lines)
        if not text.strip():
            return None
        return selection.extract(text), "\n"


class TerminalOutputLog(StickyRichLog):
    """Sticky log for terminal output."""

    def write_terminal(self, content: object) -> None:
        self.write_sticky(content)


class LogOutputLog(StickyRichLog):
    """Sticky log for diagnostic messages."""

    def write_log(self, content: object) -> None:
        self.write_sticky(content)


class JumpToBottomBar(Static):
    """One-line affordance shown when the conversation is scrolled away from the end."""

    @dataclass
    class Pressed(TextualMessage):
        bar: JumpToBottomBar

    def on_click(self) -> None:
        self.post_message(self.Pressed(self))


@dataclass(frozen=True)
class CompletionItem:
    """One row in the completion dropdown: a display prompt plus the value it completes to."""

    prompt: Text | str
    value: IndexEntry | SlashCommandEntry


def file_completion_item(entry: IndexEntry) -> CompletionItem:
    return CompletionItem(prompt=entry.path, value=entry)


def command_completion_item(entry: SlashCommandEntry) -> CompletionItem:
    prompt = Text.assemble((entry.token, "bold"), "  ", (entry.description, "dim"))
    return CompletionItem(prompt=prompt, value=entry)


class CompletionDropdown(OptionList):
    """Completion list shown above the composer for @ file mentions and / commands."""

    can_focus = False

    class StateChanged(TextualMessage):
        """The dropdown opened or closed, including Escape without a text edit."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._items: list[CompletionItem] = []

    @property
    def is_open(self) -> bool:
        return self.display

    def open_with(self, items: list[CompletionItem]) -> None:
        was_open = self.display
        self._items = list(items)
        self.clear_options()
        self.add_options([item.prompt for item in self._items])
        if self._items:
            self.highlighted = 0
        self.display = True
        if not was_open:
            self.post_message(self.StateChanged())

    def close(self) -> None:
        was_open = self.display
        self.display = False
        self._items = []
        self.clear_options()
        if was_open:
            self.post_message(self.StateChanged())

    def highlighted_entry(self) -> Optional[IndexEntry | SlashCommandEntry]:
        if self.highlighted is None or not self._items:
            return None
        if 0 <= self.highlighted < len(self._items):
            return self._items[self.highlighted].value
        return None

    def entry_at(self, index: int) -> Optional[IndexEntry | SlashCommandEntry]:
        if 0 <= index < len(self._items):
            return self._items[index].value
        return None


class ActionList(OptionList):
    """Vertical list of selectable actions (question options, plan decision).

    Unlike CompletionDropdown this list takes focus itself, so arrow keys and
    Enter work directly. Pressing a digit selects the matching option.
    """

    def show_options(self, options: list[Option]) -> None:
        self.clear_options()
        self.add_options(options)
        if options:
            self.highlighted = 0
        self.display = True

    def hide(self) -> None:
        had_focus = self.has_focus
        self.display = False
        self.clear_options()
        if had_focus:
            composer = self.screen.query_one("#composer", ChatComposer)
            if not composer.disabled:
                composer.focus()

    def action_cursor_down(self) -> None:
        """Move down through options, or from the bottom option into composer."""
        if self.option_count and self.highlighted == self.option_count - 1:
            focus_composer = getattr(self.app, "_focus_composer_from_active_prompt", None)
            if callable(focus_composer) and focus_composer(self):
                return
        super().action_cursor_down()

    def on_key(self, event: events.Key) -> None:
        if event.character and event.character.isdigit():
            index = int(event.character) - 1
            if 0 <= index < self.option_count:
                self.highlighted = index
                self.action_select()
                event.stop()


class PromptPanel(Vertical):
    """A bordered panel that pairs a prompt header with its ActionList of options.

    The question (or permission request) is shown as the panel header above the
    selectable options, so the prompt and its answers read as a single unit
    instead of a chat bubble disconnected from a separate option box.
    """

    def __init__(self, *, actions_id: str, title: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._actions_id = actions_id
        self._title = title

    def compose(self) -> ComposeResult:
        self.border_title = self._title
        with VerticalScroll(classes="prompt-header-scroll"):
            yield Static("", classes="prompt-header", markup=True)
        yield ActionList(id=self._actions_id)

    @property
    def actions(self) -> ActionList:
        return self.query_one(ActionList)

    def prompt(self, header: str, options: list[Option]) -> None:
        self.query_one(".prompt-header", Static).update(Text.from_markup(header))
        self.actions.show_options(options)
        self.display = True
        # Focus the options synchronously (not via Widget.focus(), which defers to a
        # later event-loop tick): in a real terminal that deferred focus races with the
        # refresh loop and the composer being disabled, so the options never get focus
        # and arrow/Enter keys do nothing. Matches the other selection lists in this file.
        self.screen.set_focus(self.actions)

    def hide(self) -> None:
        self.display = False
        # App teardown prunes children before their ancestors, and the turn
        # worker's cancellation cleanup can run mid-teardown — tolerate an
        # already-removed ActionList.
        for actions in self.query(ActionList):
            actions.hide()


class ChatComposer(TextArea):
    """Multiline chat input that submits on Enter and inserts newlines on Shift+Enter."""

    if TYPE_CHECKING:

        @property
        def app(self) -> KolegaAppBase: ...

    BINDINGS = [
        *TextArea.BINDINGS,
        Binding("enter", "submit", "Send", priority=True),
        Binding(
            "shift+enter,ctrl+enter,ctrl+j",
            "insert_newline",
            "New line",
            key_display="Shift+Enter / Ctrl+J",
            priority=True,
        ),
        Binding("ctrl+l", "select_all", "Select all", key_display="Ctrl+L", priority=True),
        Binding("super+a", "select_all", "Select all", show=False, key_display="Cmd+A", priority=True),
        Binding("up", "mention_prev", "Previous match", show=False, priority=True),
        Binding("down", "mention_next", "Next match", show=False, priority=True),
        Binding("tab", "mention_accept", "Complete path", show=False, priority=True),
        Binding("escape", "mention_dismiss", "Dismiss matches", show=False, priority=True),
        # Ctrl+Shift+V needs extended key encoding (often missing in plain tmux).
        # Alt+V is a portable fallback; /attach with no path also reads the clipboard.
        Binding(
            "ctrl+shift+v,alt+v",
            "paste_clipboard_image",
            "Paste image",
            key_display="Ctrl+Shift+V / Alt+V",
            priority=True,
        ),
    ]

    MENTION_QUERY_RE = re.compile(r"(?:^|(?<=\s))@(\S*)$")
    SLASH_QUERY_RE = re.compile(r"^\s*/([\w-]*)$")
    MENTION_ACTIONS = {"mention_prev", "mention_next", "mention_accept", "mention_dismiss"}

    @dataclass
    class Submitted(TextualMessage):
        composer: ChatComposer
        value: str

        @property
        def control(self) -> ChatComposer:
            return self.composer

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Prompt-history recall (GitHub #622): prompts submitted this run, the
        # current navigation index (None when not navigating), and the draft
        # saved when navigation began so Down-past-newest can restore it.
        self._prompt_history: list[str] = []
        self._history_index: Optional[int] = None
        self._history_draft: str = ""

    def _reset_history_navigation(self) -> None:
        """Leave history-navigation mode, discarding the saved draft."""
        self._history_index = None
        self._history_draft = ""

    def _record_submitted_prompt(self, text: str) -> None:
        """Append a submitted prompt to the recall history (shell-like).

        Empty submissions and consecutive duplicates are skipped; the list is
        capped so a long session cannot grow it without bound.
        """
        entry = text.strip()
        if entry and (not self._prompt_history or self._prompt_history[-1] != entry):
            self._prompt_history.append(entry)
            del self._prompt_history[:-PROMPT_HISTORY_MAX]
        self._reset_history_navigation()

    @property
    def prompt_history(self) -> list[str]:
        """A copy of the recall history, oldest first (newest last)."""
        return list(self._prompt_history)

    def restore_prompt_history(self, entries: list[str]) -> None:
        """Seed the recall history from persisted state (oldest first)."""
        self._prompt_history = list(entries[-PROMPT_HISTORY_MAX:])
        self._reset_history_navigation()

    def load_text(self, text: str) -> None:
        # Programmatic rewrites (submit-clear, queued-restore, slash commands)
        # start navigation fresh — never continue from a stale history index.
        self._reset_history_navigation()
        super().load_text(text)

    def _load_history_text(self, text: str) -> None:
        """Replace the composer text for history recall, cursor at the end."""
        super().load_text(text)
        self.move_cursor(self.document.end, record_width=False)

    def _recall_history(self, backward: bool) -> bool:
        """Walk the prompt history; returns False when there is nothing to recall.

        Up enters navigation (saving the current draft) and walks backward; Down
        only walks forward while already navigating, and past the newest entry
        restores the draft saved when navigation began.
        """
        if not self._prompt_history:
            return False
        if backward:
            index = self._history_index
            if index is None:
                self._history_draft = self.text
                index = len(self._prompt_history) - 1
            elif index > 0:
                index -= 1
            self._history_index = index
            self._load_history_text(self._prompt_history[index])
            return True
        index = self._history_index
        if index is None:
            return False
        index += 1
        if index >= len(self._prompt_history):
            # Capture the draft before resetting — the reset clears it.
            draft = self._history_draft
            self._reset_history_navigation()
            self._load_history_text(draft)
        else:
            self._history_index = index
            self._load_history_text(self._prompt_history[index])
        return True

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        if action in self.MENTION_ACTIONS:
            dropdown = self.mention_dropdown()
            return dropdown is not None and dropdown.is_open
        return super().check_action(action, parameters)

    def mention_dropdown(self) -> Optional[CompletionDropdown]:
        try:
            return self.screen.query_one("#completion_dropdown", CompletionDropdown)
        except Exception:
            return None

    def active_mention_query(self) -> Optional[tuple[str, int, int]]:
        """Return (query, start_col, end_col) for the @ token under the cursor, if any."""
        row, col = self.cursor_location
        try:
            line = self.document.get_line(row)
        except Exception:
            return None
        match = self.MENTION_QUERY_RE.search(line[:col])
        if match is None:
            return None
        return match.group(1), match.start(), col

    def active_slash_query(self) -> Optional[tuple[str, int, int]]:
        """Return (query, start_col, end_col) for a /command token starting the input, if any.

        Only fires when the cursor is on the first line and the slash is the
        first non-whitespace character, so paths like ``src/foo`` never match.
        """
        row, col = self.cursor_location
        if row != 0:
            return None
        try:
            line = self.document.get_line(0)
        except Exception:
            return None
        match = self.SLASH_QUERY_RE.match(line[:col])
        if match is None:
            return None
        return match.group(1), match.start(1) - 1, col

    def apply_completion(self, entry: IndexEntry | SlashCommandEntry) -> None:
        if isinstance(entry, SlashCommandEntry):
            active = self.active_slash_query()
            if active is None:
                return
            _, start_col, end_col = active
            self.replace(f"{entry.token} ", (0, start_col), (0, end_col), maintain_selection_offset=False)
            return
        active = self.active_mention_query()
        if active is None:
            return
        _, start_col, end_col = active
        row, _ = self.cursor_location
        token = f'@"{entry.path}"' if " " in entry.path else f"@{entry.path}"
        if not entry.is_dir:
            token += " "
        self.replace(token, (row, start_col), (row, end_col), maintain_selection_offset=False)

    def _accept_mention_completion(self) -> bool:
        dropdown = self.mention_dropdown()
        if dropdown is None or not dropdown.is_open:
            return False
        entry = dropdown.highlighted_entry()
        if entry is None:
            return False
        self.apply_completion(entry)
        if isinstance(entry, SlashCommandEntry) or not entry.is_dir:
            dropdown.close()
        return True

    def action_submit(self) -> None:
        if self._accept_mention_completion():
            return
        self._record_submitted_prompt(self.text)
        self.post_message(self.Submitted(self, self.text))

    def action_insert_newline(self) -> None:
        self.insert("\n", maintain_selection_offset=False)

    def action_delete_to_start_of_line(self) -> None:
        """Delete backward with multi-line repeat behavior for chat drafts.

        Textual's default Ctrl+U deletes to the start of the current line and
        then no-ops when the cursor is already at column 0. In the composer that
        makes held Ctrl+U get stuck while clearing multi-line prompts, so at the
        start of a non-first line we consume the previous line and its newline.
        """
        if self.read_only:
            return

        selection = self.selection
        start, end = selection
        if not selection.is_empty:
            self._delete_via_keyboard(start, end)
            return

        row, col = self.cursor_location
        if col > 0:
            self._delete_via_keyboard((row, col), (row, 0))
            return
        if row > 0:
            self._delete_via_keyboard((row - 1, 0), (row, 0))

    def action_cursor_up(self, select: bool = False) -> None:
        """Move up in the draft, from the top line to active options, or recall prompt history."""
        if select:
            super().action_cursor_up(select)
            return

        dropdown = self.mention_dropdown()
        if dropdown is not None and dropdown.is_open:
            dropdown.action_cursor_up()
            return

        row, _ = self.cursor_location
        if row == 0:
            focus_prompt = getattr(self.app, "_focus_active_prompt_from_composer", None)
            if callable(focus_prompt) and focus_prompt():
                return
            # Prompt-history recall (GitHub #622) — only when the cursor cannot
            # move up within the input, so multiline editing keeps its arrows.
            if self.navigator.is_first_wrapped_line(self.cursor_location) and self._recall_history(backward=True):
                return

        super().action_cursor_up(select)

    def action_cursor_down(self, select: bool = False) -> None:
        """Move down in the draft, or walk prompt history forward from the last line."""
        if select:
            super().action_cursor_down(select)
            return

        dropdown = self.mention_dropdown()
        if dropdown is not None and dropdown.is_open:
            dropdown.action_cursor_down()
            return

        if (
            self._history_index is not None
            and self.navigator.is_last_wrapped_line(self.cursor_location)
            and self._recall_history(backward=False)
        ):
            return

        super().action_cursor_down(select)

    def action_mention_prev(self) -> None:
        dropdown = self.mention_dropdown()
        if dropdown is not None and dropdown.is_open:
            dropdown.action_cursor_up()

    def action_mention_next(self) -> None:
        dropdown = self.mention_dropdown()
        if dropdown is not None and dropdown.is_open:
            dropdown.action_cursor_down()

    def action_mention_accept(self) -> None:
        self._accept_mention_completion()

    def action_mention_dismiss(self) -> None:
        dropdown = self.mention_dropdown()
        if dropdown is not None:
            dropdown.close()

    def action_paste_clipboard_image(self) -> None:
        app = self.app
        app.run_worker(app._paste_clipboard_image_worker(), name="paste-image", group="turns")

    async def on_paste(self, event: events.Paste) -> None:
        text = event.text or ""
        import base64 as _b64
        from pathlib import Path as _Path

        from kolega_code.utils.images import (
            MAX_IMAGE_BYTES,
            encode_image_attachment,
            encode_image_file,
            image_media_type,
        )

        stripped = text.strip()
        if stripped.startswith("data:image/") and ";base64," in stripped:
            header, _, b64data = stripped.partition(";base64,")
            media_type = header[len("data:") :]  # e.g. image/png
            # Priced on the encoded length (base64 is 4/3 of the bytes): decoding an
            # oversized payload on the loop, or letting it fall through to the
            # composer, would both paste megabytes of base64.
            if len(b64data) > MAX_IMAGE_BYTES * 4 // 3 + 4:
                from .. import messages

                self.app._show_composer_hint(
                    messages.ATTACH_TOO_LARGE.format(
                        size_mb=len(b64data) * 3 / 4 / (1024 * 1024),
                        limit_mb=MAX_IMAGE_BYTES // (1024 * 1024),
                    ),
                    tone="warning",
                )
                event.prevent_default()
                event.stop()
                return
            try:
                raw = _b64.b64decode(b64data)
            except Exception:
                # Not a valid data-URI image — fall through to default paste.
                return
            self.app.add_pending_image_attachment(encode_image_attachment(raw, media_type, path="pasted-data-uri"))
            event.prevent_default()
            event.stop()
            return
        # Treat pasted text as an image file path only when it is a single line
        # (CR or LF) and has a supported image extension. The cheap extension
        # check runs before the filesystem probe so ordinary pasted text never
        # reaches os.stat(), which raises OSError [Errno 63] (ENAMETOOLONG) on
        # long inputs. See GitHub #218.
        if stripped and "\n" not in stripped and "\r" not in stripped and image_media_type(stripped) is not None:
            try:
                path_exists = _Path(stripped).exists()
            except OSError:
                # e.g. path too long or otherwise inaccessible — not a usable image path.
                path_exists = False
            if path_exists:
                att = encode_image_file(_Path(stripped))
                if att is not None:
                    att["path"] = stripped
                    self.app.add_pending_image_attachment(att)
                    event.prevent_default()
                    event.stop()
                    return
        # No image detected — let TextArea's default _on_paste insert the text.
        return

    def on_blur(self, event) -> None:
        dropdown = self.mention_dropdown()
        if dropdown is not None:
            dropdown.close()
