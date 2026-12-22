"""Transcript, tool, sub-agent, and workflow rendering for the CLI TUI."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

from rich.console import Group, RenderableType
from rich.markdown import Markdown as RichMarkdown
from rich.markup import escape
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from kolega_code.agent import AgentEvent
from kolega_code.events import ArtifactRef, KnownEventType
from kolega_code.llm.models import (
    ImageBlock,
    Message,
    ResponsesReasoningBlock,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    ToolResult,
    WebSearchCallBlock,
)
from kolega_code.tool_subjects import (
    build_tool_display,
    build_tool_subject,
    configured_tool_subject_secrets,
    sanitize_tool_display,
    sanitize_tool_subject,
)
from kolega_code.utils.images import cached_ascii_thumbnail_from_base64

from .. import messages, theme
from ..skills import skill_activation_label, skill_names_in_text
from ..theme import Color, Glyph
from .constants import QUESTION_TOOL_NAME
from .startup import StartupEntryWidget
from .state import (
    ConversationEntry,
    PhaseState,
    SessionFileChange,
    SubAgentActivity,
    SubAgentRouting,
    SubAgentTerminalEntry,
    TurnState,
    WorkflowActivity,
    TOOL_STATE_PRESENTATION,
)
from . import app_base as tui_app_base
from . import pacing as tui_pacing
from . import widgets as tui_widgets
from .sub_agent_screen import SubAgentEntryWidget
from .terminal_images import image_blocks_from_payload
from .widgets import ConversationEntryWidget, JumpToBottomBar, ToolEntryWidget
from .tool_presentation import edit_previews, entry_paths, merge_edit_preview, path_label, tool_title


def _is_standalone_system_reminder_history_item(item: dict) -> bool:
    """Whether a raw history item is a generated volatile-context message."""
    if item.get("role") != "user":
        return False
    content = item.get("content")
    if not isinstance(content, list) or len(content) != 1:
        return False
    block = content[0]
    if not isinstance(block, dict) or block.get("type") != "text":
        return False
    text = block.get("text")
    return (
        isinstance(text, str)
        and text.startswith('<system-reminder source="')
        and not text.startswith('<system-reminder source="subagent">')
        and text.endswith("</system-reminder>")
    )


class _IndentedRenderState:
    """Incremental render cache for an indented streaming body (assistant/thinking).

    Holds the Rich ``Text`` built so far plus enough state to append only newly
    arrived characters on each flush, instead of re-splitting the whole growing
    buffer. The output matches ``_format_indented_text`` for ``\\n``-delimited content
    (the common case); completion does a canonical full reformat as a safety net.
    """

    __slots__ = ("text", "length", "started", "deferred_newline", "style", "prefix")

    def __init__(self, style, prefix=None):
        self.text = Text()
        self.length = 0  # chars of entry.content already folded into `text`
        self.started = False  # has the first line's indentation been emitted?
        # One pending line break: a "\n" defers its new line until either more content or
        # another "\n" arrives, so a *trailing* terminator leaves no empty indented line
        # (matching str.splitlines, which drops only the final terminator).
        self.deferred_newline = False
        self.style = style
        # Optional (text, style) pair emitted instead of the first line's indent —
        # the inline role glyph, sized to exactly TRANSCRIPT_INDENT cells.
        self.prefix = prefix


def precompute_history_thumbnails(history: list[dict]) -> None:
    """Render the image thumbnails a transcript restore will show, from a worker.

    ``ImageBlock.to_markdown`` decodes the picture with Pillow, and the restore
    pass runs on the event loop. Warming the thumbnail memo first keeps that
    pass constant-time: it re-parses the same dicts, and the memo key reuses the
    hash the shared ``data`` strings already carry.
    """
    for item in history:
        try:
            message = Message.from_dict(item)
        except Exception:
            continue
        if not isinstance(message.content, list):
            continue
        for block in message.content:
            _precompute_block_thumbnail(block)


def _precompute_block_thumbnail(block: object) -> None:
    if isinstance(block, ImageBlock):
        block.to_markdown()
    elif isinstance(block, ToolResult) and isinstance(block.content, list):
        for inner in block.content:
            _precompute_block_thumbnail(inner)


def _split_content_blocks(content: object) -> tuple[str, tuple[ImageBlock, ...]]:
    if isinstance(content, str):
        return content, ()
    if not isinstance(content, list):
        return str(content), ()
    texts: list[str] = []
    images: list[ImageBlock] = []
    for item in content:
        if isinstance(item, TextBlock):
            texts.append(item.text)
        elif isinstance(item, ImageBlock):
            if item.image_type == "base64" and item.data:
                images.append(item)
            else:
                texts.append(item.to_markdown())
        elif isinstance(item, ToolResult):
            text, nested = _split_content_blocks(item.content)
            if text:
                texts.append(text)
            images.extend(nested)
        else:
            texts.append(item.to_markdown() if hasattr(item, "to_markdown") else str(item))
    return "\n\n".join(part for part in texts if part), tuple(images)


def _strip_image_fallbacks(text: str, images: tuple[ImageBlock, ...]) -> str:
    for block in images:
        if block.image_type != "base64":
            continue
        fallback = cached_ascii_thumbnail_from_base64(block.data, block.media_type)
        if fallback and fallback in text:
            text = text.replace(fallback, "", 1)
    return text.strip()


class TranscriptRenderingMixin(tui_app_base.KolegaAppBase):
    def _restore_conversation_history(self, history: list[dict], *, preserve_background: bool = True) -> None:
        # Model/settings rebuilds should not undo the user's disclosure choices.
        running = {key: value for key, value in self._sub_agent_activities.items() if value.background}
        self.conversation_entries = [entry for entry in self.conversation_entries if entry.kind == "startup"]
        self._stream_entries = {}
        self._tool_entries = {}
        self._tool_stream_buffers = {}
        self._sub_agent_activities = running
        self._sub_agent_by_tool_call = {
            key: value for key, value in self._sub_agent_by_tool_call.items() if value in running
        }
        self._sub_agent_seq = max((activity.index for activity in running.values()), default=0)
        self._workflow_activities = {}
        self._restore_plan_action_visibility()
        self._cancel_pending_question()
        self._cancel_pending_model_selection()
        self._cancel_pending_effort_selection()
        self._cancel_pending_theme_selection()
        self._refresh_planning_sidebar()
        self._ensure_startup_entry(render=False)
        # If the restored agent is in a compacted state, place the collapsible
        # summary where it sat in the live transcript: after the retained tail
        # messages, before any newer turns. The history length captured when
        # compaction ran tells us that position; old sessions without it fall
        # back to the compaction boundary so the summary still renders.
        summary_entry = self._resume_compaction_entry()
        if summary_entry is not None:
            compaction = self.session.compaction or {}
            through = int(compaction.get("compacted_through") or 0)
            boundary = min(through, len(history))
            summary_index = int(compaction.get("compacted_history_length") or boundary)
            summary_index = min(summary_index, len(history))
            self.conversation_entries.extend(self._conversation_entries_from_history_items(history[:summary_index]))
            self.conversation_entries.append(summary_entry)
            self.conversation_entries.extend(self._conversation_entries_from_history_items(history[summary_index:]))
        else:
            self.conversation_entries.extend(self._conversation_entries_from_history_items(history))
        # A completion may already be represented in the supplied root history
        # while its archived UI projection is also present. Keep its original
        # rendering once, without inserting the UI-only message into model context.
        seen_completions: set[str] = set()
        unique_entries: list[ConversationEntry] = []
        for entry in self.conversation_entries:
            origin = entry.origin or {}
            if origin.get("kind") == "subagent_completion":
                job_id = str(origin.get("job_id") or "")
                if job_id and job_id in seen_completions:
                    continue
                if job_id:
                    seen_completions.add(job_id)
            unique_entries.append(entry)
        self.conversation_entries = unique_entries
        if not preserve_background:
            # Rewind keeps only cards whose completion survived replay. Ordinary
            # same-session rebuilds also keep live cards and their disclosure state.
            running = {key: value for key, value in running.items() if key in seen_completions}
            self._sub_agent_activities = running
            self._sub_agent_by_tool_call = {
                key: value for key, value in self._sub_agent_by_tool_call.items() if value in running
            }
            self._sub_agent_seq = max((activity.index for activity in running.values()), default=0)
        self.conversation_entries.extend(activity.entry for activity in running.values())
        if len(self.conversation_entries) > 1:
            self._fold_startup_entry(render=False)
        self._render_conversation()

    def _resume_compaction_entry(self) -> Optional[ConversationEntry]:
        """A collapsible summary entry for the restored compaction boundary, or None.

        Built from the session's persisted compaction metadata (the same data the
        agent was restored from), so it does not depend on agent internals.
        """
        data = self.session.compaction or {}
        summary_text = (data.get("summary") or "").strip()
        if not summary_text or int(data.get("compacted_through") or 0) <= 0:
            return None
        return ConversationEntry(kind="compaction_summary", content=summary_text)

    def _conversation_entries_from_history_items(self, history: list[dict]) -> list[ConversationEntry]:
        """Build restored transcript entries, coalescing completed tool executions.

        Live tool events render one row per execution by mutating a running
        ``tool_call`` entry into ``tool_result``/``tool_error``. Saved history stores
        the assistant ToolCall and the user ToolResult as separate provider messages,
        so restore needs to rejoin them for the transcript to match the live UI.
        """
        entries: list[ConversationEntry] = []
        pending_tool_entries: dict[str, ConversationEntry] = {}

        def remember_tool_entry(block: ToolCall, entry: ConversationEntry) -> None:
            for value in (getattr(block, "id", None), getattr(block, "execution_id", None)):
                if value:
                    pending_tool_entries[str(value)] = entry

        def forget_tool_entry(entry: ConversationEntry) -> None:
            for key, candidate in list(pending_tool_entries.items()):
                if candidate is entry:
                    pending_tool_entries.pop(key, None)

        for item in history:
            if _is_standalone_system_reminder_history_item(item):
                continue
            try:
                message = Message.from_dict(item)
            except Exception:
                continue
            entries.extend(
                self._conversation_entries_from_message(
                    message,
                    pending_tool_entries=pending_tool_entries,
                    remember_tool_entry=remember_tool_entry,
                    forget_tool_entry=forget_tool_entry,
                )
            )

        return entries

    def _conversation_entries_from_message(
        self,
        message: Message,
        *,
        pending_tool_entries: Optional[dict[str, ConversationEntry]] = None,
        remember_tool_entry: Optional[Callable[[ToolCall, ConversationEntry], None]] = None,
        forget_tool_entry: Optional[Callable[[ConversationEntry], None]] = None,
    ) -> list[ConversationEntry]:
        entries: list[ConversationEntry] = []

        if isinstance(message.content, str):
            content = message.content.strip()
            if content:
                entries.append(self._conversation_entry_for_text(message.role, content))
            return entries

        pending_text: list[str] = []
        pending_images: list[ImageBlock] = []

        def flush_text() -> None:
            text = "\n".join(part for part in pending_text if part).strip()
            images = tuple(pending_images)
            pending_text.clear()
            pending_images.clear()
            if text or images:
                entry = (
                    self._conversation_entry_for_text(message.role, text)
                    if text
                    else ConversationEntry(kind=self._entry_kind_for_role(message.role), content="")
                )
                entry.ui_images = images
                entries.append(entry)

        for block in message.content:
            if isinstance(block, TextBlock):
                pending_text.append(block.text)
            elif isinstance(block, ImageBlock):
                if block.image_type == "base64" and block.data:
                    pending_images.append(block)
                else:
                    pending_text.append(block.to_markdown())
            elif isinstance(block, (ThinkingBlock, ResponsesReasoningBlock)):
                # Restore reasoning as the same collapsed thinking row the live
                # transcript shows. Anthropic carries plaintext `thinking`; flash
                # carries the raw chain-of-thought as `content` parts; OpenAI/
                # ChatGPT carry only a plaintext `summary` beside the encrypted
                # blob. Encrypted-only items have nothing renderable — skip
                # without flushing so surrounding text isn't split for nothing.
                if isinstance(block, ThinkingBlock):
                    text = block.thinking
                else:
                    text = "\n\n".join(block.content) or "\n\n".join(block.summary)
                text = (text or "").strip()
                if text:
                    flush_text()
                    capped = self._capped_tool_text(text)
                    entries.append(
                        ConversationEntry(
                            kind="thinking",
                            content=capped,
                            word_count=len(capped.split()),
                        )
                    )
            elif isinstance(block, WebSearchCallBlock):
                # Hosted web search executed on the provider's servers: there is
                # no ToolResult in history, the block itself is the whole record.
                # Render the same completed row the live stream produced.
                flush_text()
                summary = block.result_summary()
                entries.append(
                    ConversationEntry(
                        kind="tool_result",
                        content=self._tool_result_preview(summary),
                        tool_name=block.tool_label,
                        tool_call_id=block.item_id or None,
                        tool_subject=self._restored_tool_subject(block.tool_label, block.action),
                        full_content=self._capped_tool_text(summary),
                    )
                )
            elif isinstance(block, ToolCall):
                flush_text()
                entry = ConversationEntry(
                    kind="tool_call",
                    content=f"Calling {block.name}",
                    complete=False,
                    tool_name=block.name,
                    tool_call_id=getattr(block, "execution_id", None),
                    tool_subject=self._restored_tool_subject(block.name, block.input),
                    tool_display=self._restored_tool_display(block.name, block.input),
                )
                entries.append(entry)
                if remember_tool_entry is not None:
                    remember_tool_entry(block, entry)
            elif isinstance(block, ToolResult):
                flush_text()
                text, images = _split_content_blocks(block.content)
                entry = self._restored_tool_entry_for_result(block, text, pending_tool_entries)
                if entry is None:
                    entries.append(
                        ConversationEntry(
                            kind="tool_error" if block.is_error else "tool_result",
                            content=self._truncate_tool_text(text)
                            if block.is_error
                            else self._tool_result_preview(text),
                            tool_name=block.name,
                            tool_call_id=getattr(block, "execution_id", None),
                            tool_error_kind=block.error_kind,
                            full_content=self._capped_tool_text(text),
                            ui_images=images,
                        )
                    )
                else:
                    entry.kind = "tool_error" if block.is_error else "tool_result"
                    entry.content = (
                        self._truncate_tool_text(text) if block.is_error else self._tool_result_preview(text)
                    )
                    entry.complete = True
                    entry.tool_name = block.name or entry.tool_name
                    entry.tool_call_id = getattr(block, "execution_id", None) or entry.tool_call_id
                    entry.tool_error_kind = block.error_kind
                    entry.full_content = self._capped_tool_text(text)
                    entry.ui_images = images or entry.ui_images
                    if forget_tool_entry is not None:
                        forget_tool_entry(entry)

        flush_text()
        return entries

    def _restored_tool_entry_for_result(
        self,
        block: ToolResult,
        text: str,
        pending_tool_entries: Optional[dict[str, ConversationEntry]],
    ) -> Optional[ConversationEntry]:
        if not pending_tool_entries:
            return None
        for value in (getattr(block, "tool_use_id", None), getattr(block, "execution_id", None)):
            if value:
                entry = pending_tool_entries.get(str(value))
                if entry is not None:
                    return entry
        return None

    def _conversation_entry_for_text(self, role: str, text: str) -> ConversationEntry:
        if role == "user" and text.startswith('<system-reminder source="subagent">\n'):
            try:
                lines = text.split("\n", 4)
                payload = json.loads(lines[2])
                report = lines[4].removesuffix("\n</system-reminder>")
                return ConversationEntry(
                    kind="system",
                    content=(
                        f"Background {payload['agent_type']} {payload['status']} ({payload['job_id']}):\n\n{report}"
                    ),
                    origin={"kind": "subagent_completion", "job_id": payload["job_id"]},
                )
            except (ValueError, IndexError, KeyError, TypeError):
                return ConversationEntry(kind="system", content=text)
        names = skill_names_in_text(text)
        if names:
            return ConversationEntry(kind="skill", content=skill_activation_label(*names))
        return ConversationEntry(kind=self._entry_kind_for_role(role), content=text)

    def _entry_kind_for_role(self, role: str) -> str:
        if role == "assistant":
            return "assistant"
        if role == "user":
            return "user"
        return "system"

    def _tool_content_to_text(self, content: object) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n\n".join(item.to_markdown() if hasattr(item, "to_markdown") else str(item) for item in content)
        return str(content)

    def _accumulate_stream_entry(
        self,
        entries: list[ConversationEntry],
        stream_index: dict[str, ConversationEntry],
        *,
        kind: str,
        chunk_uuid: str,
        text: str,
        complete: bool,
        merge_into_completed_no_uuid: bool,
    ) -> Optional[ConversationEntry]:
        """One streamed thinking/response chunk → its transcript entry, shared by the
        main transcript and sub-agent trajectories so the semantics cannot drift.

        Empty first chunks never create an entry: the agent flushes an empty complete
        response after every tool-call round, and rendering one is a bare glyph line.
        Deltas land in stream_parts (O(1)) and fold into content on completion (and at
        render time by ConversationEntryWidget.refresh_content) — a per-delta
        `content += text` is O(n^2) over a long reasoning stream.

        merge_into_completed_no_uuid: uuid-less chunks share a kind-qualified sentinel
        key; when the sentinel's entry is already complete, the sub-agent trajectory
        merges the next chunk into it (compact steps) while the main transcript starts
        a new entry (a new bubble for a new segment).

        Returns the entry, or None when the chunk was dropped.
        """
        cache_key = chunk_uuid or f"__nouuid__:{kind}"
        entry = stream_index.get(cache_key)
        if entry is None or (not merge_into_completed_no_uuid and not chunk_uuid and entry.complete):
            if not text:
                return None
            entry = ConversationEntry(kind=kind, content="", complete=complete, uuid=chunk_uuid or None)
            entries.append(entry)
            stream_index[cache_key] = entry
        if text:
            entry.stream_parts.append(text)
            if kind == "thinking":
                # Incremental count: the collapsed title shows progress without
                # ever rescanning the accumulated text (a word straddling a
                # chunk seam counts twice, so the tally may run one high per chunk).
                entry.word_count += len(text.split())
        entry.complete = complete
        if complete:
            if kind == "thinking" and entry.elapsed_s is None:
                entry.elapsed_s = max(0.0, time.monotonic() - entry.created_at)
            entry.materialize()
        return entry

    def _apply_stream_chunk(self, chunk: dict, *, kind: str) -> None:
        entry = self._accumulate_stream_entry(
            self.conversation_entries,
            self._stream_entries,
            kind=kind,
            chunk_uuid=str(chunk.get("uuid") or ""),
            text=str(chunk.get("content") or ""),
            complete=bool(chunk.get("complete")),
            merge_into_completed_no_uuid=False,
        )
        if entry is not None:
            self._invalidate_conversation(entry)

    def _begin_turn_progress(self, activity: str = messages.WORKING, *, preserve_inspector: bool = False) -> None:
        if not preserve_inspector:
            self._close_sub_agent_inspector()
        self._tool_entries = {}
        self._tool_stream_buffers = {}
        self._sub_agent_activities = {
            key: value for key, value in self._sub_agent_activities.items() if value.background
        }
        self._sub_agent_by_tool_call = {
            key: value for key, value in self._sub_agent_by_tool_call.items() if value in self._sub_agent_activities
        }
        self._sub_agent_seq = max((item.index for item in self._sub_agent_activities.values()), default=0)
        self._workflow_activities = {}
        self._turn_active = True
        self._set_chat_enabled(True)
        self._set_composer_status(messages.QUEUE_PLACEHOLDER)
        self._start_turn_timer(activity)
        self._set_status_activity(activity, turn_state=TurnState.GENERATING)
        self._update_progress(activity, complete=False, state=TurnState.GENERATING)

    def _update_progress(self, content: str, complete: bool, state: Optional[TurnState] = None) -> None:
        if complete:
            final_state = state or TurnState.IDLE
            self._complete_turn_timer(content, final_state)
            self._set_status_activity(content, turn_state=final_state)
            if final_state is not TurnState.IDLE:
                tone = "error" if final_state is TurnState.ERROR else "warning"
                self._add_conversation_entry(
                    ConversationEntry(kind="progress", content=content, complete=True, tone=tone)
                )
            self._restore_composer_placeholder()
            return

        text_changed = self._turn_status_text != content
        state_changed = state is not None and self._status_state.turn_state != state
        if not text_changed and not state_changed:
            return
        if text_changed:
            self._turn_status_text = content
            self._refresh_turn_status_strip()
        self._set_status_activity(content, turn_state=state)

    def _update_activity_progress(self, content: str, state: Optional[TurnState] = None) -> None:
        if self._turn_active:
            self._update_progress(content, complete=False, state=state)

    def _finish_turn_progress(self, content: str, state: TurnState = TurnState.IDLE) -> None:
        self._update_progress(content, complete=True, state=state)

    def _restored_tool_subject(self, tool_name: str, tool_input: object) -> str:
        return build_tool_subject(
            tool_name,
            tool_input,
            project_path=self.active_project_path,
            secret_values=(*configured_tool_subject_secrets(self.config), *self.settings.api_keys.values()),
        )

    def _restored_tool_display(self, tool_name: str, tool_input: object) -> dict[str, list[str] | str]:
        return build_tool_display(
            tool_name,
            tool_input,
            project_path=self.active_project_path,
            secret_values=(*configured_tool_subject_secrets(self.config), *self.settings.api_keys.values()),
        )

    def _add_tool_message(self, message_type: str, content: dict) -> None:
        tool_name = str(content.get("tool_description") or content.get("tool_name") or "tool")
        tool_call_id = str(content.get("tool_call_id") or "")
        tool_subject = sanitize_tool_subject(content.get("tool_subject"))
        tool_display = sanitize_tool_display(content.get("tool_display"))
        tool_error_kind = str(content.get("tool_error_kind") or "") or None
        text = str(content.get("text") or "")
        images = image_blocks_from_payload(content.get("images"))
        if images:
            text = _strip_image_fallbacks(text, images)
        if tool_name == QUESTION_TOOL_NAME and message_type in {"tool_call", "tool_result"}:
            return
        entry = self._find_tool_entry(tool_call_id, tool_name)

        if message_type == "tool_call":
            self._clear_tool_stream_buffer(tool_call_id, tool_name)
            entry_content = text or f"Calling {tool_name}"
            full_content = ""
            complete = False
            self._update_activity_progress(messages.RUNNING_TOOL.format(tool=tool_name), state=TurnState.RUNNING_TOOL)
        elif message_type == "tool_error":
            entry_content = self._truncate_tool_text(text)
            full_content = self._capped_tool_text(text)
            complete = True
            self._clear_tool_stream_buffer(tool_call_id, tool_name)
            self._update_activity_progress(messages.TOOL_FAILED.format(tool=tool_name))
        else:
            entry_content = self._tool_result_preview(text)
            full_content = self._capped_tool_text(text)
            complete = True
            self._clear_tool_stream_buffer(tool_call_id, tool_name)
            self._update_activity_progress(messages.TOOL_DONE.format(tool=tool_name))

        if entry is None:
            new_entry = ConversationEntry(
                kind=message_type,
                content=entry_content,
                complete=complete,
                tool_name=tool_name,
                tool_call_id=tool_call_id or None,
                tool_subject=tool_subject,
                tool_display=tool_display,
                tool_error_kind=tool_error_kind,
                full_content=full_content,
                ui_images=images,
            )
            # A preview event can land before this entry exists; apply any stash now.
            pending = getattr(self, "_pending_edit_previews", None)
            if pending and tool_call_id and tool_call_id in pending:
                new_entry.edit_preview = pending.pop(tool_call_id)
            self._add_conversation_entry(new_entry)
            return

        entry.kind = message_type
        entry.content = entry_content
        entry.complete = complete
        entry.tool_name = tool_name
        entry.full_content = full_content
        entry.tool_call_id = tool_call_id or entry.tool_call_id
        entry.tool_subject = tool_subject or entry.tool_subject
        entry.tool_display = tool_display or entry.tool_display
        entry.tool_error_kind = tool_error_kind
        if images:
            entry.ui_images = images
        if entry.tool_call_id:
            self._tool_entries[entry.tool_call_id] = entry
        self._invalidate_conversation(entry)

    def _schedule_tool_image_artifacts(self, event: AgentEvent) -> None:
        refs = [ref for ref in event.artifacts if ref.purpose == "image" and str(ref.media_type).startswith("image/")]
        if not refs:
            return
        content = event.content
        tool_name = str(content.get("tool_description") or content.get("tool_name") or "tool")
        tool_call_id = str(content.get("tool_call_id") or "")
        self.run_worker(
            self._resolve_tool_image_artifacts(tool_call_id, tool_name, refs),
            name="tool-image-artifacts",
            group="terminal-images",
        )

    async def _resolve_tool_image_artifacts(self, tool_call_id: str, tool_name: str, refs: list[ArtifactRef]) -> None:
        store = getattr(self.recording_connection_manager, "artifact_store", None)
        blocks: list[ImageBlock] = []
        for ref in refs:
            try:
                if store is not None:
                    raw = await store.open(ref)
                elif ref.path:
                    raw = await asyncio.to_thread(Path(ref.path).read_bytes)
                else:
                    continue
            except Exception:
                continue
            blocks.append(
                ImageBlock(
                    image_type="base64",
                    media_type=ref.media_type,
                    data=base64.b64encode(raw).decode("ascii"),
                )
            )
        if not blocks:
            return
        entry = self._find_tool_entry(tool_call_id, tool_name)
        if entry is None:
            return
        self._attach_images_to_entry(entry, tuple(blocks))

    def _attach_images_to_entry(self, entry: ConversationEntry, images: tuple[ImageBlock, ...]) -> None:
        if not images:
            return
        entry.ui_images = images
        if entry.full_content:
            entry.full_content = _strip_image_fallbacks(entry.full_content, images)
        if entry.kind in {"tool_result", "tool_error"} and entry.full_content:
            entry.content = (
                self._tool_result_preview(entry.full_content)
                if entry.kind == "tool_result"
                else self._truncate_tool_text(entry.full_content)
            )
        else:
            entry.content = _strip_image_fallbacks(entry.content, images)
        self._invalidate_conversation(entry)

    def _apply_tool_streaming_update(self, content: dict) -> None:
        tool_name = str(content.get("tool_name") or content.get("tool_description") or "tool")
        tool_call_id = str(content.get("tool_call_id") or "")
        tool_subject = sanitize_tool_subject(content.get("tool_subject"))
        tool_display = sanitize_tool_display(content.get("tool_display"))
        text = str(content.get("text") or "")
        is_complete = bool(content.get("is_complete"))
        stream_mode = str(content.get("stream_mode") or "replace")
        entry = self._find_tool_entry(tool_call_id, tool_name)
        buffer_key = self._tool_stream_buffer_key(tool_call_id, tool_name)

        if is_complete:
            self._clear_tool_stream_buffer(tool_call_id, tool_name)
            entry_content = self._tool_result_preview(text)
            full_content = self._capped_tool_text(text)
        elif stream_mode == "append":
            # Bound the live buffer to the full-content cap window. The preview is the
            # tail and the live expand view is capped to this many chars anyway, and on
            # completion the entry is recomputed from the complete text. Storing the
            # whole stream via `get()+text` per delta is O(n^2) and stalled the UI on
            # long streamed tool output.
            cap = theme.TOOL_FULL_CONTENT_CAP_CHARS
            buffer_text = (self._tool_stream_buffers.get(buffer_key, "") + text)[-cap:]
            self._tool_stream_buffers[buffer_key] = buffer_text
            entry_content = self._tool_stream_preview(buffer_text)
            full_content = self._capped_tool_text(buffer_text)
        else:
            self._tool_stream_buffers[buffer_key] = text
            entry_content = self._truncate_tool_text(text)
            full_content = self._capped_tool_text(text)

        if is_complete:
            self._update_activity_progress(messages.TOOL_DONE.format(tool=tool_name))
        else:
            self._update_activity_progress(messages.RUNNING_TOOL.format(tool=tool_name), state=TurnState.RUNNING_TOOL)

        if entry is None:
            self._add_conversation_entry(
                ConversationEntry(
                    kind="tool_result" if is_complete else "tool_call",
                    content=entry_content or f"Running {tool_name}",
                    complete=is_complete,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id or None,
                    tool_subject=tool_subject,
                    tool_display=tool_display,
                    full_content=full_content,
                )
            )
            return

        entry.kind = "tool_result" if is_complete else "tool_call"
        entry.content = entry_content or entry.content
        entry.complete = is_complete
        entry.tool_name = tool_name
        entry.full_content = full_content or entry.full_content
        entry.tool_call_id = tool_call_id or entry.tool_call_id
        entry.tool_subject = tool_subject or entry.tool_subject
        entry.tool_display = tool_display or entry.tool_display
        if entry.tool_call_id:
            self._tool_entries[entry.tool_call_id] = entry
        self._invalidate_conversation(entry)

    def _tool_stream_buffer_key(self, tool_call_id: str, tool_name: str) -> str:
        return tool_call_id or f"name:{tool_name}"

    def _clear_tool_stream_buffer(self, tool_call_id: str, tool_name: str) -> None:
        if tool_call_id:
            self._tool_stream_buffers.pop(tool_call_id, None)
        self._tool_stream_buffers.pop(f"name:{tool_name}", None)

    def _apply_edit_preview(self, content: dict) -> None:
        """Attach a UI-only diff/head preview (from a file_edit_preview event) to its tool entry."""
        tool_call_id = str(content.get("tool_call_id") or "")
        tool_name = str(content.get("tool_name") or "")
        if not tool_call_id:
            return
        content = self._display_edit_preview(content)
        entry = self._find_tool_entry(tool_call_id, tool_name)
        if entry is None:
            # Preview can arrive before the tool entry exists; stash and apply on creation.
            previews: dict[str, dict] = getattr(self, "_pending_edit_previews", None) or {}
            previews[tool_call_id] = merge_edit_preview(previews.get(tool_call_id), content)
            self._pending_edit_previews = previews
            return
        entry.edit_preview = merge_edit_preview(entry.edit_preview, content)
        self._invalidate_conversation(entry)

    def _display_edit_preview(self, content: dict) -> dict:
        """Normalize only the UI copy, not the event used for change tracking."""
        display = self._restored_tool_display("read", {"file_path": content.get("path")})
        paths = display.get("paths")
        return {**content, "path": paths[0] if isinstance(paths, list) and paths else "file"}

    def _record_file_change_event(self, event: AgentEvent) -> Optional[SessionFileChange]:
        """Capture a UI-only edit preview in the live session changes list."""
        content = event.content or {}
        path = str(content.get("path") or "").strip()
        kind = str(content.get("kind") or "").strip()
        if not path or kind not in {"diff", "head"}:
            return None
        origin_root = Path(str(content.get("workspace_root") or self.active_project_path)).resolve(strict=False)
        candidate = Path(path)
        absolute_path = (candidate if candidate.is_absolute() else origin_root / candidate).resolve(strict=False)
        try:
            relative_path = absolute_path.relative_to(self.active_project_path)
        except ValueError:
            # A delayed preview from a workspace that has already been switched
            # away must not be reinterpreted beneath the new tracker root.
            return None
        path = relative_path.as_posix()

        agent_id = ""
        agent_name = ""
        source_label = "Agent"
        if event.sub_agent_info:
            activity = self._ensure_sub_agent_activity(event)
            agent_id = activity.agent_id
            agent_name = activity.agent_name
            source_label = f"Sub-agent {activity.agent_name} #{activity.index}"
        elif event.sender:
            agent_name = str(event.sender)

        index = len(self._session_file_changes) + 1
        change = SessionFileChange(
            index=index,
            path=path,
            preview=dict(content),
            tool_name=str(content.get("tool_name") or ""),
            tool_call_id=str(content.get("tool_call_id") or ""),
            agent_id=agent_id,
            agent_name=agent_name,
            source_label=source_label,
            created_at=self._now(),
        )
        self._session_file_changes.append(change)
        self._invalidate_changes_detail(change)
        return change

    def _apply_sub_agent_edit_preview(self, event: AgentEvent) -> None:
        """Attach a file edit preview to the matching sub-agent tool step."""
        content = event.content or {}
        tool_call_id = str(content.get("tool_call_id") or "").strip()
        if not tool_call_id:
            return
        content = self._display_edit_preview(content)
        activity = self._ensure_sub_agent_activity(event)
        step = activity.tool_steps.get(tool_call_id)
        if step is None:
            activity.pending_edit_previews[tool_call_id] = merge_edit_preview(
                activity.pending_edit_previews.get(tool_call_id), content
            )
        else:
            step.edit_preview = merge_edit_preview(step.edit_preview, content)
        self._invalidate_sub_agent_detail(activity, step)

    def _attach_pending_sub_agent_edit_preview(self, activity: SubAgentActivity, step: ConversationEntry) -> None:
        tool_call_id = step.tool_call_id or ""
        if not tool_call_id:
            return
        preview = activity.pending_edit_previews.pop(tool_call_id, None)
        if preview:
            step.edit_preview = preview

    def _invalidate_changes_detail(self, change: Optional[SessionFileChange] = None) -> None:
        """Refresh the open changes inspector if present (no-op when closed)."""
        screen = getattr(self, "_changes_inspector", None)
        if screen is not None:
            screen.note_change_updated(change)

    def _find_tool_entry(self, tool_call_id: str, tool_name: str) -> Optional[ConversationEntry]:
        if tool_call_id:
            return self._tool_entries.get(tool_call_id)
        for entry in reversed(self.conversation_entries):
            if entry.kind not in {"tool_call", "tool_result", "tool_error"}:
                continue
            if entry.complete:
                continue
            if entry.tool_name == tool_name:
                return entry
        return None

    def _sub_agent_key(self, event: AgentEvent) -> str:
        info = event.sub_agent_info or {}
        return str(info.get("agent_id") or info.get("parent_tool_call_id") or info.get("agent_name") or event.sender)

    def _ensure_sub_agent_activity(self, event: AgentEvent) -> SubAgentActivity:
        key = self._sub_agent_key(event)
        info = event.sub_agent_info or {}
        activity = self._sub_agent_activities.get(key)
        created = activity is None
        if activity is None:
            self._sub_agent_seq += 1
            entry = ConversationEntry(kind="sub_agent", content="", complete=False)
            activity = SubAgentActivity(
                agent_id=key,
                agent_name=str(info.get("agent_name") or event.sender or "sub-agent"),
                task="",
                index=self._sub_agent_seq,
                entry=entry,
                started_at=self._now(),
            )
            self._sub_agent_activities[key] = activity
        before = (
            activity.agent_name,
            activity.task,
            activity.task_full,
            activity.parent_agent_id,
            activity.parent_tool_call_id,
            activity.depth,
            activity.background,
            activity.routing,
            activity.tokens,
            activity.workflow_run_id,
            activity.workflow_phase,
        )
        previous_task = activity.task
        for field_name, info_key in (
            ("agent_name", "agent_name"),
            ("task", "task"),
            ("parent_agent_id", "parent_agent_id"),
            ("parent_tool_call_id", "parent_tool_call_id"),
            ("workflow_run_id", "workflow_run_id"),
            ("workflow_phase", "phase"),
        ):
            value = info.get(info_key)
            if isinstance(value, str) and value.strip():
                setattr(activity, field_name, value)
        depth = info.get("depth")
        if isinstance(depth, int) and not isinstance(depth, bool) and depth >= 1:
            activity.depth = depth
        if isinstance(info.get("background"), bool):
            activity.background = info["background"]
        routing = SubAgentRouting.from_info(info)
        if routing is not None:
            if activity.routing is not None:
                effective = info["effective_routing"]
                if "thinking_effort" not in effective and "effort" not in effective:
                    routing = replace(routing, effort=activity.routing.effort)
            if "requested_routing" not in info and activity.routing is not None:
                routing = replace(routing, overridden=activity.routing.overridden)
            activity.routing = routing
        elif activity.routing is not None and "requested_routing" in info:
            activity.routing = replace(activity.routing, overridden=info["requested_routing"] is not None)
        for tokens in (
            event.content.get("total_tokens"),
            event.content.get("tokens"),
            info.get("total_tokens"),
            info.get("tokens"),
        ):
            if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0:
                activity.tokens = tokens
                break
        task_full = info.get("task_full") or info.get("task")
        task_step = None
        if (
            isinstance(task_full, str)
            and task_full
            and (info.get("task_full") or not activity.task_full or activity.task_full == previous_task)
        ):
            if task_full != activity.task_full:
                activity.task_full = task_full
                task_step = next((step for step in activity.steps if step.kind == "sub_agent_task"), None)
                if task_step is None:
                    activity.steps.insert(0, ConversationEntry(kind="sub_agent_task", content=task_full))
                else:
                    task_step.content = task_step.full_content = task_full
        if activity.parent_tool_call_id:
            self._sub_agent_by_tool_call[activity.parent_tool_call_id] = key
        after = (
            activity.agent_name,
            activity.task,
            activity.task_full,
            activity.parent_agent_id,
            activity.parent_tool_call_id,
            activity.depth,
            activity.background,
            activity.routing,
            activity.tokens,
            activity.workflow_run_id,
            activity.workflow_phase,
        )
        if created:
            activity.entry.content = self._format_sub_agent_content(activity)
            self._add_conversation_entry(activity.entry)
            self._refresh_sub_agent_activity_status()
            self._note_workflow_sub_agent(activity)
        elif before != after:
            self._refresh_sub_agent_entry(activity)
            self._note_workflow_sub_agent(activity)
        if created or before != after:
            self._invalidate_sub_agent_detail(activity, task_step)
        return activity

    def _render_sub_agent_terminal(self, event: AgentEvent) -> None:
        activity = self._ensure_sub_agent_activity(event)
        content = event.content
        tool_call_id = str(content.get("tool_call_id") or "").strip()
        step = activity.terminal_steps.get(tool_call_id)
        is_command = event.event_type == KnownEventType.TERMINAL_COMMAND
        if step is None or (not tool_call_id and is_command):
            if step is not None:
                step.kind = "tool_result"
                step.complete = True
                step.normalizer.flush()
                step.materialize()
                self._invalidate_sub_agent_detail(activity, step)
            step = SubAgentTerminalEntry(
                kind="tool_call",
                content="",
                complete=False,
                tool_name="terminal",
                tool_call_id=tool_call_id or None,
            )
            activity.terminal_steps[tool_call_id] = step
            activity.steps.append(step)
        if is_command:
            step.tool_display = sanitize_tool_display({"command": str(content.get("command") or "")})
            step.normalizer.reset()
            activity.last_activity = "terminal command"
        else:
            output = content.get("display_output")
            if output is None:
                output = content.get("output", "")
            step.append_output(str(output))
            activity.last_activity = "terminal output"
        if activity.status == "running":
            activity.current_action = activity.last_activity
        if activity.status != "running":
            step.complete = True
            step.kind = "tool_error" if activity.status == "failed" else "tool_result"
        self._refresh_sub_agent_entry(activity)
        self._invalidate_sub_agent_detail(activity, step)

    def _finish_sub_agent_terminal_steps(self, activity: SubAgentActivity) -> None:
        for step in activity.terminal_steps.values():
            if not step.complete:
                step.complete = True
                step.kind = "tool_error" if activity.status == "failed" else "tool_result"
                step.materialize()
                self._invalidate_sub_agent_detail(activity, step)

    def _render_sub_agent_event(self, event: AgentEvent) -> None:
        activity = self._ensure_sub_agent_activity(event)
        content = event.content
        status = content.get("status")
        if status:  # lifecycle event from AgentTool
            if status != "GENERATING":
                message = str(content.get("message") or "")
                failed = status == "ERROR" or message.startswith("Error")
                activity.status = "failed" if failed else "completed"
                activity.finished_at = self._now()
                activity.entry.complete = True
                activity.current_action = ""
                activity.last_activity = message if failed else ""
                self._finish_sub_agent_terminal_steps(activity)
                self._refresh_sub_agent_activity_status()
            self._refresh_sub_agent_entry(activity, force=True)
            self._invalidate_sub_agent_detail(activity)
            self._note_workflow_sub_agent(activity)
            return

        message_type = content.get("message_type", "response")
        text = str(content.get("text") or "")
        if message_type == "tool_call":
            activity.tool_calls += 1
            tool = str(content.get("tool_description") or content.get("tool_name") or "tool")
            activity.last_activity = tool
            activity.current_action = tool
            step = self._record_sub_agent_tool_step(activity, "tool_call", content)
        elif message_type in {"tool_result", "tool_error"}:
            suffix = "failed" if message_type == "tool_error" else "done"
            tool = str(content.get("tool_description") or content.get("tool_name") or "tool")
            activity.last_activity = f"{tool} {suffix}"
            activity.current_action = f"{tool} {suffix}"
            step = self._record_sub_agent_tool_step(activity, message_type, content)
            terminal = activity.terminal_steps.get(str(content.get("tool_call_id") or ""))
            if terminal is not None:
                terminal.kind = message_type
                terminal.complete = True
                terminal.materialize()
                self._invalidate_sub_agent_detail(activity, terminal)
        elif message_type == "thinking":
            step = self._apply_sub_agent_thinking(activity, event, text)
        else:  # streamed response text - accumulate by chunk uuid
            step = self._apply_sub_agent_response(activity, event, text)
        self._refresh_sub_agent_entry(activity)
        self._invalidate_sub_agent_detail(activity, step)

    def _render_sub_agent_delta(self, event: AgentEvent) -> None:
        """Render a sub-agent's reasoning or prose from the event stream.

        The main agent's deltas are recording-only here because this TUI renders
        them from ``process_message_stream``. A sub-agent's generator is consumed
        inside ``AgentTool`` instead, so for delegated work these events are the
        only copy the TUI ever sees.
        """
        activity = self._ensure_sub_agent_activity(event)
        text = str(event.content.get("text") or "")
        if event.event_type == KnownEventType.THINKING_DELTA:
            step = self._apply_sub_agent_thinking(activity, event, text)
        else:
            step = self._apply_sub_agent_response(activity, event, text)
        self._refresh_sub_agent_entry(activity)
        self._invalidate_sub_agent_detail(activity, step)

    def _apply_sub_agent_thinking(
        self, activity: SubAgentActivity, event: AgentEvent, text: str
    ) -> ConversationEntry | None:
        activity.last_activity = "thinking"
        activity.current_action = "thinking"
        return self._accumulate_sub_agent_stream(activity, "thinking", event, text)

    def _apply_sub_agent_response(
        self, activity: SubAgentActivity, event: AgentEvent, text: str
    ) -> ConversationEntry | None:
        activity.current_action = "responding"
        if event.uuid and text:
            # Keep only a bounded tail. The card shows just the last
            # SUB_AGENT_TAIL_CHARS (whitespace-collapsed), so storing the whole
            # response via `get()+text` per delta was pure O(n^2) waste that froze
            # the UI on long reasoning streams. A small multiple of the display
            # window preserves the truncation/ellipsis behavior at O(1) per delta.
            tail_cap = theme.SUB_AGENT_TAIL_CHARS * 4
            buffer = (activity.stream_buffers.get(event.uuid, "") + text)[-tail_cap:]
            activity.stream_buffers[event.uuid] = buffer
            activity.active_stream_uuid = event.uuid
        return self._accumulate_sub_agent_stream(activity, "assistant", event, text)

    def _record_sub_agent_tool_step(
        self, activity: SubAgentActivity, message_type: str, content: dict
    ) -> ConversationEntry:
        """Capture a sub-agent tool_call/result/error as a ConversationEntry step,
        pairing call->result by tool_call_id exactly like _add_tool_message.

        Sub-agent tool events always carry a stable tool_call_id (the emitter sets it from
        tool_execution_id). The no-id branch is a defensive fallback: a call always gets its
        own step, and a result/error attaches to the most recent unpaired same-name call so
        distinct executions of the same tool can never collide onto one shared step.
        """
        tool_name = str(content.get("tool_description") or content.get("tool_name") or "tool")
        tool_call_id = str(content.get("tool_call_id") or "").strip()
        tool_subject = sanitize_tool_subject(content.get("tool_subject"))
        tool_display = sanitize_tool_display(content.get("tool_display"))
        tool_error_kind = str(content.get("tool_error_kind") or "") or None
        text = str(content.get("text") or "")
        if message_type == "tool_call":
            entry_content = text or f"Calling {tool_name}"
            full_content = ""
            complete = False
        elif message_type == "tool_error":
            entry_content = self._truncate_tool_text(text)
            full_content = self._capped_tool_text(text)
            complete = True
        else:  # tool_result
            entry_content = self._tool_result_preview(text)
            full_content = self._capped_tool_text(text)
            complete = True

        step = None
        if tool_call_id:
            step = activity.tool_steps.get(tool_call_id)
        elif message_type != "tool_call":
            step = self._last_unpaired_sub_agent_tool_step(activity, tool_name)
        if step is None:
            step = ConversationEntry(
                kind=message_type,
                content=entry_content,
                complete=complete,
                tool_name=tool_name,
                tool_call_id=tool_call_id or None,
                tool_subject=tool_subject,
                tool_display=tool_display,
                tool_error_kind=tool_error_kind,
                full_content=full_content,
            )
            activity.steps.append(step)
            if tool_call_id:
                activity.tool_steps[tool_call_id] = step
            self._attach_pending_sub_agent_edit_preview(activity, step)
            return step
        step.kind = message_type
        step.content = entry_content
        step.complete = complete
        step.tool_name = tool_name
        step.tool_subject = tool_subject or step.tool_subject
        step.tool_display = tool_display or step.tool_display
        step.tool_error_kind = tool_error_kind
        step.full_content = full_content or step.full_content
        self._attach_pending_sub_agent_edit_preview(activity, step)
        return step

    def _last_unpaired_sub_agent_tool_step(
        self, activity: SubAgentActivity, tool_name: str
    ) -> Optional[ConversationEntry]:
        """Most recent still-running tool step for a tool name (name-based result pairing)."""
        for step in reversed(activity.steps):
            if step.kind == "tool_call" and not step.complete and step.tool_name == tool_name:
                return step
        return None

    def _accumulate_sub_agent_stream(
        self, activity: SubAgentActivity, kind: str, event: AgentEvent, text: str
    ) -> ConversationEntry | None:
        return self._accumulate_stream_entry(
            activity.steps,
            activity.stream_steps,
            kind=kind,
            chunk_uuid=str(event.uuid or ""),
            text=text,
            complete=not event.is_streaming,
            merge_into_completed_no_uuid=True,
        )

    def _note_sub_agent_tool_stream(self, event: AgentEvent) -> None:
        activity = self._ensure_sub_agent_activity(event)
        tool_name = str(event.content.get("tool_name") or event.content.get("tool_description") or "tool")
        is_complete = bool(event.content.get("is_complete"))
        activity.last_activity = f"{tool_name} done" if is_complete else f"{tool_name} streaming"
        self._refresh_sub_agent_entry(activity)

    def _note_sub_agent_context(self, event: AgentEvent) -> None:
        """Record a sub-agent's context-window usage on its own card, so it never
        overwrites the main agent's context indicator on the status dashboard."""
        activity = self._ensure_sub_agent_activity(event)
        content = event.content
        activity.context_percentage = self._as_optional_float(content.get("usage_percentage"))
        activity.context_input_tokens = self._as_optional_int(content.get("input_tokens"))
        self._refresh_sub_agent_entry(activity)
        self._invalidate_sub_agent_detail(activity)

    def _note_sub_agent_status(self, event: AgentEvent) -> None:
        """Surface a sub-agent's status notice (e.g. provider overload) on its card,
        keeping it off the main activity line."""
        activity = self._ensure_sub_agent_activity(event)
        message = str(event.content.get("message") or "").strip()
        if message:
            activity.last_activity = message
            if activity.status == "running":
                activity.current_action = message
        self._refresh_sub_agent_entry(activity)
        self._invalidate_sub_agent_detail(activity)

    def _refresh_sub_agent_entry(self, activity: SubAgentActivity, *, force: bool = False) -> None:
        activity.entry.content = self._format_sub_agent_content(activity)
        self._invalidate_conversation(activity.entry)
        if force:
            self._flush_conversation_render()

    def _format_sub_agent_content(self, activity: SubAgentActivity) -> str:
        header = Text.from_markup(self._sub_agent_header(activity)).plain
        body = "\n".join(self._sub_agent_body_lines(activity))
        return f"{header}\n{body}" if body else header

    def _format_sub_agent_renderable(self, activity: SubAgentActivity) -> Text | Group:
        return self._entry_renderable(
            self._sub_agent_header(activity),
            "\n".join(self._sub_agent_body_lines(activity)),
        )

    def _sub_agent_header(self, activity: SubAgentActivity) -> str:
        if activity.finished_at is not None:
            elapsed = max(0.0, activity.finished_at - activity.started_at)
        else:
            elapsed = max(0.0, self._now() - activity.started_at)
        duration = self._format_turn_duration(elapsed)

        if activity.status == "running":
            color, state = Color.ACCENT, f"running {theme.g(Glyph.BULLET_SEP)} {duration}"
        elif activity.status == "completed":
            color, state = Color.SUCCESS, f"completed in {duration}"
        elif activity.status == "failed":
            color, state = Color.ERROR, f"failed after {duration}"
        else:
            color, state = Color.WARNING, f"stopped after {duration}"

        return theme.role_header(
            Glyph.SUB_AGENT,
            escape(activity.agent_name),
            color,
            state=f"#{activity.index} {theme.g(Glyph.BULLET_SEP)} {state}",
            detail=self._format_sub_agent_routing(activity) or None,
        )

    def _format_sub_agent_routing(self, activity: SubAgentActivity) -> str:
        """Compact routing label: [provider/]model[ (effort)]; "" when unreported.

        The provider prefix appears only when it differs from the session's own
        provider; a parent-pinned override is tinted ACCENT (still dim in situ).
        """
        routing = activity.routing
        if routing is None:
            return ""
        label = escape(routing.model)
        session_provider = getattr(getattr(self, "_status_state", None), "provider", None)
        if routing.provider != session_provider:
            label = f"{escape(routing.provider)}/{label}"
        if routing.effort:
            label = f"{label} ({escape(routing.effort)})"
        if routing.overridden:
            label = f"[{Color.ACCENT}]{label}[/{Color.ACCENT}]"
        return label

    def _sub_agent_body_lines(self, activity: SubAgentActivity) -> list[str]:
        sep = theme.g(Glyph.BULLET_SEP)
        body_lines: list[str] = []
        parent = self._sub_agent_parent_label(activity)
        if parent:
            body_lines.append(f"Parent: {parent}")
        if activity.task:
            task = activity.task
            if len(task) > theme.SUB_AGENT_TASK_PREVIEW_CHARS:
                task = f"{task[: theme.SUB_AGENT_TASK_PREVIEW_CHARS]}{theme.g(Glyph.ELLIPSIS)}"
            body_lines.append(f"Task: {task}")
        tools_line = f"{activity.tool_calls} tool{'' if activity.tool_calls == 1 else 's'}"
        if activity.tokens is not None:
            tools_line += f" {sep} {self._format_token_count(activity.tokens)} tok"
        if activity.context_percentage is not None:
            tools_line += f" {sep} ctx {activity.context_percentage:.0f}%"
        if activity.last_activity:
            tools_line += f" {sep} last: {activity.last_activity}"
        body_lines.append(tools_line)
        if activity.status == "running" and activity.current_action:
            body_lines.append(f"{theme.g(Glyph.TOOL)} now: {activity.current_action}")
        if activity.status == "running" and activity.active_stream_uuid:
            tail = activity.stream_buffers.get(activity.active_stream_uuid, "")
            tail = " ".join(tail.split())
            if tail:
                if len(tail) > theme.SUB_AGENT_TAIL_CHARS:
                    tail = f"{theme.g(Glyph.ELLIPSIS)}{tail[-theme.SUB_AGENT_TAIL_CHARS :]}"
                body_lines.append(tail)
        if any(step.kind != "sub_agent_task" for step in activity.steps):
            body_lines.append(messages.SUB_AGENT_INSPECT_HINT)

        return body_lines

    def _sub_agent_parent_label(self, activity: SubAgentActivity) -> str:
        parent_id = activity.parent_agent_id
        if parent_id is None:
            return ""
        if parent_id == "root":
            return "root"
        parent = self._sub_agent_activities.get(parent_id)
        if parent is not None:
            return f"#{parent.index} {parent.agent_name}"
        return parent_id

    def _format_token_count(self, tokens: int) -> str:
        """Compact token count for cards/roster: 980, 3.1k, 1.2M."""
        if tokens < 1000:
            return str(tokens)
        if tokens < 1_000_000:
            return f"{tokens / 1000:.1f}k".replace(".0k", "k")
        return f"{tokens / 1_000_000:.1f}M".replace(".0M", "M")

    def _invalidate_sub_agent_detail(self, activity: SubAgentActivity, step: ConversationEntry | None = None) -> None:
        screen = self._sub_agent_inspector
        if screen is not None:
            screen.note_activity_updated(activity, step)

    def _sub_agent_activity_for_entry(self, entry: ConversationEntry) -> Optional[SubAgentActivity]:
        for activity in self._sub_agent_activities.values():
            if activity.entry is entry:
                return activity
        return None

    def _running_sub_agents(self) -> list[SubAgentActivity]:
        return [a for a in self._sub_agent_activities.values() if a.status == "running"]

    def _refresh_sub_agent_activity_status(self) -> None:
        running = self._running_sub_agents()
        if running:
            if len(running) == 1:
                text = messages.RUNNING_SUB_AGENT.format(name=running[0].agent_name, index=running[0].index)
            else:
                text = messages.RUNNING_SUB_AGENTS.format(count=len(running))
            self._update_activity_progress(text, state=TurnState.RUNNING_SUB_AGENTS)
        elif self._turn_active:
            self._update_activity_progress(messages.WORKING, state=TurnState.GENERATING)

    def _finalize_sub_agent_activities(self, status: str = "stopped") -> None:
        """Mark still-running sub-agents as finished (no lifecycle event arrives on cancel)."""
        changed = False
        for activity in self._sub_agent_activities.values():
            if activity.status == "running" and not activity.background:
                activity.status = status
                activity.finished_at = self._now()
                activity.entry.complete = True
                self._finish_sub_agent_terminal_steps(activity)
                activity.entry.content = self._format_sub_agent_content(activity)
                self._invalidate_conversation(activity.entry)
                self._invalidate_sub_agent_detail(activity)
                changed = True
        if changed:
            self._flush_conversation_render()

    def _tick_running_sub_agents(self) -> None:
        running = self._running_sub_agents()
        if not running:
            return
        for activity in running:
            activity.entry.content = self._format_sub_agent_content(activity)
            self._invalidate_conversation(activity.entry)

    # ---- workflow cards ("gigacode") ------------------------------------------

    def _handle_workflow_start(self, content: dict) -> None:
        run_id = str(content.get("workflow_run_id") or "")
        if not run_id or run_id in self._workflow_activities:
            return
        phases: list[PhaseState] = []
        for raw in content.get("phases") or []:
            # meta.phases entries may be dicts ({title, detail}) or bare strings;
            # extract_meta only guarantees name+description, so guard the shape.
            if isinstance(raw, dict):
                title = str(raw.get("title") or "").strip()
                detail = str(raw.get("detail") or "").strip()
            else:
                title, detail = str(raw).strip(), ""
            if title:
                phases.append(PhaseState(title=title, detail=detail))
        entry = ConversationEntry(kind="workflow", content="", complete=False)
        activity = WorkflowActivity(
            run_id=run_id,
            name=str(content.get("name") or "workflow"),
            description=str(content.get("description") or ""),
            entry=entry,
            phases=phases,
            started_at=self._now(),
        )
        self._workflow_activities[run_id] = activity
        entry.content = self._format_workflow_content(activity)
        self._add_conversation_entry(entry)

    def _handle_workflow_phase(self, content: dict) -> None:
        title = str(content.get("text") or "").strip()
        activity = self._workflow_for_run(content)
        if title:
            self._update_activity_progress(f"workflow: {title}", state=TurnState.RUNNING_SUB_AGENTS)
        if activity is None or not title:
            return
        # phase() calls are sequential, so a new explicit phase retires the prior one.
        if activity.current_phase and activity.current_phase != title:
            prev = activity.phase_by_title(activity.current_phase)
            if prev is not None and prev.state == "active":
                prev.state = "done"
        phase = activity.phase_by_title(title)
        if phase is None:
            phase = PhaseState(title=title)
            activity.phases.append(phase)
        if phase.state == "pending":
            phase.state = "active"
        activity.current_phase = title
        self._refresh_workflow_entry(activity)

    def _handle_workflow_log(self, content: dict) -> None:
        message = str(content.get("text") or "").strip()
        activity = self._workflow_for_run(content)
        if activity is None or not message:
            return
        activity.latest_log = message
        self._refresh_workflow_entry(activity)

    def _handle_workflow_end(self, content: dict) -> None:
        activity = self._workflow_for_run(content)
        if activity is None:
            return
        status = str(content.get("status") or "completed")
        activity.status = status
        activity.finished_at = self._now()
        activity.current_phase = ""
        for phase in activity.phases:
            if status == "failed":
                # Only an in-flight phase failed; phases never reached stay pending.
                if phase.state == "active":
                    phase.state = "failed"
            elif phase.state in {"active", "pending"}:
                phase.state = "done"
        activity.entry.complete = True
        self._refresh_workflow_entry(activity, force=True)

    def _workflow_for_run(self, content: dict) -> Optional[WorkflowActivity]:
        run_id = str(content.get("workflow_run_id") or "")
        return self._workflow_activities.get(run_id) if run_id else None

    def _note_workflow_sub_agent(self, activity: SubAgentActivity) -> None:
        """Roll a workflow sub-agent's phase/tokens into its workflow card.

        sub_agent_info carries workflow_run_id + phase for every workflow-dispatched
        agent; consuming it here drives per-phase agent counts and marks a phase active
        even when the script used the agent(phase=...) kwarg (which emits no phase event).
        """
        card = self._workflow_activities.get(activity.workflow_run_id) if activity.workflow_run_id else None
        if card is None:
            return
        self._recompute_workflow_rollup(card)
        self._refresh_workflow_entry(card)

    def _recompute_workflow_rollup(self, card: WorkflowActivity) -> None:
        """Idempotently derive agent counts + tokens for a card from its sub-agents."""
        members = [a for a in self._sub_agent_activities.values() if a.workflow_run_id == card.run_id]
        card.agent_count = len(members)
        card.tokens = sum(a.tokens for a in members if isinstance(a.tokens, int))
        by_phase: dict[str, list[SubAgentActivity]] = {}
        for member in members:
            by_phase.setdefault(member.workflow_phase, []).append(member)
        for phase in card.phases:
            members_for_phase = by_phase.get(phase.title, [])
            phase.agents_total = len(members_for_phase)
            phase.agents_done = sum(1 for a in members_for_phase if a.status != "running")
            if members_for_phase and phase.state == "pending":
                phase.state = "active"
        # Phases that exist only via the agent(phase=...) kwarg, never declared in meta.
        for title, members_for_phase in by_phase.items():
            if title and card.phase_by_title(title) is None:
                card.phases.append(
                    PhaseState(
                        title=title,
                        state="active",
                        agents_total=len(members_for_phase),
                        agents_done=sum(1 for a in members_for_phase if a.status != "running"),
                    )
                )

    def _refresh_workflow_entry(self, activity: WorkflowActivity, *, force: bool = False) -> None:
        activity.entry.content = self._format_workflow_content(activity)
        self._invalidate_conversation(activity.entry)
        if force:
            self._flush_conversation_render()

    def _workflow_activity_for_entry(self, entry: ConversationEntry) -> Optional[WorkflowActivity]:
        for activity in self._workflow_activities.values():
            if activity.entry is entry:
                return activity
        return None

    def _tick_running_workflows(self) -> None:
        for activity in self._workflow_activities.values():
            if activity.status == "running":
                activity.entry.content = self._format_workflow_content(activity)
                self._invalidate_conversation(activity.entry)

    def _finalize_workflow_activities(self, status: str = "stopped") -> None:
        """Mark still-running workflow cards as finished (workflow_end never arrives on cancel)."""
        changed = False
        for activity in self._workflow_activities.values():
            if activity.status == "running":
                activity.status = status
                activity.finished_at = self._now()
                activity.current_phase = ""
                if status == "completed":
                    for phase in activity.phases:
                        if phase.state in {"active", "pending"}:
                            phase.state = "done"
                # On a stop/cancel, leave phase glyphs as they were — an interrupted
                # phase stays "active" rather than misreporting as done or pending.
                activity.entry.complete = True
                activity.entry.content = self._format_workflow_content(activity)
                self._invalidate_conversation(activity.entry)
                changed = True
        if changed:
            self._flush_conversation_render()

    def _workflow_phase_glyph(self, phase: PhaseState) -> tuple[str, str]:
        if phase.state == "done":
            return Glyph.CHECK, Color.SUCCESS
        if phase.state == "failed":
            return Glyph.CROSS, Color.ERROR
        if phase.state == "active":
            return Glyph.RUNNING, Color.ACCENT
        return Glyph.PENDING, Color.MUTED

    def _workflow_header(self, activity: WorkflowActivity) -> str:
        if activity.finished_at is not None:
            elapsed = max(0.0, activity.finished_at - activity.started_at)
        else:
            elapsed = max(0.0, self._now() - activity.started_at)
        duration = self._format_turn_duration(elapsed)
        sep = theme.g(Glyph.BULLET_SEP)
        if activity.status == "running":
            color, state = Color.ACCENT, f"running {sep} {duration}"
        elif activity.status == "completed":
            color, state = Color.SUCCESS, f"completed in {duration}"
        elif activity.status == "failed":
            color, state = Color.ERROR, f"failed after {duration}"
        else:
            color, state = Color.WARNING, f"stopped after {duration}"
        return theme.role_header(
            Glyph.PLAN,
            escape(activity.name or "workflow"),
            color,
            state=f"workflow {sep} {state}",
        )

    def _workflow_footer_line(self, activity: WorkflowActivity) -> str:
        sep = theme.g(Glyph.BULLET_SEP)
        bits: list[str] = []
        if activity.status == "running" and activity.current_phase:
            bits.append(f"now: {activity.current_phase}")
        if activity.agent_count:
            bits.append(f"{activity.agent_count} agent{'' if activity.agent_count == 1 else 's'}")
        if activity.tokens:
            bits.append(f"{self._format_token_count(activity.tokens)} tok")
        if activity.latest_log:
            log = activity.latest_log
            if len(log) > theme.SUB_AGENT_TASK_PREVIEW_CHARS:
                log = f"{log[: theme.SUB_AGENT_TASK_PREVIEW_CHARS]}{theme.g(Glyph.ELLIPSIS)}"
            bits.append(log)
        return f" {sep} ".join(bits)

    def _workflow_phase_rows(self, activity: WorkflowActivity) -> list[Text]:
        sep = theme.g(Glyph.BULLET_SEP)
        indent = " " * theme.TRANSCRIPT_INDENT
        rows: list[Text] = []
        for phase in activity.phases:
            glyph, color = self._workflow_phase_glyph(phase)
            line = Text()
            line.append(indent)
            line.append(f"{theme.g(glyph)} ", style=color)
            title_style = "bold" if phase.state == "active" else ("dim" if phase.state == "pending" else "")
            line.append(phase.title, style=title_style)
            if phase.detail:
                line.append(f"  {sep} {phase.detail}", style="dim")
            if phase.agents_total:
                line.append(f"  {sep} {phase.agents_done}/{phase.agents_total} agents", style="dim")
            rows.append(line)
        return rows

    def _format_workflow_renderable(self, activity: WorkflowActivity) -> Group:
        parts: list = [Text.from_markup(self._workflow_header(activity))]
        if activity.description:
            parts.append(self._format_indented_text(activity.description, style="dim"))
        parts.extend(self._workflow_phase_rows(activity))
        footer = self._workflow_footer_line(activity)
        if footer:
            parts.append(self._format_indented_text(footer, style="dim"))
        return Group(*parts)

    def _format_workflow_content(self, activity: WorkflowActivity) -> str:
        header = Text.from_markup(self._workflow_header(activity)).plain
        lines = [header]
        if activity.description:
            lines.append(activity.description)
        for phase in activity.phases:
            glyph, _ = self._workflow_phase_glyph(phase)
            row = f"{theme.g(glyph)} {phase.title}"
            if phase.detail:
                row += f" — {phase.detail}"
            if phase.agents_total:
                row += f" ({phase.agents_done}/{phase.agents_total} agents)"
            lines.append(row)
        footer = self._workflow_footer_line(activity)
        if footer:
            lines.append(footer)
        return "\n".join(lines)

    def _tool_result_preview(self, text: str) -> str:
        # The entry header already conveys completion; the body is just the preview.
        return self._truncate_tool_text(text)

    def _truncate_tool_text(self, text: str) -> str:
        if len(text) <= theme.TOOL_RESULT_PREVIEW_CHARS:
            return text
        return f"{text[: theme.TOOL_RESULT_PREVIEW_CHARS]}{theme.g(Glyph.ELLIPSIS)}"

    def _capped_tool_text(self, text: str) -> str:
        if len(text) <= theme.TOOL_FULL_CONTENT_CAP_CHARS:
            return text
        return f"{text[: theme.TOOL_FULL_CONTENT_CAP_CHARS]}{theme.g(Glyph.ELLIPSIS)}"

    def _tool_stream_preview(self, text: str) -> str:
        if len(text) <= theme.TOOL_STREAM_PREVIEW_CHARS:
            return text
        notice = messages.STREAM_TRUNCATED.format(chars=theme.TOOL_STREAM_PREVIEW_CHARS)
        return f"{notice}\n{text[-theme.TOOL_STREAM_PREVIEW_CHARS :]}"

    def _invalidate_conversation(self, entry: Optional[ConversationEntry] = None) -> None:
        """Mark the conversation dirty and coalesce re-renders.

        Hot paths (stream chunks, tool updates, sub-agent ticks) call this
        instead of rendering directly, so rapid event bursts produce at most
        one flush per coalesce interval, and a flush only touches new or
        changed entry widgets.
        """
        if entry is not None:
            self._dirty_entry_ids.add(entry.entry_id)
        if self._render_pending:
            return
        self._render_pending = True
        interval = self._render_coalesce_interval(entry)
        try:
            self.set_timer(
                interval,
                self._flush_conversation_render,
                name="conversation-render",
            )
        except Exception:
            # Timers are unavailable before the app is running; render directly.
            self._flush_conversation_render()

    def _render_coalesce_interval(self, entry: Optional[ConversationEntry]) -> float:
        """Back off the flush cadence for very large live entries and for a late loop.

        Each flush makes Textual re-measure the auto-height streaming widget (O(height)),
        so for big reasoning streams fewer, larger flushes beat ~20/sec full re-measures.
        Length lags one flush (deltas materialize at flush time), which is fine: the entry
        only grows, so the cadence steps up within one interval of crossing a threshold.
        The load-paced interval is a floor under both size tiers: whichever backoff is
        larger wins.
        """
        paced = self._flush_pacer.interval()
        if entry is None:
            return paced
        size = len(entry.content)
        if size >= tui_pacing.RENDER_COALESCE_LARGE_CHARS:
            return max(paced, tui_pacing.RENDER_COALESCE_INTERVAL_LARGE)
        if size >= tui_pacing.RENDER_COALESCE_MEDIUM_CHARS:
            return max(paced, tui_pacing.RENDER_COALESCE_INTERVAL_MEDIUM)
        return paced

    def _get_transcript_window(self) -> tui_widgets.ScrollbackWindow:
        """The lazily-created scrollback window bounding mounted transcript widgets."""
        window = self._transcript_window
        if window is None:
            window = tui_widgets.ScrollbackWindow(
                self._conversation,
                self._make_entry_widget,
                max_mounted=theme.TRANSCRIPT_WINDOW_MAX,
                trim_chunk=theme.TRANSCRIPT_WINDOW_TRIM_CHUNK,
                expand_chunk=theme.TRANSCRIPT_WINDOW_EXPAND_CHUNK,
            )
            self._transcript_window = window
        return window

    @property
    def _entry_widgets(self) -> dict[str, tui_widgets.ConversationEntryWidget | tui_widgets.ToolEntryWidget]:
        """Mounted entry widgets in transcript order."""
        return self._get_transcript_window().widgets

    def _maybe_expand_transcript_window(self) -> None:
        """Mount older transcript entries when the user scrolls near the top."""
        # A pending tail anchor that no longer follows must not swallow paging
        # input, especially if the reader has already reached the mounted top.
        if self._modal_cover_active or (self._conversation_anchor_pending and self._conversation.auto_follow_bottom):
            return
        window = self._transcript_window
        if window is None:
            return
        window.expand_up(self.conversation_entries)

    def _maybe_expand_transcript_window_down(self) -> None:
        window = self._transcript_window
        if not self._modal_cover_active and window is not None:
            window.expand_down(self.conversation_entries)

    def _restore_transcript_tail(self) -> None:
        window = self._transcript_window
        if not self._modal_cover_active and window is not None:
            window.show_tail(self.conversation_entries)
        self._schedule_conversation_bottom_anchor()

    def _flush_conversation_render(self) -> None:
        if not self._render_pending:
            return
        self._render_pending = False
        if self._modal_cover_active:
            # A full-screen modal (sub-agent inspector, settings, ...) covers the
            # transcript: skip all widget work — reflowing the hidden screen is
            # pure burn. One windowed rebuild catches up when the modal closes.
            self._transcript_sync_pending = True
            self._dirty_entry_ids.clear()
            return
        try:
            view = self._conversation
        except Exception:
            # A coalesced flush can fire after the widget is unmounted (e.g. on exit).
            self._dirty_entry_ids.clear()
            return
        if not view.is_attached or view._pruning:
            # Textual marks the subtree pruning before removing its children.
            # The view can still be attached while entry titles are already gone.
            self._dirty_entry_ids.clear()
            return

        should_follow = bool(getattr(view, "auto_follow_bottom", False)) or view.is_at_bottom()
        window = self._get_transcript_window()

        # Fast path for the common streaming case: the transcript shape is unchanged
        # and only already-mounted entries need their renderables refreshed.
        if (
            self._dirty_entry_ids
            and len(self.conversation_entries) == self._rendered_entry_count
            and all(entry_id in window.widgets for entry_id in self._dirty_entry_ids)
        ):
            window.refresh_dirty(self._dirty_entry_ids)
            if should_follow:
                self._schedule_conversation_bottom_anchor()
            else:
                self._update_jump_button()
            return

        window.sync(self.conversation_entries, self._dirty_entry_ids, follow_bottom=should_follow)
        self._rendered_entry_count = len(self.conversation_entries)
        if should_follow:
            self._schedule_conversation_bottom_anchor()
        else:
            self._update_jump_button()

    def _render_conversation(self) -> None:
        """Full rebuild of the conversation view (restore, reset, startup changes)."""
        self._render_pending = False
        self._dirty_entry_ids.clear()
        if self._modal_cover_active:
            self._transcript_sync_pending = True
            return
        try:
            view = self._conversation
        except Exception:
            return
        if not view.is_attached or view._pruning:
            return
        had_rendered_entries = bool(self._entry_widgets)
        should_follow = (
            not had_rendered_entries or bool(getattr(view, "auto_follow_bottom", False)) or view.is_at_bottom()
        )
        self._get_transcript_window().rebuild(self.conversation_entries)
        self._rendered_entry_count = len(self.conversation_entries)
        if should_follow:
            self._schedule_conversation_bottom_anchor()
        else:
            view.set_auto_follow(False)
            self._update_jump_button()

    def _make_entry_widget(self, entry: ConversationEntry) -> ConversationEntryWidget | ToolEntryWidget:
        if entry.kind == "startup":
            return StartupEntryWidget(
                entry,
                self._startup_title,
                self._startup_summary,
                self._format_startup_entry,
                self._startup_recent_sessions,
            )
        if (entry.origin or {}).get("kind") == "subagent_completion":
            # Keep the full delivery projection for replay/export, but never dump
            # its report into the visible transcript without explicit disclosure.
            return ToolEntryWidget(entry, self._background_completion_title)
        if entry.kind in {"tool_call", "tool_result", "tool_error"}:
            return ToolEntryWidget(
                entry,
                self._tool_entry_title,
                self._tool_preview_renderable,
                title_for_width=self._tool_entry_title,
                preview_for_width=self._tool_preview_renderable,
            )
        if entry.kind == "thinking":
            return ToolEntryWidget(entry, self._thinking_entry_title)
        if entry.kind == "compaction_summary":
            return ToolEntryWidget(entry, self._compaction_summary_title)
        if entry.kind == "sub_agent":
            return SubAgentEntryWidget(entry, self._format_conversation_entry)
        return ConversationEntryWidget(entry, self._format_conversation_entry)

    def _background_completion_title(self, entry: ConversationEntry) -> str:
        # Both live and restored projections use this header. The opaque job ID
        # stays in the expanded body, not in the compact completion row.
        job_id = (entry.origin or {}).get("job_id", "")
        label = entry.content.partition("\n\n")[0].removesuffix(":").removesuffix(f" ({job_id})")
        status = label.rsplit(" ", 1)[-1]
        color = {
            "completed": Color.SUCCESS,
            "failed": Color.ERROR,
            "cancelled": Color.WARNING,
            "interrupted": Color.WARNING,
        }.get(status, Color.TOOL)
        return theme.role_header(Glyph.SUB_AGENT, escape(label), color, detail="report")

    def _compaction_summary_title(self, entry: ConversationEntry) -> str:
        return theme.role_header(Glyph.STATUS, messages.COMPACTION_SUMMARY_TITLE, Color.ACCENT)

    def _thinking_entry_title(self, entry: ConversationEntry) -> str:
        """Collapsed-thinking header: progress counters only, never the text.

        Streaming: `● Thinking · … · 1.2k words` (the growing count is the live
        progress signal). Complete: `● Thought · 12s · 1.2k words`; restored
        entries have no measured duration and drop the seconds segment.
        """
        sep = theme.g(Glyph.BULLET_SEP)
        details: list[str] = []
        if entry.complete and entry.elapsed_s is not None:
            seconds = int(round(entry.elapsed_s))
            details.append(f"{seconds // 60}m{seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s")
        if entry.word_count:
            details.append(f"{self._format_token_count(entry.word_count)} words")
        label = messages.THINKING_DONE_TITLE if entry.complete else messages.THINKING_TITLE
        state = None if entry.complete else theme.g(Glyph.ELLIPSIS)
        detail = f" {sep} ".join(details) if details else None
        return theme.role_header(Glyph.AGENT, label, Color.THINKING, state=state, detail=detail)

    def _schedule_conversation_bottom_anchor(self, *, update_button: bool = True) -> None:
        """Pin the transcript to the latest output after layout has settled."""
        try:
            view = self._conversation
        except Exception:
            return
        if not view.is_attached:
            return
        view.set_auto_follow(True)
        if getattr(self, "_conversation_anchor_pending", False):
            return
        self._conversation_anchor_pending = True

        def anchor_after_refresh() -> None:
            # A scroll away from the bottom can arrive between scheduling and
            # refresh. Explicit Jump requests follow again through the scheduler.
            if not view.is_attached or not view.auto_follow_bottom:
                self._conversation_anchor_pending = False
                return
            # Textual anchoring bottom-aligns even a short transcript (negative
            # scroll offset). A fresh startup card belongs at the top instead.
            fresh = len(self.conversation_entries) <= 2 and all(
                entry.kind in {"startup", "progress"} for entry in self.conversation_entries
            )
            # A refused resume adds a visible system notice, not a conversation.
            # Keep the choices in place so the next click still hits the same row.
            fresh = fresh or (
                bool(self._startup_recent_sessions())
                and all(entry.kind in {"startup", "progress", "system"} for entry in self.conversation_entries)
            )
            view.anchor(not fresh)
            if fresh:
                view.scroll_to(y=0, animate=False, immediate=True)
            self._conversation_anchor_pending = False
            if update_button:
                self.call_after_refresh(self._update_jump_button)

        self.call_after_refresh(anchor_after_refresh)

    def _update_jump_button(self) -> None:
        try:
            view = self._conversation
            bar = self.query_one("#jump_to_bottom", JumpToBottomBar)
        except Exception:
            return
        should_display = (not bool(getattr(view, "auto_follow_bottom", False))) and not view.is_at_bottom()
        if bar.display != should_display:
            bar.display = should_display
            try:
                self.call_after_refresh(self._update_jump_button)
            except Exception:
                pass

    def on_jump_to_bottom_bar_pressed(self, message: JumpToBottomBar.Pressed) -> None:
        self._restore_transcript_tail()

    def _format_conversation_entry(self, entry: ConversationEntry) -> RenderableType:
        """Render an entry.

        User and assistant messages open with an inline role glyph (`❯ ` / `● `)
        sized to the transcript indent, so bodies align at column 2 with no label
        line; thinking is bare dim-italic text at the same indent. Every other
        kind keeps the shared header grammar:
        <colored glyph> <bold label> [ · state] — body indented beneath.
        """
        if entry.kind == "startup":
            return self._format_startup_entry(entry)
        streaming = None if entry.complete else theme.g(Glyph.ELLIPSIS)
        if entry.kind == "user":
            return self._with_entry_images(
                self._format_indented_text(entry.content, prefix=(theme.g(Glyph.USER) + " ", Color.USER)),
                entry,
            )
        if entry.kind == "peer_message":
            sender = "peer"
            origin = entry.origin
            if isinstance(origin, dict) and origin.get("title"):
                sender = str(origin["title"])
            header = theme.role_header(theme.g(Glyph.SUB_AGENT), f"← {sender}", Color.TOOL)
            return self._with_entry_images(self._entry_renderable(header, entry.content), entry)
        if entry.kind == "assistant":
            prefix = (theme.g(Glyph.AGENT) + " ", Color.AGENT)
            if entry.complete and entry.content.strip():
                return self._with_entry_images(self._glyph_markdown_entry(prefix, entry.content), entry)
            if not entry.complete:
                return self._streaming_indented_renderable(entry, prefix=prefix)
            return self._with_entry_images(self._format_indented_text(entry.content, prefix=prefix), entry)
        if entry.kind == "thinking":
            if not entry.complete:
                return self._streaming_indented_renderable(entry, body_style="italic dim")
            return self._format_indented_text(entry.content, style="italic dim")
        if entry.kind == "progress":
            color = Color.ERROR if entry.tone == "error" else Color.WARNING
            header = theme.role_header(Glyph.STATUS, "Status", color, state=streaming)
            return self._entry_renderable(header, entry.content)
        if entry.kind == "queued":
            header = theme.role_header(Glyph.STATUS, "Queued", Color.ACCENT)
            return self._with_entry_images(self._entry_renderable(header, entry.content, body_style="dim"), entry)
        if entry.kind == "plan":
            header = theme.role_header(Glyph.PLAN, "Plan", Color.SUCCESS)
            if entry.content.strip():
                return self._markdown_entry(header, entry.content)
            return Text.from_markup(header)
        if entry.kind == "question":
            header = theme.role_header(Glyph.QUESTION, "Question", Color.ACCENT)
            return self._entry_renderable(header, entry.content)
        if entry.kind == "skill":
            header = theme.role_header(Glyph.PLAN, "Skill", Color.SUCCESS)
            return self._entry_renderable(header, entry.content)
        if entry.kind == "workflow":
            wf = self._workflow_activity_for_entry(entry)
            if wf is not None:
                return self._format_workflow_renderable(wf)
            return Text(entry.content)
        if entry.kind == "sub_agent_task":
            header = theme.role_header(Glyph.USER, "Task", Color.USER)
            return self._entry_renderable(header, entry.content)
        if entry.kind == "sub_agent":
            activity = self._sub_agent_activity_for_entry(entry)
            if activity is not None:
                return self._format_sub_agent_renderable(activity)
            return Text(entry.content)
        if entry.kind in TOOL_STATE_PRESENTATION:
            return self._format_tool_entry(entry)
        if entry.kind == "system":
            return Text(entry.content, style="dim")
        if entry.kind == "lsp":
            return self._markdown_entry(
                theme.role_header(Glyph.STATUS, "LSP", Color.ACCENT),
                entry.content,
            )
        return Text(entry.content)

    def _entry_renderable(
        self,
        header: str,
        body: Optional[str] = None,
        *,
        body_style: Optional[str] = None,
    ) -> Text | Group:
        header_text = Text.from_markup(header)
        if body is None:
            return header_text
        return Group(header_text, self._format_indented_text(body, style=body_style))

    def _entry_image_renderable(self, entry: ConversationEntry) -> RenderableType:
        parts = [self._terminal_images.render_block(entry.entry_id, block) for block in entry.ui_images]
        return Padding(Group(*parts), (0, 0, 0, theme.TRANSCRIPT_INDENT))

    def _with_entry_images(self, renderable: RenderableType, entry: ConversationEntry) -> RenderableType:
        if not entry.ui_images:
            return renderable
        return Group(renderable, self._entry_image_renderable(entry))

    def _streaming_indented_renderable(
        self,
        entry,
        *,
        body_style: Optional[str] = None,
        prefix: Optional[tuple[str, str]] = None,
    ) -> Text:
        """Indented body for a still-streaming entry, built incrementally (O(delta) per flush).

        Caches the rendered Text on the entry so each flush only appends the newly
        arrived characters instead of re-splitting and re-rendering the whole buffer
        (the O(n^2) cliff). On completion the dispatcher routes to the canonical
        _format_indented_text/_glyph_markdown_entry instead.
        """
        state = entry.render_cache
        content = entry.content
        if (
            not isinstance(state, _IndentedRenderState)
            or state.style != body_style
            or state.prefix != prefix
            or state.length > len(content)
        ):
            # First render for this entry, a style/prefix change (e.g. theme switch
            # mid-stream), or a defensive shrink: fold the whole current buffer once.
            state = _IndentedRenderState(body_style, prefix)
            entry.render_cache = state
            self._extend_indented(state, content)
        elif state.length < len(content):
            self._extend_indented(state, content[state.length :])
        return state.text

    def _extend_indented(self, state: "_IndentedRenderState", delta: str) -> None:
        """Append ``delta`` to cached indented Text, matching _format_indented_text for "\\n".

        A pending newline is flushed (its new line materialized) as soon as another
        newline *or* content follows it; only a still-pending terminator at the very end
        is left unrendered, so the result equals ``_format_indented_text`` over the buffer.
        """
        if not delta and state.started:
            return
        indent = " " * theme.TRANSCRIPT_INDENT
        text = state.text

        def flush_deferred() -> None:
            if state.deferred_newline:
                text.append("\n")
                text.append(indent)
                state.deferred_newline = False

        if not state.started:
            if state.prefix is not None:
                text.append(state.prefix[0], style=state.prefix[1])
            else:
                text.append(indent)
            state.started = True

        for index, segment in enumerate(delta.split("\n")):
            if index > 0:
                # A "\n" boundary confirms any prior deferred line, then defers its own.
                flush_deferred()
                state.deferred_newline = True
            if segment:
                flush_deferred()
                text.append(segment, style=state.style)
        state.length += len(delta)

    def _markdown_entry(self, header: str, content: str) -> Group:
        return Group(
            Text.from_markup(header),
            Padding(
                RichMarkdown(content, code_theme=theme.markdown_code_theme()),
                (0, 0, 0, theme.TRANSCRIPT_INDENT),
            ),
        )

    def _glyph_markdown_entry(self, prefix: tuple[str, str], content: str) -> Table:
        """Markdown body opening with an inline role glyph.

        A two-column grid keeps the glyph at column 0 of the first line while
        every markdown line — including soft-wrapped ones — aligns at the
        transcript indent, matching the plain-Text glyph entries.
        """
        grid = Table.grid(expand=True)
        grid.add_column(width=theme.TRANSCRIPT_INDENT)
        grid.add_column(ratio=1)
        grid.add_row(
            Text(prefix[0], style=prefix[1]),
            RichMarkdown(content, code_theme=theme.markdown_code_theme()),
        )
        return grid

    def _format_startup_entry(self, entry: ConversationEntry) -> Text:
        rendered = Text()
        for line in entry.content.splitlines()[2:]:
            if rendered:
                rendered.append("\n")
            label, sep, value = line.partition(": ")
            if sep and label and len(label) <= 18:
                rendered.append(f"{label}: ", style=Color.MUTED)
                rendered.append(value)
            else:
                rendered.append(line, style=Color.MUTED)
        return rendered

    def _format_tool_entry(self, entry: ConversationEntry) -> Text | Group:
        header = self._tool_entry_title(entry)
        if not entry.content:
            return Text.from_markup(header)
        return self._entry_renderable(header, entry.content)

    @staticmethod
    def _tool_entry_title(entry: ConversationEntry, width: int | None = None) -> str:
        return tool_title(entry, width)[0].markup

    def _tool_preview_renderable(self, entry: ConversationEntry, width: int | None = None) -> Optional[Group]:
        """Inline diff/file-head preview for an edit tool, or None to hide the preview region."""
        previews = edit_previews(entry.edit_preview)
        paths = entry_paths(entry)
        parts: list[RenderableType] = []
        if previews:
            try:
                show_path = len(paths) != 1 or len(previews) != 1
                parts = [self._build_edit_preview(preview, show_path=show_path, width=width) for preview in previews]
                seen = {preview.get("path") for preview in previews}
                if show_path:
                    parts.extend(path_label(path, width) for path in paths if path not in seen)
            except Exception:
                parts = []
        elif len(paths) > 1:
            # Pending, failed, binary/no-op, and restored patches may have no
            # diff events. Keep their files identifiable without a title list.
            parts.extend(path_label(path, width) for path in paths)
        if entry.ui_images:
            parts.append(self._entry_image_renderable(entry))
        return Group(*parts) if parts else None

    def _build_edit_preview(self, preview: dict, *, show_path: bool = True, width: int | None = None) -> Group:
        kind = str(preview.get("kind") or "")
        path = str(preview.get("path") or "file")
        lines = preview.get("lines") or []
        more = int(preview.get("more") or 0)

        counts = Text()
        if kind == "diff":
            counts.append(f"+{int(preview.get('adds') or 0)}", style=Color.SUCCESS)
            counts.append(" ")
            counts.append(f"-{int(preview.get('dels') or 0)}", style=Color.ERROR)
        meta = Text()
        if show_path:
            path_width = None if width is None else max(0, width - (counts.cell_len + 2 if counts else 0))
            meta.append_text(path_label(path, path_width))
        if counts:
            if meta:
                meta.append("  ")
            meta.append_text(counts)

        if kind == "head":
            code = "\n".join(str(row[1]) for row in lines if isinstance(row, (list, tuple)) and len(row) >= 2)
            body = self._edit_preview_code(code, str(preview.get("language") or "text"))
        else:
            body = self._edit_preview_diff(lines)

        parts: list = [meta, body] if meta else [body]
        if more > 0:
            footer = Text(f"{theme.g(Glyph.ELLIPSIS)} +{more} more lines", style="dim")
            parts.append(footer)
        return Group(*parts)

    def _edit_preview_diff(self, lines: list) -> Text:
        styles = {"add": Color.SUCCESS, "del": Color.ERROR, "meta": "dim", "context": "dim"}
        rendered = Text()
        for index, row in enumerate(lines):
            if isinstance(row, (list, tuple)) and len(row) >= 2:
                tag, text = str(row[0]), str(row[1])
            else:
                tag, text = "context", str(row)
            if index:
                rendered.append("\n")
            rendered.append(text, style=styles.get(tag))
        return rendered

    def _edit_preview_code(self, code: str, language: str):
        try:
            from rich.syntax import Syntax

            return Syntax(
                code,
                language or "text",
                theme=theme.markdown_code_theme(),
                background_color="default",
                word_wrap=False,
            )
        except Exception:
            # Unknown lexer / pathological content: fall back to plain text.
            rendered = Text()
            for index, line in enumerate(code.split("\n")):
                if index:
                    rendered.append("\n")
                rendered.append(line)
            return rendered

    def _format_indented_text(
        self,
        content: str,
        style: Optional[str] = None,
        prefix: Optional[tuple[str, str]] = None,
    ) -> Text:
        indent = " " * theme.TRANSCRIPT_INDENT
        lines = content.splitlines() or [""]
        rendered = Text()
        for index, line in enumerate(lines):
            if index:
                rendered.append("\n")
                rendered.append(indent)
            elif prefix is not None:
                rendered.append(prefix[0], style=prefix[1])
            else:
                rendered.append(indent)
            if line:
                rendered.append(line, style=style)
        return rendered
