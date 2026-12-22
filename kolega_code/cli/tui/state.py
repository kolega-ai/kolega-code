"""State models and presentation helpers for the Textual UI."""

from __future__ import annotations

import itertools
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

from kolega_code.llm.models import ImageBlock
from kolega_code.permissions import PermissionMode, PermissionRequest, PermissionRuleOption

from ..provider_registry import UI_DEFAULT_MODEL, UI_DEFAULT_PROVIDER
from ..theme import Color, TOOL_FULL_CONTENT_CAP_CHARS
from .constants import BUILD_INTERACTION_MODE
from .terminal_display import TerminalDisplayNormalizer


class TurnState(str, Enum):
    """Explicit lifecycle state of the active turn, shown on the status dashboard."""

    IDLE = "Idle"
    GENERATING = "Generating"
    THINKING = "Thinking"
    RUNNING_TOOL = "Running tool"
    RUNNING_SUB_AGENTS = "Running sub-agents"
    WAITING_FOR_USER = "Waiting for input"
    STOPPING = "Stopping"
    STOPPED = "Stopped"
    ERROR = "Error"


# Role colors are stored as Color attribute NAMES (not values) so they resolve
# against the active theme at render time instead of snapshotting it at import;
# see theme.apply_theme(), which reassigns the Color attributes on theme switch.
TURN_STATE_STYLES = {
    TurnState.IDLE: "SUCCESS",
    TurnState.STOPPING: "WARNING",
    TurnState.STOPPED: "WARNING",
    TurnState.ERROR: "ERROR",
}

TOOL_STATE_PRESENTATION = {
    "tool_call": ("running", "ACCENT"),
    "tool_result": ("done", "SUCCESS"),
    "tool_error": ("failed", "ERROR"),
}


def turn_state_color(state: TurnState) -> str:
    """Live role color for a turn state (resolves against the active theme)."""
    return getattr(Color, TURN_STATE_STYLES.get(state, "ACCENT"))


def tool_state_presentation(kind: str, *, error_kind: Optional[str] = None) -> tuple[str, str]:
    """(state label, live role color) for a tool-entry kind."""
    if kind == "tool_error" and error_kind == "invalid_arguments":
        return "invalid call", Color.WARNING
    label, attr = TOOL_STATE_PRESENTATION.get(kind, ("running", "ACCENT"))
    return label, getattr(Color, attr)


_ENTRY_ID_COUNTER = itertools.count(1)


def _next_entry_id() -> str:
    return f"entry-{next(_ENTRY_ID_COUNTER)}"


@dataclass
class ConversationEntry:
    kind: str
    content: str
    complete: bool = True
    uuid: Optional[str] = None
    tool_name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_subject: str = ""  # bounded, sanitized input subject; never raw tool arguments
    tool_display: dict[str, list[str] | str] = field(default_factory=dict)  # safe paths / command, not raw args
    tool_error_kind: Optional[str] = None
    tone: Optional[str] = None  # "warning" | "error" styling hint for progress entries
    full_content: str = ""  # untruncated tool output for expand-on-demand (capped)
    edit_preview: Optional[dict] = None  # UI-only structured diff/head preview for edit tools (not persisted)
    ui_images: tuple[ImageBlock, ...] = field(default_factory=tuple, compare=False, repr=False)
    entry_id: str = field(default_factory=_next_entry_id)  # UI-only widget key, not persisted
    # Streaming buffers (UI-only, excluded from equality/repr). Deltas accumulate in
    # stream_parts and are joined into content once per render flush, not per chunk, to
    # avoid O(n^2) attribute concatenation. render_cache holds the incrementally-built
    # indented renderable so each flush appends only the new text rather than re-splitting
    # the whole buffer. See transcript._apply_stream_chunk / _streaming_indented_renderable.
    stream_parts: list[str] = field(default_factory=list, compare=False, repr=False)
    render_cache: object = field(default=None, compare=False, repr=False)
    # Thinking-entry progress metadata: word_count grows per streamed delta (an
    # incremental counter, so the collapsed title never rescans the full text),
    # elapsed_s is stamped when the streamed segment completes. Restored entries
    # get word_count at creation and no elapsed_s.
    created_at: float = field(default_factory=time.monotonic, compare=False, repr=False)
    word_count: int = field(default=0, compare=False, repr=False)
    elapsed_s: Optional[float] = field(default=None, compare=False, repr=False)
    # Provenance for entries that did not originate from the local user —
    # e.g. {"kind": "peer", "session_id": ..., "title": ...}. UI-only display
    # metadata; excluded from equality like the other render caches.
    origin: Optional[dict] = field(default=None, compare=False, repr=False)
    # Startup disclosure state survives scrollback remounts, not session storage.
    startup_collapsed: bool = field(default=False, compare=False, repr=False)
    startup_details_expanded: bool = field(default=False, compare=False, repr=False)
    startup_auto_folded: bool = field(default=False, compare=False, repr=False)
    startup_tip_shown: bool = field(default=False, compare=False, repr=False)

    def materialize(self) -> str:
        """Fold any deferred stream deltas into ``content`` and return it.

        Streaming appends land in ``stream_parts`` (O(1)); they are joined into
        ``content`` once here — on each render flush and when the segment completes —
        rather than on every chunk, so growth stays O(n) instead of O(n^2)."""
        if self.stream_parts:
            self.content += "".join(self.stream_parts)
            self.stream_parts.clear()
        return self.content


@dataclass
class SubAgentTerminalEntry(ConversationEntry):
    output_limit: int = TOOL_FULL_CONTENT_CAP_CHARS
    output_parts: deque[str] = field(default_factory=deque, compare=False, repr=False)
    output_chars: int = field(default=0, compare=False, repr=False)
    output_head_offset: int = field(default=0, compare=False, repr=False)
    output_dirty: bool = field(default=False, compare=False, repr=False)
    normalizer: TerminalDisplayNormalizer = field(default_factory=TerminalDisplayNormalizer, compare=False, repr=False)

    def append_output(self, text: str) -> None:
        text = self.normalizer.feed(text)
        if not text:
            return
        text = text[-self.output_limit :]
        self.output_parts.append(text)
        self.output_chars += len(text)
        while self.output_chars > self.output_limit:
            excess = self.output_chars - self.output_limit
            remaining = len(self.output_parts[0]) - self.output_head_offset
            if remaining > excess:
                self.output_head_offset += excess
                self.output_chars -= excess
            else:
                self.output_parts.popleft()
                self.output_head_offset = 0
                self.output_chars -= remaining
        self.output_dirty = True

    def materialize(self) -> str:
        if self.output_dirty:
            self.content = self.full_content = "".join(self.output_parts)[self.output_head_offset :]
            self.output_dirty = False
        return self.content


@dataclass
class QueuedMessage:
    """One UI-local follow-up queued while the current turn is running.

    ``entry`` is the future transcript entry and stays out of
    ``conversation_entries`` until the queued message begins processing.

    ``text`` is what the agent receives. ``display_text`` is what the human
    sees in the queue preview and the future transcript entry; they differ for
    inputs carrying framing the model needs but the user does not (peer
    provenance preambles). ``origin`` is None for ordinary typed messages.
    """

    queue_id: str
    text: str
    attachments: list[dict] | None
    entry: ConversationEntry
    display_text: str
    origin: Optional[dict] = None

    @property
    def is_peer(self) -> bool:
        return isinstance(self.origin, dict) and self.origin.get("kind") == "peer"


@dataclass
class SessionFileChange:
    """One UI-only file edit preview captured during the live TUI session."""

    index: int
    path: str
    preview: dict
    tool_name: str = ""
    tool_call_id: str = ""
    agent_id: str = ""
    agent_name: str = ""
    source_label: str = "Agent"
    created_at: float = 0.0


@dataclass(frozen=True)
class PendingWorkspaceSwitch:
    """A committed workspace switch waiting for the current turn to end.

    ``switch_worktree`` persists the journal boundary and session metadata
    mid-turn, but the agent cannot be rebuilt while its own turn is running,
    so the turn lifecycle applies the rebuild once the stream finishes.
    """

    new_root: Path
    old_root: Path
    branch: str  # new checkout's branch, "" when detached
    old_branch: str  # previous checkout's branch, "" when detached
    previous_active_metadata: Optional[str]  # session.active_project_path before the commit


@dataclass(frozen=True)
class SubAgentRouting:
    """Effective provider/model/effort route for one dispatched sub-agent."""

    provider: str
    model: str
    effort: Optional[str] = None
    overridden: bool = False  # parent explicitly pinned this route via model_override

    @classmethod
    def from_info(cls, info: Optional[Mapping[str, Any]]) -> Optional["SubAgentRouting"]:
        """Parse event sub_agent_info; tolerates old/partial shapes by returning None.

        Ordinary dispatch keys effort as "thinking_effort"; workflow dispatch keys
        it as "effort" — both are accepted here.
        """
        if not isinstance(info, Mapping):
            return None
        effective = info.get("effective_routing")
        if not isinstance(effective, Mapping):
            return None
        provider = effective.get("provider")
        model = effective.get("model")
        if not isinstance(provider, str) or not provider.strip() or not isinstance(model, str) or not model.strip():
            return None
        effort = effective.get("thinking_effort", effective.get("effort"))
        if not isinstance(effort, str) or not effort.strip():
            effort = None
        return cls(
            provider=provider.strip(),
            model=model.strip(),
            effort=effort,
            overridden=info.get("requested_routing") is not None,
        )


@dataclass
class SubAgentActivity:
    """Live display state for one dispatched sub-agent."""

    agent_id: str
    agent_name: str
    task: str
    index: int  # display ordinal within the turn: #1, #2, ...
    entry: ConversationEntry  # kind="sub_agent", updated in place
    task_full: str = ""  # untruncated task, shown as the first step in the inspector
    status: str = "running"  # running | completed | failed | stopped
    background: bool = False
    tool_calls: int = 0
    last_activity: str = ""
    started_at: float = 0.0
    finished_at: Optional[float] = None
    stream_buffers: dict[str, str] = field(default_factory=dict)  # chunk uuid -> accumulated text
    active_stream_uuid: Optional[str] = None
    # Full captured trajectory for the inspector. Steps are ConversationEntry objects so
    # the existing entry widgets/renderers display them verbatim. They live on the activity
    # (not in the top-level conversation) so the main transcript stays an append-only summary.
    steps: list[ConversationEntry] = field(default_factory=list)
    tool_steps: dict[str, ConversationEntry] = field(default_factory=dict)  # tool_call_id/name -> step
    terminal_steps: dict[str, SubAgentTerminalEntry] = field(default_factory=dict)
    stream_steps: dict[str, ConversationEntry] = field(default_factory=dict)  # chunk uuid -> step
    pending_edit_previews: dict[str, dict] = field(default_factory=dict)  # tool_call_id -> preview payload
    tokens: Optional[int] = None  # cumulative tokens consumed, from lifecycle events
    # Context-window occupancy (how full this sub-agent's own context is right now),
    # from llm_context_update events. Distinct from cumulative `tokens` above.
    context_percentage: Optional[float] = None
    context_input_tokens: Optional[int] = None
    depth: int = 1
    parent_agent_id: Optional[str] = None
    parent_tool_call_id: Optional[str] = None
    routing: Optional[SubAgentRouting] = None  # effective model route, None when unreported
    current_action: str = ""  # live "now:" action while running
    workflow_run_id: str = ""  # set when dispatched by a workflow, for card rollup
    workflow_phase: str = ""  # the workflow phase this agent runs under


@dataclass
class PhaseState:
    """One stage of a workflow, shown as a checklist row on the workflow card."""

    title: str
    detail: str = ""
    state: str = "pending"  # pending | active | done | failed
    agents_total: int = 0
    agents_done: int = 0


@dataclass
class WorkflowActivity:
    """Live display state for one running workflow ("gigacode"), shown inline as a card."""

    run_id: str
    name: str
    description: str
    entry: ConversationEntry  # kind="workflow", updated in place
    phases: list[PhaseState] = field(default_factory=list)
    status: str = "running"  # running | completed | failed | stopped
    current_phase: str = ""
    latest_log: str = ""
    agent_count: int = 0
    tokens: int = 0
    started_at: float = 0.0
    finished_at: Optional[float] = None

    def phase_by_title(self, title: str) -> Optional[PhaseState]:
        for phase in self.phases:
            if phase.title == title:
                return phase
        return None


@dataclass
class PendingQuestion:
    """A planning question this client is currently showing.

    Like a permission prompt, identified by its control-channel request id: the
    tool's wait lives in the channel, so answering means responding to that id.
    """

    question: str
    options: list[str]  # selectable option labels; the selected label is the answer
    request_id: str
    descriptions: Optional[list[str]] = None  # per-option descriptions, parallel to options


@dataclass
class PendingApproval:
    """A permission prompt this client is currently showing.

    Identified by the control-channel request id rather than holding a future:
    the agent's wait lives in the channel, and this client answers it by
    responding to that id like any other frontend would.
    """

    request: PermissionRequest
    rule_options: list[PermissionRuleOption]
    request_id: str


@dataclass
class PendingModelSelection:
    provider: str
    options: list[tuple[str, str]]


@dataclass
class PendingEffortSelection:
    provider: str
    model: str
    options: list[tuple[str, str]]


@dataclass
class PendingThemeSelection:
    # (display name, value); value == display name for themes.
    options: list[tuple[str, str]]


@dataclass
class StatusDashboardState:
    provider: str = UI_DEFAULT_PROVIDER
    model: str = UI_DEFAULT_MODEL
    thinking_effort: Optional[str] = None
    mode: str = BUILD_INTERACTION_MODE
    permission_mode: str = PermissionMode.ASK.value
    gigacode_enabled: bool = False
    goal: Optional[str] = None
    loop: Optional[str] = None
    turn_state: TurnState = TurnState.IDLE
    activity: str = "Ready"
    input_tokens: Optional[int] = None
    max_tokens: Optional[int] = None
    usage_percentage: Optional[float] = None
    compression_threshold: Optional[float] = None
    alert_level: str = "normal"
    context_note: str = ""
    is_compacting: bool = False
    compaction_message: str = ""


@dataclass(frozen=True)
class TuiExitAction:
    """Post-quit action executed by the CLI launcher after Textual exits cleanly."""

    kind: Literal["restart", "update_and_restart"]
    session_id: str
    project_path: Path
