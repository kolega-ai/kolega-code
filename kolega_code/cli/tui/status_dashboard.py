"""Status dashboard and turn timer behavior for the CLI TUI."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Optional

from rich.cells import cell_len
from rich.markup import escape
from rich.text import Text
from textual.content import Content
from textual.widgets import Static

from kolega_code.agent import AgentEvent
from kolega_code.llm.pricing import usage_cost_summary

from .. import messages, theme
from ..theme import Color, Glyph
from . import app_base as tui_app_base
from . import state as tui_state
from .turn_status import TurnStatus
from .background_status import BackgroundStatus

if TYPE_CHECKING:
    from kolega_code.llm.ledger import UsageLedger, UsageSnapshot


class StatusDashboardMixin(tui_app_base.KolegaAppBase):
    _status_usage_snapshot: tuple[UsageLedger, UsageSnapshot] | None = None
    _last_status_session: tuple[Static, str] | None = None
    _last_status_dashboard: tuple[Static, str] | None = None
    _last_status_usage: tuple[Static, str] | None = None

    @property
    def _status_session(self) -> Static:
        return self.query_one("#status_session", Static)

    @property
    def _status_dashboard(self) -> Static:
        return self.query_one("#status_dashboard", Static)

    @property
    def _turn_status(self) -> TurnStatus:
        return self.query_one("#turn_status", TurnStatus)

    @property
    def _status_usage(self) -> Static:
        return self.query_one("#status_usage", Static)

    def _refresh_status_dashboard(self) -> None:
        self._refresh_metadata()
        self._refresh_shortcut_context()
        provider, model = self._startup_model()
        self._status_state.provider = provider
        self._status_state.model = model
        self._status_state.thinking_effort = self._startup_thinking_effort()
        self._status_state.mode = self.interaction_mode
        self._status_state.permission_mode = self.permission_mode.value
        self._status_state.gigacode_enabled = self._gigacode_enabled
        self._status_state.goal = self._goal_summary()
        self._status_state.loop = self._loop_summary()
        try:
            session_widget = self._status_session
            session_card = self._format_session_card()
            if self._last_status_session != (session_widget, session_card):
                session_widget.update(session_card)
                self._last_status_session = (session_widget, session_card)

            dashboard_widget = self._status_dashboard
            dashboard_card = self._format_status_dashboard()
            if self._last_status_dashboard != (dashboard_widget, dashboard_card):
                dashboard_widget.update(dashboard_card)
                self._last_status_dashboard = (dashboard_widget, dashboard_card)

            usage_widget = self._status_usage
            usage_lines = self._usage_summary_lines()
            if self._last_status_usage != (usage_widget, usage_lines):
                usage_widget.update(usage_lines)
                self._last_status_usage = (usage_widget, usage_lines)
                self.query_one("#status_usage_section").set_class(
                    usage_lines == messages.STATUS_USAGE_EMPTY_MESSAGE, "empty-state"
                )
        except Exception:
            return

    def _format_session_card(self) -> str:
        session_name = escape(getattr(self.session, "name", "") or "")
        session_title = escape(getattr(self.session, "title", "") or "")
        session_id_short = escape(str(getattr(self.session, "session_id", ""))[:8])

        if session_title and session_title != session_name:
            return f"[bold]{session_title}[/bold]\n[dim]{session_name} · {session_id_short}[/dim]"
        return f"[bold]{session_name or session_id_short}[/bold] [dim]({session_id_short})[/dim]"

    def _format_status_dashboard(self) -> str:
        state = self._status_state
        disconnected = self.config is None
        provider_model = (
            messages.DISCONNECTED_MODEL
            if disconnected
            else (f"{state.provider}/{state.model}" if state.model else state.provider)
        )
        effort = state.thinking_effort or "not supported"
        mode = state.mode.title()
        permission_mode = state.permission_mode.title()
        gigacode = "On" if state.gigacode_enabled else "Off"
        turn_style = theme.textual_color(tui_state.turn_state_color(state.turn_state))
        context_style = theme.textual_color(self._context_style(state.usage_percentage, state.compression_threshold))

        def label(text: str) -> str:
            return theme.styled_textual(text, Color.MUTED)

        goal_line = ""
        if state.goal:
            goal_line = f"{label('Goal')} [bold]{escape(state.goal)}[/bold]\n"
        loop_line = ""
        if state.loop:
            loop_line = f"{label('Loop')} [bold]{escape(state.loop)}[/bold]\n"
        if state.usage_percentage is None:
            context_lines = label(f"Context · {messages.STATUS_CONTEXT_EMPTY_MESSAGE}")
        else:
            percentage = f"{state.usage_percentage:.1f}%"
            token_line = self._context_token_line(state.input_tokens, state.max_tokens)
            threshold = self._compression_threshold_line(state.compression_threshold)
            context_lines = (
                f"{label('Context')}\n[{context_style}]{self._context_bar(state.usage_percentage)}[/] "
                f"[bold {context_style}]{percentage}[/]\n"
                f"{token_line}\n"
                f"{theme.styled_textual(threshold, Color.MUTED)}"
            )
        if state.context_note:
            note_style = theme.textual_color(self._context_note_style(state.alert_level))
            context_lines += f"\n[{note_style}]{escape(state.context_note)}[/{note_style}]"

        if state.is_compacting:
            indicator = escape(state.compaction_message or messages.COMPACTING)
            context_lines += f"\n[{Color.ACCENT}]{theme.g(Glyph.RUNNING)} {indicator}[/{Color.ACCENT}]"

        turn_line = (
            f"{label('Turn')} [{turn_style}]{theme.g(Glyph.STATUS)}[/{turn_style}] "
            f"[bold]{escape(state.turn_state.value)}[/bold]"
        )
        worktree_line = ""
        worktree = self._worktree_summary()
        if worktree:
            worktree_line = f"{label(messages.STATUS_WORKTREE_LABEL)} [bold]{escape(worktree)}[/bold]\n"

        return (
            f"{label('Model')}\n[bold]{escape(provider_model)}[/bold]\n\n"
            f"{label('Thinking effort')} [bold]{escape(effort)}[/bold]\n"
            f"{label('Mode')} [bold]{mode}[/bold]\n"
            f"{label('Permissions')} [bold]{permission_mode}[/bold]\n"
            f"{label('Gigacode')} [bold]{gigacode}[/bold]\n"
            f"{goal_line}"
            f"{loop_line}"
            f"{worktree_line}"
            f"{turn_line}\n\n"
            f"{context_lines}\n\n"
            f"{label('Activity')}\n"
            f"{escape(messages.DISCONNECTED_ACTIVITY if disconnected else state.activity)}"
        )

    def _usage_summary_lines(self) -> str:
        """Content of the Usage card: journal-derived baseline + live run.

        The baseline (``session.usage``) is derived once at load and never
        includes this process's run (the accounting marker is written after
        load), so adding the live ledger snapshot cannot double-count.
        """
        baseline = self.session.usage or {}
        ledger = self._usage_ledger
        cached = self._status_usage_snapshot
        if cached is not None and cached[0] is ledger and cached[1].revision == ledger.revision:
            live = cached[1]
        else:
            live = ledger.snapshot()
            self._status_usage_snapshot = (ledger, live)

        def combined(key: str) -> int:
            base = baseline.get(key)
            return (base if isinstance(base, int) else 0) + getattr(live, key)

        coverage = baseline.get("coverage") or {}
        partial = (
            isinstance(coverage, dict)
            and any(value for key, value in coverage.items() if key not in {"accounted_runs", "full"})
        ) or bool(
            getattr(live, "unreported", 0)
            or getattr(live, "open", 0)
            or getattr(live, "partial", 0)
            or getattr(live, "missing", 0)
        )
        # No requests is different from a request with zero/unreported tokens.
        # Historical partial coverage must remain visible even with zero totals.
        if not partial and not any(
            combined(key)
            for key in (
                "requests",
                "failed",
                "total_tokens",
                "input_tokens",
                "output_tokens",
                "cache_read_input_tokens",
                "cache_write_input_tokens",
                "reasoning_output_tokens",
            )
        ):
            return messages.STATUS_USAGE_EMPTY_MESSAGE

        total = combined("total_tokens")
        session_line = f"Session: [bold]{self._format_token_count(total)}[/bold] tokens"
        if partial:
            # Turns journaled before accounting existed: totals are a floor.
            session_line += theme.styled_textual(" (partial)", Color.MUTED)

        split_line = (
            f"In {self._format_token_count(combined('input_tokens'))}"
            f" · Out {self._format_token_count(combined('output_tokens'))}"
        )
        cache_reads = combined("cache_read_input_tokens")
        input_total = combined("input_tokens")
        hit_pct = 100.0 * cache_reads / input_total if input_total else 0.0
        cache_line = f"Cache reads {self._format_token_count(cache_reads)} · Cache hit {hit_pct:.2f}%"

        requests_line = f"Requests: {combined('requests'):,}"
        failed = combined("failed")
        if failed:
            requests_line += " · " + theme.styled_textual(f"{failed:,} failed", Color.ERROR)

        prior_costs = baseline.get("costs") or ({"complete": False} if baseline else {})
        cost_line = usage_cost_summary(prior_costs, getattr(live, "costs", None))
        return f"{session_line}\n{split_line}\n{cache_line}\n{requests_line}" + (
            f"\n{escape(cost_line)}" if cost_line else ""
        )

    def _worktree_summary(self) -> str:
        """``name (branch)`` when this session runs in a linked worktree, else "".

        Several instances working in sibling worktrees are otherwise
        indistinguishable in the dashboard. Reads only the cached diff scope,
        so it never shells out on the UI thread.
        """
        scope = self._session_diff_scope
        if scope is None or not scope.linked_worktree or not scope.root_label:
            return ""
        return f"{scope.root_label} ({scope.branch})" if scope.branch else scope.root_label

    def _context_bar(self, usage_percentage: float) -> str:
        return theme.context_bar(usage_percentage)

    def _context_token_line(self, input_tokens: Optional[int], max_tokens: Optional[int]) -> str:
        if input_tokens is None or max_tokens is None:
            return theme.styled_textual(messages.STATUS_TOKENS_UNKNOWN, Color.MUTED)
        return f"Tokens: {input_tokens:,} / {max_tokens:,}"

    def _compression_threshold_line(self, compression_threshold: Optional[float]) -> str:
        if compression_threshold is None:
            return "Compression threshold unknown"
        return f"Compresses at {compression_threshold:.0f}%"

    def _context_style(self, usage_percentage: Optional[float], compression_threshold: Optional[float]) -> str:
        if usage_percentage is None:
            return Color.SUCCESS
        if compression_threshold is not None and usage_percentage >= compression_threshold:
            return Color.ERROR
        if usage_percentage >= 60:
            return Color.WARNING
        return Color.SUCCESS

    def _context_note_style(self, alert_level: str) -> str:
        if alert_level.lower() in {"error", "critical"}:
            return Color.ERROR
        return Color.WARNING

    def _goal_summary(self) -> Optional[str]:
        """One-line goal summary for the status dashboard, or None when inactive."""
        goal = getattr(self, "_goal", None)
        if goal is None or not goal.condition:
            return None
        from ..goal import goal_status_label

        condition = goal.condition
        if len(condition) > 48:
            condition = condition[:47].rstrip() + "…"
        return f"{condition} ({goal_status_label(goal)})"

    def _set_status_activity(self, content: str, *, turn_state: Optional[tui_state.TurnState] = None) -> None:
        changed = False
        if content and self._status_state.activity != content:
            self._status_state.activity = content
            changed = True
        if turn_state is not None and self._status_state.turn_state != turn_state:
            self._status_state.turn_state = turn_state
            changed = True
        if changed:
            self._refresh_status_dashboard()

    def _apply_compaction_status(self, content: dict) -> None:
        """Toggle the 'compaction in progress' indicator and record finished
        summaries or automatic compaction failures in the transcript."""
        phase = str(content.get("phase") or "")
        if phase == "started":
            self._status_state.is_compacting = True
            message = content.get("message")
            self._status_state.compaction_message = (
                message if isinstance(message, str) and message else messages.COMPACTING
            )
        else:  # "finished" | "error"
            self._status_state.is_compacting = False
            self._status_state.compaction_message = ""
            if phase == "finished":
                self._last_compaction_error = None
                summary = content.get("summary")
                if isinstance(summary, str) and summary.strip():
                    self._add_conversation_entry(
                        tui_state.ConversationEntry(kind="compaction_summary", content=summary.strip())
                    )
            elif phase == "error":
                trigger = str(content.get("trigger") or "")
                reason = str(content.get("reason") or "")
                raw_message = content.get("message")
                detail = raw_message.strip() if isinstance(raw_message, str) else ""
                if (
                    trigger != "manual"
                    and reason not in ("too_few", "nothing_to_summarize")
                    and detail
                    and detail != getattr(self, "_last_compaction_error", None)
                ):
                    self._last_compaction_error = detail
                    warning = messages.AUTO_COMPACTION_FAILED.format(error=detail)
                    self._add_conversation_entry(
                        tui_state.ConversationEntry(kind="system", content=warning, tone="warning")
                    )
                    notify = getattr(self, "_notify_user", None)
                    if callable(notify):
                        notify(warning, severity="warning")
                if reason not in ("too_few", "nothing_to_summarize"):
                    check_drift = getattr(self, "_check_install_drift", None)
                    if callable(check_drift):
                        check_drift()
        self._refresh_status_dashboard()

    def _apply_context_status_update(self, content: dict) -> None:
        self._status_state.input_tokens = self._as_optional_int(content.get("input_tokens"))
        self._status_state.max_tokens = self._as_optional_int(content.get("max_tokens"))
        self._status_state.usage_percentage = self._as_optional_float(content.get("usage_percentage"))
        self._status_state.compression_threshold = self._as_optional_float(content.get("compression_threshold"))
        self._status_state.alert_level = str(content.get("alert_level") or "normal")
        message = content.get("message")
        self._status_state.context_note = message if isinstance(message, str) else ""
        self._refresh_status_dashboard()

    def _display_text_from_event(self, event: AgentEvent) -> str:
        for key in ("text", "message"):
            value = event.content.get(key)
            if isinstance(value, str):
                return value
        return ""

    def _as_optional_int(self, value: object) -> Optional[int]:
        try:
            return int(value) if value is not None else None  # pyright: ignore[reportArgumentType]
        except (TypeError, ValueError):
            return None

    def _as_optional_float(self, value: object) -> Optional[float]:
        try:
            return float(value) if value is not None else None  # pyright: ignore[reportArgumentType]
        except (TypeError, ValueError):
            return None

    def _now(self) -> float:
        return time.monotonic()

    def _start_turn_timer(self, status_text: str) -> None:
        if self._turn_timer is not None:
            self._turn_timer.stop()
        self._turn_started_at = self._now()
        self._turn_finished_duration = None
        self._turn_status_text = status_text
        self._turn_final_text = ""
        self._turn_final_state = tui_state.TurnState.IDLE
        self._spinner_frame = 0
        self._turn_timer = self.set_interval(
            theme.TURN_STATUS_SPINNER_INTERVAL, self._refresh_turn_status_strip, name="turn-status"
        )
        self._update_background_status_timer()
        self._refresh_turn_status_strip()

    def _complete_turn_timer(self, content: str, state: tui_state.TurnState = tui_state.TurnState.IDLE) -> None:
        if self._turn_timer is not None:
            self._turn_timer.stop()
            self._turn_timer = None
        if self._turn_started_at is None:
            return

        self._turn_finished_duration = max(0.0, self._now() - self._turn_started_at)
        duration = self._format_turn_duration(self._turn_finished_duration)
        self._turn_final_state = state
        if state is tui_state.TurnState.ERROR:
            self._turn_final_text = messages.ERRORED_AFTER.format(duration=duration)
        elif state in {tui_state.TurnState.STOPPED, tui_state.TurnState.STOPPING}:
            self._turn_final_text = messages.STOPPED_AFTER.format(duration=duration)
        else:
            self._turn_final_text = messages.DONE_IN.format(duration=duration)
        self._turn_started_at = None
        self._update_background_status_timer()
        self._refresh_turn_status_strip()

    def _clear_turn_status_strip(self) -> None:
        if self._turn_timer is not None:
            self._turn_timer.stop()
            self._turn_timer = None
        self._turn_started_at = None
        self._turn_finished_duration = None
        self._turn_status_text = ""
        self._turn_final_text = ""
        self._turn_final_state = tui_state.TurnState.IDLE
        self._update_background_status_timer()
        self._refresh_turn_status_strip()

    def _background_status(self) -> BackgroundStatus:
        return self._background_status_summary

    def _schedule_background_status_refresh(self) -> None:
        if self._background_status_refresh_pending or self._exit or not self.is_running:
            return
        self._background_status_refresh_pending = True
        self.call_next(self._sync_background_agent_status)

    def _sync_background_agent_status(self) -> None:
        self._background_status_refresh_pending = False
        if self._exit or self._pruning:
            return
        jobs = self._background_jobs
        if jobs is not self._background_status_owner:
            self._background_status_owner = jobs
            if jobs is None:
                self._background_acknowledged_failures.clear()
        self._background_status_rows = jobs.status_snapshot() if jobs is not None else []
        self._background_status_summary = BackgroundStatus.from_rows(
            self._background_status_rows,
            self._background_acknowledged_failures,
            delivery_failed=self._background_delivery_failed if jobs is not None else False,
        )
        if self._sub_agent_inspector is not None:
            self._sync_background_inspector_activities()
        self._update_background_status_timer()
        self._refresh_turn_status_strip()
        self._refresh_shortcut_context()

    def _update_background_status_timer(self) -> None:
        animate = (
            self._background_status().animating
            and self._turn_timer is None
            and not self._exit
            and self.animation_level != "none"
        )
        if animate and self._background_status_timer is None:
            self._background_status_timer = self.set_interval(
                0.25, self._refresh_turn_status_strip, name="background-status"
            )
        elif not animate and self._background_status_timer is not None:
            self._background_status_timer.stop()
            self._background_status_timer = None

    def _acknowledge_background_failure(self, key: str, *, completion_id: str | None = None) -> None:
        for row in self._background_status_rows:
            if (
                row["job_id"] == key
                and row["status"] in {"failed", "interrupted"}
                and (completion_id is None or row["completion_id"] == completion_id)
                and row["completion_id"] not in self._background_acknowledged_failures
            ):
                self._background_acknowledged_failures.add(row["completion_id"])
                self._sync_background_agent_status()
                break

    def on_turn_status_agents_requested(self, event: TurnStatus.AgentsRequested) -> None:
        event.stop()
        self.action_open_sub_agent()

    def on_turn_status_resized(self, event: TurnStatus.Resized) -> None:
        event.stop()
        self._refresh_turn_status_strip()

    def _refresh_turn_status_strip(self) -> None:
        if self._exit or self._pruning:
            return
        try:
            strip = self._turn_status
        except Exception:
            return
        if not strip.is_attached or strip._pruning:
            return

        self._update_background_status_timer()
        self._spinner_frame += 1
        content = self._turn_status_content(width=strip.content_size.width or None)
        available = self._background_status().visible
        strip.agents_available = available
        strip.tooltip = "Background agents — click or press Ctrl+G to inspect" if available else None
        strip.display = bool(content)
        if content != self._last_turn_status_content:
            self._last_turn_status_content = content
            # layout=False: the strip is a fixed one-line band (styles: height 1) and
            # only its text changes, so a full-screen reflow per spinner frame
            # is pure waste on large transcripts.
            # Rich and Textual use different markup grammars, particularly for
            # action metadata and literal brackets/backslashes in status text.
            strip.update(Content.from_rich_text(Text.from_markup(content, emoji=False)), layout=False)
        # Tick elapsed time on running sub-agents at most once per second so the
        # faster spinner cadence only touches this cheap status strip.
        now = self._now()
        if now - self._last_sub_agent_tick >= 1.0:
            self._last_sub_agent_tick = now
            self._tick_running_sub_agents()
            self._tick_running_workflows()

    def _turn_status_content(self, *, width: int | None = None) -> str:
        status = self._background_status()
        if not status.visible:
            return self._foreground_turn_status_content(width=width)
        frame = theme.g(Glyph.RUNNING)
        background = status.render(frame, width=width)
        prefix, shortcut = f"{frame} ", " · Ctrl+G"
        if status.animating and background.plain.startswith(prefix) and background.plain.endswith(shortcut):
            label_end = len(background) - len(shortcut)
            # Use a turn-independent clock so foreground turn boundaries
            # never restart the background sweep. Glyph and shortcut stay steady.
            label = self._turn_status.shimmer(background[len(prefix) : label_end], self._now())
            background = background[: len(prefix)] + label + background[label_end:]
        # Text.markup drops Style(meta=...) when serializing. Keep the action
        # tag explicit so both Rich and Textual preserve this exact hit region.
        background_markup = f'[@click="inspect_agents"]{background.markup}[/@click]'
        foreground = Text()
        if self._turn_started_at is not None:
            remaining = None if width is None else width - background.cell_len - 3
            if remaining is None or remaining >= 28:
                foreground = Text.from_markup(self._foreground_turn_status_content(width=remaining))
            elif remaining >= len("Esc interrupt"):
                # Keep a short foreground interrupt hint when the full status
                # would crowd the independently right-anchored agent indicator.
                foreground = Text("Esc interrupt", style="dim")
        # Reserve the same right-hand position even when no foreground status
        # is shown. Padding is deliberately outside the clickable action.
        gap = (3 if foreground else 0) if width is None else max(0, width - foreground.cell_len - background.cell_len)
        return foreground.markup + " " * gap + background_markup

    def _foreground_turn_status_content(self, *, width: int | None = None) -> str:
        if self._turn_started_at is not None:
            elapsed = max(0.0, self._now() - self._turn_started_at)
            status = self._turn_status_text or messages.WORKING
            frames = theme.spinner_frames()
            frame = frames[self._spinner_frame % len(frames)]
            separator = theme.g(Glyph.BULLET_SEP)
            meta = f"{separator} {self._format_turn_duration(elapsed)} {separator} {messages.TURN_INTERRUPT_HINT}"
            # Reserve room for the interrupt hint, even when activity text is long.
            # Rich counts terminal cells correctly for wide Unicode characters.
            label = Text(status.replace("\r", " ").replace("\n", " "))
            if width is not None:
                label.truncate(max(0, width - cell_len(f"{frame}  {meta}")), overflow="ellipsis")
            # Reuse the existing 80 ms repaint cadence. Only the activity label
            # shimmers; the elapsed time and interrupt hint remain steady.
            label = self._turn_status.shimmer(label, elapsed)
            return f"[{Color.ACCENT}]{frame}[/{Color.ACCENT}] {label.markup} [dim]{escape(meta)}[/dim]"
        if self._turn_final_text:
            if self._turn_final_state is tui_state.TurnState.ERROR:
                glyph, color = Glyph.CROSS, Color.ERROR
            elif self._turn_final_state in {tui_state.TurnState.STOPPED, tui_state.TurnState.STOPPING}:
                glyph, color = Glyph.CROSS, Color.WARNING
            else:
                glyph, color = Glyph.CHECK, Color.SUCCESS
            return f"[{color}]{theme.g(glyph)}[/{color}] {escape(self._turn_final_text)}"
        return ""

    def _format_turn_duration(self, seconds: float) -> str:
        total_seconds = max(0, int(seconds))
        minutes, remaining_seconds = divmod(total_seconds, 60)
        if minutes:
            return f"{minutes}m {remaining_seconds:02d}s"
        return f"{remaining_seconds}s"
