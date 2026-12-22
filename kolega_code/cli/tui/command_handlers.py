"""Slash-command and command-adjacent behavior for the CLI TUI."""

from __future__ import annotations

import asyncio
import os
from concurrent.futures import CancelledError as ExportCancelledError
from contextvars import copy_context
from functools import partial
from pathlib import Path
from typing import Awaitable, Callable, Literal, Optional


from kolega_code.agent import PromptExtension
from kolega_code.agent.custom_agents import discover_custom_agents, validate_custom_agent_models
from kolega_code.agent.prompt_dump import (
    dump_prompt_overrides,
    format_prompt_dump_result,
    format_prompt_list_result,
    format_prompt_validation_result,
    list_prompt_overrides,
    validate_prompt_overrides,
)
from kolega_code.agent.prompts import build_init_agents_prompt
from kolega_code.agent.handoff import HandoffCancelledError, generate_handoff_document
from kolega_code.auth import constants as chatgpt_constants
from kolega_code.auth.aws_sso import SsoAccountRole, SsoLoginError, run_sso_login_flow
from kolega_code.auth.chatgpt_oauth import run_login_flow
from kolega_code.config import AGENT_ROLE_BY_NAME, ModelProvider
from kolega_code.llm import bedrock
from kolega_code.llm.models import Message, TextBlock
from kolega_code.memory import MemoryUnavailableError
from kolega_code.permissions import normalize_permission_mode

from .. import messages, theme
from ..goal import (
    GOAL_CLEAR_ALIASES,
    build_goal_task_prompt,
    format_goal_status,
)
from ..loop import (
    LoopError,
    format_loop_status,
    parse_loop_command,
)
from ..provider_registry import (
    AGENT_ROLE_LABELS,
    UI_DEFAULT_PROVIDER,
    default_model_for_provider,
    default_ui_thinking_effort,
    get_ui_model,
    provider_has_featured_models,
    ui_model_options,
    ui_thinking_effort_options,
)
from ..skills import activated_skill_names, skill_activation_label
from ..slash_commands import SKILLS_LIST_COMMAND, TUI_COMMAND_NAMES, agent_command_names
from ..updater import check_for_update, update_status_message
from . import app_base as tui_app_base
from . import constants as tui_constants
from . import mcp_ops
from . import state as tui_state
from . import widgets as tui_widgets
from .terminal_images import image_blocks_from_attachments
from .bug_report import BugReportJob, diagnostics_summary_lines


MCP_USAGE = "Usage: /mcp [reconnect (<server>|all) | enable|disable (<server>|all) | import]"


class CommandHandlersMixin(tui_app_base.KolegaAppBase):
    def _tui_command_handlers(self) -> dict[str, Callable[[str], Awaitable[None]]]:
        return {
            "/attach": self._command_attach,
            "/agents": self._command_agents,
            "/detach": self._command_detach,
            "/init": self._command_init,
            "/plan": self._command_plan,
            "/build": self._command_build,
            "/sidebar": self._command_sidebar,
            "/settings": self._command_settings,
            "/context": self._command_context,
            "/memory": self._command_memory,
            "/permissions": self._command_permissions,
            "/model": self._command_model,
            "/effort": self._command_effort,
            "/lsp": self._command_lsp,
            "/mcp": self._command_mcp,
            "/login": self._command_login,
            "/logout": self._command_logout,
            "/gigacode": self._command_gigacode,
            "/web-search": self._command_web_search,
            "/websearch": self._command_web_search,
            "/goal": self._command_goal,
            "/loop": self._command_loop,
            "/tasks": self._command_tasks,
            "/peers": self._command_peers,
            "/rename": self._command_rename,
            "/retitle": self._command_retitle,
            "/prompts": self._command_prompts,
            "/queue-clear": self._command_queue_clear,
            "/rewind": self._command_rewind,
            "/handoff": self._command_handoff,
            "/theme": self._command_theme,
            "/share": self._command_share,
            "/copy": self._command_copy,
            "/diagnostics": self._command_diagnostics,
            "/bug": self._command_bug,
            "/version": self._command_version,
            "/update": self._command_update,
            "/restart": self._command_restart,
            "/quit": self._command_quit,
            "/exit": self._command_quit,
        }

    async def _handle_tui_slash_command(self, stripped_text: str, composer: tui_widgets.ChatComposer) -> bool:
        if not stripped_text.startswith("/"):
            return False
        command_text, _, args = stripped_text.partition(" ")
        handler = self._tui_command_handlers().get(command_text.lower())
        if handler is None:
            return False
        if command_text.lower() != "/model":
            self._cancel_pending_model_selection()
        if command_text.lower() != "/effort":
            self._cancel_pending_effort_selection()
        if command_text.lower() != "/theme":
            self._cancel_pending_theme_selection()
        composer.load_text("")
        await handler(args.strip())
        return True

    def _model_supports_vision(self) -> bool:
        """Safely check if the current agent's model supports vision input.

        Returns ``False`` when no agent is loaded (conservative: images won't
        work without a model, so a warning is the right default).
        """
        if self.agent is None:
            return False
        return getattr(self.agent, "supports_vision", False)

    def _format_vision_mismatch(self, template: str) -> str:
        model_config = getattr(self.agent, "primary_model_config", None)
        provider = getattr(model_config, "provider", None)
        provider_name = getattr(provider, "value", provider)
        model_name = getattr(model_config, "model", None)
        if provider_name and model_name:
            effective_model = f"{provider_name}/{model_name}"
        else:
            effective_model = model_name or "The current model"

        agent_name = getattr(self.agent, "agent_name", None)
        role = AGENT_ROLE_BY_NAME.get(agent_name or "")
        config = self.config
        if role is not None and config is not None and role.value in config.agent_models:
            role_label = AGENT_ROLE_LABELS[role]
            switch_guidance = f"open /settings and set Agent Models → {role_label} to a vision-capable model"
        else:
            switch_guidance = "use /model to switch to a vision-capable model"
        return template.format(model=effective_model, switch_guidance=switch_guidance)

    def _add_vision_mismatch_system_message(self, *, context: str) -> None:
        """Add a persistent warning to the transcript when images meet a non-vision model.

        ``context`` is ``"attachment"`` (new image attached) or ``"model_switch"``
        (switched to a non-vision model with images in history). Deduplicated per
        model session so repeated attachments don't spam the transcript — the
        composer hint still updates with each attachment (showing all names), but
        the transcript system message appears only once.
        """
        if self._vision_warning_shown:
            return
        if context == "attachment":
            message = self._format_vision_mismatch(
                "⚠ {model} does not support vision. Use /detach to remove image attachments or {switch_guidance}."
            )
        else:  # model_switch
            message = self._format_vision_mismatch(messages.MODEL_NON_VISION_IMAGE_HISTORY)
        self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=message, tone="warning"))
        self._vision_warning_shown = True

    def add_pending_image_attachment(self, attachment: dict) -> None:
        """Stash a pending image attachment for the next submitted message.

        Centralized vision check: when the current model does not support vision,
        shows a combined warning-tone hint (attachment confirmation + vision
        mismatch) and a persistent system message in the transcript. This is the
        single funnel for clipboard paste (Ctrl+Shift+V / Alt+V and on_paste) and
        /attach, so the warning is consistent across all three paths.
        """
        self._pending_image_attachments.append(attachment)
        names = ", ".join(a.get("path", "image") for a in self._pending_image_attachments)
        if not self._model_supports_vision():
            self._show_composer_hint(
                f"Attached: {names}. {self._format_vision_mismatch(messages.MODEL_NON_VISION_IMAGE_ATTACHED)}",
                tone="warning",
            )
            self._add_vision_mismatch_system_message(context="attachment")
        else:
            self._show_composer_hint(f"Attached images: {names} (press Enter to send, × to remove)", tone="info")

    async def _command_attach(self, args: str) -> None:
        """Attach an image: clipboard when no path is given, otherwise a file path.

        Empty args is the portable path under tmux / terminals that cannot
        deliver Ctrl+Shift+V — same system-clipboard reader as the key binding.
        """
        arg = args.strip()
        if not arg:
            await self._paste_clipboard_image_worker()
            return
        from pathlib import Path as _Path

        from kolega_code.utils.images import encode_image_file

        candidate = _Path(arg)
        if not candidate.is_absolute():
            candidate = (self.active_project_path / arg).resolve()
        attachment = encode_image_file(candidate)
        if attachment is None:
            self._show_composer_hint(
                f"Could not attach {arg}: not a supported image, missing, or too large (>20MB). "
                "Use /attach <path> or /attach with an image on the clipboard.",
                tone="warning",
            )
            return
        attachment["path"] = arg
        self.add_pending_image_attachment(attachment)

    async def _command_detach(self, args: str) -> None:
        """Remove all pending image attachments (clears the attach queue).

        The user has no other way to discard a pending image once attached,
        especially on a non-vision model where the image can't be sent.
        """
        if not self._pending_image_attachments:
            self._show_composer_hint("No pending image attachments to remove.", tone="info")
            return
        names = ", ".join(a.get("path", "image") for a in self._pending_image_attachments)
        count = len(self._pending_image_attachments)
        self._pending_image_attachments.clear()
        self._show_composer_hint(f"Removed {count} image attachment(s): {names}", tone="info")

    async def _paste_clipboard_image_worker(self) -> None:
        from kolega_code.cli.clipboard_image import read_clipboard_image
        from kolega_code.utils.images import MAX_IMAGE_BYTES, encode_image_attachment

        result = await read_clipboard_image()
        if result is None:
            self._show_composer_hint(messages.ATTACH_CLIPBOARD_EMPTY, tone="warning")
            return
        data, media_type = result
        if len(data) > MAX_IMAGE_BYTES:
            self._show_composer_hint(
                messages.ATTACH_TOO_LARGE.format(
                    size_mb=len(data) / (1024 * 1024), limit_mb=MAX_IMAGE_BYTES // (1024 * 1024)
                ),
                tone="warning",
            )
            return
        attachment = encode_image_attachment(data, media_type, path="clipboard")
        # Vision check is centralized in add_pending_image_attachment.
        self.add_pending_image_attachment(attachment)

    async def _command_plan(self, args: str) -> None:
        if self._mode_switch_blocked():
            return
        await self._set_interaction_mode(tui_constants.PLAN_INTERACTION_MODE)
        prompt = args.strip()
        if not prompt:
            return
        if self.agent is None:
            self._set_settings_status(messages.SETTINGS_REQUIRED, tone="warning")
            return
        attachments = self._build_mention_attachments(prompt)
        self._add_conversation_entry(
            tui_state.ConversationEntry(
                kind="user",
                content=prompt,
                ui_images=image_blocks_from_attachments(attachments),
            )
        )
        self.agent_worker = self.run_worker(
            self._process_message(prompt, attachments),
            name="kolega-turn",
            group="turns",
            exclusive=True,
        )

    async def _command_build(self, args: str) -> None:
        if self._mode_switch_blocked():
            return
        await self._set_interaction_mode(tui_constants.BUILD_INTERACTION_MODE)

    async def _command_gigacode(self, args: str) -> None:
        if self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_MODE_SWITCH)
            self._notify_user(messages.BLOCK_STOP_BEFORE_MODE_SWITCH, severity="warning")
            return
        if self.agent is None:
            self._set_settings_status(messages.SETTINGS_REQUIRED, tone="warning")
            return

        clean = args.strip().lower()
        if clean in ("", "toggle"):
            new_state = not self._gigacode_enabled
        elif clean in ("on", "enable", "enabled", "true"):
            new_state = True
        elif clean in ("off", "disable", "disabled", "false"):
            new_state = False
        else:
            self._notify_user("Usage: /gigacode [on|off]", severity="warning")
            return

        self._gigacode_enabled = new_state
        self.agent.apply_gigacode(new_state, self._gigacode_prompt_extension() if new_state else None)
        await self._save_session_async()

        if new_state:
            note = (
                "gigacode workflow orchestration enabled — I can now author multi-agent "
                "workflows with the run_workflow tool for large fan-out tasks."
            )
            if self.interaction_mode == tui_constants.PLAN_INTERACTION_MODE:
                note += " In plan mode, workflow sub-agents are read-only (parallel research only)."
        else:
            note = "gigacode workflow orchestration disabled."
        self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=note))
        self._update_mode_chrome()

    async def _command_web_search(self, args: str) -> None:
        if self.agent is None:
            self._set_settings_status(messages.SETTINGS_REQUIRED, tone="warning")
            return

        from kolega_code.cli.config import WEB_SEARCH_MODES

        clean = args.strip().lower()
        if not clean:
            mode = getattr(self.agent, "web_search_mode", "auto")
            state = self._web_search_state_note()
            self._add_conversation_entry(
                tui_state.ConversationEntry(kind="system", content=f"Web search mode: {mode} ({state}).")
            )
            return
        if clean not in WEB_SEARCH_MODES:
            self._notify_user("Usage: /web-search [auto|hosted|client|off]", severity="warning")
            return

        if self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_MODE_SWITCH)
            self._notify_user(messages.BLOCK_STOP_BEFORE_MODE_SWITCH, severity="warning")
            return
        self._web_search_mode = clean
        self.agent.apply_web_search_mode(clean)
        await self._save_session_async()
        self._add_conversation_entry(
            tui_state.ConversationEntry(
                kind="system",
                content=f"Web search mode set to {clean} ({self._web_search_state_note()}).",
            )
        )

    def _web_search_state_note(self) -> str:
        if getattr(self.agent, "hosted_web_search_active", False) or getattr(self.agent, "server_tools", None):
            return "hosted server-side search active; client web tools off"
        if getattr(self.agent, "client_web_tools_enabled", True):
            return "client web_search/web_fetch tools active"
        return "no web tools"

    def _gigacode_prompt_extension(self) -> PromptExtension:
        from kolega_code.agent.orchestration.guide import gigacode_prompt_extension

        return gigacode_prompt_extension()

    async def _command_goal(self, args: str) -> None:
        clean = args.strip()
        first, _, rest = clean.partition(" ")
        first_lower = first.lower()

        # /goal clear | stop | off | reset | none | cancel
        if first_lower in GOAL_CLEAR_ALIASES:
            if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
                self._show_composer_hint(messages.GOAL_BLOCK_STOP_FIRST)
                self._notify_user(messages.GOAL_BLOCK_STOP_FIRST, severity="warning")
                return
            if self._goal is None:
                self._add_conversation_entry(
                    tui_state.ConversationEntry(kind="system", content=messages.GOAL_NONE_ACTIVE)
                )
                return
            await self._clear_active_goal(note=messages.GOAL_CLEARED)
            return

        # /goal (no args) -> status
        if not clean:
            if self._goal is None:
                self._add_conversation_entry(
                    tui_state.ConversationEntry(kind="system", content=messages.GOAL_NONE_ACTIVE)
                )
            else:
                self._add_conversation_entry(
                    tui_state.ConversationEntry(kind="system", content=format_goal_status(self._goal))
                )
            return

        # Setting a goal requires a connected agent and an idle turn.
        if self.agent is None:
            self._set_settings_status(messages.GOAL_BLOCK_SETTINGS, tone="warning")
            return
        if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
            self._show_composer_hint(messages.GOAL_BLOCK_STOP_FIRST)
            self._notify_user(messages.GOAL_BLOCK_STOP_FIRST, severity="warning")
            return
        if self._scheduled_loop is not None and self._scheduled_loop.is_active:
            # Both drive the exclusive turn worker; see _command_loop.
            self._show_composer_hint(messages.GOAL_BLOCK_LOOP_ACTIVE)
            self._notify_user(messages.GOAL_BLOCK_LOOP_ACTIVE, severity="warning")
            return

        # /goal -p <condition> | /goal --print <condition> -> run to completion
        run_to_completion = False
        condition_text = clean
        if first_lower in ("-p", "--print"):
            run_to_completion = True
            condition_text = rest.strip()
        if not condition_text:
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=messages.GOAL_USAGE))
            return

        replacing = await self._activate_goal(condition_text, run_to_completion=run_to_completion)

        transcript = f"/goal {clean}"
        self._add_conversation_entry(tui_state.ConversationEntry(kind="user", content=transcript))
        if run_to_completion:
            self._add_conversation_entry(
                tui_state.ConversationEntry(kind="system", content=messages.GOAL_RUN_TO_COMPLETION)
            )
        self._add_conversation_entry(
            tui_state.ConversationEntry(
                kind="system",
                content=messages.GOAL_REPLACED if replacing else messages.GOAL_SET,
            )
        )

        # Kick off the first work turn; _process_message runs the goal loop after it.
        prompt = build_goal_task_prompt(condition_text)
        self.agent_worker = self.run_worker(
            self._process_message(prompt, turn_label=f"Goal: {condition_text}"),
            name="kolega-turn",
            group="turns",
            exclusive=True,
        )

    async def _command_loop(self, args: str) -> None:
        command = parse_loop_command(args)

        if command.action == "status":
            content = (
                messages.LOOP_NONE_ACTIVE if self._scheduled_loop is None else format_loop_status(self._scheduled_loop)
            )
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=content))
            return

        if command.action == "stop":
            if self._agent_execution_draining():
                self._show_composer_hint(messages.LOOP_BLOCK_STOP_FIRST)
                self._notify_user(messages.LOOP_BLOCK_STOP_FIRST, severity="warning")
                return
            if self._scheduled_loop is None or self._scheduled_loop.stopped:
                self._add_conversation_entry(
                    tui_state.ConversationEntry(kind="system", content=messages.LOOP_NONE_ACTIVE)
                )
                return
            await self._stop_loop(
                messages.LOOP_STOPPED.format(iterations=self._scheduled_loop.iterations), tone="info", notify=False
            )
            return

        if command.action == "usage" or command.spec is None:
            reason = f"{command.reason}\n\n" if command.reason else ""
            self._add_conversation_entry(
                tui_state.ConversationEntry(kind="system", content=f"{reason}{messages.LOOP_USAGE}", tone="warning")
            )
            return

        # Starting a loop requires a connected agent and an idle turn.
        if self.agent is None:
            self._set_settings_status(messages.LOOP_BLOCK_SETTINGS, tone="warning")
            return
        if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
            self._show_composer_hint(messages.LOOP_BLOCK_STOP_FIRST)
            self._notify_user(messages.LOOP_BLOCK_STOP_FIRST, severity="warning")
            return
        # A goal loop and a scheduled loop both drive the exclusive ``turns``
        # worker, so letting the goal's evaluate-and-continue cycle consume a
        # scheduled iteration would make ownership of the turn ambiguous.
        if self._goal is not None and self._goal.is_active:
            self._show_composer_hint(messages.LOOP_BLOCK_GOAL_ACTIVE)
            self._notify_user(messages.LOOP_BLOCK_GOAL_ACTIVE, severity="warning")
            return

        self._add_conversation_entry(tui_state.ConversationEntry(kind="user", content=f"/loop {args}".rstrip()))
        try:
            replacing = await self._activate_loop(command.spec)
        except LoopError as exc:
            self._add_conversation_entry(
                tui_state.ConversationEntry(kind="system", content=f"{exc}\n\n{messages.LOOP_USAGE}", tone="warning")
            )
            return

        assert self._scheduled_loop is not None
        template = messages.LOOP_REPLACED if replacing else messages.LOOP_STARTED
        self._add_conversation_entry(
            tui_state.ConversationEntry(
                kind="system",
                content=template.format(
                    schedule=self._scheduled_loop.schedule_label(), when=self._loop_when_text(self._scheduled_loop)
                ),
            )
        )

        # Interval loops run the first iteration right away; cron loops wait for
        # the first matching wall-clock time.
        if self._scheduled_loop.is_due():
            self._launch_loop_iteration()

    async def _command_prompts(self, args: str) -> None:
        clean_args = args.strip()
        parts = clean_args.split() if clean_args else []
        usage = "Usage: /prompts list | /prompts validate | /prompts dump [--force] [prompt ...]"
        if not parts:
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=usage))
            return

        command = parts[0].lower()
        if command == "list" and len(parts) == 1:
            result = list_prompt_overrides(self.project_path)
            self._add_conversation_entry(
                tui_state.ConversationEntry(kind="system", content=format_prompt_list_result(result))
            )
            return

        if command == "validate" and len(parts) == 1:
            context = self.agent.build_prompt_context() if self.agent is not None else None
            prompt_provider = getattr(self.agent, "prompt_provider", None) if self.agent is not None else None
            mode = getattr(self.agent, "agent_mode", None) if self.agent is not None else None
            project_template_slug = (
                getattr(self.agent, "project_template_slug", None) if self.agent is not None else None
            )
            result = validate_prompt_overrides(
                self.project_path,
                context=context,
                mode=mode,
                project_template_slug=project_template_slug,
                prompt_provider=prompt_provider,
            )
            self._add_conversation_entry(
                tui_state.ConversationEntry(kind="system", content=format_prompt_validation_result(result))
            )
            if not result.ok:
                self._notify_user("Some prompt override files are invalid.", severity="error")
            return

        if command == "dump":
            force = False
            selectors: list[str] = []
            for part in parts[1:]:
                if part == "--force":
                    force = True
                elif part.startswith("--"):
                    self._add_conversation_entry(
                        tui_state.ConversationEntry(kind="system", content=f"Unknown option: {part}\n\n{usage}")
                    )
                    return
                else:
                    selectors.append(part)

            if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
                message = "Stop the current turn before dumping prompt overrides."
                self._show_composer_hint(message)
                self._notify_user(message, severity="warning")
                return
            base_context = self.agent.build_prompt_context() if self.agent is not None else None
            prompt_provider = getattr(self.agent, "prompt_provider", None) if self.agent is not None else None
            try:
                result = dump_prompt_overrides(
                    self.project_path,
                    force=force,
                    selectors=selectors,
                    base_context=base_context,
                    prompt_provider=prompt_provider,
                )
            except ValueError as exc:
                self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=str(exc)))
                self._notify_user(str(exc), severity="warning")
                return
            if self.agent is not None and result.written:
                self.agent.refresh_system_prompt()
            self._add_conversation_entry(
                tui_state.ConversationEntry(kind="system", content=format_prompt_dump_result(result))
            )
            if result.errors:
                self._notify_user("Some prompt override files could not be written.", severity="error")
            return

        self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=usage))

    async def _command_agents(self, args: str) -> None:
        command = args.strip().lower()
        usage = "Usage: /agents [list|validate]"
        if command not in {"", "list", "validate"}:
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=usage))
            return

        catalog = discover_custom_agents(self.project_path, self.settings_store.root)
        if self.config is not None:
            catalog = validate_custom_agent_models(catalog, self.config)

        content = catalog.format_catalog()
        content += (
            "\n\nCustom-agent file changes become dispatchable after the active agent is rebuilt "
            "(for example, by switching modes) or the TUI is restarted."
        )
        self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=content))
        if command == "validate" and catalog.has_errors():
            self._notify_user("Some custom-agent definitions are invalid.", severity="error")

    async def _command_tasks(self, args: str) -> None:
        """Show the shared task list in the transcript.

        Reads session state directly and never starts an agent turn, so it works
        in both interaction modes and before an agent exists. Build mode owns the
        list; plan mode can only read it.
        """
        if args.strip():
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content="Usage: /tasks"))
            return

        content = self.session.task_list_markdown.strip() or messages.TASK_LIST_EMPTY_MESSAGE
        self._add_conversation_entry(
            tui_state.ConversationEntry(kind="system", content=f"{messages.TASK_LIST_HEADER}\n\n{content}")
        )
        self._refresh_planning_sidebar()

    async def _command_peers(self, args: str) -> None:
        """Show reachable peer sessions and this session's messaging state.

        Same discovery the list_agents tool uses — one view for the model and
        the human — plus diagnostics: own name/address and why peers might be
        missing (no socket).
        """
        if args.strip():
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content="Usage: /peers"))
            return

        from kolega_code.cli.peer_messaging import format_peer_table, store_title_lookup
        from kolega_code.session.inbox import discover_peers, messaging_dir

        lines = [f"This session: {self.session.name} ({self.session.session_id[:8]})"]
        if self.session.title and self.session.title != self.session.name:
            lines[0] += f" — {self.session.title}"
        if self.messaging_socket_path:
            lines.append(f"Address: {self.messaging_socket_path}")
        else:
            lines.append("Transport: in-process only (no socket bound).")
        try:
            peers = await discover_peers(
                self.inbox_registry,
                messaging_dir(self.store.root),
                exclude_session_id=self.session.session_id,
                title_lookup=store_title_lookup(self.store),
            )
        except Exception as exc:  # noqa: BLE001 — a broken transport must not break /peers
            lines.append(f"Discovery failed: {exc}")
            peers = []
        lines.append(format_peer_table(peers))
        self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content="\n".join(lines)))

    async def _command_rename(self, args: str) -> None:
        """Rename this session; the persisted name becomes its peer address."""
        from ..peer_messaging import PEER_NAME_MAX_CHARS

        name = args.strip()
        if not name or len(name) > PEER_NAME_MAX_CHARS:
            self._add_conversation_entry(
                tui_state.ConversationEntry(
                    kind="system",
                    content=f"Usage: /rename <name> (1–{PEER_NAME_MAX_CHARS} characters)",
                    tone="warning",
                )
            )
            return

        previous = self.session.name
        previous_title = self.session.title
        self.session.name = name
        if not self.session.title or self.session.title == previous:
            self.session.title = name
        try:
            await self._save_session_async()
        except Exception as exc:  # noqa: BLE001 — keep the in-memory rename, report the failure
            self.session.name = previous
            self.session.title = previous_title
            self._notify_user(f"Rename failed: {exc}", severity="warning")
            return
        self._update_mode_chrome()
        # The inbox registration reads session.name live, so peers see the new
        # name on their next discovery without re-registration.
        self._add_conversation_entry(
            tui_state.ConversationEntry(
                kind="system",
                content=messages.PEER_RENAMED.format(previous=previous, name=name),
            )
        )

    async def _command_retitle(self, args: str) -> None:
        """Pin a title, or unpin it and regenerate the title and description."""
        title = args.strip()
        if not title and (self._turn_active or self.agent_worker is not None or self._agent_execution_draining()):
            self._notify_user("Cannot retitle while a turn is in progress.", severity="warning")
            return

        previous = (self.session.title, self.session.title_pinned)
        self.session.title = title or self.session.title
        self.session.title_pinned = bool(title)
        try:
            await self._save_session_async()
        except Exception as exc:  # noqa: BLE001
            self.session.title, self.session.title_pinned = previous
            self._notify_user(f"Retitle failed: {exc}", severity="warning")
            return

        if title:
            self._update_mode_chrome()
            self._add_conversation_entry(
                tui_state.ConversationEntry(
                    kind="system",
                    content=f"Session title pinned: '{title}'. Run /retitle without a title to return to "
                    "automatic titles.",
                )
            )
            return

        self._add_conversation_entry(
            tui_state.ConversationEntry(
                kind="progress",
                content="Regenerating session title and description…",
            )
        )
        self.run_worker(
            self._update_session_metadata_worker(user_requested=True),
            name="kolega-session-metadata",
            group="metadata",
            exclusive=True,
        )

    async def _command_sidebar(self, args: str) -> None:
        await self.action_toggle_sidebar()

    async def _command_settings(self, args: str) -> None:
        self.action_open_settings()

    async def _command_context(self, args: str) -> None:
        action = args.strip().lower()
        if action in {"", "modal", "inspect"}:
            self.action_open_context()
            return
        if action in {"text", "inline"}:
            if self.agent is None:
                self._add_conversation_entry(
                    tui_state.ConversationEntry(
                        kind="system",
                        content="No active agent — configure a model in /settings first.",
                        tone="warning",
                    )
                )
                return
            from kolega_code.agent.context_breakdown import analyze_agent_context, format_context_breakdown_text

            is_live_turn = bool(self._turn_active or self.agent_worker is not None or self._agent_execution_draining())
            breakdown = await analyze_agent_context(
                self.agent,
                is_live_turn=is_live_turn,
                refresh_provider_count=False,
            )
            self._add_conversation_entry(
                tui_state.ConversationEntry(kind="system", content=format_context_breakdown_text(breakdown))
            )
            return
        self._add_conversation_entry(
            tui_state.ConversationEntry(kind="system", content="Usage: /context [text]", tone="warning")
        )

    async def _command_memory(self, args: str) -> None:
        """Browse or manage the app-owned private project-memory service."""
        manager = self.memory_manager
        if manager is None:
            self._add_memory_message("Project memory is unavailable.", tone="error")
            return

        parts = args.split(maxsplit=1)
        command = parts[0].lower() if parts else ""
        if command in {"", "browse"}:
            if len(parts) > 1:
                self._add_memory_message(
                    "Usage: /memory [browse|status|on|off|files|show [path]|path]",
                    tone="warning",
                )
                return
            self.action_open_memory()
            return
        if command not in {"status", "on", "off", "files", "show", "path"} or (len(parts) > 1 and command != "show"):
            self._add_memory_message(
                "Usage: /memory [browse|status|on|off|files|show [path]|path]",
                tone="warning",
            )
            return

        if command == "status":
            try:
                status = await asyncio.to_thread(manager.status)
            except Exception as error:
                self._add_memory_message(f"Could not inspect memory: {error}", tone="error")
                return
            backend = status.backend
            detail = (
                f"{backend.entry_count} entries, {backend.total_bytes:,} bytes"
                if backend is not None
                else "backend unavailable"
            )
            availability = "available" if status.available else "unavailable"
            text = (
                f"Project memory is {'on' if status.enabled else 'off'} · "
                f"{status.backend_id} ({availability}) · {detail}"
            )
            text += f"\nProject identity: {status.identity_kind} · {status.display_path}"
            if backend is not None and backend.private_path:
                text += f"\nPrivate storage: {backend.private_path}"
                text += f"\nStartup context: {backend.startup_lines} lines, {backend.startup_bytes:,} bytes"
                if backend.startup_truncated:
                    text += " (truncated)"
                if backend.warnings:
                    text += "\nWarnings: " + "; ".join(backend.warnings)
            if status.diagnostic:
                text += f"\n{status.diagnostic}"
            if status.available:
                try:
                    context = await asyncio.to_thread(manager.prompt_context)
                    text += (
                        f"\n\nAgent startup context ({context.line_count} lines, {context.byte_count:,} bytes"
                        f"{', truncated' if context.truncated else ''}):\n{context.text}"
                    )
                except MemoryUnavailableError:
                    text += "\n\nAgent startup context: none (memory is off)."
                except Exception as error:
                    text += f"\nStartup context unavailable: {error}"
            self._add_memory_message(
                text,
                tone="info" if status.available else "warning",
            )
            return

        if command == "path":
            try:
                status = await asyncio.to_thread(manager.status)
            except Exception as error:
                self._add_memory_message(f"Could not inspect memory: {error}", tone="error")
                return
            private_path = status.backend.private_path if status.backend else None
            self._add_memory_message(
                f"Private memory storage: {private_path or manager.memory_dir}",
                tone="info",
            )
            return

        if command == "files":
            try:
                entries = await asyncio.to_thread(
                    manager.list_entries,
                    None,
                    allow_disabled=True,
                )
            except Exception as error:
                self._add_memory_message(f"Could not list memory: {error}", tone="error")
                return
            lines = ["Private project-memory entries:"]
            lines.extend(f"- {entry.reference} ({entry.byte_count:,} bytes)" for entry in entries)
            if not entries:
                lines.append("- No entries")
            self._add_memory_message("\n".join(lines), tone="info")
            return

        if command == "show":
            reference = parts[1].strip() if len(parts) > 1 else "MEMORY.md"
            try:
                entry = await asyncio.to_thread(
                    manager.read_entry,
                    reference,
                    allow_disabled=True,
                )
            except Exception as error:
                self._add_memory_message(f"Could not read memory: {error}", tone="error")
                return
            if not entry.present:
                self._add_memory_message(
                    f"Memory entry does not exist: {entry.reference}",
                    tone="warning",
                )
                return
            content = self._bound_memory_display(entry.content or "")
            warning = f"\n\nWarnings: {'; '.join(entry.warnings)}" if entry.warnings else ""
            self._add_memory_message(
                f"{entry.reference} · {entry.byte_count:,} bytes\n\n{content or '[Empty entry]'}{warning}",
                tone="warning" if entry.warnings else "info",
            )
            return

        if self._memory_mutation_blocked():
            return

        if command in {"on", "off"}:
            enabled = command == "on"
            try:
                await self._apply_memory_enabled(enabled)
            except Exception as error:
                self._add_memory_message(f"Could not update memory: {error}", tone="error")
                return
            self._add_memory_message(
                f"Project memory is now {'on' if enabled else 'off'}.",
                tone="success",
            )
            return

    def _add_memory_message(self, content: str, *, tone: str) -> None:
        self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=content, tone=tone))
        self.notify(content.splitlines()[0])

    @staticmethod
    def _bound_memory_display(content: str) -> str:
        """Bound transcript output for /memory show; the prompt bound lives in the backend."""
        lines = content.splitlines()[:200]
        bounded = "\n".join(lines)
        encoded = bounded.encode("utf-8")
        truncated = len(content.splitlines()) > 200 or len(encoded) > 25 * 1024
        if len(encoded) > 25 * 1024:
            bounded = encoded[: 25 * 1024].decode("utf-8", errors="ignore")
        if truncated:
            bounded += "\n\n[Preview truncated]"
        return bounded

    async def _command_init(self, args: str) -> None:
        if self._pending_question is not None:
            self._set_composer_status(messages.QUESTION_PLACEHOLDER)
            self._notify_user(messages.BLOCK_PENDING_QUESTION_INIT, severity="warning")
            return

        if self._pending_approval is not None:
            self._set_composer_status(messages.APPROVAL_PLACEHOLDER)
            self._notify_user(messages.BLOCK_PENDING_APPROVAL, severity="warning")
            return

        if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_INIT)
            self._notify_user(messages.BLOCK_STOP_BEFORE_INIT, severity="warning")
            return

        if self._plan_decision_active:
            self._set_composer_status(messages.PLAN_READY_PLACEHOLDER)
            self._notify_user(messages.BLOCK_PLAN_DECISION_INIT, severity="warning")
            return

        if self.agent is None:
            self._set_settings_status(messages.SETTINGS_REQUIRED, tone="warning")
            return

        if self.interaction_mode != tui_constants.BUILD_INTERACTION_MODE:
            await self._set_interaction_mode(tui_constants.BUILD_INTERACTION_MODE)

        if self.agent is None:
            self._set_settings_status(messages.SETTINGS_REQUIRED, tone="warning")
            return

        prompt = build_init_agents_prompt(args)
        transcript = "/init" if not args else f"/init {args}"
        self._add_conversation_entry(tui_state.ConversationEntry(kind="user", content=transcript))
        self.agent_worker = self.run_worker(
            self._process_message(prompt, turn_label=transcript), name="kolega-turn", group="turns", exclusive=True
        )

    async def _command_permissions(self, args: str) -> None:
        if self._permission_mode_switch_blocked():
            return

        clean_args = args.strip().lower()
        if not clean_args:
            lines = [
                messages.PERMISSIONS_STATUS.format(mode=self.permission_mode.value),
                messages.PERMISSIONS_SWITCH_HINT,
            ]
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content="\n".join(lines)))
            return

        if clean_args == "toggle":
            await self.action_toggle_permission_mode()
            return

        try:
            mode = normalize_permission_mode(clean_args, default=self.permission_mode)
        except ValueError as exc:
            self._notify_user(str(exc), severity="warning")
            return

        await self._set_permission_mode(mode)

    async def _command_model(self, args: str) -> None:
        provider = self.settings.active_provider or UI_DEFAULT_PROVIDER
        model_options = ui_model_options(provider)
        if not args:
            if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
                self._show_composer_hint(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH)
                self._notify_user(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH, severity="warning")
                return

            current_provider, current_model = self._startup_model()
            current_effort = self._startup_thinking_effort()
            active_model_line = (
                messages.SETTINGS_ACTIVE_MODEL.format(provider=current_provider, model=current_model)
                if current_model
                else messages.SETTINGS_ACTIVE_MODEL_UNCONFIGURED
            )
            listing_is_partial = provider_has_featured_models(provider)
            lines = [
                active_model_line,
                messages.SETTINGS_THINKING_EFFORT_LINE.format(effort=current_effort or "not supported"),
                "",
                "Most-used models:" if listing_is_partial else "Available models:",
                *(f"- `{value}` ({label})" for label, value in model_options),
            ]
            if listing_is_partial:
                lines.extend(
                    [
                        "",
                        messages.MODEL_PARTIAL_LISTING_HINT.format(provider=provider),
                    ]
                )
            lines.extend(["", messages.MODEL_SWITCH_HINT])
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content="\n".join(lines)))
            self._pending_model_selection = tui_state.PendingModelSelection(provider=provider, options=model_options)
            self._cancel_pending_effort_selection()
            self._show_model_options()
            self._set_composer_status(messages.MODEL_PLACEHOLDER)
            return

        if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH)
            self._notify_user(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH, severity="warning")
            return

        matched = self._match_model_value(model_options, args)
        if matched is None:
            self._notify_user(messages.MODEL_UNKNOWN.format(model=args, provider=provider), severity="warning")
            return

        await self._switch_model(provider, matched)

    async def _answer_model_option(self, option_index: int) -> None:
        pending = self._pending_model_selection
        if pending is None:
            return
        if option_index < 0 or option_index >= len(pending.options):
            return
        await self._switch_model(pending.provider, pending.options[option_index][1])

    async def _answer_model_selection(self, answer: str) -> None:
        pending = self._pending_model_selection
        if pending is None:
            return

        clean_answer = answer.strip()
        if not clean_answer:
            self._set_composer_status(messages.MODEL_PLACEHOLDER)
            return

        matched = self._match_model_value(pending.options, clean_answer)
        if matched is None:
            self._set_composer_status(messages.MODEL_PLACEHOLDER)
            self._notify_user(
                messages.MODEL_UNKNOWN.format(model=clean_answer, provider=pending.provider),
                severity="warning",
            )
            return

        await self._switch_model(pending.provider, matched)

    async def _switch_model(self, provider: str, model: str) -> None:
        if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH)
            self._notify_user(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH, severity="warning")
            return
        self._cancel_pending_model_selection()
        self._cancel_pending_effort_selection()
        self.settings.active_provider = provider
        self.settings.active_model = model
        self.settings.active_thinking_effort = default_ui_thinking_effort(provider, model)
        self.settings_store.save(self.settings)
        await self._ensure_agent_from_settings(rebuild=True)
        try:
            self._populate_settings_controls()
        except Exception:
            pass
        self._restore_composer_placeholder()
        # Reset the per-session dedup flag so the new model gets a fresh warning.
        self._vision_warning_shown = False
        if self.agent is not None and not self._model_supports_vision():
            conversation = getattr(self.agent, "conversation", None)
            if conversation is not None and conversation.has_image_blocks():
                # Dual-channel: persistent transcript message + ephemeral composer hint.
                self._add_vision_mismatch_system_message(context="model_switch")
                self._show_composer_hint(
                    self._format_vision_mismatch(messages.MODEL_NON_VISION_IMAGE_HISTORY),
                    tone="warning",
                )
        elif self.agent is not None and self._model_supports_vision():
            # Switching to a vision-capable model: clear any stale non-vision warning.
            self._clear_composer_hint()
        self._notify_user(
            messages.MODEL_SWITCHED.format(
                provider=provider,
                model=model,
                effort=self.settings.active_thinking_effort or "not supported",
            )
        )

    def _match_model_value(self, model_options: list[tuple[str, str]], value: str) -> Optional[str]:
        clean_value = value.strip()
        lowered = clean_value.lower()
        matched = next((model for _, model in model_options if model.lower() == lowered), None)
        if matched is not None:
            return matched
        # A gateway provider only offers its most-used models above, but every
        # catalogued model stays selectable by typing its exact id.
        provider = self.settings.active_provider or UI_DEFAULT_PROVIDER
        if clean_value and get_ui_model(provider, clean_value) is not None:
            return clean_value
        return None

    # Providers the user can sign in to with /login <provider>. Add new targets
    # here as more OAuth integrations land.
    LOGIN_TARGETS: tuple[str, ...] = ("chatgpt", "bedrock")

    async def _command_login(self, args: str) -> None:
        """Sign in to a provider: ``/login <provider>`` (e.g. ``/login chatgpt``)."""
        words = args.strip().lower().split()
        target = words[0] if words else ""
        targets = ", ".join(self.LOGIN_TARGETS)
        if target == "chatgpt":
            await self._login_chatgpt()
        elif target == "bedrock":
            await self._login_bedrock(words[1:])
        elif target in ("", "help"):
            self._add_conversation_entry(
                tui_state.ConversationEntry(kind="system", content=messages.LOGIN_USAGE.format(targets=targets))
            )
        else:
            self._notify_user(messages.LOGIN_UNKNOWN_TARGET.format(target=target, targets=targets), severity="warning")

    async def _login_bedrock(self, args: list[str]) -> None:
        """Start the "Sign in with AWS" device-code flow in a background worker."""
        if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH)
            self._notify_user(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH, severity="warning")
            return
        inline = [word for word in args if word]
        start_url = inline[0] if inline else self.settings.bedrock_sso_start_url
        sso_region = inline[1] if len(inline) > 1 else self.settings.bedrock_sso_region
        if not start_url or bedrock.normalize_sso_region(sso_region) is None:
            self._notify_user(
                messages.BEDROCK_LOGIN_USAGE.format(targets=", ".join(self.LOGIN_TARGETS)), severity="warning"
            )
            return
        self._add_conversation_entry(
            tui_state.ConversationEntry(kind="system", content=messages.BEDROCK_LOGIN_STARTING)
        )
        self.run_worker(
            self._do_bedrock_login(start_url, sso_region or ""), name="bedrock-login", group="auth", exclusive=True
        )

    def _on_bedrock_login_url(self, url: str) -> None:
        self._add_conversation_entry(
            tui_state.ConversationEntry(kind="system", content=messages.BEDROCK_LOGIN_URL.format(url=url))
        )

    def _on_bedrock_login_code(self, code: str) -> None:
        self._add_conversation_entry(
            tui_state.ConversationEntry(kind="system", content=messages.BEDROCK_LOGIN_CODE.format(code=code))
        )

    async def _select_sso_account_role(self, pairs: list[SsoAccountRole]) -> SsoAccountRole:
        options = [f"{pair.account_name or pair.account_id} ({pair.account_id}) — {pair.role_name}" for pair in pairs]
        answer = await self._ask_user_choice(
            "Sign in with AWS: which account and role should Kolega Code use?", options
        )
        if answer not in options:
            raise SsoLoginError("No AWS account or role was chosen.")
        return pairs[options.index(answer)]

    async def _do_bedrock_login(self, start_url: str, sso_region: str) -> None:
        try:
            tokens = await run_sso_login_flow(
                start_url,
                sso_region,
                on_url=self._on_bedrock_login_url,
                on_user_code=self._on_bedrock_login_code,
                select_account_role=self._select_sso_account_role,
            )
        except Exception as exc:  # SsoLoginError / AwsSsoError / unexpected
            text = messages.BEDROCK_LOGIN_FAILED.format(error=exc)
            self._notify_user(text, severity="error")
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=text, tone="error"))
            return

        if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH)
            self._notify_user(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH, severity="warning")
            return
        self.settings.set_oauth_token(bedrock.PROVIDER, tokens.model_dump(mode="json"))
        self.settings.bedrock_sso_start_url = tokens.start_url
        self.settings.bedrock_sso_region = tokens.sso_region
        self.settings_store.save(self.settings)
        self._add_conversation_entry(
            tui_state.ConversationEntry(
                kind="system",
                content=messages.BEDROCK_LOGIN_SUCCESS.format(
                    account=tokens.account_name or tokens.account_id, role=tokens.role_name
                ),
            )
        )
        raw_region, _ = bedrock.region_source(os.environ, self.settings)
        if bedrock.normalize_region(raw_region) is None:
            self._notify_user(messages.BEDROCK_LOGIN_SWITCHED)
            return
        try:
            await self._switch_model(ModelProvider.BEDROCK.value, default_model_for_provider(ModelProvider.BEDROCK))
        except Exception as exc:
            self._notify_user(messages.BEDROCK_LOGIN_SWITCH_FAILED.format(error=exc), severity="warning")

    async def _login_chatgpt(self) -> None:
        """Start the browser "Sign in with ChatGPT" flow in a background worker.

        The flow can wait up to a few minutes for the browser round-trip, so it
        runs as a worker to keep the UI responsive.
        """
        if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH)
            self._notify_user(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH, severity="warning")
            return
        self._add_conversation_entry(
            tui_state.ConversationEntry(kind="system", content=messages.CHATGPT_LOGIN_STARTING)
        )
        self.run_worker(self._do_chatgpt_login(), name="chatgpt-login", group="auth", exclusive=True)

    def _on_login_url(self, url: str) -> None:
        self._add_conversation_entry(
            tui_state.ConversationEntry(kind="system", content=messages.CHATGPT_LOGIN_URL.format(url=url))
        )

    async def _do_chatgpt_login(self) -> None:
        try:
            tokens = await run_login_flow(on_url=self._on_login_url)
        except Exception as exc:  # LoginError / TokenRefreshError / unexpected
            text = messages.CHATGPT_LOGIN_FAILED.format(error=exc)
            self._notify_user(text, severity="error")
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=text, tone="error"))
            return

        if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH)
            self._notify_user(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH, severity="warning")
            return
        self.settings.set_oauth_token(chatgpt_constants.PROVIDER_KEY, tokens.model_dump(mode="json"))
        self.settings_store.save(self.settings)
        self._add_conversation_entry(
            tui_state.ConversationEntry(
                kind="system",
                content=messages.CHATGPT_LOGIN_SUCCESS.format(
                    email=tokens.email or "your ChatGPT account",
                    plan=tokens.plan_type or "subscription",
                ),
            )
        )
        # Switch to the ChatGPT provider so it's usable immediately. The stored
        # token is already saved above, so the agent rebuild inside _switch_model
        # picks it up.
        try:
            await self._switch_model(chatgpt_constants.PROVIDER_KEY, chatgpt_constants.DEFAULT_MODEL)
        except Exception as exc:
            self._notify_user(messages.CHATGPT_LOGIN_SWITCH_FAILED.format(error=exc), severity="warning")

    async def _command_logout(self, args: str) -> None:
        """Sign out of a provider: ``/logout <provider>`` (e.g. ``/logout chatgpt``)."""
        target = args.strip().lower()
        targets = ", ".join(self.LOGIN_TARGETS)
        if target == "chatgpt":
            self._logout_chatgpt()
        elif target == "bedrock":
            self._logout_bedrock()
        elif target in ("", "help"):
            self._add_conversation_entry(
                tui_state.ConversationEntry(kind="system", content=messages.LOGOUT_USAGE.format(targets=targets))
            )
        else:
            self._notify_user(messages.LOGOUT_UNKNOWN_TARGET.format(target=target, targets=targets), severity="warning")

    def _logout_chatgpt(self) -> None:
        if self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH)
            self._notify_user(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH, severity="warning")
            return
        if not self.settings.has_oauth_token(chatgpt_constants.PROVIDER_KEY):
            self._notify_user(messages.CHATGPT_LOGOUT_NONE, severity="warning")
            return
        self.settings.clear_oauth_token(chatgpt_constants.PROVIDER_KEY)
        self.settings_store.save(self.settings)
        self._notify_user(messages.CHATGPT_LOGOUT_DONE)

    def _logout_bedrock(self) -> None:
        if self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH)
            self._notify_user(messages.BLOCK_STOP_BEFORE_MODEL_SWITCH, severity="warning")
            return
        if not self.settings.has_oauth_token(bedrock.PROVIDER):
            self._notify_user(messages.BEDROCK_LOGOUT_NONE, severity="warning")
            return
        self.settings.clear_oauth_token(bedrock.PROVIDER)
        self.settings_store.save(self.settings)
        self._notify_user(messages.BEDROCK_LOGOUT_DONE)

    async def _command_effort(self, args: str) -> None:
        provider, model = self._startup_model()
        effort_options = ui_thinking_effort_options(provider, model)
        current_effort = self._startup_thinking_effort()
        if not effort_options:
            self._notify_user(messages.EFFORT_UNSUPPORTED.format(provider=provider, model=model), severity="warning")
            return

        if not args:
            if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
                self._show_composer_hint(messages.BLOCK_STOP_BEFORE_EFFORT_SWITCH)
                self._notify_user(messages.BLOCK_STOP_BEFORE_EFFORT_SWITCH, severity="warning")
                return

            active_model_line = (
                messages.SETTINGS_ACTIVE_MODEL.format(provider=provider, model=model)
                if model
                else messages.SETTINGS_ACTIVE_MODEL_UNCONFIGURED
            )
            lines = [
                active_model_line,
                messages.SETTINGS_THINKING_EFFORT_LINE.format(effort=current_effort or "not supported"),
                "",
                "Available thinking efforts:",
                *(f"- `{value}` ({label})" for label, value in effort_options),
                "",
                messages.EFFORT_SWITCH_HINT,
            ]
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content="\n".join(lines)))
            self._pending_effort_selection = tui_state.PendingEffortSelection(
                provider=provider,
                model=model,
                options=effort_options,
            )
            self._show_effort_options()
            self._set_composer_status(messages.EFFORT_PLACEHOLDER)
            return

        if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_EFFORT_SWITCH)
            self._notify_user(messages.BLOCK_STOP_BEFORE_EFFORT_SWITCH, severity="warning")
            return

        matched = self._match_effort_value(effort_options, args)
        if matched is None:
            self._notify_user(
                messages.EFFORT_UNKNOWN.format(effort=args, provider=provider, model=model),
                severity="warning",
            )
            return

        self._cancel_pending_effort_selection()
        await self._switch_thinking_effort(provider, model, matched)

    async def _answer_effort_option(self, option_index: int) -> None:
        pending = self._pending_effort_selection
        if pending is None:
            return
        if option_index < 0 or option_index >= len(pending.options):
            return
        await self._switch_thinking_effort(pending.provider, pending.model, pending.options[option_index][1])

    async def _answer_effort_selection(self, answer: str) -> None:
        pending = self._pending_effort_selection
        if pending is None:
            return

        clean_answer = answer.strip()
        if not clean_answer:
            self._set_composer_status(messages.EFFORT_PLACEHOLDER)
            return

        matched = self._match_effort_value(pending.options, clean_answer)
        if matched is None:
            self._set_composer_status(messages.EFFORT_PLACEHOLDER)
            self._notify_user(
                messages.EFFORT_UNKNOWN.format(
                    effort=clean_answer,
                    provider=pending.provider,
                    model=pending.model,
                ),
                severity="warning",
            )
            return

        await self._switch_thinking_effort(pending.provider, pending.model, matched)

    async def _switch_thinking_effort(self, provider: str, model: str, effort: str) -> None:
        if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_EFFORT_SWITCH)
            self._notify_user(messages.BLOCK_STOP_BEFORE_EFFORT_SWITCH, severity="warning")
            return
        self._cancel_pending_effort_selection()
        self.settings.active_provider = provider
        self.settings.active_model = model
        self.settings.active_thinking_effort = effort
        self.settings_store.save(self.settings)
        await self._ensure_agent_from_settings(rebuild=True)
        try:
            self._populate_settings_controls()
        except Exception:
            pass
        self._restore_composer_placeholder()
        self._notify_user(messages.EFFORT_SWITCHED.format(effort=effort, provider=provider, model=model))

    def _match_effort_value(self, effort_options: list[tuple[str, str]], value: str) -> Optional[str]:
        clean_value = value.strip().lower()
        return next((effort for _, effort in effort_options if effort.lower() == clean_value), None)

    async def _command_theme(self, args: str) -> None:
        if not args:
            current = self.settings.active_theme or theme.DEFAULT_THEME_NAME
            lines = [
                messages.SETTINGS_ACTIVE_THEME.format(theme=current),
                "",
                "Available themes:",
                *(f"- `{name}`" for name in theme.available_themes()),
                "",
                messages.THEME_SWITCH_HINT,
            ]
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content="\n".join(lines)))
            self._pending_theme_selection = tui_state.PendingThemeSelection(
                options=[(name, name) for name in theme.available_themes()]
            )
            self._show_theme_options()
            self._set_composer_status(messages.THEME_PLACEHOLDER)
            return

        matched = self._match_theme_value(args)
        if matched is None:
            self._notify_user(messages.THEME_UNKNOWN.format(theme=args), severity="warning")
            return
        await self._switch_theme(matched)

    async def _answer_theme_option(self, option_index: int) -> None:
        pending = self._pending_theme_selection
        if pending is None:
            return
        if option_index < 0 or option_index >= len(pending.options):
            return
        await self._switch_theme(pending.options[option_index][1])

    async def _answer_theme_selection(self, answer: str) -> None:
        pending = self._pending_theme_selection
        if pending is None:
            return
        clean_answer = answer.strip()
        if not clean_answer:
            self._set_composer_status(messages.THEME_PLACEHOLDER)
            return
        matched = self._match_theme_value(clean_answer)
        if matched is None:
            self._set_composer_status(messages.THEME_PLACEHOLDER)
            self._notify_user(messages.THEME_UNKNOWN.format(theme=clean_answer), severity="warning")
            return
        await self._switch_theme(matched)

    async def _switch_theme(self, name: str) -> None:
        if self._agent_execution_draining():
            self._set_settings_status("Stop the active turn before applying settings.", "warning")
            return
        self._cancel_pending_theme_selection()
        self.settings.active_theme = name
        self.settings_store.save(self.settings)
        self._apply_theme(name)
        try:
            self._populate_settings_controls()
        except Exception:
            pass
        self._restore_composer_placeholder()
        self._notify_user(messages.THEME_SWITCHED.format(theme=name))

    def _match_theme_value(self, value: str) -> Optional[str]:
        clean_value = value.strip().lower()
        return next((name for name in theme.available_themes() if name.lower() == clean_value), None)

    def _apply_theme(self, name: Optional[str]) -> None:
        """Apply a theme live: swap Rich roles + Textual CSS, then re-skin the UI."""
        theme.apply_theme(name)
        try:
            self.theme = theme.textual_theme_name(name)
        except Exception:
            pass
        # Already-mounted Rich renderables baked in the old Color strings; rebuild
        # the conversation and dashboard so they pick up the new palette.
        self._render_conversation()
        self._refresh_status_dashboard()

    async def _command_share(self, args: str) -> None:
        """Start, stop, or re-show a live link to this session.

        ``/share`` | ``/share lan`` | ``/share [lan] <port>`` | ``/share stop``.
        Naming a port matters when a tunnel is forwarding it: the OS-picked
        default changes on every share, which would mean re-pointing the tunnel.
        """
        from kolega_code.web.hosting import (
            ALL_INTERFACES,
            DEFAULT_PORT,
            LOOPBACK,
            ShareServer,
            ShareServerError,
        )

        words = args.split()
        if words and words[0].lower() == "stop":
            if len(words) > 1 or self._share_server is None:
                message = messages.SHARE_USAGE if len(words) > 1 else messages.SHARE_NOT_RUNNING
                self._notify_user(message, severity="warning")
                return
            await self._stop_share_server()
            self._notify_user(messages.SHARE_STOPPED)
            return

        exposed = bool(words) and words[0].lower() == "lan"
        if exposed:
            words = words[1:]
        port = 0
        if words:
            if len(words) > 1 or not words[0].isdigit() or not 1 <= int(words[0]) <= 65535:
                self._notify_user(messages.SHARE_USAGE, severity="warning")
                return
            port = int(words[0])

        bind = ALL_INTERFACES if exposed else LOOPBACK
        wanted = port or DEFAULT_PORT
        server = self._share_server
        # A different reach or a different port is a different server, so the old
        # one has to go rather than silently keeping the old address.
        stale_reach = server is not None and server.exposed != exposed
        stale_port = server is not None and port and server.handle is not None and server.handle.port != port
        if stale_reach or stale_port:
            await self._stop_share_server()
            server = None

        already = server is not None
        moved = False
        if server is None:
            server = ShareServer(self.store, bind=bind, port=wanted, session_id=self.session.session_id)
            try:
                await server.start()
            except (ShareServerError, OSError) as exc:
                # A port the user named is a requirement — a tunnel is probably
                # pointed at it. The default is only a convenience, so another
                # share already holding it just moves this one out of the way.
                if port:
                    self._notify_user(messages.SHARE_FAILED.format(error=exc), severity="error")
                    return
                server = ShareServer(self.store, bind=bind, port=0, session_id=self.session.session_id)
                try:
                    await server.start()
                except (ShareServerError, OSError) as fallback_error:
                    self._notify_user(messages.SHARE_FAILED.format(error=fallback_error), severity="error")
                    return
                moved = True
            self._share_server = server

        url = server.session_url(self.session.session_id)
        self.copy_to_clipboard(url)
        lines = [messages.SHARE_LINK_HEADING, url, "", messages.SHARE_READ_ONLY_NOTE, messages.SHARE_UNREDACTED_NOTE]
        if moved:
            lines.append(messages.SHARE_PORT_TAKEN.format(port=DEFAULT_PORT))
        lines.append(messages.SHARE_LAN_WARNING if exposed else messages.SHARE_LOOPBACK_NOTE)
        self._add_conversation_entry(
            tui_state.ConversationEntry(
                kind="system",
                content="\n".join(lines),
                tone="warning" if exposed else None,
            )
        )
        self._notify_user(messages.SHARE_ALREADY if already else messages.SHARE_STARTED)

    async def _stop_share_server(self) -> None:
        """Shut the share server down. Never raises; used on quit too."""
        server = self._share_server
        self._share_server = None
        if server is None:
            return
        try:
            await server.stop()
        except Exception:
            pass

    async def _command_copy(self, args: str) -> None:
        entry = next(
            (entry for entry in reversed(self.conversation_entries) if entry.kind == "assistant" and entry.content),
            None,
        )
        if entry is None:
            self._notify_user(messages.COPY_NOTHING, severity="warning")
            return
        self.copy_to_clipboard(entry.content)
        self._notify_user(messages.COPY_LAST_RESPONSE)

    def _diagnostics_summary_lines(self) -> list[str]:
        header: dict = {}
        try:
            header = self._diagnostics_header()
        except Exception:
            pass
        return diagnostics_summary_lines(header, self._diag)

    async def _command_diagnostics(self, args: str) -> None:
        self._add_conversation_entry(
            tui_state.ConversationEntry(kind="system", content="\n".join(self._diagnostics_summary_lines()))
        )

    async def _command_bug(self, args: str) -> None:
        if self._bug_export_stopping or self._session_shutdown_task is not None:
            return
        diag = self._diag
        if diag is None or not diag.enabled:
            self._add_conversation_entry(
                tui_state.ConversationEntry(
                    kind="system", content="Diagnostics are disabled, so there is nothing to bundle."
                )
            )
            return
        if self._bug_export_job is not None:
            self._add_conversation_entry(
                tui_state.ConversationEntry(kind="system", content="A bug report is already being prepared.")
            )
            return
        entry = tui_state.ConversationEntry(kind="progress", content="Preparing bug report…", complete=False)
        self._add_conversation_entry(entry)
        header: dict = {}
        try:
            header = self._diagnostics_header()
        except Exception:
            pass
        job = BugReportJob(self.session.session_id, self.session.name, self.store, diag, header, entry)
        self._bug_export_job = job
        loop = asyncio.get_running_loop()
        app_context = copy_context()

        def progress(content: str) -> None:
            # Timers created by progress rendering need Textual's active-app context.
            loop.call_soon_threadsafe(self._bug_export_progress, job, content, context=app_context)

        job.future = loop.run_in_executor(None, job.prepare, progress)
        job.worker = self.run_worker(
            partial(self._run_bug_export, job), name="kolega-bug-export", group="bug-export", exit_on_error=False
        )

    def _bug_export_progress(self, job: BugReportJob, content: str) -> None:
        if (
            self._bug_export_job is job
            and not self._bug_export_stopping
            and self._session_shutdown_task is None
            and not self._exit
            and not job.cancel_event.is_set()
            and self.session.session_id == job.session_id
            and any(entry is job.entry for entry in self.conversation_entries)
        ):
            job.entry.content = content
            self._invalidate_conversation(job.entry)

    async def _run_bug_export(self, job: BugReportJob) -> None:
        try:
            bundle = await job.wait()
            if (
                job.cancel_event.is_set()
                or self._bug_export_stopping
                or self._session_shutdown_task is not None
                or self._exit
            ):
                return
            if self.session.session_id != job.session_id:
                notice = (
                    f"Bug report for {job.session_name} ({job.session_id}) written to:\n{bundle}"
                    if bundle is not None
                    else f"Could not assemble the bug bundle for {job.session_name} ({job.session_id})."
                )
                self._notify_user(notice, severity="information" if bundle is not None else "warning")
                return
            content = self._bug_export_completion(bundle)
            job.entry.kind = "system"
            job.entry.content = content
            job.entry.complete = True
            if any(entry is job.entry for entry in self.conversation_entries):
                self._invalidate_conversation(job.entry)
            else:
                self._add_conversation_entry(job.entry)
        except (asyncio.CancelledError, ExportCancelledError):
            job.cancel_event.set()
        finally:
            if self._bug_export_job is job:
                self._bug_export_job = None

    def _bug_export_completion(self, bundle: Path | None) -> str:
        if bundle is None:
            return "Could not assemble the bug bundle."
        try:
            self.copy_to_clipboard(str(bundle))
            copied = " (path copied to clipboard)"
        except Exception:
            copied = ""
        return (
            f"Bug report written to:\n  {bundle}{copied}\n\n"
            "It contains this session's conversation and file contents (API keys are scrubbed) — "
            "review before posting publicly.\n"
            "Open an issue: https://github.com/kolega-ai/kolega-code/issues/new"
        )

    async def _cancel_bug_export(self) -> None:
        self._bug_export_stopping = True
        job = self._bug_export_job
        if job is None:
            return
        job.cancel_event.set()
        try:
            await job.wait()
        except (asyncio.CancelledError, ExportCancelledError):
            pass
        finally:
            if self._bug_export_job is job:
                self._bug_export_job = None

    async def _command_lsp(self, args: str) -> None:
        """Show LSP status: detected languages, servers, and install instructions."""
        msg = self._format_lsp_status()
        if msg:
            self._add_conversation_entry(tui_state.ConversationEntry(kind="lsp", content=msg))
        else:
            self._add_conversation_entry(
                tui_state.ConversationEntry(
                    kind="system",
                    content="LSP is not available (disabled or not configured).",
                )
            )

    async def _command_mcp(self, args: str) -> None:
        """Manage MCP servers: open the panel, or reconnect/enable/disable from the composer."""
        parts = args.split()
        action = parts[0].lower() if parts else ""
        if action in {"", "panel", "status"}:
            self.action_open_mcp()
            return
        if action == "import":
            self.action_open_mcp_import()
            return
        needs_target = action in {"enable", "disable"} and len(parts) != 2
        if action not in {"reconnect", "enable", "disable"} or len(parts) > 2 or needs_target:
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=MCP_USAGE))
            return
        if mcp_ops.change_blocked(self):
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=mcp_ops.BLOCKED_MESSAGE))
            return
        if self._mcp_operation_in_flight():
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=mcp_ops.BUSY_MESSAGE))
            return

        target = parts[1] if len(parts) > 1 else "all"
        if action == "reconnect":
            task = asyncio.create_task(self._mcp_text_action(action, target), name="mcp-reconnect")
            self._mcp_reconnect_task = task
            self._set_mcp_operation_in_flight(task, True)
            task.add_done_callback(self._finish_mcp_reconnect)
            self._add_conversation_entry(
                tui_state.ConversationEntry(kind="system", content="Reconnecting MCP servers… Press Esc to cancel.")
            )
            return
        self._set_mcp_operation_in_flight(self, True)
        try:
            lines = await self._mcp_text_action(action, target)
        except mcp_ops.OPERATION_ERRORS as exc:
            lines = [mcp_ops.operation_error(exc)]
        finally:
            self._set_mcp_operation_in_flight(self, False)
            self._schedule_maybe_start_queued_message()
        self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content="\n".join(lines)))

    def _finish_mcp_reconnect(self, task: asyncio.Task[list[str]]) -> None:
        if self._mcp_reconnect_task is not task:
            return
        self._mcp_reconnect_task = None
        self._set_mcp_operation_in_flight(task, False)
        try:
            lines = task.result()
        except asyncio.CancelledError:
            lines = ["MCP reconnect cancelled."]
        except mcp_ops.OPERATION_ERRORS as exc:
            lines = [mcp_ops.operation_error(exc)]
        except Exception:
            lines = [mcp_ops.INCOMPLETE_MESSAGE]
        if self.is_running:
            self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content="\n".join(lines)))
            self._schedule_maybe_start_queued_message()

    def _request_mcp_reconnect_cancel(self) -> bool:
        task = self._mcp_reconnect_task
        if task is None or task.done():
            return False
        if not task.cancelling():
            task.cancel()
        return True

    async def _cancel_mcp_reconnect(self) -> None:
        task = self._mcp_reconnect_task
        if task is not None:
            self._request_mcp_reconnect_cancel()
            await asyncio.gather(asyncio.shield(task), return_exceptions=True)

    async def _mcp_text_action(self, action: str, target: str) -> list[str]:
        config = mcp_ops.load_config(self)
        if action == "reconnect":
            if target == "all":
                targets = mcp_ops.reconnect_targets(self)
            elif target in config.servers:
                targets = [target]
            else:
                return [f"MCP server not found or not loaded: {mcp_ops.plain_text(target)}"]
            if not targets:
                return ["Every enabled MCP server is already connected."]
            lines: list[str] = []
            for server_id in targets:
                result = await mcp_ops.verify(self, server_id)
                if result is None:
                    lines.append(mcp_ops.BLOCKED_MESSAGE)
                    break
                lines.append(f"{'✓' if result.ok else '✗'} {server_id}: {result.message}")
            return lines

        rows = mcp_ops.status_rows(self, config)
        selected = rows if target == "all" else [row for row in rows if row["id"] == target]
        if target != "all":
            selected = [row for row in selected if row["health"].health != "pending_trust"] or selected
        if not selected:
            return [f"MCP server not found: {mcp_ops.plain_text(target)}"]
        enable = action == "enable"
        verb = "Enabled" if enable else "Disabled"
        lines = []
        for row in selected:
            try:
                changed = await mcp_ops.set_enabled(self, str(row["id"]), row["scope"], enable)
            except mcp_ops.OPERATION_ERRORS as exc:
                lines.append(f"{row['id']}: {mcp_ops.operation_error(exc)}")
                continue
            lines.append(
                f"{verb} {row['id']}" if changed else f"Could not {action} {row['id']}: it is no longer defined."
            )
        return lines

    async def _command_version(self, args: str) -> None:
        result = await asyncio.to_thread(check_for_update)
        lines = [messages.VERSION_INFO.format(version=result.current_version)]
        update_message = update_status_message(result, include_up_to_date=True, include_errors=True)
        if update_message:
            lines.append(update_message)
        self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content="\n".join(lines)))

    async def _request_exit_action(
        self,
        kind: Literal["restart", "update_and_restart"],
        *,
        blocker_message: str,
    ) -> None:
        if (
            self._turn_active
            or self.agent_worker is not None
            or self._agent_execution_draining()
            or self._handoff_in_progress
        ):
            self._show_composer_hint(blocker_message)
            self._notify_user(blocker_message, severity="warning")
            return
        self.exit_action = tui_state.TuiExitAction(
            kind=kind,
            session_id=self.session.session_id,
            project_path=Path(self.session.project_path),
        )
        await self.action_quit()
        if not self._quit_cleanly:
            self.exit_action = None

    async def _command_update(self, args: str) -> None:
        await self._request_exit_action("update_and_restart", blocker_message=messages.BLOCK_STOP_BEFORE_UPDATE)

    async def _command_restart(self, args: str) -> None:
        await self._request_exit_action("restart", blocker_message=messages.BLOCK_STOP_BEFORE_RESTART)

    async def _command_queue_clear(self, args: str) -> None:
        count = self._clear_queued_messages()
        message = messages.QUEUE_CLEARED.format(count=count)
        self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=message))
        self._notify_user(message)

    async def _command_rewind(self, args: str) -> None:
        if not self._changes_available():
            self._notify_user(messages.REWIND_UNAVAILABLE, severity="warning")
            return
        ladder = self._changes_baseline_ladder()
        if len(ladder) < 2:
            self._notify_user(messages.REWIND_NO_CHECKPOINTS)
            return
        turns_back = 1
        if args.strip():
            try:
                turns_back = max(1, int(args.strip()))
            except ValueError:
                self._add_conversation_entry(tui_state.ConversationEntry(kind="system", content=messages.REWIND_USAGE))
                return
        # Clamp: asking for more turns back than exist lands on Turn 1, never
        # silently on the session-start baseline.
        baseline = ladder[max(1, len(ladder) - turns_back)]
        self.action_open_changes(baseline_id=baseline)

    async def _command_handoff(self, args: str) -> None:
        """Summarize this session and switch to a fresh session seeded with it.

        The old session is flushed and left resumable; the new session records
        it as ``parent_session_id``. Esc during generation aborts cooperatively
        and leaves everything unchanged.
        """
        if self._handoff_in_progress:
            return
        if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_HANDOFF)
            self._notify_user(messages.BLOCK_STOP_BEFORE_HANDOFF, severity="warning")
            return
        if self.agent is None:
            self._notify_user(messages.SETTINGS_REQUIRED, severity="warning")
            return

        focus = args.strip() or None
        self._handoff_in_progress = True
        self._handoff_cancel_event = asyncio.Event()
        self._set_composer_status(messages.HANDOFF_GENERATING)
        self._set_chat_enabled(False)
        try:
            result = await generate_handoff_document(
                self.agent.history,
                llm=self.agent.llm,
                model=self.agent.primary_model_config.model,
                temperature=self.agent.model_default_temperature,
                thinking=self.agent.primary_model_config.thinking_effort,
                focus=focus,
                cancel_event=self._handoff_cancel_event,
            )
        except HandoffCancelledError:
            self._restore_composer_placeholder()
            self._set_chat_enabled(True)
            self._notify_user(messages.HANDOFF_CANCELLED, severity="warning")
            return
        finally:
            self._handoff_in_progress = False
            self._handoff_cancel_event = None

        if not result.ok:
            self._restore_composer_placeholder()
            self._set_chat_enabled(True)
            severity = "warning" if result.reason == "too_few" else "error"
            self._notify_user(result.message, severity=severity)
            return

        try:
            await self._handoff_session(result.document)
        except Exception as exc:  # noqa: BLE001 — surface the failure, never crash the TUI
            self._restore_composer_placeholder()
            self._set_chat_enabled(self.agent is not None)
            self._notify_user(messages.HANDOFF_FAILED.format(error=exc), severity="error")
            return
        self._restore_composer_placeholder()
        self._set_chat_enabled(True)

    async def _command_quit(self, args: str) -> None:
        await self.action_quit()

    async def _handle_skill_slash_command(self, stripped_text: str, composer: tui_widgets.ChatComposer) -> bool:
        command = self._parse_skill_slash_command(stripped_text)
        if command is None:
            return False

        command_name, prompt = command
        composer.load_text("")

        if command_name == "skills":
            self._add_conversation_entry(
                tui_state.ConversationEntry(
                    kind="system",
                    content=(self.skill_catalog.format_catalog() if self.skills_enabled else messages.SKILLS_DISABLED),
                )
            )
            self._log_status(messages.SKILLS_LISTED, "ok")
            return True

        if self._pending_question is not None:
            self._set_composer_status(messages.QUESTION_PLACEHOLDER)
            self._notify_user(messages.BLOCK_PENDING_QUESTION_SKILL, severity="warning")
            return True

        if self._pending_approval is not None:
            self._set_composer_status(messages.APPROVAL_PLACEHOLDER)
            self._notify_user(messages.BLOCK_PENDING_APPROVAL, severity="warning")
            return True

        if self._plan_decision_active:
            self._set_composer_status(messages.PLAN_READY_PLACEHOLDER)
            self._notify_user(messages.BLOCK_PLAN_DECISION_SKILL, severity="warning")
            return True

        if self._turn_active or self.agent_worker is not None or self._agent_execution_draining():
            self._show_composer_hint(messages.BLOCK_STOP_BEFORE_SKILL)
            self._notify_user(messages.BLOCK_STOP_BEFORE_SKILL, severity="warning")
            return True

        if self.agent is None:
            self._set_settings_status(messages.SETTINGS_REQUIRED_SKILL, tone="warning")
            return True

        self._activate_skill_in_agent(command_name)
        self._add_conversation_entry(
            tui_state.ConversationEntry(kind="skill", content=skill_activation_label(command_name))
        )
        self._notify_user(messages.SKILL_ACTIVATED.format(name=command_name))

        if prompt:
            command_line = f"/{command_name} {prompt}"
            attachments = self._build_mention_attachments(prompt)
            self._add_conversation_entry(tui_state.ConversationEntry(kind="user", content=command_line))
            self.agent_worker = self.run_worker(
                self._process_message(command_line, attachments), name="kolega-turn", group="turns", exclusive=True
            )
        else:
            await self._save_session_history_async()
            self._restore_composer_placeholder()
            self._set_chat_enabled(True)

        return True

    def _parse_skill_slash_command(self, stripped_text: str) -> Optional[tuple[str, str]]:
        if not stripped_text.startswith("/"):
            return None

        command_text, _, prompt = stripped_text.partition(" ")
        command = command_text.lower()
        if command == SKILLS_LIST_COMMAND:
            return "skills", prompt.strip()
        if command in agent_command_names() or command in TUI_COMMAND_NAMES:
            return None

        skill_name = command.removeprefix("/")
        if self.skill_catalog.get(skill_name) is None:
            return None

        return skill_name, prompt.strip()

    def _activate_skill_in_agent(self, skill_name: str) -> str:
        if self.agent is None:
            raise RuntimeError("Cannot activate a skill before an agent exists.")

        active_names = activated_skill_names(self.agent.history)
        content = self.skill_catalog.activation_content(skill_name, active_names=active_names)
        if skill_name not in active_names:
            self._session_recorder.record_context_message(Message(role="user", content=[TextBlock(text=content)]))
            self.agent.append_user_message([TextBlock(text=content)])
        return content
