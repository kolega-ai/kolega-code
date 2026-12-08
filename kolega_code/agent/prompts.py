"""Reusable prompt text loaded from bundled prompt templates."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

import jinja2

from kolega_code.agent.volatile_context import scrub_reminder_markup

_BASE_DIR = Path(__file__).parent / "prompt_templates"
_LOADER = jinja2.FileSystemLoader(str(_BASE_DIR))
_ENV = jinja2.Environment(
    loader=_LOADER,
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
    auto_reload=False,
)


@lru_cache(maxsize=None)
def prompt_template_source(template_name: str) -> str:
    """Return the raw source for a bundled prompt template."""
    source, _, _ = _LOADER.get_source(_ENV, template_name)
    return source.strip()


@lru_cache(maxsize=None)
def _prompt_template(template_name: str) -> jinja2.Template:
    return _ENV.get_template(template_name)


def render_prompt_template(template_name: str, **variables: Any) -> str:
    """Render a bundled prompt template with Jinja variables."""
    return _prompt_template(template_name).render(**variables).strip()


COMPRESSION_SUMMARY_SYSTEM_PROMPT = render_prompt_template("auxiliary/compression/summary.system.md")
HANDOFF_SYSTEM_PROMPT = render_prompt_template("auxiliary/handoff/document.system.md")
SHELL_SAFETY_SYSTEM_PROMPT = render_prompt_template("auxiliary/terminal/safety.system.md")
SHARED_TASK_LIST_PROMPT = render_prompt_template("extensions/cli/shared_task_list.md")
SHARED_TASK_LIST_READONLY_PROMPT = render_prompt_template("extensions/cli/shared_task_list_readonly.md")
PLANNING_QUESTION_PROMPT = render_prompt_template("extensions/cli/planning_questions.md")
BUILD_QUESTION_PROMPT = render_prompt_template("extensions/cli/build_questions.md")
SILENT_TURN_EXHAUSTED_NOTICE = render_prompt_template("auxiliary/agent_loop/silent_turn_exhausted.user.md")

_PRELOADED_TEMPLATES: tuple[str, ...] = (
    "auxiliary/compression/summary.user.md.j2",
    "auxiliary/handoff/document.user.md.j2",
    "auxiliary/agent_loop/silent_turn_nudge.user.md.j2",
    "auxiliary/agent_loop/truncated_turn_nudge.user.md.j2",
    "auxiliary/agent_loop/interrupted_turn_nudge.user.md.j2",
    "user_tasks/cli/implement_plan.md.j2",
    "extensions/cli/current_plan_artifact.md.j2",
    "extensions/cli/scratchpad.md.j2",
    "extensions/cli/worktree_control.md.j2",
    "extensions/cli/mode_switch_notice.md.j2",
    "user_tasks/cli/init_agents.md.j2",
    "extensions/skills/catalog.md.j2",
)
# Pre-compile parameterized templates so long sessions never make a cold disk
# read on first compaction/handoff/nudge after an out-of-band package update.
for _template_name in _PRELOADED_TEMPLATES:
    _prompt_template(_template_name)


def build_compression_summary_user_prompt(history: str, previous_summary: Optional[str] = None) -> str:
    return render_prompt_template(
        "auxiliary/compression/summary.user.md.j2",
        history=history,
        previous_summary=previous_summary,
    )


def build_handoff_user_prompt(transcript: str, focus: Optional[str] = None) -> str:
    return render_prompt_template(
        "auxiliary/handoff/document.user.md.j2",
        transcript=transcript,
        focus=focus,
    )


def build_silent_turn_nudge(attempt: int) -> str:
    """Escalating reminder injected when the model ends a turn with no tool call and no visible text."""
    return render_prompt_template("auxiliary/agent_loop/silent_turn_nudge.user.md.j2", attempt=attempt)


def build_truncated_turn_nudge(attempt: int) -> str:
    """Escalating continuation prompt injected when a reply is cut off at the output-token limit."""
    return render_prompt_template("auxiliary/agent_loop/truncated_turn_nudge.user.md.j2", attempt=attempt)


def build_interrupted_turn_nudge(attempt: int) -> str:
    """Continuation prompt injected when a transport ends after visible partial output."""
    return render_prompt_template("auxiliary/agent_loop/interrupted_turn_nudge.user.md.j2", attempt=attempt)


def build_implement_plan_prompt(
    plan: str,
    gigacode_enabled: bool = False,
    plan_artifact_path: Optional[str | Path] = None,
) -> str:
    return render_prompt_template(
        "user_tasks/cli/implement_plan.md.j2",
        plan=plan,
        gigacode_enabled=gigacode_enabled,
        plan_artifact_path=str(plan_artifact_path) if plan_artifact_path else "",
    )


def build_current_plan_artifact_prompt(plan_artifact_path: str | Path) -> str:
    return render_prompt_template(
        "extensions/cli/current_plan_artifact.md.j2",
        plan_artifact_path=str(plan_artifact_path),
    )


def build_scratchpad_prompt(scratchpad_path: str | Path) -> str:
    return render_prompt_template(
        "extensions/cli/scratchpad.md.j2",
        scratchpad_path=str(scratchpad_path),
    )


def build_worktree_control_prompt(plan_mode: bool = False) -> str:
    """Policy for agent-initiated Git worktree creation and workspace switching.

    Plan mode has no ``switch_worktree`` tool (it is filtered out of the
    planning agent's registry), but its body teaches the planner to put the
    build-mode workspace handoff before any work in the target checkout.
    """
    return render_prompt_template("extensions/cli/worktree_control.md.j2", plan_mode=plan_mode)


MODE_SWITCH_NOTICE_SOURCE = "interaction-mode"
CONTEXT_USAGE_REMINDER_SOURCE = "context_usage"


def build_context_usage_reminder(
    *,
    input_tokens: int,
    max_input_tokens: int,
    compression_threshold: float,
) -> Optional[str]:
    """Factual context-window utilization reminder for the model, or None when budget is unset."""
    if max_input_tokens <= 0:
        return None
    tokens = max(0, int(input_tokens))
    usage_pct = round((tokens / max_input_tokens) * 100)
    threshold_pct = f"{round(compression_threshold * 100, 1):g}"
    body = (
        f"Context usage: {tokens:,} / {max_input_tokens:,} input tokens "
        f"({usage_pct}%; automatic compaction at {threshold_pct}%)."
    )
    return f'<system-reminder source="{CONTEXT_USAGE_REMINDER_SOURCE}">\n{body}\n</system-reminder>'


def build_mode_switch_notice(
    *,
    to_plan: bool,
    removed_tools: Sequence[str],
    added_tools: Sequence[str],
) -> str:
    """Model-visible notice that a plan/build switch changed the toolset.

    Injected into history as a standalone user message so the model sees, at the
    exact point it happened, which tools disappeared and appeared. Tool names can
    come from MCP servers and extensions, so the body is scrubbed before it is
    wrapped in the genuine reminder envelope.
    """
    body = render_prompt_template(
        "extensions/cli/mode_switch_notice.md.j2",
        to_plan=to_plan,
        removed_tools=list(removed_tools),
        added_tools=list(added_tools),
    )
    return f'<system-reminder source="{MODE_SWITCH_NOTICE_SOURCE}">\n{scrub_reminder_markup(body)}\n</system-reminder>'


def build_init_agents_prompt(arguments: str) -> str:
    return render_prompt_template("user_tasks/cli/init_agents.md.j2", arguments=arguments.strip())


def build_skill_catalog_prompt(catalog: str, *, skill_names: Sequence[str] = (), slash_commands: bool = True) -> str:
    return render_prompt_template(
        "extensions/skills/catalog.md.j2",
        catalog=catalog,
        skill_names=list(skill_names),
        slash_commands=slash_commands,
    )
