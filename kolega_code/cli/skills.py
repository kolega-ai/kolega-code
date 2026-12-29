"""Agent Skills discovery and activation helpers for the CLI and for hosts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

from kolega_code.agent import PromptExtension, ToolExtension
from kolega_code.agent.prompts import build_skill_catalog_prompt
from kolega_code.agent.tool_definitions import tool_description_asset
from kolega_code.agent.prompt_provider import AgentMode
from kolega_code.llm.models import Message
from kolega_code.llm.specs import get_model_specs
from kolega_code.tools import ToolError


PROJECT_SKILLS_DIR = Path(".agents") / "skills"
USER_SKILLS_DIR = Path(".agents") / "skills"
BUNDLED_SKILLS_DIR = Path(__file__).resolve().parents[1] / "_bundled_skills" / "skills"
SKILL_SCOPE_PRECEDENCE = {
    "bundled": 0,
    "user": 1,
    "project": 2,
}
MAX_RESOURCE_FILES = 100
# Where a skill's files are copied when the agent works on a filesystem other than this machine's
# disk (a host's sandbox). It sits outside the project so the files are never committed or deployed.
REMOTE_SKILLS_ROOT = "/tmp/kolega-skills"
DEFAULT_SKILL_METADATA_CHAR_BUDGET = 8_000
MAX_SKILL_METADATA_CHAR_BUDGET = 48_000
SKILL_METADATA_CONTEXT_WINDOW_PERCENT = 2
APPROX_CHARS_PER_TOKEN = 4
SKILL_DESCRIPTION_TRUNCATION_SUFFIX = "..."
SKILL_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")
SKILL_CONTENT_RE = re.compile(r'<skill_content name="([^"]+)">')
SKILL_SUGGESTION_MAX = 5
SKILL_SUGGESTION_CUTOFF = 0.5


@dataclass(frozen=True)
class SkillCatalogBudget:
    max_chars: int
    source: str = "explicit"

    @classmethod
    def for_context_window(cls, context_window_tokens: Optional[int]) -> "SkillCatalogBudget":
        if context_window_tokens and context_window_tokens > 0:
            budget_tokens = max(1, context_window_tokens * SKILL_METADATA_CONTEXT_WINDOW_PERCENT // 100)
            return cls(
                max_chars=min(
                    MAX_SKILL_METADATA_CHAR_BUDGET,
                    budget_tokens * APPROX_CHARS_PER_TOKEN,
                ),
                source=f"{SKILL_METADATA_CONTEXT_WINDOW_PERCENT}% of context window",
            )
        return cls(max_chars=DEFAULT_SKILL_METADATA_CHAR_BUDGET, source="default")

    def normalized(self) -> "SkillCatalogBudget":
        return SkillCatalogBudget(max_chars=max(1, int(self.max_chars)), source=self.source)


@dataclass(frozen=True)
class SkillCatalogRenderReport:
    total_count: int
    truncated_description_count: int = 0


@dataclass(frozen=True)
class SkillCatalogRenderResult:
    markdown: str
    report: SkillCatalogRenderReport


@dataclass(frozen=True)
class SkillDiagnostic:
    severity: str
    message: str
    path: Path

    def format(self) -> str:
        return f"{self.severity}: {self.message} ({self.path})"


@dataclass(frozen=True)
class SkillRecord:
    name: str
    description: str
    skill_dir: Path
    skill_file: Path
    scope: str


@dataclass
class SkillCatalog:
    skills: dict[str, SkillRecord] = field(default_factory=dict)
    diagnostics: list[SkillDiagnostic] = field(default_factory=list)

    def has_skills(self) -> bool:
        return bool(self.skills)

    def get(self, name: str) -> Optional[SkillRecord]:
        return self.skills.get(name)

    def format_catalog(self, *, include_diagnostics: bool = True) -> str:
        lines: list[str] = []
        if self.skills:
            lines.append("# Available Skills")
            lines.append("")
            for record in self.skills.values():
                lines.append(f"- `/{record.name}` ({record.scope}): {record.description}")
        else:
            lines.append("No Agent Skills found.")

        if include_diagnostics and self.diagnostics:
            lines.append("")
            lines.append("# Skill Diagnostics")
            for diagnostic in self.diagnostics:
                lines.append(f"- {diagnostic.format()}")

        return "\n".join(lines)

    def render_prompt_catalog(self, budget: Optional[SkillCatalogBudget] = None) -> SkillCatalogRenderResult:
        render = _render_skill_metadata_records(
            list(self.skills.values()),
            budget or SkillCatalogBudget.for_context_window(None),
        )
        markdown = _append_skill_metadata_notes(render.markdown, render.report)
        return SkillCatalogRenderResult(markdown=markdown, report=render.report)

    def prompt_catalog(
        self,
        *,
        context_window_tokens: Optional[int] = None,
        budget: Optional[SkillCatalogBudget] = None,
        slash_commands: bool = True,
    ) -> str:
        effective_budget = budget or SkillCatalogBudget.for_context_window(context_window_tokens)
        return build_skill_catalog_prompt(
            self.render_prompt_catalog(effective_budget).markdown,
            skill_names=list(self.skills),
            slash_commands=slash_commands,
        )

    def activation_content(
        self,
        name: str,
        *,
        active_names: Optional[set[str]] = None,
        skill_dir: Optional[str] = None,
    ) -> str:
        """The activation message for a skill.

        ``skill_dir`` overrides the directory the agent is told to find the skill's files in, for
        hosts whose agent works on a copy of them (see ``copy_skill_files``).
        """
        record = self._require_skill(name)
        active_names = active_names or set()
        if record.name in active_names:
            already = f"Skill `{record.name}` is already active in this conversation. Continue using its instructions."
            return f"{already} Its files are in {skill_dir}." if skill_dir else already

        _metadata, body = _parse_skill_file(record.skill_file)
        resources, truncated = self.resource_paths(record.name)
        resource_lines = [f"  <file>{resource}</file>" for resource in resources]
        if truncated:
            resource_lines.append(f"  <truncated>Only the first {MAX_RESOURCE_FILES} resources are listed.</truncated>")
        resource_listing = "\n".join(resource_lines)

        return (
            f'<skill_content name="{record.name}">\n'
            f"{body}\n\n"
            f"Skill directory: {skill_dir or record.skill_dir}\n"
            "Relative paths in this skill are relative to the skill directory.\n"
            "<skill_resources>\n"
            f"{resource_listing}\n"
            "</skill_resources>\n"
            "</skill_content>"
        )

    def resource_paths(self, name: str, *, max_files: int = MAX_RESOURCE_FILES) -> tuple[list[str], bool]:
        record = self._require_skill(name)
        root = record.skill_dir
        paths: list[str] = []

        for path in sorted(root.rglob("*")):
            if len(paths) >= max_files:
                return paths, True
            if not path.is_file():
                continue
            if path.name == "SKILL.md":
                continue
            if any(part in {".git", "node_modules", "__pycache__"} for part in path.relative_to(root).parts):
                continue
            try:
                resolved = path.resolve()
                resolved.relative_to(root.resolve())
            except ValueError:
                continue
            paths.append(path.relative_to(root).as_posix())

        return paths, False

    def _require_skill(self, name: str) -> SkillRecord:
        skill_name = name.strip()
        record = self.skills.get(skill_name)
        if record is None:
            raise ValueError(_skill_not_found_message(skill_name, self.skills.values()))
        return record


def _render_skill_metadata_records(
    records: Sequence[SkillRecord],
    budget: SkillCatalogBudget,
) -> SkillCatalogRenderResult:
    budget = budget.normalized()
    records = list(records)
    total_count = len(records)
    if not records:
        return SkillCatalogRenderResult(
            markdown="",
            report=SkillCatalogRenderReport(total_count=0),
        )

    full_lines = [_skill_metadata_line(record, _clean_description(record.description)) for record in records]
    if _joined_len(full_lines) <= budget.max_chars:
        return SkillCatalogRenderResult(
            markdown="\n".join(full_lines),
            report=SkillCatalogRenderReport(total_count=total_count),
        )

    minimum_lines = [_skill_metadata_line(record, "") for record in records]
    if _joined_len(minimum_lines) <= budget.max_chars:
        lines, truncated_count = _largest_description_limited_lines(records, budget.max_chars)
        return SkillCatalogRenderResult(
            markdown="\n".join(lines),
            report=SkillCatalogRenderReport(
                total_count=total_count,
                truncated_description_count=truncated_count,
            ),
        )

    # Even name-only lines exceed the budget: list every name anyway. The roster
    # must never hide a skill name; description text is the only thing shed.
    return SkillCatalogRenderResult(
        markdown="\n".join(minimum_lines),
        report=SkillCatalogRenderReport(
            total_count=total_count,
            truncated_description_count=sum(1 for record in records if _clean_description(record.description)),
        ),
    )


def _largest_description_limited_lines(records: Sequence[SkillRecord], max_chars: int) -> tuple[list[str], int]:
    max_description_len = max((len(_clean_description(record.description)) for record in records), default=0)
    best_lines = [_skill_metadata_line(record, "") for record in records]
    best_truncated_count = sum(1 for record in records if _clean_description(record.description))
    low = 0
    high = max_description_len

    while low <= high:
        mid = (low + high) // 2
        lines, truncated_count = _description_limited_lines(records, mid)
        if _joined_len(lines) <= max_chars:
            best_lines = lines
            best_truncated_count = truncated_count
            low = mid + 1
        else:
            high = mid - 1

    return best_lines, best_truncated_count


def _description_limited_lines(records: Sequence[SkillRecord], description_limit: int) -> tuple[list[str], int]:
    lines: list[str] = []
    truncated_count = 0
    for record in records:
        description = _clean_description(record.description)
        rendered_description = _truncate_description(description, description_limit)
        if rendered_description != description:
            truncated_count += 1
        lines.append(_skill_metadata_line(record, rendered_description))
    return lines, truncated_count


def _truncate_description(description: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(description) <= limit:
        return description
    if limit <= len(SKILL_DESCRIPTION_TRUNCATION_SUFFIX):
        return description[:limit].rstrip()
    body_limit = max(0, limit - len(SKILL_DESCRIPTION_TRUNCATION_SUFFIX))
    return f"{description[:body_limit].rstrip()}{SKILL_DESCRIPTION_TRUNCATION_SUFFIX}"


def _skill_metadata_line(record: SkillRecord, description: str) -> str:
    if description:
        return f"- `{record.name}`: {description}"
    return f"- `{record.name}`:"


def _clean_description(description: str) -> str:
    return " ".join(description.split())


def _joined_len(lines: Sequence[str]) -> int:
    return len("\n".join(lines))


def _append_skill_metadata_notes(markdown: str, report: SkillCatalogRenderReport) -> str:
    if not report.truncated_description_count:
        return markdown
    note = "Skill descriptions were shortened to fit the skill metadata budget."
    if markdown:
        return f"{markdown}\n\n- {note}"
    return f"- {note}"


def _skill_not_found_message(name: str, records: Iterable[SkillRecord]) -> str:
    message = f"Skill not found: {name}"
    matches = close_skill_matches(name, records)
    if matches:
        suggestions = ", ".join(f"`{match}`" for match in matches)
        message += f". Did you mean: {suggestions}?"
    return message


def close_skill_matches(
    name: str,
    records: Iterable[SkillRecord],
    *,
    max_matches: int = SKILL_SUGGESTION_MAX,
) -> list[str]:
    """Rank catalog names for a mistyped activation: prefix matches first, then fuzzy similarity."""
    import difflib  # Deferred: only a failed activation needs suggestions, not CLI startup.

    clean_name = name.strip().lower()
    if not clean_name:
        return []
    catalog_names = [record.name for record in records]
    exact = {candidate for candidate in catalog_names if candidate.lower() == clean_name}
    prefix = [
        candidate for candidate in catalog_names if candidate not in exact and candidate.lower().startswith(clean_name)
    ]
    fuzzy = difflib.get_close_matches(clean_name, catalog_names, n=max_matches, cutoff=SKILL_SUGGESTION_CUTOFF)
    ranked: list[str] = []
    for candidate in prefix + fuzzy:
        if candidate not in ranked:
            ranked.append(candidate)
    return ranked[:max_matches]


def discover_skills(
    project_path: Path,
    *,
    user_home: Optional[Path] = None,
    bundled_root: Optional[Path] = BUNDLED_SKILLS_DIR,
) -> SkillCatalog:
    """Discover bundled, user, and project Agent Skills."""
    user_home = user_home or Path.home()
    catalog = SkillCatalog()
    scan_roots: list[tuple[str, Path]] = []
    if bundled_root is not None:
        scan_roots.append(("bundled", bundled_root))
    scan_roots.extend(
        [
            ("user", user_home / USER_SKILLS_DIR),
            ("project", project_path / PROJECT_SKILLS_DIR),
        ]
    )

    for scope, root in scan_roots:
        for skill_file in _iter_skill_files(root):
            record, diagnostics = _load_skill(skill_file, scope)
            catalog.diagnostics.extend(diagnostics)
            if record is None:
                continue

            existing = catalog.skills.get(record.name)
            if existing is None:
                catalog.skills[record.name] = record
                continue

            existing_precedence = SKILL_SCOPE_PRECEDENCE.get(existing.scope, -1)
            record_precedence = SKILL_SCOPE_PRECEDENCE.get(record.scope, -1)
            if record_precedence > existing_precedence:
                catalog.diagnostics.append(
                    SkillDiagnostic(
                        severity="warning",
                        message=(
                            f"{record.scope.capitalize()} skill `{record.name}` overrides "
                            f"{existing.scope} skill at {existing.skill_dir}."
                        ),
                        path=record.skill_file,
                    )
                )
                catalog.skills[record.name] = record
                continue

            catalog.diagnostics.append(
                SkillDiagnostic(
                    severity="warning",
                    message=f"Duplicate skill `{record.name}` ignored; already loaded from {existing.skill_dir}.",
                    path=record.skill_file,
                )
            )

    catalog.skills = dict(sorted(catalog.skills.items()))
    return catalog


def context_window_tokens_for_skill_budget(config: object, agent_name: Optional[str]) -> Optional[int]:
    try:
        model_config = config.model_config_for_agent(agent_name)  # type: ignore[attr-defined]
        specs = get_model_specs(model_config.provider, model_config.model)
        context_length = int(specs.get("context_length") or 0)
    except Exception:
        return None
    return context_length if context_length > 0 else None


CLI_SKILL_MODES: list[AgentMode | str] = [AgentMode.CLI, AgentMode.ASK]


def build_skill_prompt_extension(
    catalog: SkillCatalog,
    *,
    context_window_tokens: Optional[int] = None,
    modes: Optional[list[AgentMode | str]] = CLI_SKILL_MODES,
    slash_commands: bool = True,
) -> Optional[PromptExtension]:
    """The skill catalog as a prompt section.

    By default only the interactive TUI (CLI) and the non-interactive `ask` command (ASK) get it;
    hosts that wire skills themselves pass ``modes=None`` for every mode.
    """
    if not catalog.has_skills():
        return None
    return PromptExtension(
        id="cli-agent-skills",
        title="Agent Skills",
        markdown=catalog.prompt_catalog(context_window_tokens=context_window_tokens, slash_commands=slash_commands),
        modes=modes,
    )


def build_skill_tool_extension(
    catalog: SkillCatalog,
    history_provider: Callable[[], Iterable[Message]],
) -> Optional[ToolExtension]:
    if not catalog.has_skills():
        return None

    def make_skill(
        provider: Callable[[], Iterable[Message]],
        filesystem_provider: Callable[[], Any] = lambda: None,
    ) -> Callable[..., Any]:
        async def skill(name: str) -> str:
            try:
                record = catalog._require_skill(name)
                filesystem = filesystem_provider()
                skill_dir = None
                if filesystem is not None and not _is_local_filesystem(filesystem):
                    # The agent's shell and file tools work on that filesystem, which cannot see
                    # this machine's copy of the skill. Copy it on every activation, so a restarted
                    # sandbox gets the files back.
                    skill_dir = copy_skill_files(catalog, record.name, filesystem)
                return catalog.activation_content(
                    name, active_names=activated_skill_names(provider()), skill_dir=skill_dir
                )
            except ValueError as exc:
                raise ToolError(str(exc)) from None
            except OSError as exc:
                raise ToolError(f"Could not copy the files of skill `{name}` into the workspace: {exc}") from None

        return skill

    return ToolExtension(
        name="cli-agent-skills",
        tools={"skill": make_skill(history_provider)},
        agent_tool_factories={
            "skill": lambda agent: make_skill(lambda: agent.history, lambda: getattr(agent, "filesystem", None))
        },
        tool_descriptions={"skill": tool_description_asset("skill")},
        tool_schemas={
            "skill": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "The skill name to activate, without a leading slash.",
                    }
                },
                "required": ["name"],
            }
        },
        tool_groups={
            "planning_tools": ["skill"],
            "cli_skill_tools": ["skill"],
        },
    )


def _is_local_filesystem(filesystem: Any) -> bool:
    from kolega_code.services.file_system import LocalFileSystem

    return isinstance(filesystem, LocalFileSystem)


def copy_skill_files(catalog: SkillCatalog, name: str, filesystem: Any) -> str:
    """Copy a skill's files (everything but SKILL.md) onto ``filesystem``; return their directory there.

    Used when the agent works on a filesystem other than this machine's disk, such as a host's
    sandbox: the skill's scripts must sit where the agent's shell runs. The copy goes outside the
    project, under ``REMOTE_SKILLS_ROOT``, so it is never committed or deployed with the project.
    """
    record = catalog._require_skill(name)
    target = f"{REMOTE_SKILLS_ROOT}/{record.name}"
    resources, _truncated = catalog.resource_paths(record.name)
    for relative in resources:
        filesystem.write_bytes(f"{target}/{relative}", (record.skill_dir / relative).read_bytes())
    return target


def discover_skill_roots(
    roots: Sequence[Path | str],
    *,
    names: Optional[Sequence[str]] = None,
    scope: str = "bundled",
) -> SkillCatalog:
    """A catalog of the skills found directly under ``roots``, optionally limited to ``names``.

    Earlier roots win when two hold a skill of the same name. Names that are not found are left
    out; check ``catalog.get(name)`` when a skill is required.
    """
    catalog = SkillCatalog()
    wanted = set(names) if names is not None else None
    for root in roots:
        for skill_file in _iter_skill_files(Path(root)):
            record, diagnostics = _load_skill(skill_file, scope)
            catalog.diagnostics.extend(diagnostics)
            if record is None or (wanted is not None and record.name not in wanted):
                continue
            catalog.skills.setdefault(record.name, record)
    catalog.skills = dict(sorted(catalog.skills.items()))
    return catalog


def skill_extensions(
    names: Optional[Sequence[str]] = None,
    *,
    roots: Optional[Sequence[Path | str]] = None,
    context_window_tokens: Optional[int] = None,
) -> tuple[list[PromptExtension], list[ToolExtension]]:
    """Agent Skills for a host that builds its own agents (for example a hosted service).

    Returns the skill catalog prompt section (for every mode) and the ``skill`` tool for the
    bundled skills, or for the skills under ``roots`` when given, limited to ``names`` when given.
    When an agent works on a filesystem other than this machine's disk, activating a skill copies
    its files there (see ``copy_skill_files``). Both lists are empty when no skill is found.
    """
    catalog = discover_skill_roots(roots if roots is not None else [BUNDLED_SKILLS_DIR], names=names)
    prompt = build_skill_prompt_extension(
        catalog, context_window_tokens=context_window_tokens, modes=None, slash_commands=False
    )
    tool = build_skill_tool_extension(catalog, lambda: [])
    return ([prompt] if prompt else []), ([tool] if tool else [])


def activated_skill_names(history: Iterable[Message]) -> set[str]:
    names: set[str] = set()
    for message in history or []:
        for text in _message_text_parts(message):
            names.update(SKILL_CONTENT_RE.findall(text))
    return names


def skill_names_in_text(text: str) -> list[str]:
    return SKILL_CONTENT_RE.findall(text)


def skill_activation_label(*names: str) -> str:
    """One-line transcript label for a skill activation (live and restored)."""
    listed = ", ".join(f"`/{name}`" for name in names)
    return f"Activated skill {listed}."


def _iter_skill_files(root: Path) -> Iterable[Path]:
    if not root.is_dir():
        return []
    return [path / "SKILL.md" for path in sorted(root.iterdir()) if path.is_dir() and (path / "SKILL.md").is_file()]


def _load_skill(skill_file: Path, scope: str) -> tuple[Optional[SkillRecord], list[SkillDiagnostic]]:
    diagnostics: list[SkillDiagnostic] = []
    try:
        metadata, _body = _parse_skill_file(skill_file)
    except Exception as exc:
        return None, [
            SkillDiagnostic(
                severity="error",
                message=f"Could not parse SKILL.md: {exc}",
                path=skill_file,
            )
        ]

    name = str(metadata.get("name") or "").strip()
    description = str(metadata.get("description") or "").strip()

    if not name:
        diagnostics.append(SkillDiagnostic("error", "Skill is missing required `name`.", skill_file))
        return None, diagnostics
    if not description:
        diagnostics.append(SkillDiagnostic("error", f"Skill `{name}` is missing required `description`.", skill_file))
        return None, diagnostics

    parent_name = skill_file.parent.name
    if name != parent_name:
        diagnostics.append(
            SkillDiagnostic(
                "warning",
                f"Skill name `{name}` does not match directory `{parent_name}`.",
                skill_file,
            )
        )
    if len(name) > 64 or not SKILL_NAME_RE.match(name) or "--" in name:
        diagnostics.append(
            SkillDiagnostic(
                "warning",
                f"Skill name `{name}` does not follow the Agent Skills name convention.",
                skill_file,
            )
        )

    if len(description) > 1024:
        diagnostics.append(
            SkillDiagnostic(
                "warning",
                f"Skill `{name}` description exceeds 1024 characters.",
                skill_file,
            )
        )

    return (
        SkillRecord(
            name=name,
            description=description,
            skill_dir=skill_file.parent.resolve(),
            skill_file=skill_file.resolve(),
            scope=scope,
        ),
        diagnostics,
    )


def _parse_skill_file(skill_file: Path) -> tuple[dict, str]:
    return _parse_skill_text(skill_file.read_text(encoding="utf-8"))


@lru_cache(maxsize=256)
def _parse_skill_text(text: str) -> tuple[dict, str]:
    # PyYAML is only needed to parse frontmatter; importing it here keeps its
    # ~20 ms of parser setup off CLI starts that never discover a skill.
    import yaml

    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("missing YAML frontmatter")

    closing_index = None
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            closing_index = index
            break
    if closing_index is None:
        raise ValueError("missing closing YAML frontmatter delimiter")

    frontmatter = "\n".join(lines[1:closing_index])
    metadata = yaml.safe_load(frontmatter) or {}
    if not isinstance(metadata, dict):
        raise ValueError("YAML frontmatter must be a mapping")

    body = "\n".join(lines[closing_index + 1 :]).strip()
    return metadata, body


def _message_text_parts(message: Message) -> Iterable[str]:
    content = getattr(message, "content", None)
    return _content_text_parts(content)


def _content_text_parts(content: object) -> list[str]:
    if isinstance(content, str):
        return [content]
    if not isinstance(content, list):
        return []

    parts: list[str] = []
    for block in content:
        if hasattr(block, "text"):
            parts.append(str(block.text))
        elif hasattr(block, "content"):
            block_content = block.content
            if isinstance(block_content, str):
                parts.append(block_content)
            else:
                parts.extend(_content_text_parts(block_content))
    return parts
