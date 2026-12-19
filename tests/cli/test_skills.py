from pathlib import Path

import pytest

from kolega_code.cli.skills import (
    MAX_SKILL_METADATA_CHAR_BUDGET,
    SkillCatalogBudget,
    activated_skill_names,
    build_skill_prompt_extension,
    build_skill_tool_extension,
    close_skill_matches,
    discover_skills,
)
from kolega_code.llm.models import Message, TextBlock, ToolResult
from kolega_code.tools import ToolError


def write_skill(
    root: Path, name: str, description: str = "Use this skill for testing.", body: str = "Do the work."
) -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n",
        encoding="utf-8",
    )
    return skill_dir


def test_discover_skills_loads_user_and_project_spec_paths(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    project.mkdir()

    user_skills = user_home / ".agents" / "skills"
    project_skills = project / ".agents" / "skills"
    write_skill(user_skills, "user-skill", "Use this user skill.")
    write_skill(project_skills, "project-skill", "Use this project skill.")

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)

    assert list(catalog.skills) == ["project-skill", "user-skill"]
    assert catalog.skills["project-skill"].scope == "project"
    assert catalog.skills["user-skill"].scope == "user"


def test_discover_skills_does_not_scan_singular_project_agent_path(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    project.mkdir()
    write_skill(project / ".agent" / "skills", "ignored-skill", "Use this ignored skill.")

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)

    assert "ignored-skill" not in catalog.skills


def test_project_skill_overrides_user_skill_with_same_name(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    project.mkdir()
    write_skill(user_home / ".agents" / "skills", "shared-skill", "Use the user skill.", body="user body")
    write_skill(project / ".agents" / "skills", "shared-skill", "Use the project skill.", body="project body")

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)

    assert catalog.skills["shared-skill"].scope == "project"
    assert "project body" in catalog.activation_content("shared-skill")
    assert any("overrides user skill" in diagnostic.message for diagnostic in catalog.diagnostics)


def test_discover_skills_supports_folded_yaml_description(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    skills_root = project / ".agents" / "skills"
    skill_dir = skills_root / "folded-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        """---
name: folded-skill
description: >
  Use this folded skill
  when testing YAML descriptions.
---

Follow folded instructions.
""",
        encoding="utf-8",
    )

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)

    assert catalog.skills["folded-skill"].description == "Use this folded skill when testing YAML descriptions."


def test_prompt_catalog_uses_only_names_and_descriptions(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    project.mkdir()
    write_skill(project / ".agents" / "skills", "plain-skill", "Use this plain skill.")

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)
    prompt = catalog.prompt_catalog(budget=SkillCatalogBudget(max_chars=1_000))

    assert "- `plain-skill`: Use this plain skill." in prompt
    assert "/plain-skill" not in prompt
    assert "(project)" not in prompt


def test_prompt_catalog_truncates_descriptions_to_keep_all_names(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    project.mkdir()
    skills_root = project / ".agents" / "skills"
    long_description = "Use this skill " + ("for a very long specialized workflow " * 8)
    for name in ("alpha-skill", "beta-skill", "gamma-skill"):
        write_skill(skills_root, name, long_description)

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)
    render = catalog.render_prompt_catalog(SkillCatalogBudget(max_chars=95))

    assert render.report.total_count == 3
    assert render.report.truncated_description_count == 3
    assert "`alpha-skill`" in render.markdown
    assert "`beta-skill`" in render.markdown
    assert "`gamma-skill`" in render.markdown
    assert "Skill descriptions were shortened" in render.markdown
    assert long_description not in render.markdown


def test_prompt_catalog_lists_every_name_when_budget_is_tiny(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    project.mkdir()
    skills_root = project / ".agents" / "skills"
    for index in range(10):
        write_skill(skills_root, f"skill-{index:02d}", f"Use skill {index}.")

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)
    render = catalog.render_prompt_catalog(SkillCatalogBudget(max_chars=30))

    assert render.report.total_count == 10
    for index in range(10):
        assert f"`skill-{index:02d}`" in render.markdown
    assert "omitted" not in render.markdown


def test_build_skill_prompt_extension_uses_context_window_budget(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    project.mkdir()
    write_skill(
        project / ".agents" / "skills",
        "budgeted-skill",
        "Use this skill " + ("when the model needs a long detailed workflow " * 12),
    )

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)
    extension = build_skill_prompt_extension(catalog, context_window_tokens=1_000)

    assert extension is not None
    assert "`budgeted-skill`" in extension.markdown
    assert "Skill descriptions were shortened" in extension.markdown
    assert "(project)" not in extension.markdown


def test_context_window_budget_has_hard_cap() -> None:
    budget = SkillCatalogBudget.for_context_window(1_000_000)

    assert budget.max_chars == MAX_SKILL_METADATA_CHAR_BUDGET


def test_large_context_skill_prompt_extension_stays_bounded(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    project.mkdir()
    skills_root = project / ".agents" / "skills"
    long_description = "Use this skill " + ("when the model needs a long detailed stress workflow " * 10)
    for index in range(200):
        write_skill(skills_root, f"stress-skill-{index:03d}", long_description)

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)
    extension = build_skill_prompt_extension(catalog, context_window_tokens=1_000_000)

    assert extension is not None
    assert len(extension.markdown) <= MAX_SKILL_METADATA_CHAR_BUDGET + 500
    assert "`stress-skill-000`" in extension.markdown
    assert "`stress-skill-199`" in extension.markdown
    assert "Skill descriptions were shortened" in extension.markdown


@pytest.mark.asyncio
async def test_skill_tool_returns_activation_envelope(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    project.mkdir()
    skills_root = project / ".agents" / "skills"
    skill_dir = write_skill(skills_root, "demo-skill", "Use the demo skill.", body="# Demo steps")
    (skill_dir / "references").mkdir()
    (skill_dir / "references" / "guide.md").write_text("guide content", encoding="utf-8")

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)
    extension = build_skill_tool_extension(catalog, lambda: [])
    assert extension is not None
    assert set(extension.tools) == {"skill"}
    assert extension.tool_groups["planning_tools"] == ["skill"]
    assert extension.tool_groups["cli_skill_tools"] == ["skill"]

    output = await extension.tools["skill"](name="demo-skill")
    assert '<skill_content name="demo-skill">' in output
    assert "# Demo steps" in output
    assert "Skill directory:" in output
    assert "<file>references/guide.md</file>" in output


@pytest.mark.asyncio
async def test_skill_tool_short_circuits_when_already_active(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    project.mkdir()
    write_skill(project / ".agents" / "skills", "demo-skill", "Use the demo skill.", body="# Demo steps")

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)
    history = [Message("user", [TextBlock('<skill_content name="demo-skill">body</skill_content>')])]
    extension = build_skill_tool_extension(catalog, lambda: history)
    assert extension is not None

    output = await extension.tools["skill"](name="demo-skill")
    assert "already active" in output
    assert "# Demo steps" not in output


@pytest.mark.asyncio
async def test_skill_tool_unknown_name_lists_close_matches(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    project.mkdir()
    skills_root = project / ".agents" / "skills"
    for name in ("release-notes", "deep-research", "docx"):
        write_skill(skills_root, name, f"Use {name}.")

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)
    extension = build_skill_tool_extension(catalog, lambda: [])
    assert extension is not None

    with pytest.raises(ToolError, match=r"Skill not found: releas-note\..*`release-notes`"):
        await extension.tools["skill"](name="releas-note")

    with pytest.raises(ToolError, match=r"Skill not found: doc\..*`docx`"):
        await extension.tools["skill"](name="doc")

    with pytest.raises(ToolError, match=r"Skill not found: zzz$"):
        await extension.tools["skill"](name="zzz")


def test_close_skill_matches_ranks_prefix_before_fuzzy(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    project.mkdir()
    skills_root = project / ".agents" / "skills"
    for name in ("release-notes", "deep-research", "docx", "release-tag"):
        write_skill(skills_root, name, f"Use {name}.")

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)

    matches = close_skill_matches("release", catalog.skills.values())
    assert matches == ["release-notes", "release-tag"]

    matches = close_skill_matches("", catalog.skills.values())
    assert matches == []


def test_discover_skills_skips_missing_description_and_malformed_yaml(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    skills_root = project / ".agents" / "skills"
    missing = skills_root / "missing-description"
    malformed = skills_root / "malformed-skill"
    missing.mkdir(parents=True)
    malformed.mkdir(parents=True)
    (missing / "SKILL.md").write_text("---\nname: missing-description\n---\nbody\n", encoding="utf-8")
    (malformed / "SKILL.md").write_text(
        "---\nname: malformed-skill\ndescription: Use when: yaml breaks\n---\nbody\n",
        encoding="utf-8",
    )

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)

    assert catalog.skills == {}
    assert len(catalog.diagnostics) == 2
    assert all(diagnostic.severity == "error" for diagnostic in catalog.diagnostics)


def test_activation_content_wraps_body_and_lists_resources(tmp_path: Path) -> None:
    project = tmp_path / "project"
    user_home = tmp_path / "home"
    skill_dir = write_skill(project / ".agents" / "skills", "resource-skill", "Use resources.", body="# Steps")
    (skill_dir / "references").mkdir()
    (skill_dir / "references" / "guide.md").write_text("reference content", encoding="utf-8")
    (skill_dir / "scripts").mkdir()
    (skill_dir / "scripts" / "run.py").write_text("print('ok')", encoding="utf-8")

    catalog = discover_skills(project, user_home=user_home, bundled_root=None)
    content = catalog.activation_content("resource-skill")

    assert '<skill_content name="resource-skill">' in content
    assert "# Steps" in content
    assert "Skill directory:" in content
    assert "<file>references/guide.md</file>" in content
    assert "<file>scripts/run.py</file>" in content
    assert "name: resource-skill" not in content


def test_skill_parse_reuses_identical_content_and_sees_edits(tmp_path: Path) -> None:
    from kolega_code.cli.skills import _parse_skill_file

    skill_file = write_skill(tmp_path, "cached-skill") / "SKILL.md"
    first_metadata, first_body = _parse_skill_file(skill_file)
    second_metadata, second_body = _parse_skill_file(skill_file)

    assert second_metadata is first_metadata
    assert second_body == first_body

    skill_file.write_text("---\nname: cached-skill\ndescription: Edited.\n---\n\nEdited body.\n", encoding="utf-8")
    metadata, body = _parse_skill_file(skill_file)

    assert metadata["description"] == "Edited."
    assert body == "Edited body."


def test_activated_skill_names_scans_text_and_tool_results() -> None:
    history = [
        Message("user", [TextBlock('<skill_content name="one">body</skill_content>')]),
        Message("user", '<skill_content name="two">body</skill_content>'),
        Message(
            "user",
            [
                ToolResult(
                    tool_use_id="toolu_123",
                    content=[TextBlock('<skill_content name="three">body</skill_content>')],
                    name="skill",
                    is_error=False,
                )
            ],
        ),
    ]

    assert activated_skill_names(history) == {"one", "two", "three"}


# --- Skills for hosts, files on other filesystems, and the frontend-design rule ---


class RecordingFileSystem:
    """A stand-in for a host's sandbox filesystem: not this machine's disk."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    def write_bytes(self, path: str, content: bytes) -> None:
        self.files[path] = content


def _skill_with_script(root: Path, name: str = "frontend-design") -> Path:
    skill_dir = write_skill(root, name, "Use before building any user interface.")
    (skill_dir / "scripts").mkdir()
    (skill_dir / "scripts" / "roll.py").write_text("print('hands')\n", encoding="utf-8")
    return skill_dir


@pytest.mark.asyncio
async def test_skill_files_are_copied_outside_the_project_on_a_remote_filesystem(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from kolega_code.cli.skills import REMOTE_SKILLS_ROOT

    _skill_with_script(tmp_path / "skills")
    catalog = discover_skills(tmp_path / "project", user_home=tmp_path / "home", bundled_root=tmp_path / "skills")
    extension = build_skill_tool_extension(catalog, lambda: [])
    assert extension is not None
    filesystem = RecordingFileSystem()
    agent = SimpleNamespace(history=[], filesystem=filesystem)
    skill = extension.agent_tool_factories["skill"](agent)

    content = await skill("frontend-design")

    copied = f"{REMOTE_SKILLS_ROOT}/frontend-design/scripts/roll.py"
    assert filesystem.files == {copied: b"print('hands')\n"}
    assert f"Skill directory: {REMOTE_SKILLS_ROOT}/frontend-design\n" in content
    assert not any(path.endswith("SKILL.md") for path in filesystem.files)

    # A second activation (say, after the sandbox restarted) copies the files again.
    filesystem.files.clear()
    agent.history = [Message(role="user", content=[TextBlock(text=content)])]
    again = await skill("frontend-design")
    assert "already active" in again and f"{REMOTE_SKILLS_ROOT}/frontend-design" in again
    assert copied in filesystem.files


@pytest.mark.asyncio
async def test_skill_files_stay_in_place_on_the_local_disk(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from kolega_code.services.file_system import LocalFileSystem

    skill_dir = _skill_with_script(tmp_path / "skills")
    catalog = discover_skills(tmp_path / "project", user_home=tmp_path / "home", bundled_root=tmp_path / "skills")
    extension = build_skill_tool_extension(catalog, lambda: [])
    assert extension is not None
    agent = SimpleNamespace(history=[], filesystem=LocalFileSystem(tmp_path / "project"))

    content = await extension.agent_tool_factories["skill"](agent)("frontend-design")

    assert f"Skill directory: {skill_dir.resolve()}\n" in content
    assert not (tmp_path / "project" / ".kolega").exists()


def test_frontend_design_rule_appears_only_when_the_skill_is_available(tmp_path: Path) -> None:
    _skill_with_script(tmp_path / "with")
    write_skill(tmp_path / "without", "other-skill")

    with_skill = discover_skills(tmp_path / "p", user_home=tmp_path / "h", bundled_root=tmp_path / "with")
    without_skill = discover_skills(tmp_path / "p", user_home=tmp_path / "h", bundled_root=tmp_path / "without")

    rule = "activate the `frontend-design` skill and follow it"
    assert rule in with_skill.prompt_catalog()
    assert rule not in without_skill.prompt_catalog()


def test_skill_extensions_for_hosts_cover_every_mode_and_filter_by_name(tmp_path: Path) -> None:
    from kolega_code import skill_extensions

    _skill_with_script(tmp_path / "skills")
    write_skill(tmp_path / "skills", "docx")

    prompts, tools = skill_extensions(["frontend-design"], roots=[tmp_path / "skills"])

    assert len(prompts) == 1 and len(tools) == 1
    assert prompts[0].modes is None
    assert "`frontend-design`" in prompts[0].markdown
    assert "`docx`" not in prompts[0].markdown
    assert "/skill-name" not in prompts[0].markdown  # hosts have no slash commands
    assert skill_extensions(["missing"], roots=[tmp_path / "skills"]) == ([], [])


def test_cli_skill_prompt_keeps_cli_and_ask_modes(tmp_path: Path) -> None:
    from kolega_code.agent.prompt_provider import AgentMode

    write_skill(tmp_path / "skills", "demo")
    catalog = discover_skills(tmp_path / "p", user_home=tmp_path / "h", bundled_root=tmp_path / "skills")
    extension = build_skill_prompt_extension(catalog)
    assert extension is not None
    assert extension.modes == [AgentMode.CLI, AgentMode.ASK]
    assert "/skill-name" in extension.markdown
