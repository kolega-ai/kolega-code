# Kolega Code

**A terminal coding agent where the model writes its own multi-agent workflows.**

[![PyPI version](https://img.shields.io/pypi/v/kolega-code)](https://pypi.org/project/kolega-code/)
[![Python versions](https://img.shields.io/pypi/pyversions/kolega-code)](https://pypi.org/project/kolega-code/)
[![CI](https://github.com/kolega-ai/kolega-code/actions/workflows/ci.yml/badge.svg)](https://github.com/kolega-ai/kolega-code/actions/workflows/ci.yml)
[![Coverage](docs/src/assets/coverage.svg)](https://github.com/kolega-ai/kolega-code/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-kolega--ai.github.io-blue)](https://kolega-ai.github.io/kolega-code/)
[![Changelog](https://img.shields.io/badge/changelog-keep%20up-blue)](CHANGELOG.md)

Kolega Code is a local-first terminal coding agent. For work that is too broad
for one agent loop, its **Gigacode** engine has the model write a Python program
that orchestrates multiple sub-agents. The runtime then executes that program.

![Kolega Code in action](docs/src/assets/demo.gif)

## Gigacode: model-authored orchestration

For a repo-wide review, a migration, or a plan with independent workstreams, the
model writes an orchestration program instead of delegating workers one at a
time. The program can combine parallel phases, pipelines, adversarial
verification, judge panels, and synthesis gates to fit the task. The runtime
saves the script so it can be inspected and run again.

Claude Code uses the same model-authored approach for its dynamic workflows
(ultracode). Kolega Code provides an open, provider-agnostic implementation
whose runtime source is available in this repository.

The runtime journals each completed agent call to disk. Resume is content-keyed
rather than positional: when you use `resume_from_run_id`, calls with unchanged
semantic inputs replay from the journal at zero token cost. This still works if
the script was edited or reordered, and it works across sessions and process
restarts.

Read [how gigacode works](how-gigacode-works.md) for the architecture, or an
[unedited model-authored workflow](examples/parallel-code-review.py) with its
full provenance and execution record.

## How it works

The model investigates your repo, then writes a Python program against a small
runtime API (`agent`, `parallel`, `pipeline`, `phase`, `budget`). The runtime
enforces concurrency caps, an agent-count backstop, and token-budget accounting.
It dispatches typed sub-agents, including read-only investigators, coders, and
browser agents, whose activity streams into the TUI's sub-agent inspector.

As the run progresses, the runtime writes the script, per-call results,
transcripts, and final result to disk. An interrupted or budget-capped run keeps
its journal and can be resumed, with unchanged calls replaying free. The
mechanics, guarantees, and limitations are documented in
[how-gigacode-works.md](how-gigacode-works.md).

## The rest of the agent

Gigacode is off by default. Enable it with `/gigacode on`. For focused changes,
use Kolega Code as an ordinary terminal coding agent:

- **Plan/Build modes:** read-only Plan mode for investigation and a reviewable
  task list, Build mode to implement (`Shift+Tab` to switch). In Plan mode,
  workflow sub-agents are forced read-only too.
- **Repo tools:** read and search code, create files, apply precise edits, and
  inspect session changes/diffs.
- **Terminal execution:** run shell commands with streamed output and
  project-level permission controls.
- **Web search and browsing:** DuckDuckGo by default with no key; Firecrawl,
  Tavily, and SearXNG configurable; direct URL fetch; a Playwright-powered
  browser agent for interactive sites.
- **MCP servers:** connect `streamable_http`, `sse`, and `stdio` MCP servers
  (including OAuth-enabled HTTP servers) as permission-gated tools.
- **Interactive or scriptable:** Textual TUI with queued follow-ups, one-shot
  `kolega-code ask` with JSON output, session list/export/resume, `doctor`.
- **Editor integration:** drive the full agent from Zed or VS Code over the
  Agent Client Protocol — streamed responses, tool cards, diffs, permission
  prompts, plan/build approval, session restore, slash commands, and sub-agent
  transcripts ([docs](https://kolega-ai.github.io/kolega-code/editor-integration/)).
- **Extensibility:** agent skills, project prompt-template overrides
  ([docs](https://kolega-ai.github.io/kolega-code/configuration/prompt-overrides/)),
  lifecycle hooks, persistent project permission rules.
- **Local-first state:** sessions, settings, permissions, OAuth tokens, and
  API-key settings stay on your machine with restrictive permissions where
  applicable.

## Editor integration (ACP)

`kolega-code acp` serves the Agent Client Protocol, so Zed and VS Code can host
the full agent — including permissions, plan/build modes, and sub-agent
transcripts. Configure Zed with:

```json
{
  "agent_servers": {
    "Kolega Code": {
      "command": "/absolute/path/to/bin/kolega-code",
      "args": ["acp", "--permission-mode", "ask"]
    }
  }
}
```

Use an absolute binary path: a bare `kolega-code` resolves to whatever is on the
editor's `PATH`, so an installed release can shadow a dev checkout. Full setup
for Zed, VS Code, and other ACP clients is in the
[editor integration docs](https://kolega-ai.github.io/kolega-code/editor-integration/).

## Quick start

**1. Install** with the script:

```bash
curl -fsSL https://kolega.ai/code/install.sh | sh
```

Or with [uv](https://docs.astral.sh/uv/) (or `pip`):

```bash
uv tool install kolega-code
# or: pip install kolega-code
```

Kolega Code supports Python 3.11.5–3.14. uv uses its newest Python unless told
otherwise, so if that is 3.15 or newer add `--python 3.14` (`--python 3.12` on
Intel Macs). The install script picks a supported version for you.

Verify the install:

```bash
kolega-code --version
```

**2. Start a session** in your project:

```bash
kolega-code .
```

**3. Connect a model.** Complete the first-run wizard with ChatGPT sign-in or an
API key. Later, open Settings from the sidebar or with `/settings`. Use
`Shift+Tab` to switch between **Plan** and **Build** mode, or run `/gigacode on`
when a task is broad enough for fan-out.

Resume a previous conversation:

```bash
kolega-code . --resume            # latest session
kolega-code . --resume <id>       # a specific Resume ID from `sessions list`
```

## Two ways to use it

| Mode | Command | Best for |
| --- | --- | --- |
| **Interactive TUI** | `kolega-code .` | Day-to-day development, exploration, orchestration |
| **One-shot** | `kolega-code ask "…"` | Scripting, automation, quick questions, CI |

Helper commands for sessions and setup:

```bash
kolega-code ask "summarize this repository" --project .
kolega-code sessions list --project .
kolega-code doctor --project .
```

## Models and routing

Kolega Code can route models by role. You can use a strong long-context model
for the main loop, a faster model for utility calls, and a dedicated model for
extended thinking. Per-agent-role overrides are available for planning,
building, investigation, general, and browser agents. A Gigacode workflow can
also pin cheaper models to individual calls with `model_override`, allowing one
model to write the orchestration while cheaper models run its agents.

Supported model providers:

- Anthropic
- OpenAI API
- OpenAI via ChatGPT subscription sign-in
- Google
- Mistral AI (native API)
- Groq
- Together.ai
- Fireworks.ai
- xAI / Grok
- DashScope / Qwen
- OpenRouter (gateway to 250+ tool-capable models)
- Vercel AI Gateway (gateway to 250+ tool-capable models)
- Moonshot / Kimi
- MiniMax
- DeepSeek
- Z.AI / GLM Coding Plan
- Kimi Coding Plan
- Ollama Cloud
- Cloudflare Workers AI
- Amazon Bedrock (Claude, GPT, Nova and open-weight models through the Converse API; API key, AWS credentials, or `/login bedrock`)
- local Llama

With a paid **ChatGPT** plan (Plus, Pro, or Business), `/login chatgpt` runs
OpenAI models without a separate API key; tokens are stored locally (chmod `600`)
and refreshed automatically. See
[Sign in with ChatGPT](https://kolega-ai.github.io/kolega-code/configuration/sign-in-with-chatgpt/).

Web search backends include DuckDuckGo (the default, with no key), Firecrawl,
Tavily, and self-hosted SearXNG. Choose one in Settings or with
`KOLEGA_CODE_WEB_SEARCH_BACKEND`.
See [Providers & Models](https://kolega-ai.github.io/kolega-code/configuration/providers-and-models/)
for model IDs, role configuration, API-key variables, and thinking-effort options.

## Configuration

Set provider, model, and API keys from onboarding or the Settings editor, or via
environment variables and flags for non-interactive use:

```bash
export KOLEGA_CODE_PROVIDER=deepseek
export DEEPSEEK_API_KEY=...
kolega-code ask "summarize this repository" --project . --provider deepseek --model deepseek-v4-pro
```

API key variables only provide credentials. Pick a provider and model explicitly
or save them in Settings. Local session state lives under your platform's state
directory unless `KOLEGA_CODE_STATE_DIR` is set. See the
[Configuration docs](https://kolega-ai.github.io/kolega-code/configuration/settings-and-api-keys/)
for the full story.

For Mistral's own API, save a key under **Mistral AI** in Settings or export
`MISTRAL_API_KEY`, then select a model explicitly:

```bash
export MISTRAL_API_KEY=your-mistral-api-key
kolega-code . --provider mistral --model mistral-medium-3-5
```

The picker defaults to Mistral Medium 3.5 and includes Mistral Small 4
(`mistral-small-2603`), Mistral Large 4 (`mistral-large-4`), Mistral Large 3
(`mistral-large-2512`), Ministral 3 (3B/8B/14B), Codestral, and eligible native
aliases. Windows and capabilities mirror Mistral's authenticated model list; a
catalog entry does not guarantee access, because subscription tiers and
organization policies still apply. Aliases, especially `latest`, can change
their target and capabilities.

Medium 3.5, Small 4, Large 4, and Ministral 3 support image input; Codestral is
text-only. Medium 3.5, Small 4 and Large 4 expose `none` (default) or `high`
thinking, with same-provider reasoning replayed in Mistral's native format;
Large 3, Ministral 3 and Codestral expose no thinking control. Token counting is
a conservative local estimate with a safety margin, not an exact Mistral
tokenizer. The catalog's 32,768-token output reservation is Kolega's budgeting
policy, not a verified native maximum-output ceiling. Kolega Code runs the local
function-tool loop; Mistral-hosted server tools are not enabled. Native Mistral
keys and model IDs are separate from gateway credentials and routes.

Mistral publishes models between releases; `kolega-code models refresh --provider mistral`
caches the live list locally. It adds only models Kolega does not already ship
and never overrides a bundled spec.

## Requirements

- **Python 3.11.5+**
- An **API key**, ChatGPT sign-in, or local model for at least one supported model provider
- A terminal that supports a modern TUI (most do)

## Documentation

This repo includes the [Gigacode architecture document](how-gigacode-works.md)
and an [unedited model-authored example workflow](examples/parallel-code-review.py).

Full documentation lives at **[kolega-ai.github.io/kolega-code](https://kolega-ai.github.io/kolega-code/)**:

- [Gigacode user guide](https://kolega-ai.github.io/kolega-code/gigacode/)
- [Quick Start](https://kolega-ai.github.io/kolega-code/getting-started/quick-start/)
- [CLI overview](https://kolega-ai.github.io/kolega-code/cli/overview/)
- [How it works & concepts](https://kolega-ai.github.io/kolega-code/concepts/how-it-works/)
- [Configuration](https://kolega-ai.github.io/kolega-code/configuration/settings-and-api-keys/)

## Project resources

- [Documentation](https://kolega-ai.github.io/kolega-code/)
- [Releases](https://github.com/kolega-ai/kolega-code/releases)
- [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [Issue tracker](https://github.com/kolega-ai/kolega-code/issues)
- [Discord community](https://discord.gg/kaS8PKKp4)

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup,
running the test suite, and building the docs site. Please report security issues
privately per [SECURITY.md](SECURITY.md).

## Join the community

Building something with Kolega Code, hit a rough edge, or want to shape where
Gigacode goes next? Come talk to us.

[![Join our Discord](https://img.shields.io/badge/Discord-join%20the%20community-5865F2?logo=discord&logoColor=white)](https://discord.gg/kaS8PKKp4)

**→ [Join the Kolega Code Discord](https://discord.gg/kaS8PKKp4)** — share workflows,
get help, and hear about releases first.
