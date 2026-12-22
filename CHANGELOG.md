# Changelog

All notable changes to Kolega Code are documented here.

This project uses GitHub Releases for detailed generated release notes. This file provides a concise, human-maintained summary of user-visible changes.

## Unreleased

## 0.65.0 - 2026-12-22

### Added

- **Inline image previews in Ghostty and Kitty.** Image attachments and
  image-producing tool results (such as `read_image` and browser screenshots)
  render as real thumbnails in Ghostty and Kitty 0.28+ using Kitty Unicode
  placeholder cells, with capability detection, a click-to-expand preview, and
  the compact ASCII thumbnail fallback on other terminals. Previews stay off
  inside tmux and screen unless forced; set `KOLEGA_CODE_TERMINAL_IMAGES=0` or
  `KOLEGA_CODE_TERMINAL_IMAGES=1` to disable or force them.

### Changed

- **Faster long-session usage accounting.** Usage refreshes fold session events
  incrementally and aggregate coverage in one pass instead of rescanning the
  journal, so long sessions refresh with less work.
- **Faster workspace scans and LSP handling.** Workspace scans skip per-entry
  path and matcher work for match-all globs, and the LSP client drains framed
  messages in linear time instead of rescanning its buffer.

### Security

- Updated `docutils` to 0.23.1 and the optional `[tinker]` extra's
  `transformers` dependency to 5.25.0 to address their advisories.

## 0.64.2 - 2026-12-18

### Changed

- **Faster long-session usage accounting.** Session usage is derived in fewer
  passes over a session's events, cutting work when long sessions are loaded or
  refreshed.
- **Faster `@` file mentions.** File search rejects impossible matches early
  with a character mask instead of running the full subsequence match.

### Fixed

- **LLM connections are released when a session or run ends.** Providers and
  `LLMClient` now close their vendor client (`await client.aclose()`, or
  `async with LLMClient(...) as client:`), and `BaseAgent.cleanup()` closes the
  agent's client, so pooled connections no longer linger until garbage
  collection. Task workers that run each job on a new event loop no longer log
  `Task exception was never retrieved ... RuntimeError: Event loop is closed`
  when an OpenAI-, DeepSeek- or Anthropic-backed provider is collected on a later
  loop (#1349). The hook-prompt, terminal security, `web_fetch` and
  connection-test helpers now close the client they build for each call, and a
  workflow sub-agent is cleaned up when its dispatch ends. Library callers that
  build an `LLMClient` themselves should `await client.aclose()` before the event
  loop that used it ends.

### Security

- Updated the documentation site's `semver` dependency to 7.8.6 to close a ReDoS
  advisory.

## 0.64.1 - 2026-12-14

### Changed

- **Tinker catalog refresh.** Updated Tinker model pricing and metadata against
  the 2026-12-10 snapshot.
- **Smoother edits on large files.** Transcript previews for file edits are now
  built off the TUI event loop, so rewriting a large file no longer freezes the
  interface while the diff is computed.

### Fixed

- **Browser agent in hosted sandboxes.** The Browserless browser runs outside the
  sandbox, so `localhost` URLs now go to the sandbox's public address for the
  same port instead of failing. The browser agent's prompt says where its
  browser runs (local, or remote with or without that translation), and a
  browser sub-agent stops navigating after 6 failed page loads in one task
  instead of trying other addresses.

## 0.64.0 - 2026-12-09

### Changed

- **Faster Python eval output.** Large multiline prints are processed without
  repeatedly copying the remaining output.
- **Ollama Cloud catalog.** Added Ergo and GLM-5.4 and refreshed model metadata.

### Fixed

- **Eval in hosted sandboxes.** Persistent Python and JavaScript kernels now
  run in the same workspace as `exec_command` and can call the agent's file
  and terminal tools through the usual permissions. The sandbox must already
  have the requested runtime; eval never falls back to the host. Stopping or
  timing out a cell discards that kernel's state. Local eval is unchanged.

## 0.63.0 - 2026-12-08

### Added

- **Screenshot files from the browser agent.** `browser_take_screenshot` takes an
  optional `filename` (project-relative or absolute, with `~` and
  `$KOLEGA_SCRATCHPAD` expansion) and saves the capture through the agent's
  filesystem, local or sandbox, in addition to returning it, reporting the saved
  path. The extension must match `image_type`, and `ask` mode prompts for edit
  permission only when a filename is given, with path-scoped allow rules. The
  browser agent is now also dispatched for user-requested screenshots and
  skill-requested reviews such as `frontend-design`'s, and is told to save under
  `/tmp`: the dispatching agent sees only its text report, and can open the
  saved file with `read_image`.

### Fixed

- **Duplicate write announcements.** DeepSeek and other Responses-API providers
  announced each long-content write twice under different ids, leaving a tool
  card that never completed; each call is now announced once on every provider.
- **Large binary files in sandboxes.** Sandbox reads and writes use the sandbox
  files API instead of piping base64 through the shell, so full-page screenshots
  and other binary writes no longer fail past the ~128 KiB command-line limit.

## 0.62.0 - 2026-12-08

### Added

- **`frontend-design` skill.** Design guidance for building interfaces now ships
  as a bundled Agent Skill (kolega-skills v0.4.0) that the coder loads before
  any UI work: a rolled visual direction (`scripts/roll.py` deals the colour
  strategy, hue, type class, hero and more, so builds stop converging on one
  look), OKLCH colour recipes, type, composition, pictures, plain copy, a
  fresh-eyes design review and a `DESIGN.md` record. When the skill is in the
  catalog, the catalog prompt requires activating it before building or
  restyling a user interface.
- **`generate_image` (hosted modes).** Makes pictures with OpenAI's GPT Image
  models and saves them into the project: transparent backgrounds, low, medium
  and high quality, reference images for a consistent set, and a preview for
  models that can see. Like `build_frontend`, the CLI and `ask` modes exclude
  it, and it appears only when an OpenAI key is configured. Each picture is
  reported to the host's usage recorder as a `kind: "image"` record with its
  estimated cost.
- **`skill_extensions()` for hosts.** Hosts that build their own agents can
  offer bundled skills, or skills from given folders, limited by name, with the
  catalog prompt in every mode.

### Changed

- **Skills in sandboxes.** When an agent works on a filesystem other than the
  local disk, activating a skill copies its files to `/tmp/kolega-skills/<name>`
  so its scripts run where the agent's shell does; the copy is outside the
  project and is never committed.
- The interactive coder prompt no longer carries the always-on frontend
  guidance section (about 4,400 words); the `frontend-design` skill replaces
  it.
- **OpenRouter catalog.** Refreshed against OpenRouter's live catalog (19 models
  added, 17 removed; 294 total).
- **Lower overhead in long sessions and large payloads.** Session journal reads
  fold only newly appended events instead of re-folding from the start,
  streamed `eval` cell output accumulates in chunks instead of copying on every
  write, and Chrome browser-extension payload validation skips per-character
  Python scans.

## 0.61.0 - 2026-12-07

### Added

- **Amazon Bedrock provider (`bedrock`).** Claude, OpenAI GPT, Amazon Nova and
  Ergo 1.0 and the open-weight families on Bedrock through its Converse API,
  with tool calling, streaming, prompt caching and thinking replay, and no AWS
  SDK dependency. The catalog is generated from AWS's published API
  compatibility table (84 models, 19 featured; serverless models only, never
  Bedrock Marketplace); each model's limits come from its own model card and
  nothing is borrowed from a sibling. A region is required (`AWS_REGION`).
  Credentials resolve per request in this order: a Bedrock API key
  (`AWS_BEARER_TOKEN_BEDROCK`), `/login bedrock` (IAM Identity Center
  device-code sign-in, exchanged for short-lived SigV4-signed role credentials),
  AWS access keys from the environment, or a static `~/.aws/credentials`
  profile. Settings → Providers gains an AWS region field and a "Sign in with
  AWS" button; the Cloudflare account-ID field and these share one editor.
  Sign-in shows the verification URL and code together, offers a dialog to pick
  the account and role when IAM Identity Center grants more than one, and names
  the region to use when the access portal is in a different one. Cache
  breakpoints are sent only on the fields each model accepts, and a request
  rejected for one is retried once without them.
  `kolega-code models refresh --provider bedrock` is keyless. Pricing shows as
  unverified: Bedrock rates are regional and billed through AWS Marketplace.

### Changed

- **MiniMax catalog.** The M2 generation (`MiniMax-M2.7`, `M2.5`, `M2.1`, `M2`
  and their `-highspeed` variants) has been retired by MiniMax — every id now
  answers 404 even though `/v1/models` still lists it — so it is no longer
  catalogued. `MiniMax-M3.1-Flash` (the default) and `MiniMax-M3` remain.
- **Cloudflare Workers AI catalog.** Cloudflare retired GLM-5.3 Flash,
  GLM-5.2, Kimi K2.7 Code and K2.6, DeepSeek V4 Pro and Nemotron 3 120B A12B
  on 2026-11-20 (every id now answers HTTP 410), so they are no longer
  catalogued. `@cf/thinkingmachines/inkling-2-small` (1M context, vision, tool
  calling, effort `none` through `max`) is added as the first curated Inkling
  model.
- **Mistral Large 4 always reasons.** Mistral removed its `none` reasoning
  level, so `mistral-large-4` and `mistral-large-4-0` now offer `low`,
  `medium` and `high` (default `high`) instead of failing every request that
  sent the old default. `mistral-large-latest`, which Mistral now resolves to
  Large 4, picks up the same ladder along with Large 4's 1M window and pricing.
- **Less layout work in long sessions.** The status dashboard updates only the
  cards whose content changed instead of forcing a full-screen layout pass over
  the transcript on every refresh, and a collapsed tool or thinking row mounts
  4 widgets instead of 7.

### Fixed

- Turn completion no longer re-reads and re-parses the entire session journal on
  every turn end. `SessionRecorder.finish_turn` now appends directly on the
  first attempt, and genuine retries read incrementally from the parsed-prefix
  cache unless a torn tail requires full repair.
- A session no longer gets stuck after a network outage. When a connection failure
  had used up its retries, or a turn was cancelled during the retry backoff, every
  later prompt in that session failed instantly with "timed out while processing
  this request" until the app was restarted: the retry budget and attempt count
  from the failed turn were never cleared. Each turn now starts with a fresh retry
  budget.
- **`~` in file tool paths.** `read`, `write`, `edit` and the other built-in
  file tools expand a leading `~` or `~/` to the home directory, so
  `~/.config/app/settings.json` no longer fails with "File not found". The
  expansion applies only on a local filesystem, so a sandbox never sees the
  host's home directory; `~user` and `~notes.txt` are left as written.
- **Stall reports keep the main thread.** The stack dump written when the
  interface stalls now leads with the main thread and is never truncated there.
  Once the thread pool was busy, the main thread's stack was dropped, which hid
  the cause of the stall.
- Bedrock API keys (`ABSK…`) are redacted from exports, logs and tool output.
- No test can open a real browser anymore: the suite refuses `webbrowser.open`
  and fails the offending test. Two AWS sign-in tests had been opening the
  verification URL on the machine running the tests.
- Live Tinker and ChatGPT tests skip with a clear reason, instead of failing,
  when the optional `[tinker]` extra is not installed or the stored ChatGPT
  sign-in can no longer refresh.

### Security

- Updated `filelock` to 4.3.0 to address ReadWriteLock and SoftFileLock
  advisories (CVE-2026-144349 / GHSA-jcf5-mpj4-xfg8, CVE-2026-144350 /
  GHSA-gvhc-qmqx-22pq and CVE-2026-144351 / GHSA-69rv-9gxw-r2jh).
- Updated `lxml-html-clean` to 0.4.7 to address HTML Cleaner XSS advisories
  (CVE-2026-141555 / GHSA-vfhw-gfwp-vxfj and CVE-2026-141556 /
  GHSA-5gvf-7wqf-r4cv).

## 0.60.0 - 2026-12-02

### Changed

- **Large images are downscaled before they are sent, on every provider.** A
  picture over the request budget (10 MiB once encoded) goes to the model as a
  downscaled copy instead of the original, as Anthropic already did, and each
  provider's pixel limits are honored too (Anthropic 8,000 px; DeepSeek 8,192 px,
  or 4,096 px from the 15th image on). Session history keeps the original. On
  DeepSeek, two large phone photos used to push every later request over the
  provider's 48 MiB limit. Clipboard and data-URI pastes over 20 MB are now
  declined with a hint, the same limit `read_image`, `@mention` and
  `/attach <path>` already applied.

- **Command displays render faster.** Terminal command titles skip needless
  shell parsing, token sanitizing and environment re-scanning; a long plain
  command drops from about 10 ms to 1.5 ms with identical output.

- **OpenRouter model catalog refreshed** (2026-12-01): 292 tool-capable models,
  21 featured. `google/gemini-3.8-flash` and `google/gemini-4-neon` are now
  featured; `google/gemini-4-carbon` and `xiaomi/mimo-v2.6-flash` are not
  (7 models added, 12 removed in total).

### Fixed

- **Large pictures no longer freeze the interface.** An image read by a tool
  was decoded twice on the UI thread and again on every transcript restore; it
  is now rendered once off the UI thread and memoized. Downscaling prices a
  small probe instead of a discarded full-size encode, and 48 MP phone photos
  are downscaled instead of being silently replaced by a placeholder.

- **A provider's "request too large" response (HTTP 413) now reads as a clear
  error** instead of echoing the gateway's HTML page.

## 0.59.0 - 2026-11-29

### Added

- **Token-level RL trace capture for OpenAI-compatible endpoints.** Extensions
  returning `llm_trace_sink` and `LLMClient(..., trace_sink=...)` callers now
  capture structured `TokenTraceRecord` trajectories (prompt/sampled token IDs,
  logprobs, stop reasons, and cache hits) on `openai_chat` custom endpoints and
  the built-in `llama` provider, with `trace_logprobs` and `trace_extra_body`
  overrides for vLLM and SGLang backends.

### Changed

- **Shared `TokenTraceRecord` base and `llama` defaults.** Exported
  `TokenTraceRecord` from `kolega_code` (with `TinkerTraceRecord` as a
  subclass), enabled automatic reasoning replay for uncatalogued `llama`
  models, and defaulted `llama` API keys to `"local"` when omitted.

## 0.58.0 - 2026-11-27

### Added

- **Vercel AI Gateway provider.** Added the built-in `vercel_ai_gateway`
  provider (`https://ai-gateway.vercel.sh/v1`) with `VERCEL_API_KEY` (or
  `AI_GATEWAY_API_KEY`) authentication, automatic gateway prompt caching,
  reported `usage.cost` accounting, `kolega-code models refresh --provider
  vercel_ai_gateway` support, optional provider routing overrides, and
  actionable free-tier billing errors.

### Changed

- **Broader tool parameter aliases.** Normalized additional common model
  parameter variants (`exec_command` `code`, `eval` `cmd`, `read`
  `start_line`, `edit` `path`, `apply_patch` `patch`, and ignored `web_fetch`
  `max_results`) to match observed model tool calls without breaking canonical
  schemas.

### Fixed

- **Native Tinker reasoning replay.** Preserved `ThinkingBlock` reasoning
  across multi-turn tool-call histories on the `tinker` provider by routing
  history adaptation through the model's `reasoning_content` spec instead of
  dropping prior thinking.

## 0.57.1 - 2026-11-26

### Changed

- **Faster Hashline reads and TUI turn shutdown.** Memoized Hashline
  line-hash digests for repeated reads, and released inline turn callers
  promptly on completion so TUI shutdown no longer stalls on a forced drain
  timeout.

### Fixed

- **`usage_recorder` without Langfuse.** `InstrumentedLLMClient` and
  `AgentContext.create_llm_client()` now forward usage records to
  `usage_recorder` for both `generate()` and `stream()` calls even when
  `langfuse_client` is `None`.

## 0.57.0 - 2026-11-26

### Added

- **Visual `/context` inspector.** Running `/context` in the TUI opens an
  interactive modal showing a proportional grid and categorized token
  breakdown across the system prompt, tools, MCP servers, skills, memory,
  conversation turns, reasoning, images, and remaining space before
  auto-compaction, with shortcuts to refresh, copy the report, or trigger
  `/compress`.
- **Live context-usage reminders.** Agents now receive concise,
  user-invisible context-window utilization reminders after tool-call rounds
  so they can pace long runs before auto-compaction. Enabled by default and
  configurable in **Settings**, via `--context-usage-reminders on|off`, or via
  `KOLEGA_CODE_CONTEXT_USAGE_REMINDERS`.
- **`/restart` command.** Added `/restart` in the TUI to cleanly save state
  and relaunch into the same session.

### Changed

- **Tinker catalog refresh.** Added the free 64K
  `thinkingmachines/Inkling-2-Mini:peft:65536:free` entry and enabled vision
  support on `zai-org/GLM-5.3-Flash:peft:262144`,
  `deepseek-ai/DeepSeek-V4.1-Flash:peft:262144`, and
  `deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144`.
- **Faster CLI startup.** Deferred `difflib` and tool-backend imports until
  first use, speeding up `--help`, `--version`, and session listing.

### Fixed

- **Safe `/update` restarts and surfaced compaction errors.** `/update` now
  saves and exits the TUI, runs the upgrade in the terminal, and relaunches
  into the same session. `kolega-code update` and the installer preserve a
  compatible `uv` tool Python interpreter instead of replacing it under live
  sessions, warn when other sessions are active, pre-compile parameterized
  prompt templates, and surface automatic compaction failures in the TUI
  transcript instead of dropping them silently.
- **Git < 2.31 compatibility for project memory and worktrees.** Removed the
  unsupported `--path-format=absolute` flag when resolving repository roots so
  older Git installations no longer create stray directories in the working
  tree.

## 0.56.0 - 2026-11-25

### Added

- **Scoped MCP server management.** New `kolega-code mcp` commands and a
  `/mcp` panel in the TUI manage MCP servers end to end: `add` from a URL,
  a command line, or a pasted `mcpServers` JSON block (`add-json`); `list`,
  `get` and `verify`; `enable`/`disable`; and `import` from other clients'
  configuration. Servers live in three scopes — `user` (all your projects),
  `local` (this project only) or `project` (a shared `.mcp.json` committed
  with the repository). Project definitions wait for explicit trust before
  they load, the highest-precedence scope wins when a name is defined in
  more than one, and project enable/disable choices are recorded privately
  instead of editing the shared file.

### Changed

- **Faster session listings.** Summarizing a session journal no longer
  parses and validates every event. The session list and usage refreshes
  reuse a cached summary while the journal is unchanged, making repeat
  listings of long histories much faster.
- **Faster Anthropic streaming.** Tool-call argument JSON is no longer
  copied once per streamed fragment, removing quadratic work on large tool
  calls.
- **OpenRouter catalog refresh.** Dropped the retired `moonshotai/kimi-k2`,
  `moonshotai/kimi-k2-thinking` and `xiaomi/mimo-v2.5-pro` routes; other
  entries changed only with the routine metadata refresh.

## 0.55.0 - 2026-11-23

### Added

- **New model support.** Z.AI **GLM-5.4** (`glm-5.4`) on the native `zai`
  provider — 1,048,576-token context window, 131,072 output tokens, image
  input, function tools, and `low`/`high`/`max` thinking effort (default
  `max`). Thinking Machines **Inkling 2 Mini** on `thinking_machines`
  (`thinkingmachines/Inkling-2-Mini`), `openrouter`
  (`thinkingmachines/inkling-2-mini`), and the native `tinker` provider
  (including its `:peft:262144` variant) — a 1,048,576-token context window on
  every route, with image input on `thinking_machines` and `openrouter` and
  text with tool calls on `tinker`. Existing provider defaults are unchanged.
- Ollama Cloud **`hy4`** — 1,048,576-token context window, image input, and
  `low`/`medium`/`high` thinking effort (default `medium`).

### Changed

- **Refreshed OpenRouter and Tinker catalogs.** OpenRouter added the GPT-6.2
  Sol, Sol Pro, Astra and Astra Pro routes, Gemini 4 Neon, Inkling 2 Mini and
  DaisyRose 27B, and dropped five routes OpenRouter no longer lists; Tinker
  added its two native Inkling 2 Mini variants. Provider defaults and
  first-choice picker fallbacks are unchanged.
- **Optional `[tinker]` extra.** Upgraded to `tinker` 0.38.0,
  `tinker-cookbook` 0.6.0 and `tml-renderers` 0.4.0. Native Tinker context
  windows are now budgeted from the model's sampling limit rather than its
  training window, and the `none` thinking-effort option passes the minimum
  effort to native Tinker renderers that accept an effort setting instead of
  leaving it unset.
- **CLI startup.** `kolega-code --version`, `--help` and other one-shot
  commands no longer import Pillow, PyYAML or pathspec until a file is
  actually parsed, saving roughly 50–60 ms per launch.
- **TUI performance.** Usage refreshes parse only the bytes appended to the
  session journal since the last read instead of re-reading and decoding the
  whole log, about 5× faster on long sessions, and `@` mention completions
  reuse per-path ranking work across keystrokes.

### Fixed

- ACP sessions no longer fail at shutdown with
  `RuntimeError: mssage queue already closed` when a late session update, such
  as a background sub-agent's final status, arrives while the connection is
  closing. `agent-client-protocol` is upgraded to 0.12.1, which removes the
  close race.

## 0.54.0 - 2026-11-19

### Added

- **New model support.** Google **Gemini 4 Carbon** (`gemini-4-carbon`) and
  **Gemini 4 Neon** (`gemini-4-neon`) on the native `google` provider — 1M-token
  unified context window, 64K output, multimodal vision input, and
  `low`/`medium`/`high` (Carbon, default `medium`) or
  `low`/`medium`/`high`/`xhigh` (Neon, default `high`) thinking effort, without
  altering existing provider defaults.
- **"Don't show again" on startup discovery tips.** The startup discovery tips
  modal now includes a **Don't show again** action that closes the modal and
  disables **Discovery tips** in **Settings → Appearance** (where they can be
  re-enabled later).

### Changed

- **Refreshed provider catalogs.** Updated the Ollama Cloud catalog with
  `inkling-2-small` (1M context, vision, thinking ladder) and refreshed the
  Tinker catalog to drop three retired models while keeping defaults unchanged.
- **TUI performance.** Applied the saved theme before the first screen composes;
  bounded the bidirectional chat history window and per-prepend work; deferred
  tool result bodies until disclosed; cached completed Markdown reply layouts
  for repaint; bounded multiline command preview wrapping; and cut redundant
  refreshes across sub-agent trajectories, sidebar logs/usage, `@` mention
  completions, Memory controls, Changes views, and peer-name lookups.
- **CLI, streaming, tools, and replay performance.** `kolega-code --version`
  now prints immediately without an HTTP check; assistant responses stream the
  first nonempty delta immediately; sub-agent stream chunks accumulate in parts;
  `@file` attachment reads, `multi_edit`, file reads, and hashline processing
  avoid unnecessary work; and shared web replays resolve without rebuilding full
  history while retaining live turn controls.

### Fixed

- Kept TUI transcript navigation and scrollbar movement continuous across
  history windows, hid the **Jump to latest** prompt once scrolled back to the
  tail, honored manual scrolling over pending live anchors, and preserved
  scroll position when expanding older history.
- Skipped disclosure title refreshes before widget mount to prevent startup
  race errors.
- Reaped killed language-server child processes before closing their transport.

## 0.53.0 - 2026-11-18

### Added

- **New model support.** OpenAI **GPT-6.2 Sol** (`gpt-6.2-sol`) and
  **GPT-6.2 Astra** (`gpt-6.2-astra`) on both the `openai` (API-key) and
  `openai_chatgpt` (ChatGPT subscription) providers — 1.05M-token context window
  / 128K output on `openai` (500K / 400K default windows with 872K maximum
  override on `openai_chatgpt`), multimodal vision input, hosted web search,
  `codex_apply_patch`, and `low`/`medium`/`high`/`xhigh`/`max` reasoning effort
  (default `medium`), without altering existing provider defaults.

## 0.52.1 - 2026-11-17

### Changed

- Refreshed the OpenRouter catalog with current model availability, rankings,
  pricing and token limits; the default model is unchanged.
- Reused tool-handler signatures across registry rebuilds, reducing the
  overhead of preparing tools for each turn.

### Fixed

- Prevented stalled language servers from hanging edits after files were
  already changed. Automatic diagnostics now have a shared time budget, and
  language-server writes and shutdown no longer wait indefinitely.
- Kept `/bug` responsive while preparing reports in the background, with one
  session-journal snapshot and streamed, credential-redacted ZIP assembly for
  long conversations.
- Avoided repeated full-journal scans during ordinary tool recovery, keeping
  long sessions responsive without delaying event delivery behind history parsing.

## 0.52.0 - 2026-11-16

### Added

- **New model support.** Alibaba **Qwen 4 Max** (`qwen4-max` on DashScope,
  `qwen/qwen4-max` on OpenRouter) — 1M-token context window, 393K output,
  multimodal vision input, and `none`/`low`/`medium`/`high`/`xhigh`/`max`
  thinking effort (`none`/`low`/`high`/`xhigh` on OpenRouter, default `high`).

### Changed

- **Refreshed OpenRouter catalog.** Updated to this week's rankings (297
  tool-capable models, 21 featured) and current pricing and capability
  metadata.
- **Performance.** Secret redaction now pre-screens detectors by a required
  literal before running regular expressions, speeding up redaction of large
  tool outputs and transcripts with identical findings.

## 0.51.0 - 2026-11-15

### Added

- **New model support.** Google **Gemini 4 Hydrogen** (`gemini-4-hydrogen`) on
  the native Google provider — unified 1M-token context window, 64K output,
  multimodal vision input, and `low`/`medium`/`high`/`xhigh` thinking effort
  (default `high`).
- **Shared session presentation & ACP lifecycle events.** Sub-agent dispatch
  and replay linking, task-list updates, token and cost usage accounting,
  background delivery results, queued-input state, goal lifecycle state, and
  plan-approval control requests now emit shared session presentation events
  across frontends.

### Changed

- **Larger ChatGPT subscription context windows.** `gpt-6.1-sol` now uses a
  500K-token default context window, and ChatGPT subscription models accept
  `--context-window-tokens` overrides up to their 872K-token ceiling.
- **Refreshed Ollama Cloud catalog.** Added `kimi-k3.1-pro` (1M context,
  vision, thinking ladder) and removed retired models (`minimax-m2.7`,
  `mistral-large-3:675b`, `nemotron-3-nano:30b`).
- **Performance.** Google streaming and gateway reply assembly now accumulate
  text in parts (linear time instead of quadratic string copying), web session
  streams stop promptly when their viewer disconnects, terminal replay caps
  logical lines per segment rather than per character, bright ANSI colours in
  the TUI use Textual's native naming, and CLI startup defers `httpx` imports
  until a request needs a client.

### Fixed

- Retried TUI scrollback expansion compensation when layout lags so scrolling
  to the top no longer stalls partway through long session histories.
- Settled request producers before usage shutdown and preserved string message
  content in ATIF session exports.

### Security

- Updated `soupsieve` to 4.1 to address CSS selector denial-of-service
  advisories (CVE-2026-126190 / GHSA-mmhr-3c5m-f64f and CVE-2026-126192 /
  GHSA-4j63-6c4x-wfg4), raising the minimum supported Python version to
  3.11.5.
- Updated `opentelemetry-api` to 1.45.2 (with its lockstep SDK/exporter
  packages) to address a traceparent header ReDoS advisory (CVE-2026-126360 /
  GHSA-mf5v-w3w3-f6cg).

## 0.50.0 - 2026-11-10

### Added

- **New model support.** Anthropic **Claude Fable 5.2** (`claude-fable-5-2`) —
  1M context, 128K output, adaptive thinking with the full
  `low`/`medium`/`high`/`xhigh`/`max` effort ladder (default `high`), and the
  Fable line's first fast-tier pricing.
- **User images are recorded and replayed.** Images sent in a session are kept
  with the conversation and replayed in the browser session player and in ACP
  hosts' history without duplicated entries. Image-only prompts (an attached
  screenshot with no accompanying text) are now accepted, and sharing a session
  discloses that embedded image pixels are included.

### Changed

- Streamed text is now handled in linear time end to end: providers on the
  Responses API no longer re-copy the accumulated answer for every received
  delta, and session replay no longer rebuilds streamed assistant and tool text
  quadratically. Long answers, extended reasoning and large streamed tool
  outputs no longer slow the provider read loop, the web session player, or
  ACP session loads.
- Exported events and `ask --json` payloads detect environment secrets once
  per payload instead of once per string, so exporting large sessions is much
  faster while producing identical redaction.
- The bundled OpenRouter catalog is refreshed to this week's rankings (294
  tool-capable models); the default route is unchanged.
- The managed Python eval kernel bundle refreshes transitive pins (fonttools
  4.68.0, python-dateutil 4.0.0); direct pins are unchanged.

## 0.49.0 - 2026-11-07

### Added

- **Inkling 2 Small.** The `thinking_machines` provider (Tinker's
  Anthropic-compatible endpoint) gains the `thinkingmachines/Inkling-2-Small`
  route: natively multimodal (text + image), with 256K-token context and
  reasoning on by default. The thinking effort picker offers `none`, `low`,
  `medium`, `high`, `xhigh` and `max`, and pricing follows the published
  serverless rates.

### Changed

- The catalogued context window for Inkling and Inkling Small is now 256K
  tokens, matching the published Tinker serverless routes (previously listed
  as 1M).

### Fixed

- Project memory can be enabled when Kolega Code is launched from your home
  directory, or any folder that contains its state directory. Memory showed
  "Backend unavailable" there and refused to turn on. A failed memory change in
  Settings also no longer reports that previous settings could not be restored
  when nothing had been changed.

## 0.48.0 - 2026-11-06

### Added

- **Refuseless provider.** The built-in `refuseless` provider
  (`REFUSELESS_API_KEY`, or a key saved in Settings) serves five routes —
  GLM-5.3 Abliterated, GLM-5.3 Flash Abliterated, DeepSeek V4.1 Flash
  Abliterated, DeepSeek V4.1 Flash Fast and MiniMax M3.1 Flash — with each
  route's window, output limit, thinking-effort ladder and per-million pricing in
  the shared catalog. Selecting it defaults to GLM-5.3 Abliterated; saving a key
  alone does not change your provider or any existing defaults. Prepaid-credit
  exhaustion surfaces as a billing error, including mid-answer, instead of a
  silently truncated reply.
- Gateway voice notes can transcribe through OpenAI (`gpt-transcribe`, reusing
  your OpenAI key) as well as Groq, selectable under **Tools → Voice
  transcription**.
- Editor sessions over ACP accept image prompts, so a host can send screenshots
  and diagrams with a message.
- ACP sessions track durable usage accounting: a request's lifetime inference
  survives cancellation, late usage evidence and resume, and costs resolve from
  reported charges, overrides or bundled catalogue prices without network calls.

### Changed

- The install script now lives at `https://kolega.ai/code/install.sh`, which
  always serves the current script from this repository:
  `curl -fsSL https://kolega.ai/code/install.sh | sh`.
- The managed Python eval kernel now always provisions CPython 3.14, independently
  of the CLI's Python version, with numpy 2.5.4 and matplotlib 3.11.2. Runtime
  upgrades use separate version/bundle directories, and failed builds leave
  previous environments unchanged instead of falling back to an arbitrary host
  interpreter. The first eval after upgrading may download the new runtime;
  manually installed eval packages must be reinstalled, while configured
  `eval_kernel_packages` migrate automatically. `eval_python_version` is
  deprecated and ignored; `eval_python_path` remains an explicit unbundled override.
- Automatic session titles no longer get reworded after every turn: the title
  generator keeps the current title unless you move the session on to a
  different task. The description still updates each turn.
- Turns wait less on terminal and file tracking: ordinary terminal output is no
  longer parsed character by character, a checkpoint records only the paths that
  changed instead of every dirty path, and a large checkout's startup copies
  finish in the background instead of holding up the first turn.
- Startup imports fewer optional SDKs: Tavily, Firecrawl, Beautiful Soup and the
  HTML extractor load only when a search or fetch needs them, and aiohttp only
  when an aiohttp error is mapped.
- Refreshed the OpenRouter and Ollama Cloud model catalogs.

### Fixed

- A title set with `/retitle <title>` is now pinned. The automatic refresh after
  each turn no longer replaces it, and the pin is saved with the session.
  `/retitle` with no title unpins it and generates a new title and description.
- Project-memory tools now accept `file_path` as an alias for `path`, and reject
  missing or unknown arguments with the tool's usage, instead of reporting an
  opaque storage failure. Unexpected memory failures name the error type, and
  the full error is kept in the local session log and diagnostics.
- The installer and `kolega-code update` now ask uv for a supported Python
  (3.11–3.14, or 3.11–3.12 on Intel Macs), downloading one when none is
  installed. Before, uv picked its newest interpreter: on Python 3.15 several
  dependencies have no wheels yet, so a fresh install failed building
  tiktoken from source. Intel Macs no longer get 3.13 or 3.14, whose
  onnxruntime wheels are missing or need macOS 13.
- A reasoning stream that carries the reasoning tail and the first answer text in
  the same delta no longer drops the start of the reply in the TUI; the stored
  message was already complete.
- The TUI no longer grows to tens of gigabytes in checkouts with many untracked
  files: checkpoint baselines now live in an on-disk spool capped at 10 GiB per
  session and paused when the volume has under 5 GiB free, files over 8 MB are
  compared by signature instead of read, and restored copies are verified by
  hash.
- Saving settings repeatedly in one session no longer drops fields an earlier
  save in that session had written.
- An incomplete Responses stream (OpenAI and ChatGPT) no longer starts the tool
  calls it reported before the response was validated, and the truncation is
  reported as an error instead of a clean turn ending.
- A goal loop now pauses after a failed turn instead of retrying the same
  failing turn.
- MCP tools with colliding names can no longer inherit each other's saved
  permission grants, and a server id that could be parsed as another server's
  grant now gets a process-local alias.
- Hook command processes are cleaned up when a turn is cancelled.
- ACP keeps protocol stdout to itself and retains lifecycle cleanup ownership on
  shutdown, so stray output or a failed close no longer corrupts an editor
  session or leaves tasks behind.
- Skill activation history is per agent, so a sub-agent no longer reuses another
  agent's activated skills.
- Session-journal tail recovery takes the same lock as journal writers, so
  opening a session while another process is appending no longer corrupts or
  duplicates its events.
- Shared replays show sub-agent lifecycle status and fold peer messages into the
  transcript.
- Rewinding no longer leaves a stale diff cache reporting the content just rolled
  back, the vision-override warning names the model that blocks the image, and
  `exec_command` accepts `cmd=` as an alias for `command`.
- The memory screen no longer queues worker renders for rows it is pruning.

### Security

- Live sharing now requires a token and validates Host and Origin headers for
  both HTTP and WebSocket requests. Loopback and LAN links work automatically;
  tunnel users must explicitly allow their public origin with
  `KOLEGA_CODE_SHARE_ALLOWED_ORIGINS` before launching Kolega Code.
- Updated transformers to 5.20.2 in the optional `tinker` extra, fixing a
  `save_pretrained` path traversal (CVE-2026-9856) and untrusted custom
  generation code being written to disk before consent (CVE-2026-80047). The
  pin was previously impossible because tinker-cookbook capped transformers
  below the fixed releases; tinker-cookbook 0.5.9 lifts that cap.
- Updated the dev-only virtualenv pin to 21.14.13, closing twelve 21.14.x
  activation, seed-wheel and launcher advisories that stayed an accepted risk
  while langfuse held packaging below 26. langfuse moves to 4.18.0, whose
  bundle includes that fix; Langfuse tracing now uses the v4
  `start_observation`/`propagate_attributes` API. Traces keep the same span
  names, generations, user, session and tags, but require Langfuse Cloud or a
  self-hosted Langfuse server that supports the v4 SDK.

## 0.47.1 - 2026-10-27

### Changed

- GPT-6.1 Terra sessions on the ChatGPT-subscription provider now use the
  backend's advertised 500,000-token window (372,000 input tokens after the 128K
  output reservation) instead of the GPT-6 family's conservative 400,000-token
  budget, so compression runs later on long sessions.

## 0.47.0 - 2026-10-27

### Added

- **GPT-6.1 Terra support.** OpenAI's mid-tier GPT-6.1 model (`gpt-6.1-terra`)
  is selectable on both the `openai` and `openai_chatgpt` providers. It keeps the
  generation's 1,050,000-token window with 128K output reserved on the API
  provider, supports image input and hosted web search, and exposes a
  `none`/`low`/`medium`/`high`/`xhigh`/`max` reasoning-effort ladder (`medium`
  by default); only `minimal` is unavailable.

## 0.46.0 - 2026-10-27

### Added

- **Kimi K3.1 Pro support.** Moonshot's October 2026 K3.1 release is selectable
  on both Kimi providers: `kimi-k3.1-pro` and `kimi-k3.1-pro-highspeed` on
  `moonshot`, and `k3.1-pro` / `k3.1-pro-highspeed` on the Kimi Coding Plan.
  All four always think and expose a `low`/`high`/`max` reasoning-effort ladder;
  the 1M window is catalogued directly where every eligible plan has it. The
  Coding Plan's `k3.1-pro` keeps a 256K budget because its 1M window is gated to
  Pro-and-above plans.
- **Cloudflare Workers AI support.** Select `cloudflare_workers_ai` with a
  Workers AI API token (`CLOUDFLARE_API_TOKEN` or Settings) and your account ID
  (`CLOUDFLARE_ACCOUNT_ID`, or the new Account ID field on Settings → Providers
  and in onboarding). The curated catalog covers tool-calling models with at
  least a 128K window, led by GLM-5.3 (the default) plus GLM-5.3 Flash,
  Kimi K2.7 Code, DeepSeek V4.1 Flash, GPT-OSS, and more, with Cloudflare's
  per-model reasoning-effort ladders. `kolega-code models refresh --provider
  cloudflare_workers_ai` discovers newer models from your account.
  `CLOUDFLARE_AI_GATEWAY_ID` optionally routes requests through an AI Gateway.
  Exhausted free allocations and Workers Paid-only models report a billing
  error instead of retrying.

### Changed

- Refreshed the OpenRouter, Ollama Cloud, and Tinker model catalogs from their
  live endpoints (2026-10-27 snapshots) with newly available models, removal of
  retired entries, updated limits and capabilities, and a refreshed OpenRouter
  featured ordering. OpenRouter also stopped advertising `temperature` for the
  Anthropic family, matching their adaptive thinking behavior. The Perplexity
  Agent catalog is unchanged because its live endpoint could not be read.
- Updated the documentation site's undici dependency to 8.12.3.

### Security

- Updated Brotli to 1.2.1, fixing an out-of-bounds write in the decoder
  (CVE-2026-111497, GHSA-9v8h-qqgm-4m35) reachable through compressed HTTP
  responses.
- Updated filelock to 4.2.4 for three `SoftFileLock`/`ReadWriteLock`
  advisories (Kolega Code uses neither class) and setuptools to 84.2.0
  (GHSA-xmj3-9gf7-h52w). The dev-only virtualenv pin moves to 21.14.5 so
  filelock 4 resolves; its remaining advisories stay an accepted risk until
  langfuse allows the fixed release.

## 0.45.1 - 2026-10-23

### Fixed

- Healthy pauses in model responses now show "Waiting for response…" instead
  of incorrectly reporting a connection issue. The waiting notice clears when
  activity resumes without overwriting newer activity such as "Thinking…".
- Retry notices distinguish actual response timeouts from other transient
  failures, with detailed errors retained in diagnostics.

### Security

- Updated OpenTelemetry's API to 1.45.1, fixing excessive CPU use when parsing
  malicious trace-state headers (CVE-2026-114603), and refreshed its companion
  packages.

## 0.45.0 - 2026-10-22

### Added

- **First-party MiniMax support.** Select `minimax` with `MINIMAX_API_KEY`
  or a key saved in Settings. Includes MiniMax M3.1 Flash (the default), M3,
  and the M2 family, with streaming, tool calling, usage reporting, image
  input on M3 models, and adjustable adaptive thinking on M3.1 Flash.
- **Mistral model refresh.** `kolega-code models refresh --provider mistral`
  caches Mistral's live, account-visible model list so models published after a
  release resolve without upgrading. The endpoint is authenticated, so the
  command uses `MISTRAL_API_KEY` or a key saved in Settings. A refresh only adds
  models Kolega does not already know and never overrides a bundled spec.

### Changed

- Reduced session-recording overhead during long turns by avoiding redundant
  journal reads while the process exclusively owns the session.
- Updated the documentation site's image-processing dependency, sharp, to 0.35.5.

### Fixed

- **Completed turns no longer leave the TUI stuck as busy on Python 3.12+.**
  Ordinary turns, background-agent continuations, and scheduled loops now
  release their timer and active-turn state correctly.
- **Stop no longer remains indefinitely on "Stopping…".** A second Stop or
  five-second grace period restores the UI while unfinished cleanup remains
  isolated. New turns and session, model, or settings changes wait for that
  cleanup; late output cannot overwrite the current UI.
- **Silent model requests are bounded.** Separate first-response and idle
  deadlines, bounded retries, and bounded stream cleanup prevent long,
  unexplained waits. Compact connection-status notices keep the next action
  visible even in narrow terminals; detailed errors remain in diagnostics.
- Slow session writes no longer indefinitely hide finished plans or prevent
  turn finalization. Writes continue in the background with warnings and
  diagnostics, and older delayed saves cannot overwrite newer state.
- Worktree switches committed before cancellation are completed or recovered
  safely before queued work resumes.
- Quit now uses bounded waits and a final process-exit watchdog for stuck
  cleanup or worker threads. The watchdog is disarmed when shutdown returns
  normally.
- **Mistral catalog drift.** Large 4's context window is 1,048,576 tokens (was
  524,288), Mistral Large 3 (`mistral-large-2512`) and its `latest` alias are now
  catalogued, and `mistral-code-latest` resolves to Codestral. Large 4 is no
  longer labelled a preview.
- **ACP model picker honours exported credentials.** Editor sessions now list
  providers whose API key comes from the environment, matching the CLI, instead
  of only providers saved through onboarding.

### Security

- Updated aiohttp to 3.14.5 for three parser/timeout advisories, with its
  required yarl update to 1.25.1.
- Updated Pillow to 13.0.0 in the application and standalone eval bundle for
  eight security advisories.
- Updated certifi to 2026.10.19, removing compromised emSign roots.

## 0.44.0 - 2026-10-19

### Added

- **Background sub-agents.** The agent can delegate with
  `dispatch_agent(..., background=True)` and keep working while the child runs;
  foreground dispatch remains the default. Jobs belong to the session in the
  TUI, `ask`, `--loop`, goal runs, editor (ACP) sessions, and gateway chats.
  Completion reports arrive automatically and normally start a continuation
  instead of becoming extra prompts. The new `agent_job` tool lists, inspects,
  or cancels jobs, with reports retained after completion, failure, or
  cancellation. Persisted outcomes can be recovered when a session resumes, and
  reported background usage is attributed to the session. Jobs survive turns,
  not process exit; cancelling a main turn does not discard child results.
- The TUI shows a persistent background-agent indicator above the composer,
  distinguishing running, queued, undelivered, and failed work, and lists
  retained jobs in the `Ctrl+G` sub-agent inspector. Delivered reports appear as
  collapsed rows that expand on click or `Enter`, including after a session is
  restored.
- Added native Google Gemini 4 Argon (`gemini-4-argon`) and xAI Grok 4.7
  (`grok-4.7`) support, including model selectors, image input, streaming, tool
  calling, and named reasoning efforts. Argon uses a shared 1,048,576-token
  input/thinking/output window; Grok 4.7 uses 500,000 tokens and supports `xhigh`
  effort. Existing provider defaults remain unchanged.

### Fixed

- Late transcript updates during screen teardown no longer raise while the
  conversation is being pruned, so exiting or switching sessions can no longer
  fail on a stale render.

### Security

- Updated mcp to 1.30.0, closing CVE-2026-59951 (GHSA-84m7-p3x7-pcfv), a
  streamable-HTTP session exhaustion issue in the MCP client.

## 0.43.0 - 2026-10-13

### Added

- **Strict tool schemas.** Code that drives Kolega's LLM client directly can
  mark a tool definition `strict=True`. The Responses providers then ask the
  provider to hold the tool call to the schema exactly — every required field
  present and nothing extra. Tools that are not marked strict behave as before.

### Changed

- DeepSeek requests now use `https://api.deepseek.com/beta`. DeepSeek enforces
  strict tool schemas only on that endpoint and silently ignores the flag on the
  bare host, so models that required a field could previously return a tool call
  without it.

### Fixed

- A tool call whose arguments contain a raw control character — an unescaped tab
  or newline copied into a JSON string — is now kept instead of degrading to an
  empty call. Observed live with `deepseek-flash`.

## 0.42.0 - 2026-10-07

### Added

- **Native Mistral AI support.** Use Mistral's own API with `MISTRAL_API_KEY`
  or a key saved in Settings. The model picker defaults to Mistral Medium 3.5
  and also includes Mistral Small 4, Mistral Large 4 **preview**, Ministral,
  and Codestral, with streaming, tool calls, usage reporting, and vision and
  reasoning where supported.

### Changed

- Refreshed the OpenRouter, Ollama Cloud, and Perplexity Agent model catalogs
  with newly available models, removal of retired entries, updated model
  limits and capabilities, and a refreshed OpenRouter featured ordering.

## 0.41.4 - 2026-10-06

### Security

- Updated multidict to 6.9.1, closing a reference-leak vulnerability
  (GHSA-54p9-h82j-f925) in the aiohttp stack used by the Telegram gateway
  adapter, where remote input could drive unreclaimable memory growth.
- Updated the documentation site's dependencies (devalue,
  http-cache-semantics, postcss-selector-parser, smol-toml, source-map-js) to
  close all known advisories in its dependency tree.

## 0.41.3 - 2026-10-05

### Fixed

- The Settings screen no longer loses unsaved work. Leaving a section or
  closing Settings with pending MCP server edits now offers Save, Discard, or
  Keep Editing, and a failed save or verification keeps the form exactly as
  entered, including values the form does not expose (connection timeouts,
  OAuth fields).
- Scrolling inside a Settings dropdown no longer scrolls the page beneath it,
  and choosing an option keeps the page position and focus stable.
- Saving Settings or switching modes while an agent turn is running no longer
  disrupts the active turn; queued turns are deferred and preserved.
- Tool titles containing a trailing backslash or an unmatched square bracket no
  longer crash the transcript renderer.

### Security

- Updated PyJWT to 2.15.0, urllib3 to 2.8.0, and virtualenv to 21.7.13 to
  close known CVEs in those dependencies.

## 0.41.2 - 2026-09-30

### Fixed

- Switching models mid-session now correctly re-identifies the active model in
  the agent's context, so subsequent turns report and use the newly selected
  model instead of the session-start one.

## 0.41.1 - 2026-09-30

### Fixed

- Discovery tips no longer reappear after `/clear` or `/reset`; the quick-tip
  modal is offered once per launch. Dismissing a tip now keeps it dismissed for
  the rest of the run, and clearing the thread no longer brings it back.

## 0.41.0 - 2026-09-30

### Added

- **New model support.** OpenAI **GPT-6 Sol** (`gpt-6-sol`), **GPT-6 Luna**
  (`gpt-6-luna`) and **GPT-6.1 Sol** (`gpt-6.1-sol`) on both the `openai` and
  `openai_chatgpt` providers; Anthropic **Claude Opus 5.5** (`claude-opus-5-5`),
  **Claude Sonnet 5.5** (`claude-sonnet-5-5`) and **Claude Fable 5.1**
  (`claude-fable-5-1`); and Fireworks **Ember-1**
  (`accounts/fireworks/models/ember-1`). Every model was exercised against its
  live API, including the ChatGPT-subscription backend.

## 0.40.0 - 2026-09-18

### Added

- **Faster, clearer startup.** A themed splash paints immediately while the
  application loads, followed by a compact startup card with expandable details
  that folds away when the conversation begins.
- **Resume recent sessions from the startup card.** Browse recent conversations
  and resume them directly, with ownership checks to avoid opening a session
  already in use.
- **Context-sensitive keyboard help.** A shortcut bar follows the focused widget,
  and `F1` opens local help for the current context.
- **Optional discovery tips.** Fresh sessions can show dismissible tips covering
  commands, settings, and workflows; enable them in Settings.

### Changed

- **More informative tool calls.** Tool headings include concise, sanitized
  subjects such as file paths, commands, and search queries. Recorded sessions
  and the web player retain those subjects too.
- **A more compact, readable TUI.** Session metadata, empty sidebar sections,
  task lists, transcript paths, and command previews take less space. Build and
  plan indicators have distinct colors, and working-state labels use a subtle
  shimmer.

### Fixed

- Startup-card disclosure preferences persist reliably across rapid toggles and
  terminal resizes.

### Security

- Updated Soup Sieve to 2.9.2 to fix CVE-2026-86000 and CVE-2026-85999.

## 0.39.0 - 2026-09-15

### Security

- **Telegram gateway now fails closed.** Empty configured and persisted
  allowlists no longer admit everyone: access is locked, or pairing-only when
  explicitly enabled. Unknown senders cannot start sessions, run commands,
  download attachments, or consume permission buttons. First-user pairing
  requires local review of the numeric sender ID and approval of the code.
- **Strict access settings and running-policy diagnostics.** Malformed
  restrictions produce actionable field-specific errors rather than permissive
  defaults. Token-only setup warns when no operators are authorized; omitting
  `--allow` preserves configured IDs, while `--allow ''` clears only that list.
  Startup/status report the enforced access policy from the daemon heartbeat;
  old snapshots without policy fields are explicitly unknown.
- **Migration required for formerly open gateways.** Restart old daemons after
  upgrading; updating files alone does not change a running process. Configured
  IDs and `gateway_allowlist.json` approvals remain a union, with no automatic
  deletion of approvals or sessions. For exclusive-owner access, stop the
  gateway, inspect both authorization sources, remove unwanted approvals,
  configure the owner, and restart without deleting settings or credentials.
  All admitted users remain trusted operators: `ask` prompts their chat, allows
  them to approve their own tools, and does not prevent switching to `auto`;
  admitted group participants share the chat's control surface. Local echo
  smoke testing remains available without opening remote access.

## 0.38.0 - 2026-09-11

### Added

- **DeepSeek V4.1 Flash (released).** The finished model is served under
  DeepSeek's canonical `deepseek-flash` id and is available as **DeepSeek V4.1
  Flash** in the model picker, with vision and `none`/`low`/`high`/`max`
  reasoning effort (default `high`). Verified live: 1,048,576-token context and a
  393,216-token API output ceiling. DeepSeek's Responses API ignores the built-in
  `web_search` tool, so this model does not advertise hosted web search.

### Changed

- **DeepSeek now defaults to V4.1 Flash.** `deepseek-flash` is the default model
  (and first entry in the picker) for the DeepSeek provider, matching DeepSeek's
  own guidance that V4.1 Flash supersedes V4 Pro on performance, cost, speed, and
  total time. `deepseek-v4-pro` remains selectable; DeepSeek routes it to V4.1
  Flash from September 14, 2026.

### Removed

- **Retired DeepSeek flash ids.** DeepSeek only serves two models now — V4.1 Flash
  and V4 Pro — so Kolega's DeepSeek catalog lists exactly those two. The retired
  `deepseek-v4-flash` and `deepseek-v4-flash-vision-exp` entries are gone (they
  named nothing distinct: DeepSeek routes both to V4.1 Flash). Settings, sessions,
  and per-role overrides that still name one of them fall back to the DeepSeek
  default (`deepseek-flash`); naming one explicitly (`--model`,
  `KOLEGA_CODE_MODEL`) fails with a "not available for" error.
- **DeepSeek V4.1 Flash preview id.** The expired temporary
  `deepseek-v4.1-flash-expires-on-0910` id is no longer selectable. Settings and
  per-role overrides that still name it fall back to the DeepSeek default
  (`deepseek-flash`); naming it explicitly (`--model`, `KOLEGA_CODE_MODEL`) fails
  with a "not available for" error. Switch to `deepseek-flash`, which DeepSeek
  serves the same model under.

### Fixed

- **Hosted web search no longer offered where DeepSeek stopped serving it.**
  DeepSeek silently removed server-side `web_search` with the V4.1 release, so the
  flash models' `/web` toggle was advertising a capability that no longer exists.
  `deepseek-v4-pro` still executes hosted search and keeps it.

## 0.37.0 - 2026-09-09

### Added

- **DeepSeek V4.1 Flash (preview).** DeepSeek's temporary
  `deepseek-v4.1-flash-expires-on-0910` model is available under **DeepSeek V4.1
  Flash (Preview, expires Sep 10)** in the model picker, with vision, hosted web
  search, and `none`/`low`/`high`/`max` reasoning effort (default `high`). It is
  not the default and is not aliased to a stable model; the ID expires on
  September 10, 2026, after which an available stable model must be selected.

### Fixed

- Pin PDFium and the Intel Python 3.11/3.12 ONNX Runtime dependency to restore
  compatible wheel selection on macOS Monterey for both the installer and direct
  package installs. Intel Monterey requires Python 3.11 or 3.12.
- Settings saves are merged with concurrent writers instead of replacing the whole
  file, so a long-running instance can no longer drop a gateway token or API key
  another process saved after it started.
- `kolega-code gateway status` now reports an installed background service that
  is failing to start (service state, start count, last exit code, log path)
  instead of only printing "not running".

## 0.36.0 - 2026-09-07

### Added

- **GPT-6 Astra.** OpenAI's new flagship model is available on both the API
  and ChatGPT-subscription providers: 1M-token context with 128K output,
  vision, hosted web search, `codex_apply_patch` editing, and
  `low`–`max` reasoning effort levels (default `medium`). The
  ChatGPT-subscription route keeps the conservative 400K input budget until
  Astra's larger window is verified on the Codex backend.
- **Pre-registered OAuth credentials for remote MCP servers.** Servers that
  don't implement Dynamic Client Registration (HubSpot, Slack, GitHub
  Copilot, enterprise IdPs) can now be connected with a pre-registered
  client: new `--oauth-client-id`, `--oauth-client-secret`,
  `--oauth-client-secret-env`, and `--oauth-auth-method` flags on
  `kolega-code mcp add`, matching OAuth controls on the MCP page in TUI
  settings, preserved explicit redirect ports/hosts, actionable diagnostics
  when registration fails, and PBKDF2-salted OAuth cache fingerprints with
  refresh tokens preserved across reconnects.

### Fixed

- **Gateway (Telegram):** the typing indicator now stays alive for the whole
  turn. Telegram expires typing actions after ~5 seconds, so it previously
  vanished during exactly the stretches where feedback matters — model
  thinking before the first chunk and long-running tool calls.

## 0.35.1 - 2026-09-03

### Fixed

- **Gateway (Telegram):** the tool-activity status now re-appears below the
  newest reply bubble. Previously it stayed stranded in an older message once
  a reply opened, so later tool calls looked detached from the conversation.
  Adapters without message-delete support keep the edit-in-place behavior.
- **Gateway service:** the background daemon now launches through the user's
  login shell, so gateway-driven agent sessions see user-installed tools such
  as Homebrew instead of the minimal `PATH` that launchd and systemd provide.

## 0.35.0 - 2026-09-03

### Added

- Added Google Gemini 3.8 Flash (`gemini-3.8-flash`): 1M-token context, 64K
  output, vision and function calling, and `low`/`medium`/`high` thinking
  levels. It omits Google's deprecated temperature parameter and is now the
  default Google model.
- **Descriptive session titles.** Sessions now get a natural-language title
  and a short description generated in the background by the active LLM after
  substantive turns, while the stable session name keeps its role as the
  peer-addressing handle. `/retitle` regenerates them on demand, a dedicated
  Session card in the sidebar shows them, and the header, status dashboard,
  startup banner, and `sessions` CLI output all display the title.
- **`kolega-code gateway restart` and auto-restart on update.** The new
  subcommand restarts an installed gateway service in place (systemd user
  unit on Linux, launchd agent on macOS). `kolega-code update`, the `/update`
  TUI command, and the shell installer now restart the gateway automatically
  when the service is installed, so an update picks up the new build without
  a manual daemon restart.

### Changed

- OpenRouter catalog refreshed from the live endpoint (2026-09-03 snapshot):
  277 tool-capable models (20 featured), adding `google/gemini-3.8-flash` and
  the `meta/muse-spark-1.3` pair, with featured order re-ranked by the latest
  weekly token volume.

## 0.34.0 - 2026-09-02

### Added

- **Telegram gateway.** The new `kolega-code gateway` daemon drives Kolega Code
  agents from Telegram: each chat maps to a durable session, and agent turns
  stream back as edit-in-place chat messages. `kolega-code gateway telegram
  setup --verify` saves your @BotFather token, `kolega-code gateway run
  --adapter telegram` starts the daemon (an LLM-free `echo` adapter is
  included for transport testing), and `gateway install` registers it as a
  systemd user service or launchd agent — a new Gateway page in Settings
  covers configuration. Access is by sender allowlist with pairing-code
  onboarding (`gateway pairing`), group chats stay silent unless the bot is
  @mentioned or replied to, and each chat gets slash commands (`/model`,
  `/permissions`, `/status`) as ordinary messages. Permission prompts and
  agent questions arrive as tappable inline buttons. Voice notes are
  transcribed, photos attach as vision input, documents are saved where the
  agent's tools can reach them, sessions survive gateway restarts, and the
  working directory defaults to `~/kolega-code-workspace` — never the daemon's
  own. Outbound messages are redacted for known secrets, including the bot
  token.
- **`/handoff`.** `/handoff [focus instructions]` summarizes the current
  session with a one-shot LLM call and switches to a brand-new session whose
  entire context is that structured document (Goal, Constraints &
  Preferences, Progress, Key Decisions, Critical Context, Next Steps). The
  old session stays intact and resumable, recorded as the new session's
  parent; Esc during generation cancels cooperatively and leaves the session
  untouched.
- **Groq as a first-party provider, plus remote voice transcription.** Groq is
  now a catalogued provider — `openai/gpt-oss-120b`, `openai/gpt-oss-20b`,
  `qwen/qwen3-32b`, `qwen/qwen3.6-27b`, and the Llama 4 Scout/Maverick pair,
  all 131K context — with its own entry on the Providers page and the `groq`
  API key. Gateway voice notes transcribe through Groq's hosted
  `whisper-large-v3-turbo` (Settings → Tools → Voice transcription), reusing
  that same key; transcription is remote-only.
- **GLM-5.3-Flash on Z.AI.** The GLM Coding Plan catalog adds `glm-5.3-flash`
  — 1M-token context, 128K max output, `high`/`max` reasoning effort
  (default `max`), and the first GLM-5 model with native vision input.

### Changed

- Provider catalogs refreshed from live endpoints (2026-09-02 snapshots):
  OpenRouter (274 tool-capable models, 20 featured), Tinker (27 models,
  +`zai-org/GLM-5.3`), Ollama Cloud (19 models, +`glm-5.3`/`glm-5.3-flash`,
  deepseek `:preview` tags dropped), and Perplexity Agent (46 models,
  +`anthropic/claude-fable-5-1`).

## 0.33.0 - 2026-08-26

### Added

- **Cross-session messaging.** Running sessions on the same machine can now
  message each other over local sockets. `/peers` lists reachable sessions,
  `/rename` and `--name` let you address them by a stable friendly name, and
  agents get `list_agents` and `send_message` tools (sending is gated behind
  the message permission). Incoming messages arrive in the recipient like
  typed input, and sessions started by other processes — including headless
  `--goal`/`--loop` runs — participate in the same world.
- New sessions get a generated friendly name instead of the project
  directory basename, so multiple sessions in one project are easy to tell
  apart.

### Fixed

- Cross-process discovery on a stock macOS install: socket names exceeded
  the filesystem's path limit, so every host silently degraded to
  in-process-only and peer lists always appeared empty.
- Message-size handling is now consistent end to end: multibyte (for
  example CJK) text is no longer refused after passing validation, and
  oversized lines fail cleanly instead of crashing the connection.
- Stale sockets left behind by recycled process ids no longer show up as
  permanently unreachable ghosts, and a resumed session gets its address
  back.
- Headless `--goal`/`--loop` runs now deliver peer messages that arrived
  during the final turn instead of discarding them at shutdown.
- Internal retry notices no longer leak into the session transcript.

## 0.32.0 - 2026-08-24

### Added

- **Editor integration over the Agent Client Protocol (ACP).** `kolega-code acp`
  serves the full Kolega Code agent — models, tools, permissions, skills,
  plan/build modes, sub-agent fan-out — to editors over stdio; Zed hosts it
  natively through an `agent_servers` entry, and the new Editor Integration
  docs page covers setup and flags (`--permission-mode`, `--acp-log`,
  `--debug`). Each editor thread is an ordinary persisted Kolega Code session
  that replays in the TUI, `kolega-code sessions`, exports, and `/share`.
  Over the wire the agent server provides: TUI-faithful plan/build session
  modes with task-list checklist rendering in the plan view and mid-turn mode
  switching; tool approvals prompted through the editor
  (`session/request_permission`) plus a model select and auto-approve toggle
  as session config options; sub-agent dispatch cards with live progress and
  per-subagent transcripts (Zed's `subagent_session_info` convention);
  compaction shown as a collapsible thought view; advertised slash commands;
  user questions via client elicitation; file edits rendered as diffs;
  streamed terminal output; context-usage updates; and session load/restore so
  clients can reopen previous threads.
- Added DeepSeek V4 Flash Vision (`deepseek-v4-flash-vision-exp`),
  DeepSeek's first multimodal model (experimental): 1M-token context, image
  input, hosted web search, and `none`/`low`/`high`/`max` reasoning effort on
  the Responses API.

### Changed

- OpenRouter catalog refreshed from the 2026-08-24 snapshots: 274 tool-capable
  models, 20 featured.

### Fixed

- Sub-agents launched by `dispatch_agent` now run in auto permission mode.
  An ask-mode parent previously passed its approval callback down to the
  sub-agent, which could hang a turn waiting for a prompt that ACP clients
  cannot render for delegated work.
- Streaming consumers now receive reasoning and response text as clean,
  ordered segments: thinking is flushed the moment prose starts (and vice
  versa) instead of interleaving at buffer boundaries, and a lower flush
  threshold makes streaming feel more responsive in every frontend.

## 0.31.0 - 2026-08-20

### Added

- Prompt history: submitted prompts are saved per project (capped at 100)
  and persist across sessions. Press the up arrow in the composer to recall
  previous prompts, even after restarting the app.

### Changed

- Kolega Code is now licensed under the Business Source License 1.1.
- Bundled skills updated to v0.3.3.
- Model catalogs refreshed: OpenRouter now lists 273 models, Tinker 26,
  Ollama Cloud 19, and the Perplexity Agent catalog (45 models) is now
  generated from live endpoints.
- Bundled prompts are now stable across projects and no longer carry
  open-source secrecy language.

### Fixed

- Cancelling a turn (Ctrl-C) while a terminal tool call (`exec_command` /
  `write_stdin`) was in flight now stops the agent on the first press. The
  command is still killed and its partial output is kept in the transcript,
  but the agent no longer swallows the cancellation and continues with
  another model request.
- Tinker models reserve their full max output against the shared
  input/output window, so a near-full prompt can no longer leave generation
  with almost no room.
- Skill invocations now appear in the transcript as a one-line "Activated
  skill `/name`." label followed by the complete submitted command, instead
  of dumping the skill's activation contents into the chat.

## 0.30.1 - 2026-08-17

### Fixed

- Compaction now uses the primary model's thinking setting instead of
  omitting it. Empty or reasoning-only helper completions are retried,
  then can still take the zero-tail recovery path instead of being
  treated as a final `llm_error`.

## 0.30.0 - 2026-08-14

### Added

- Added Google Gemini 3.7 Flash (`gemini-3.7-flash`): 1M-token context, 64K
  output, vision and function calling, and `low`/`medium`/`high` thinking
  levels. It omits Google's deprecated temperature parameter and is now the
  default Google model.
- DeepSeek V4-Pro now routes to the Responses API by default (joining V4-Flash),
  removing the model-name carve-out. Both DeepSeek models support `none`, `low`,
  `high`, and `max` reasoning effort (`low` is new; `none` disables reasoning).
  Hosted web search is now available on V4-Pro as well as V4-Flash.
- Added support for xAI Grok 4.6 (`grok-4.6`): 500K-token context, vision input,
  and `low`/`medium`/`high`/`xhigh` reasoning effort. Selectable in the Settings
  UI, `/model` picker, CLI flags, and env vars.
- Added support for Z.AI GLM-5.3 (`glm-5.3`) on the GLM Coding Plan provider:
  1M-token context, 128K max output, and `high`/`max` thinking effort. GLM-5.3
  is now the Z.AI default model.
- Added the Perplexity Agent API provider (`perplexity_agent`): one
  `PERPLEXITY_API_KEY` reaches OpenAI, Anthropic, Google, xAI, and Perplexity
  models through Perplexity's Responses-compatible Agent API, with optional
  hosted search tools.
- `/plan` accepts an optional prompt: `/plan <task>` switches to plan mode and
  starts that planning turn. Bare `/plan` still only switches mode.

### Fixed

- Google Gemini models no longer reject builtin tool calls with a 400 about
  `additionalProperties` in function-declaration schemas.
- Quitting the TUI no longer waits up to 30s for an unresponsive language
  server to acknowledge shutdown.
- The Z.AI context-window gauge now counts tokens locally (Z.AI's count
  endpoint reports 0 for GLM-5.3) and residual usage calibrates from
  multi-provider response billing.
- MCP tools whose names contain invalid characters or exceed provider length
  limits are sanitized at collection time, and provider 400 details are shown
  in the turn error instead of a generic failure.

## 0.29.0 - 2026-08-13

### Added

- Custom endpoints: use models from any OpenAI Chat Completions, OpenAI
  Responses, or Anthropic Messages-compatible server (LM Studio, Ollama, vLLM,
  ...). Define endpoints under `custom_endpoints` in settings.json or via the
  `--custom-endpoints` / `--endpoint-url` flags and `KOLEGA_CODE_CUSTOM_ENDPOINTS`
  / `KOLEGA_CODE_ENDPOINT_*` environment variables (never persisted), then select
  them as `custom:<id>` anywhere a provider is chosen. Supports thinking-effort
  modes per wire dialect and native reasoning replay.

- Custom endpoints accept a `temperature` field (per endpoint, or per model in
  its `models` map; default 1.0), exposed in the TUI endpoint editor, via
  `--endpoint-temperature`, and via `KOLEGA_CODE_ENDPOINT_TEMPERATURE`. Sent on
  Chat Completions and Anthropic requests; ignored by Responses-style endpoints.

### Fixed

- Together models (e.g. Kimi K2.7-Code) now replay prior reasoning through the
  native `reasoning` field instead of visible `*Thinking:*` text, avoiding a full
  re-derivation of the chain-of-thought on every turn. Reasoning models without a
  declared thinking-effort spec now resolve their provider's replay field.

## 0.28.4 - 2026-08-12

### Fixed

- Conversation compaction now keeps the summarization request within the run's
  input token budget, so auto-compaction no longer fails on long conversations
  and lets the run continue instead of aborting.

## 0.28.3 - 2026-08-12

### Changed

- Claude-style `edit` and `write` tools are now the default model-facing edit
  protocol. Explicit overrides and model-catalog preferences still take
  precedence, and the legacy search/replace protocol remains available.

## 0.28.2 - 2026-08-12

### Fixed

- Native Tinker sessions now keep repeated provider tool-call IDs paired with
  their distinct executions after persistence, avoiding false interrupted-tool
  placeholders and preserving every result in subsequent model history.

## 0.28.1 - 2026-08-12

### Fixed

- Restored native Tinker tool dispatch so generated tool calls execute through
  the agent loop instead of being returned as plain assistant output.

## 0.28.0 - 2026-08-11

### Added

- ATIF v1.7 trajectory export: `sessions export --format atif` converts any
  session (including pre-upgrade v1 sessions, with explicit conversion
  warnings) into a validated [ATIF](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md)
  document, and `ask --atif-output FILE` writes one directly when a run ends —
  completed, failed, or cancelled, with or without `--save`. Embedded subagent
  trajectories, per-step token metrics, hydrated oversized tool results, and
  atomic file+assets output; image trajectories require `--output`/a file
  destination for portable relative asset paths.

- The interactive CLI and `ask` can now load one installed Python extension at
  launch with `--extension MODULE:FACTORY` and an optional opaque
  `--extension-config PATH`. An extension contributes ordinary prompt and tool
  extensions, binds to each top-level agent generation before its first model
  request, may observe structured LLM trace records (forwarded to every LLM
  client like the usage ledger), and is cleaned up exactly once per generation,
  including on interactive agent rebuilds. Extension contracts are exported
  from the package root, alongside `llm_call_origin`/`helper_origin` and
  `TinkerTraceRecord`; a minimal example package lives in `examples/extension`.

- Agent Skills can now be enabled or disabled from Settings,
  `settings.json`, `KOLEGA_CODE_SKILLS`, or `--skills on|off`.

- The TUI status usage panel now shows the provider cache hit percentage
  alongside the other usage figures.

- After quitting, the CLI prints the exact
  `kolega-code . --resume <id>` command to resume the session that was just
  saved.

- Hosts can now continue a restored conversation without inserting a user
  message: `BaseAgent.continue_from_history_stream()` runs the ordinary agent
  loop (compaction, tool execution, usage accounting, and cancellation
  included) and yields the same chunk format. Sessions containing such a
  continuation turn are not loadable by older kolega-code versions.

- Oversized terminal command output is now spilled to a file instead of being
  lost: the tool result keeps the bounded head/tail preview plus a path to
  the full output, and the PTY is drained before detaching so a killed
  command keeps its final output.

### Changed

- Automatic compaction now gets one recovery attempt when the ordinary pass —
  which keeps the six most recent messages verbatim — still leaves a request
  above the model's resolved input budget: a second pass with no retained tail
  (`keep_recent=0`, journaled with trigger `auto_tail_fallback`) folds
  everything before the safe boundary into the summary, still without touching
  the raw history or splitting a tool call from its result. A pass that failed
  at the model or hit the minimum-history guard is not retried. When the paired
  `--context-window-tokens` + `--max-output-tokens` cap is active and the
  request still does not fit, the run now fails closed with
  `LLMContextWindowExceededError` before the primary model is called (recorded
  as the `run.failed` error code) instead of dispatching the oversized request;
  uncapped runs keep the legacy provider-accept-or-reject behavior.

- **Breaking:** `kolega-code ask --json` now streams the semantic session-event
  protocol — one v2 event envelope per line (`schema: "kolega.session.event"`,
  stable `id`/`seq`/`timestamp`, agent lineage, typed `payload`) — replacing
  the former `{"kind": "message"|"event"|"summary"}` records with no
  compatibility flag. Live output and the new
  `sessions export --format events-jsonl` return the same records. Every run
  records the full journal (LLM call ids, subagent turns and tool results,
  `context.system`, compaction/rewind provenance, and `run.completed`/
  `run.failed`/`run.cancelled` terminals on every exit path); unsaved runs use
  an in-memory journal and leave no session state. Plain (non-JSON) `ask`
  output is unchanged. Session journals now write schema v2 events (v1
  sessions remain readable; resumed v1 sessions append v2 lines — older
  kolega-code versions will refuse to read those journals rather than
  mis-replaying them).

- Tool definitions are now explicit, checked-in artifacts. Every built-in
  tool's model-visible description lives as data beside the prompt assets
  (`kolega_code/agent/prompt_templates/tools/`) and its input schema as a
  literal dict in `kolega_code/agent/tool_definitions.py`; nothing about what
  the model sees is derived from signatures or docstrings anymore, and the
  migration is byte-identical on the wire. `ToolExtension` tools (including
  CLI extensions loaded with `--extension` and MCP tools) now declare an
  explicit `tool_descriptions` entry alongside `tool_schemas`; a tool missing
  either fails at registration with a clear error before any model request.

- TUI responsiveness for long sessions is improved: the transcript scrollback
  window is capped at 120 mounted entries (scroll-up still walks the full
  history), flush cadences are unified and paced by event-loop lateness,
  modal inspectors stay on the unpaced base cadence, and the native Tinker
  stack no longer loads at package import time — faster startup and fewer
  event-loop stalls.

### Removed

- The `tool_definition_from_callable` helper (and the `Args:`-block
  strip/keep rules behind it) is gone, including its `kolega_code` package
  root export: definitions are declared, not derived.

### Fixed

- A session could be opened in two kolega-code instances at once, interleaving
  duplicate event sequence numbers into the session journal until it became
  unreadable (and `switch_worktree`/`save` failed with "Session event sequence
  gap"). Resuming a session that is already open in another instance is now
  refused with a clear error, journal appends allocate sequence numbers under
  a cross-process lock, and `kolega-code sessions repair <id>` renumbers a
  corrupted journal back into a contiguous sequence.

- File tools (`read`, `write`, `edit`, `multi_edit`, `read_image`) now expand
  a `$KOLEGA_SCRATCHPAD` (or `${KOLEGA_SCRATCHPAD}`) reference in path
  arguments to the session scratchpad at the tool-dispatch choke point, so
  the shell spelling no longer creates a literal `$KOLEGA_SCRATCHPAD`
  directory in the workspace.

- Runtime model-catalog caches created before input-budget conventions were
  introduced are now ignored safely instead of injecting incomplete model
  specs that fail later with `KeyError: 'input_budget'`. Refreshing a catalog
  rewrites it in the current schema.

- Kimi Coding Plan model IDs now match the provider's real wire IDs:
  `k3-256k` (fixed 256K K3 route) and `kimi-for-coding-highspeed` are
  recognized, and the fabricated `k3[1m]` ID is gone (Kimi's 1M context is
  the same `k3` ID, tier-gated). Kimi and Moonshot input budgets treat output
  as a separate allowance (verified by live probes), so the full context
  window is usable as input instead of being cut down by the output cap.

- OpenAI and ChatGPT gpt-5.x requests that reproduced reserved Harmony
  control-token spellings as data (for example after a tool result read a
  file containing `<|channel|>`-style tokens) were rejected with
  `APIError: Request blocked`, permanently poisoning the session. The
  spellings are now escaped on the transport copy only — the persisted
  transcript is unchanged — and already-poisoned sessions heal on the next
  request.

- Responses-based providers (OpenAI, ChatGPT, DeepSeek) now return multiple
  tool calls per model round instead of one at a time.

- After history compaction (automatic or `/compact`) the approved plan and
  the shared task list are re-injected into the model's context as system
  reminders, so the model no longer loses track of them mid-run.

- Terminal sessions that end while a backgrounded `&` job still holds the PTY
  are now reported as exited instead of spinning through the whole yield
  window, and naturally exited sessions are hidden from the session listing
  instead of lingering as stale entries.

- The shared terminal-tools guidance now warns that `rg -r` means
  `--replace` (recursion is the default), which previously made `rg -rn`
  output look like a redaction layer.

## 0.27.1 - 2026-08-10

### Added

- Thinking Machines models can now be used through either the hosted API or
  the native Tinker `SamplingClient`, with model discovery, settings, usage
  tracking, and connection testing integrated across the CLI and TUI.
- History compression thresholds can now be configured from Settings,
  `settings.json`, `KOLEGA_CODE_COMPRESSION_THRESHOLD`, or
  `--compression-threshold`.
- Sub-agent dispatch can now be enabled or disabled for a session from
  Settings, `settings.json`, `KOLEGA_CODE_SUBAGENTS`, or `--subagents on|off`.

### Changed

- Compression summaries can use up to 8,192 tokens, reducing the risk that
  important context is lost in longer sessions.
- The bundled OpenRouter catalogue was refreshed from the 2026-08-10 model
  list and weekly rankings. It now includes 260 tool-capable models, including
  featured `deepseek/deepseek-v4-flash-0731`.

### Fixed

- Provider connection tests now send a system message, improving compatibility
  with models that reject probes containing only a user message.

### Security

- Updated `h2` to `4.4.1` to address `GHSA-6hr6-w5qg-qmwg`.

## 0.27.0 - 2026-08-06

### Changed

- The `eval`, `exec_command`, and `lsp` tool descriptions shipped to model
  providers are slimmer (about 450 cl100k tokens less across the three,
  roughly 8% of the whole tool payload): prose now states decision rules and
  contracts instead of restating parameter schema text, `eval`'s JavaScript
  prelude folds to "same helpers as Python, camelCase" with only the
  JS-specific pitfalls spelled out, `lsp`'s operation list groups the seven
  operations that share the `(path, line, symbol)` arguments onto one line,
  and `exec_command`'s `timeout`-alias note is gone (the alias layer absorbs
  it silently). No parameter names, types, or presence change, and no
  behavior changes ride along.

- Tool definitions sent to model providers no longer duplicate parameter
  documentation. Every tool docstring's `Args:` section is still parsed into
  per-parameter schema descriptions, but the wire description no longer also
  carries the whole section verbatim (and the schema descriptions no longer
  include the raw docstring continuation-line indentation). Tools whose
  parameters are not fully documented in their schema — freeform tools and
  tools with enum-only schema properties such as the browser tools' `button`,
  `action`, `level`, `part`, `image_type`, and `scale` — keep their `Args:`
  block, since it is the only place those parameters are documented.

- The per-type agent dispatch tools (`dispatch_general_agent`,
  `dispatch_investigation_agent`, `dispatch_browser_agent`,
  `dispatch_coding_agent`, and `dispatch_custom_agent`) are consolidated into a
  single `dispatch_agent(agent_type, task, model_override?, browser_target?)`
  tool. `agent_type` is an enum computed per session from the same conditions
  that previously gated the individual tools: `general` and `investigation`
  whenever dispatch is available, `browser` only when the browser-agent model
  supports vision, `coding` where the coding dispatch was previously offered
  (never for the coder itself), and custom agent names when definitions are
  discovered. The description documents the shared dispatch mechanics once plus
  one line per available agent type, and an unavailable `agent_type` returns an
  error listing the valid values. Old sessions that used the removed tool names
  still restore and display normally.

- All terminal-capable agents (coder, planning, investigation, general) now
  share a terminal-tools prompt section with codex-style guidance: prefer
  `rg` / `rg --files` over `grep`/`find` when searching for text or files (it is
  much faster; use alternatives if `rg` is not found), and do not use Python
  scripts (or `eval`) to print chunks of a file — use the file-reading tools
  instead.
- The `resolve` tool — which applies or discards a pending `lsp_edit(apply: false)`
  preview — is now gated like the other LSP tools. With LSP disabled (via
  settings, `KOLEGA_CODE_LSP`, or `--lsp off`) it is removed from the model's
  toolset entirely, since pending actions can only be created while LSP is on.
  Applying a pending action with `resolve` now also goes through the same
  edit-permission prompt as `edit`, `lsp_edit`, and `write`.
- The two file-read tools are merged into one `read(file_path, offset?, limit?)`
  tool. `offset` is the 1-indexed first line (default 1) and `limit` bounds the
  number of lines; omitted parameters read from the top. Output is truncated to
  2000 lines or 50KB — whichever binds first — snapped to line boundaries, with
  actionable notices such as "[Showing lines a-b of N (50KB limit). Use
  offset=b+1 to continue.]" instead of the old line-only warning and
  100,000-character backstop. A single line larger than the 50KB budget gets an
  explicit message suggesting `rg` / `exec_command` for targeted extraction.
  `path` is accepted at the dispatch boundary as an alias for the canonical
  `file_path`.

- `write(path=…)` now also succeeds under the claude_code edit protocol, where
  `write` binds to `claude_write(file_path, content)`: `path` is accepted at
  the dispatch boundary as an alias for `file_path`, matching every other file
  tool. Under the search/replace protocol `path` stays the canonical
  parameter and passes through untouched — alias resolution is signature-aware
  and never rewrites an argument name the bound tool itself accepts.

- A successful whole-file `write` (including `hashline_write` and `apply_patch`'s
  Add File) now records the just-written contents as read, so the read-before-edit
  guard accepts a subsequent edit without a fresh read — exactly as it would
  right after a read. Staleness tracking is unchanged: a file modified after the
  write still requires a fresh read before editing.
- The three skill host tools (`list_skills`, `activate_skill`, and
  `read_skill_resource`) are consolidated into a single `skill` tool with the
  same contract as the old `activate_skill`: it takes the skill name (without a
  leading slash) and returns the activation envelope with the skill's
  instructions, its absolute directory, and the resource file list. Activating
  an already-active skill short-circuits as before, and an unknown name now
  lists close matches (prefix first, then fuzzy) from the catalog so a
  mistyped activation self-corrects in one turn. The in-prompt skill roster
  always lists every skill by name: description text is shed first when the
  metadata budget binds, and skills are never omitted wholesale.

### Removed

- The `read_entire_file` and `read_file_section` tools are gone, replaced by the
  merged `read` tool above. Deleted: the `ReadFileTool.read_entire_file` /
  `read_file_section` methods and their `read_only_tools` registrations, the
  truncation notices that named `read_file_section`, and the stale
  `dispatch_investigation_agent` docstring tool list. Existing session
  histories keep the old tool names as recorded data and render as-is (restore
  is name-agnostic).

- The file-discovery tools are gone from the agent toolset: `glob` (which had
  replaced `list_directory` and `find_files_by_pattern`), and `search_codebase`.
  File and text discovery is now done through the terminal with `rg` /
  `rg --files` (falling back to `find`/`grep`). Deleted: the `GlobTool` and
  `SearchCodebaseTool` backends (the underlying `workspace_scan` service stays),
  the `ToolCollection.glob` / `ToolCollection.search_codebase` methods and their
  `read_only_tools` registrations, the stale `dispatch_investigation_agent`
  docstring tool list (now naming the real surface, including terminal access),
  and the `search_codebase` name from hashline history adaptation.
  `@`-mention autocomplete (`cli/file_index.py`) keeps its exclusions by
  inlining the constants it borrowed. Permission rules and custom-agent
  allowlists naming the removed tools must be updated to the terminal tools
  (`exec_command`, `write_stdin`, `kill_command`, `list_sessions`). Existing
  session histories keep the old tool names as recorded data and render as-is.

- The `sleep` tool is gone from the agent toolset: its blind wall-clock wait is
  strictly dominated by `write_stdin`'s empty-input poll, which waits for more
  output or process exit and returns early when the process finishes. The
  `yield_time_ms` clamp semantics (250–30000 ms when writing, 5000–300000 ms
  when polling) moved from the `write_stdin` docstring body into its parameter
  description so the poll path stays discoverable. Existing session histories
  keep the old tool name as recorded data and render as-is.

- The `think_hard` tool is gone from the agent toolset, along with the thinking
  model slot that powered it. Deleted: the `ThinkHardTool` backend and its
  `auxiliary/tools/think_hard.system.md` prompt template, the
  `ToolCollection.think_hard` method and its `read_only_tools` registration, the
  `THINK_HARD_PROMPT` constant, and the `thinking_config` model slot itself.
  `prompt` hooks now select only `"fast"` or `"long"`; the
  `--thinking-provider`/`--thinking-model` flags, the
  `KOLEGA_CODE_THINKING_PROVIDER`/`KOLEGA_CODE_THINKING_MODEL` env vars, and the
  Settings Thinking slot row were removed, and a saved `thinking` slot entry in
  `settings.json` is ignored on load. The active model's own thinking effort
  (`--thinking-effort`, `KOLEGA_CODE_THINKING_EFFORT`) is unaffected.

- The `get_host` tool is gone from the local toolset. It needs a sandbox host
  provider, so it is now offered only when a terminal manager carrying a
  `sandbox` attribute is injected (cloud sandbox deployments), and the
  localhost fallback branch in the handler is deleted — a registered
  `get_host` always has a sandbox. The gate duck-types on the attribute rather
  than `isinstance`, so kolega-code-e2b's injected `SandboxTerminalManager`
  (possibly subclassed from a pinned older version) keeps qualifying. Existing
  session histories that recorded `get_host` calls keep them as data and
  render as-is (restore is name-agnostic).

- The `list_skills`, `activate_skill`, and `read_skill_resource` host tools are
  gone, replaced by the single `skill` tool above. Deleted:
  `SkillCatalog.read_resource` and its truncation cap and traversal guard
  (skill resources are read with the ordinary `read` tool, whose `file_path`
  is relative to the absolute skill directory in the activation output), the
  model-facing list query surface (`format_model_catalog`), and the
  omitted-skills budget pathway in the prompt roster. Existing session
  histories keep the old tool names as recorded data and render as-is
  (restore is name-agnostic).

### Fixed

- Kimi-family usage is no longer dropped when a request is served entirely from
  the provider's prompt cache. `kimi-for-coding` / `moonshot` report
  `input_tokens: -1` as a sentinel for "no uncached input tokens" on a full
  cache hit; the strict usage validator previously classified that as malformed
  and nulled the whole record, silently removing both input and output tokens
  from session accounting for those turns. The sentinel is now interpreted as
  zero, and the inclusive input total is reconstructed from the cache fields
  (verified live: `-1` + 33 cached = 33 total, matching the same prompt's
  partial-cache report of 27 uncached + 6 cached).

## 0.26.10 - 2026-08-05

### Added

- Hosted (server-side) web search for Responses-API providers. On DeepSeek
  flash and OpenAI gpt-5.x (API key or ChatGPT subscription), kolega can
  request the provider's own
  `{"type": "web_search"}` tool: searches and page-opens execute on the
  provider's servers and the content is injected directly into the model's
  context (billed as input tokens; the context gauge accounts for it from
  usage, since the content never reaches the client). Calls render in the
  transcript as `web_search (hosted)`. Controlled by a new web tool mode —
  `auto` (default: hosted when the model supports it, else the client tools) /
  `hosted` / `client` / `off` — via Settings, `KOLEGA_CODE_WEB_SEARCH_MODE`,
  `ask --web-search`, or the TUI's `/web-search`. When hosted search is active
  the client-side `web_search`/`web_fetch` tools are not registered; `off`
  removes all web tools (for sandboxed/benchmark runs). Notes: provider
  per-search fees, if any, are not modeled in cost reporting (injected tokens
  are); sessions that used hosted search store a new `web_search_call` history
  block that older kolega builds cannot load.
- LSP tools can now be forced on or off for a single launch: `--lsp on|off`
  on both the TUI and `kolega-code ask`, plus a `KOLEGA_CODE_LSP` env var,
  resolved flag > env > settings > default-enabled. `--lsp on` overrides a
  persisted `lsp_enabled=false` without writing back to settings. Turning LSP
  off now removes the `lsp`/`lsp_edit` tools from the model entirely —
  previously they stayed registered and could only answer "LSP is not
  available" — and the Settings LSP status notes when the launch flag is
  forcing the mode.
- The per-session scratchpad directory is now exported as `KOLEGA_SCRATCHPAD`
  to every shell command and eval kernel, so scripts and kernels can reach the
  session's throwaway workspace by environment variable instead of hardcoding
  a temp path.

### Changed

- Thinking now renders as a collapsed row in the TUI transcript — `● Thinking
  · … · 1.2k words` while streaming (a live word counter, never the text),
  flipping to `● Thought · 12s · 1.2k words` on completion; expand the row to
  read the full reasoning. Long reasoning turns (DeepSeek flash especially) no
  longer dominate the transcript with full-height thinking walls.
- Resumed sessions now restore reasoning as the same collapsed thinking rows,
  in true interleaved order with tool and hosted web-search rows: Anthropic
  thinking text, DeepSeek flash's raw chain-of-thought, and OpenAI/ChatGPT
  reasoning summaries all render (encrypted-only reasoning items have no
  renderable text and are skipped). Previously reasoning vanished entirely
  from restored transcripts.
- The coder prompt now follows a Codex-style final-message contract: the
  closing report leads with what was delivered and its verified state, stays
  brief by default with structure scaled to complexity, references files by
  path instead of re-pasting contents, and never restates the plan step by
  step. Preambles before tool calls are tightened to a single short line
  naming the purpose of the next action, and verification effort is bounded —
  tool results are trusted (no re-reading a file to confirm an edit applied)
  and verification stops once no remaining check could realistically fail.

### Fixed

- Hosted web-search calls now render in their true position in the TUI
  transcript. Previously the rows mounted at the bottom and stayed pinned
  there while post-search reasoning kept streaming into the thinking bubble
  above them; the stream now closes the open thinking/response segment at
  each hosted call, so reasoning after a search opens a new bubble below its
  rows (think → search → think → answer). Resumed sessions now render hosted
  `web_search (hosted)` rows from history too — previously they were dropped
  from the restored transcript.
- `ask --json` no longer emits spurious synthetic message fragments when
  hosted web search flushes response text mid-stream: the lost-text fallback
  now applies once at end of turn, and only when the turn produced no
  assistant message.
- The context gauge no longer under-reads on `deepseek-v4-flash`. DeepSeek's
  Responses API silently re-attaches every prior round's reasoning server-side and
  bills it as input, but the client history held none of it, so the gauge (and the
  auto-compaction trigger) could run over 100k tokens behind the real billed
  context on reasoning-heavy sessions. Flash's plain-text reasoning is now retained
  in history and resent each turn — the same shape Codex replays, deduped by the
  server so billing is unchanged — which keeps the gauge on the real number and
  preserves chain-of-thought continuity across session restores. The retained
  reasoning text also now appears in `ask --json` message payloads (parity with
  Anthropic thinking text); encrypted-only reasoning from OpenAI/ChatGPT stays
  stripped as before.

### Security

- Dependency bumps for advisories published 2026-08-03/04: `cryptography`
  48.0.1 → 50.0.0 (PKCS#7 Bleichenbacher oracle CVE-2026-69247, a name-constraint
  wildcard bypass CVE-2026-69248, and a path-building DoS CVE-2026-69249) and
  `aiohttp` 3.14.1 → 3.14.3 (three parser advisories, including an out-of-bounds
  heap read in the C response parser). Exception: Intel Macs stay on
  `cryptography` 48.0.1 — every fixed release dropped Intel-mac wheels, and
  upgrading would break the curl installer there with a Rust+OpenSSL source
  build — so those three advisories are knowingly accepted on that legacy
  platform only.

## 0.26.9 - 2026-08-03

### Added

- Settings → Model & Account gains a **Model Slots** section for pinning the fast
  and thinking models, each with its own provider. Previously these slots were
  reachable only through CLI flags and environment variables, so in the TUI they
  silently inherited the active model — every `web_fetch` answering call ran on
  the main coding model. Slots still inherit by default, and each row now shows
  which model it currently resolves to.
- The README now includes a direct invitation to the Kolega Code Discord
  community.

### Changed

- Settings gains a **Providers** category, first in the rail, holding every model
  provider's API key and the ChatGPT sign-in, each row labelled with its live
  credential status. **Model & Account** is renamed **Models** and keeps only what
  runs. Keys now stage per provider, so credentials for a provider you are not
  currently using — needed by a fast/thinking slot or an agent-role override — can be
  entered without switching your main model and switching back. **Test Connection**
  moves with them and probes the selected provider rather than the active model, so a
  credential can be checked without running on that provider.
- **Breaking:** provider and model are now always specified together. `--provider`
  without `--model` (and the per-role/per-slot equivalents such as
  `KOLEGA_CODE_FAST_PROVIDER`) is an error instead of silently selecting that
  provider's default model, and a model named without a provider is rejected rather
  than assumed to be Anthropic's. Scripts passing only one of the pair need updating;
  the error names the missing flag. Saved settings are unaffected — the Settings UI
  always writes both — and a saved model that later leaves the catalog still degrades
  to the provider's default rather than blocking startup.

### Fixed

- `deepseek-v4-flash` no longer has its reasoning truncated mid-derivation. The
  64000-token output cap added in 0.26.8 was measured on the chat API for
  `deepseek-v4-pro` and applied to flash by assumption; flash actually runs to
  at least 112990 output tokens in a single Responses call. Hard tasks that
  reason for a long time before acting were cut off at the cap and produced no
  tool call at all. flash now uses its full published output budget, while pro
  and the fireworks/openrouter DeepSeek routes keep the 64000 cap where their
  measured ceilings apply.

### Removed

- The unreachable `DEFAULT_LONG_MODEL`, `DEFAULT_FAST_MODEL`, `DEFAULT_THINKING_MODEL`
  and their provider constants. No model was ever resolved through them — an unset
  slot inherits the active model — but they were documented as defaults, which is
  where "what is my fast model?" became unanswerable.

## 0.26.8 - 2026-08-03

### Added

- Completed model messages now carry normalized token usage across supported
  providers. Session usage is persisted across resume, exported with provider
  and model breakdowns, and shown in a dedicated Usage card on the Status tab.
- `kolega-code ask --json` now emits complete, replay-safe messages instead of
  streaming prose chunks, including normalized usage and an explicit final
  summary.
- Detached background terminal sessions now keep stdin open, so callers can
  send multiple inputs to long-running processes with `write_stdin`.

### Changed

- Build and ask agents now share stronger act-first and independent-verification
  guidance. Silent reasoning-only turns are retried with escalating prompts,
  and visible responses cut off at the output limit are asked to continue.
- Tool dispatch accepts common parameter aliases for `exec_command`, `eval`,
  and `find_files_by_pattern`, while canonical arguments still take precedence.
- Turn status now appears immediately while checkpoints are prepared, and
  session-diff baseline/checkpoint work is asynchronous and caches unchanged
  files for faster turns.
- Switching between Plan and Build with existing history now gives the model a
  hidden toolset-change notice so it does not attempt tools from the old mode.
- Web connection failures now distinguish unreachable hosts, TLS failures,
  rate limits, and retryable errors, with guidance that reflects whether
  outbound access is available.

### Fixed

- Installing on an Intel Mac no longer fails with a `cryptography` source-build
  error (`Failed to build cryptography==50.0.0` / missing OpenSSL). cryptography
  49+ stopped publishing Intel-mac wheels, so the installer tried to compile it
  with Rust and OpenSSL; Intel Macs now install the last release that ships a
  prebuilt universal2 wheel. Other platforms are unaffected.
- DeepSeek requests now always carry an explicit output-token cap (64000, on
  every provider that serves DeepSeek models: first-party, Fireworks, Ollama
  Cloud, OpenRouter). DeepSeek's real per-response ceiling is ~64k — far below
  its published 384000 — and a server-enforced cutoff is reported as a clean
  finish, so long reasoning runs were being truncated silently mid-word. An
  explicit client cap is enforced and reported honestly, so truncation now
  surfaces as a real `max_tokens` stop the agent loop can react to.
- The Responses API stream wrapper now captures the terminal
  `response.incomplete` event, so a response truncated at `max_output_tokens`
  reports stop reason `max_tokens` (and keeps its usage/billing metadata)
  instead of looking like a clean `end_turn` with no usage.
- A reply cut off at the output-token limit mid-message is no longer delivered
  as-is: the agent asks the model to continue (up to 3 escalating continuation
  prompts, mirroring the silent-turn guard), and only finalizes with the
  partial output if the reply is still truncated after that.
- The non-streaming chat `generate()` path now maps `finish_reason` (it lives
  on the choice, not the message), so its responses carry a real stop reason
  instead of `None`.
- Quitting while a question or approval is pending no longer raises a Textual
  teardown traceback.
- JavaScript eval kernels no longer wait for orphaned cell timers during
  shutdown.

### Removed

- The `KOLEGA_CODE_OPENROUTER_MAX_TOKENS` environment variable. OpenRouter
  requests still send no `max_tokens` by default (it acts as a routing filter
  on the gateway), except DeepSeek models, which now always send the honest
  clamped cap.

## 0.26.7 - 2026-08-03

### Fixed

- Local token counting no longer crashes on content that contains a tokenizer
  special-token literal (for example `<|endoftext|>` or `<|im_start|>`, common in
  ML/tokenizer files and chat-format prompts); those strings are now counted as
  ordinary text instead of aborting the run.
- The Private Project Memory screen no longer crashes with an internal
  "NoMatches" error when it is closed while still loading.

## 0.26.6 - 2026-08-03

### Changed

- `kolega-code ask` now runs with a system prompt built for autonomous,
  non-interactive use: it carries a task through to a verified result on its own
  instead of pausing to check in.
- A background process started with `exec_command background=true` (for example a
  dev server) now keeps running after kolega-code exits, instead of being stopped
  when the session ends. Stop it explicitly with `kill_command`.

## 0.26.5 - 2026-08-02

### Fixed

- DeepSeek `deepseek-v4-flash` on the Responses API no longer crashes mid-task
  with a 400 "No tool output found for tool call ..." when the model returns tool
  calls together with assistant text. The text was serialized between the tool
  calls and their outputs, which DeepSeek rejects; it is now emitted before the
  calls so each call's output stays adjacent. Tool calls are also defensively
  guaranteed a matching output on replay.

## 0.26.4 - 2026-08-02

### Changed

- `deepseek-v4-flash` now connects over DeepSeek's **Responses API**
  (`https://api.deepseek.com`) for its native tool-calling format and graded
  reasoning effort. Every other DeepSeek model (including `deepseek-v4-pro`)
  continues to use the OpenAI-compatible Chat Completions endpoint. This is a
  per-model routing decision; no configuration change is required.

## 0.26.3 - 2026-08-02

### Added

- `kolega-code ask --no-memory-tools` disables the persistent project-memory
  tools (read/list/write/edit/delete memory) and their prompt guidance for a
  run — useful for headless or benchmark use where there is no durable memory
  store.
- `search_codebase` accepts `path` to restrict the search to a subdirectory and
  `max_results` to cap how many files are returned.

### Changed

- `eval` now defaults `language` to `py`, so a call that omits the language runs
  Python instead of failing.
- A tool call made with the wrong arguments now returns a clear message naming
  the expected signature (for example `Usage: eval(code, language='py', …)`) and
  no longer exposes internal class or method names.
- "Memory off" now has a single, consistent representation: a non-local host,
  the new `--no-memory-tools` flag, and the memory toggle all behave the same
  way, hiding both the memory tools and the memory prompt section.
- The browser agent's dispatch tool is now hidden when the model configured for
  the browser agent cannot accept images, instead of failing only when invoked.

## 0.26.2 - 2026-07-31

### Added

- `kolega-code ask --gigacode` enables gigacode workflow orchestration in
  headless runs, matching the TUI's `/gigacode` toggle: the `run_workflow` and
  `list_workflow_runs` tools are exposed and the authoring guide is injected.
  The setting persists with the session, so `ask --session <id>` resumes with
  gigacode still on.

### Changed

- Gigacode's concurrent-worker cap is now a flat 8 instead of being derived from
  the host's core count. Workers wait on provider responses rather than CPU, so
  the old formula only made fan-out width vary with the machine — and collapse to
  a single serial worker on a one-CPU host or container.

## 0.26.1 - 2026-07-31

### Fixed

- Gigacode resume now matches cached `agent()` results by call content instead
  of call position, so completed work no longer re-runs after `pipeline()`
  timing drift or script edits that shift call positions (one production resume
  had salvaged only 6 of 91 completed calls). Resumed runs also journal what
  they replayed, making a resume of a resume exact, and a duplicate `agent()`
  label now logs a one-time authoring hint. Existing journals work unchanged.
- Workflow scripts now have a designated drafting location. The authoring
  guide and `script_path` docs direct models to draft long scripts in the
  session scratchpad instead of the project working tree — generated scripts
  in the repo pollute `git status` and go stale for later sessions. The
  executed script is persisted under the run directory either way.
- Workflow token budgets are harder to undersize by accident. The
  `token_budget` schema, tool docstrings, and authoring guide now carry
  evidence-based sizing anchors (measured across real runs: review calls
  median ~6k/p90 ~24k output tokens, coder calls median ~20k/p90 ~80k,
  reasoning included — size as review_calls × 15k + coder_calls × 50k,
  doubled, or omit), the run warns in the progress log at 75% and 90% spend,
  and a run
  that dies on budget exhaustion tells the model in its tool result that it is
  resumable — with the exact `resume_from_run_id` call and the count of
  journaled calls that will replay free.
- Workflow fan-out failures are no longer silent. A `pipeline()` stage or
  `parallel()` thunk that raises still drops its item to `None`, but the drop
  is now reported live in the progress log and recorded in the transcript with
  the exception and the offending script line; the `run_workflow` result warns
  with an aggregate (e.g. `AttributeError at script line 299 (x6)`) and
  `run.json` records `script_exception_drops`. A fan-out that comes back all
  `None` with drops is called out as a likely script bug. Budget and agent-cap
  exhaustion now propagate out of fan-outs and fail the run (cancelling and
  draining the remaining chains) instead of shredding it into `None`s —
  previously a run could report `completed` after a script bug silently
  discarded every result.
- An interrupted gigacode workflow's run id is now recoverable. Runs are
  stamped with their owning session, cancelling a turn marks the run
  `interrupted` in `run.json`, and the new session-scoped `list_workflow_runs`
  tool lists this session's runs (status, tokens, journaled calls, artifact
  paths) so the agent can resume an interrupted run with `resume_from_run_id`
  instead of re-running it from scratch — previously the run id was only
  returned on normal completion, so an interrupted run's journal was orphaned.

## 0.26.0 - 2026-07-31

### Added

- **New bundled research and writing skills.** `deep-research` orchestrates
  evidence-backed research and materializes cited reports, while `humanizer`
  helps revise generated prose into more natural writing.
- **OpenRouter provider.** `openrouter` (`OPENROUTER_API_KEY`) reaches the
  OpenRouter gateway, shipping a generated catalog of every tool-capable
  OpenRouter model with per-model context, output, vision, reasoning-effort and
  edit-protocol metadata. Because the catalog runs to hundreds of models, the
  Settings picker, `/model` and the sub-agent model catalog list OpenRouter's 20
  most-used models — in the order of OpenRouter's own LLM Leaderboard — while
  every other catalogued model stays selectable by exact ID via `--model`,
  `/model`, `KOLEGA_CODE_MODEL` or `settings.json`. Reasoning effort maps to
  OpenRouter's nested `reasoning` control, prompt caching is enabled
  automatically, and `max_tokens` is deliberately not sent so an output cap
  cannot bias upstream routing (override with
  `KOLEGA_CODE_OPENROUTER_MAX_TOKENS`). Models default to the Claude Code-style
  edit tool, except OpenAI models which use Codex `apply_patch`.
- **`kolega-code models` command.** `models list` inspects the model catalog
  (`--provider`, `--featured`, `--sort`, `--json`), and `models refresh` caches
  OpenRouter's current model list locally so models published after a release
  can be used without upgrading. Startup merges the cache without any network
  access; `KOLEGA_CODE_OPENROUTER_CATALOG` and
  `KOLEGA_CODE_DISABLE_OPENROUTER_CATALOG` control it.
- **Settings "Other…" model picker.** The main Model dropdown and every Agent
  Models role row lead with OpenRouter's most-used models and then offer an
  "Other…" entry backed by a free-text field, so any catalogued model id
  (bundled or added by `models refresh`) can be selected from Settings instead
  of only by exact ID on the command line. Typed ids are validated against the
  catalog before saving, and the Browser role keeps its vision-capability gate.
- **Worktree-aware startup and workspace switching.** Interactive and headless
  launches can select a registered checkout with `--worktree`, or create one
  safely with `--create-worktree` plus optional `--from` and
  `--worktree-path`. In the TUI, the top-level build-mode agent can switch its
  complete active workspace between registered sibling worktrees, but only when
  the user has explicitly asked it to: the agent never creates a worktree or
  moves the session on its own initiative, plan mode has no workspace-switching
  tool at all, and every agent-initiated switch is confirmed by the user first,
  with a declined or unanswered prompt leaving the workspace unchanged. Once
  approved, the switch commits immediately and applies at the end of the agent's
  turn by rebuilding the workspace — terminal, filesystem, LSP, snapshots,
  skills, autocomplete, and Changes/Rewind scope move together — after which the
  agent is prompted to continue in the new checkout. Session identity and
  sibling-checkout isolation remain unchanged, and active workspace selection
  persists across resume.
- The public `ToolExtension` API now accepts additive `exclusive_tools`
  metadata for tools that must run alone in a model tool-call batch.
- `browser_scroll` on both browser backends, taking exactly one of a target, a
  count of viewports, or an absolute offset. On a page too large to snapshot in
  one call, scrolling is how the rest is reached, and until now nothing could
  move the viewport on the Chrome backend at all.

### Changed

- The TUI `set_goal` tool is now build-mode only. Plan mode's tool inventory is
  meant to be read-only plus investigation, and a planning turn should not be
  able to start an autonomous loop on its own; `/goal <condition>` still works in
  either mode, and a goal set in build mode keeps driving turns after switching
  to plan mode.
- Project memory, repository guidance (`AGENTS.md`/`KOLEGA.md`), and the current
  date are no longer rendered into the system prompt. They now reach the agent as
  `<system-reminder>` context updates, sent once each time they change. Because
  providers cache on a prefix match and the system prompt is processed ahead of
  every message, a single `edit_memory` call previously invalidated the cached
  prefix for the whole conversation and re-billed it on the next turn — on the
  order of a dollar per write in a long session, and worse on providers whose
  prefix caching is automatic and offers no way to compensate. The system prompt
  is now byte-stable for the life of a session.
- Prompt-cache breakpoints are placed more deliberately: the tool list and the
  system prompt each get one with a 1-hour TTL, and the conversation carries two
  rolling breakpoints a turn apart rather than one. A single trailing breakpoint
  could fail to match after a turn with many parallel tool calls, which discarded
  the whole conversation's cache; the second one bounds that loss to one turn.

- The Chrome browser backend now works on large real-world pages. Selector
  resolution, snapshots, text search and focus handling previously failed
  outright on any page over about a thousand DOM nodes, so an ordinary
  application page returned an empty snapshot and refused every selector. Work
  is now bounded by a wall-clock budget with the browser's own APIs doing the
  filtering, and a bound that is reached degrades with a report instead of
  failing.
- Snapshots emit the nodes nearest the viewport first and attach a `Coverage:`
  line naming what was omitted, why, and where the viewport sits in the page, so
  a partial snapshot reads as "narrow the scope" rather than "the page is
  unreadable".
- `browser_find` distinguishes three outcomes: absent from the page, present but
  outside the region the snapshot covered, and undetermined because the search
  was truncated. Only the first is a reliable absence.
- Text waits that could not read the whole page now fail immediately with a
  `search_truncated` explanation instead of polling to a timeout and implying the
  text was not there.
- `browser_press_key` scrolls for `PageDown`, `PageUp`, `Home`, `End`, arrow keys
  and `Space`, matching the Playwright backend, unless the page handles the key
  itself or focus is in a text field or select.
- Chrome snapshot `depth` now counts emitted nodes rather than raw DOM nesting,
  so it means roughly what it means on the Playwright backend.
- Tall full-page screenshots on Chrome are clipped from the current scroll
  position and report the omission, instead of being downscaled until unreadable.
  Native Messaging envelopes are now bounded per direction, following Chrome's
  own asymmetric limits.
- Errors from the Chrome extension keep their error code, and codes that mean
  "too large to cover in one call" carry the concrete next step.
- The responsiveness watchdog now captures stacks for event-loop stalls from ~1
  second (was 5) and counts shorter gaps into a periodic `loop_gap_histogram`
  diagnostics entry, so choppy-but-not-frozen UI leaves evidence instead of
  nothing. Stack dumps are capped per session so a pathological session cannot
  fill the timeline.
- `read_image` now refuses files above 20 MB (the limit image encoding already
  applied elsewhere) instead of reading them and having the provider reject the
  request.

### Fixed

- Standalone generated `<system-reminder>` context no longer appears in the TUI
  transcript after resuming a session or rebuilding the agent for model and
  settings changes; the context remains unchanged in model and session history.
- Continuing after cancelling an in-flight tool call no longer duplicates the
  next prompt or makes Anthropic reject the request for exceeding its maximum
  of four `cache_control` blocks.
- Plan mode now carries requested Build-mode session handoffs into approved
  plans: worktree plans switch the complete session before setup or edits in
  the linked checkout, and authorized autonomous-goal plans place `set_goal` at
  the intended transition after any required prerequisites.
- Stopped image-heavy sessions from freezing the TUI. Building request history
  re-encoded every screenshot in history on every LLM request, on the event
  loop — dozens of multi-second stalls per session, multiplied by each running
  sub-agent. Resized copies are now memoized per image and dimension cap
  (surviving the small byte-budget shifts a newly captured screenshot causes),
  and the repair/adapt pass runs in a worker thread.
- Moved LLM request preparation off the event loop. Building a request body is
  proportional to conversation size, and on the Anthropic streaming path it
  blocked the UI for 0.4 s per request with an image-heavy history — multiplied
  by every concurrently running sub-agent. The worst event-loop gap per request
  drops from 111 ms to 19 ms with 6 MiB of images in history, and from 425 ms to
  69 ms at 24 MiB.
- Stopped `web_fetch` from freezing the UI on large pages. Scoring an extraction
  re-parsed the entire raw document on the event loop, once per extractor
  attempt plus once more for single-page-app detection; the document is now
  measured once per fetch in a worker thread. On an 11.6 MB page the worst
  event-loop gap drops from 774 ms to 219 ms, and on a pathological 13.8 MB page
  from 48 s to 0.5 s.
- Moved `read_image`'s file read and base64 encode off the event loop.

## 0.25.2 - 2026-07-28

### Fixed

- Downscaled outbound image copies to satisfy Anthropic's per-image dimensions
  and aggregate request-size limit, preventing image-heavy conversations from
  failing later turns while preserving full-resolution history and artifacts.

## 0.25.1 - 2026-07-28

### Fixed

- Resized oversized images only in outbound Anthropic request history while
  preserving full originals in session artifacts and replay, preventing one
  large image from breaking every later turn in a resumed conversation.

## 0.25.0 - 2026-07-28

### Added

- **Scheduled loops.** `/loop 5m check whether CI went green` re-runs a prompt on
  a fixed interval or a 5-field cron schedule (`/loop --cron "0 9 * * 1-5" ...`)
  inside the current session. Iterations run only between turns while the session
  is idle, messages you type always take priority, and missed windows never pile
  up — one iteration runs when the agent goes idle, not one per skipped window.
  Loops are capped (100 iterations, 7 days by default), shown live in the status
  dashboard, saved with the session and restored on resume, and stopped by `Esc`,
  `/loop stop`, `/clear`, or a rewind. `--fresh` starts each iteration from a
  clean thread for long-running watchdogs, and `.kolega/loop.md` can commit a
  project's standard loop prompt and schedule. Also available headless via
  `kolega-code ask --loop`/`--loop-cron`.
- **Shareable session replay.** `kolega-code share export <session-id>` writes a
  self-contained bundle that plays a session back in any browser with pause,
  seek, turn-by-turn jumping, and 1x/2x/4x/max playback. Long idle gaps are
  compressed so a session with a break in it stays watchable. Secrets are
  scrubbed, local filesystem paths are stripped, and only tool output and images
  are included — opaque provider payloads such as reasoning signatures are never
  shared. The command prints exactly what it removed.
- **Built-in session server.** `kolega-code serve` exposes recorded sessions over
  HTTP and WebSocket, including a replay player, a generated OpenAPI reference at
  `/docs`, and a stream endpoint that replays a session's backlog and then follows
  it live, so a second client can attach to a running session and lose nothing on
  reconnect. Bound to loopback by default, with `--token` and `--bind` for use
  behind a private network or tunnel. Read-only.
- **Durable session event stream.** Sessions now record an ordered event stream
  alongside their conversation history, sharing one sequence space so UI activity
  and provider messages are correlatable. High-volume output is coalesced, large
  payloads are offloaded to content-addressed artifacts, and retention ceilings
  record an explicit truncation marker rather than losing data silently.
- Assistant responses, reasoning, and turn boundaries are now carried on the event
  stream. They previously reached only the terminal UI, which meant no other
  frontend could render a conversation.
- Added Anthropic Claude Opus 5 (`claude-opus-5`) with a 1M-token context
  window, 128K max output, vision input, and adaptive thinking with
  `low`/`medium`/`high`/`xhigh`/`max` effort levels.
- Added Fireworks Kimi K3 (`accounts/fireworks/models/kimi-k3`) with a 1M-token
  context window, 131K configured output, vision and tool-calling support, and
  max reasoning effort.

### Changed

- `AgentEvent` gained `session_id`, `workspace_id`, `thread_id`, `seq`,
  `elapsed_ms`, `artifacts`, and `schema_version`; `event_type` is now an open
  string rather than a closed literal, and `timestamp` is timezone-aware UTC.
  `fastapi`, `uvicorn`, `websockets`, and `pygments` are now direct dependencies.
  See `MIGRATION.md` for host applications embedding this package.

- Made Claude Opus 5 the default Anthropic long-context and thinking model.

## 0.24.1 - 2026-07-26

### Changed

- Updated provider SDK dependencies (`google-genai` and `openai`) for improved wire compatibility.

### Fixed

- Serialized Google Gemini tool execution results as user turns to comply with wire protocol requirements.

## 0.24.0 - 2026-07-24

### Added

- Added persistent Python and JavaScript eval kernels whose state survives
  between calls, with a loopback bridge for invoking agent tools from eval code.
- Added managed background shell sessions for development servers and other
  long-running processes.
- Added a private per-session scratchpad for temporary agent files.

### Changed

- Kept agent-created Git worktrees in the project's `.kolega/worktrees/`
  directory instead of using temporary system paths.

### Fixed

- Enabled mouse text selection and copying in the sidebar Terminal and Logs tabs.
- Announced eval environment provisioning only when provisioning actually starts.
- Corrected shell guidance for background processes so it no longer recommends
  unsupported ways to outlive the agent session.

### Security

- Updated and constrained eval bundle dependencies to resolve known
  vulnerabilities.

## 0.23.0 - 2026-07-23

### Added

- Added stable Google Gemini 3.6 Flash and Gemini 3.5 Flash-Lite model support,
  including model-specific thinking levels and omission of their deprecated
  sampling temperature parameter.
- Displayed each sub-agent's provider, model, and thinking effort in live status,
  completed transcript summaries, and the sub-agent inspector.

## 0.22.1 - 2026-07-22

### Fixed

- Eliminated post-edit LSP diagnostics delays by invalidating cached diagnostics
  immediately and avoiding redundant waits after successful edits.
- Hardened subagent dispatch guidance and schemas so optional model overrides are
  omitted by default and explicit overrides cannot contain blank route fields.
- Clarified that contingent future work remains ordinary task execution and does
  not authorize autonomous goal mode.

## 0.22.0 - 2026-07-22

### Added

- Bundled the `docx`, `pdf`, `pptx`, `review`, `skill-authoring`, and `xlsx`
  workflows from `kolega-skills` v0.2.1 so they are available out of the box.
- Added a top-level TUI `set_goal` tool so explicit user, Agent Skill, or host
  workflow instructions can enter the existing persistent autonomous goal loop
  without synthesizing a `/goal` command.
- Added atomic per-dispatch model overrides for built-in, custom, and Gigacode
  subagents, with credential-free model discovery and strict route validation.
- Allowed file-editing and LSP tools to operate on explicitly requested absolute
  and parent-relative paths outside the project while preserving permission and
  policy gates.

### Changed

- Exposed the active model's vision capability to every bundled agent prompt and
  prompt override.
- Made saved-session listings easier to resume with labeled IDs, chronological
  ordering, and a clear empty state.

### Fixed

- Bounded Gigacode delegation depth so direct workflow workers are leaves by
  default, with an explicit one-hop nested-agent opt-in. Built-in nested workers
  share the workflow lifetime-agent count and output-token budget; concurrency
  caps active execution chains and serializes nested dispatch within each direct
  worker. Completed spend blocks later launches while in-flight calls may produce
  bounded overshoot. Depth-2 recursion supports only built-in dispatch tools until
  opaque host `ToolExtension` callbacks have a workflow-aware accounting and depth
  protocol. Run totals and failed-agent artifacts now retain finalized nested or
  pre-failure output usage. Ordinary non-workflow extension and delegation behavior
  is unchanged, and no supported API, metadata schema, cache-key field, or artifact
  field was removed or renamed.
- Resolved relative shell-command working directories against the target project
  instead of the directory where Kolega Code was launched.
- Prevented model-facing shells from inheriting Kolega Code's own `uv run`
  virtualenv while preserving user-activated and project-local virtualenvs.

### Security

- Updated the documentation toolchain and `pyasn1` dependency to patched
  releases, clearing the known dependency alerts.

## 0.21.1 - 2026-07-20

### Changed

- Kept the terminal UI responsive in large sessions by bounding mounted
  transcript and subagent rows while preserving scrollback and navigation.

### Fixed

- Preserved the active model and reasoning effort when opening settings instead
  of allowing stale selector events to reset them.

## 0.21.0 - 2026-07-17

### Added

- Added `/rewind [turns-back]` to restore workspace files and conversation to
  their state before an earlier turn, with a pre-rewind snapshot captured for
  recovery.

### Fixed

- Replaced the leftover lime text-selection color in the docs with a
  theme-aware cyan.
- Hardened diagnostics file writes to avoid a CodeQL clear-text-storage false
  positive, creating log and sidecar files owner-only from the outset.

## 0.20.0 - 2026-07-17

### Added

- Added Kimi K3 as the default Moonshot model, with native vision, a 1M-token
  context window, fixed sampling parameters, and `max` reasoning effort.
- Added Kimi Coding Plan's tier-specific `k3` and `k3[1m]` model IDs.

## 0.19.0 - 2026-07-16

### Added

- Added private, project-scoped memory outside repositories, with bounded
  Markdown storage, model tools, startup context, linked-worktree sharing,
  `/memory` commands, settings controls, and a TUI browser and editor.

### Changed

- Pinned the MCP SDK to stable `1.28.1` and stopped globally enabling
  prerelease dependency resolution.
- Added the stable-lock `filelock` dependency required by project memory.

### Removed

- Stopped loading or modifying legacy repository `AGENT_MEMORY.md` files.
  Existing files are not automatically migrated to private project memory.

### Fixed

- Preserved separate OpenAI and ChatGPT Responses reasoning-summary parts so
  thinking summaries render as clean, separated lines.
- Fixed MCP 1.x stream, timeout, and camelCase result compatibility, and now
  report nested transport failures as credential-safe tool errors instead of
  opaque `TaskGroup` messages.

### Security

- Sanitized terminal-rendered control sequences and unsafe hyperlink metadata
  while preserving raw model, tool, and session content internally.

## 0.18.0 - 2026-07-14

### Added

- Added custom Markdown subagents with project and user discovery, YAML
  frontmatter configuration, safe tool and mode restrictions, and CLI/TUI
  commands for listing and validating definitions.
- Added GPT-5.6 Sol, Terra, and Luna to the OpenAI API-key and ChatGPT-subscription
  model catalogs, with vision and `none` through `max` reasoning effort.
- Added model-specific editing surfaces, including Codex-style `apply_patch`,
  Claude-style editing, and a reproducible multi-language benchmark corpus.
- Replaced mutable session snapshots with an append-only event journal that
  preserves more context across crashes, repairs incomplete tails, and lazily
  migrates existing saved sessions.
- Added guided first-run onboarding and a full-screen settings editor with
  staged validation, connection testing, and safe apply/discard controls.
- Queued messages can now steer an active agent turn at the next tool boundary
  instead of always waiting to start a separate turn.

### Changed

- GPT-5.6 Sol is now the default for the OpenAI API-key and
  ChatGPT-subscription providers.
- OpenAI and ChatGPT models now prefer `apply_patch`, while direct DeepSeek
  models prefer Claude-style edits; explicit edit-protocol choices remain
  respected.
- Corrected the reasoning-effort choices exposed for GPT-5.4 Mini.
- Refreshed the TUI settings, onboarding, and transcript presentation with
  clearer summaries, compact controls, and inline role glyphs.

### Fixed

- Prevented empty completed responses from creating blank subagent trajectory
  steps rendered as orphan role glyphs.

## 0.17.0 - 2026-07-10

### Changed

- Rebuilt the browser agent on a Playwright MCP-style accessibility-snapshot
  toolset (`browser_navigate`, `browser_snapshot`, `browser_find`,
  `browser_click`, `browser_type`, and more). Actions use stable element refs
  (e.g. `e12`) and return an updated snapshot, so the agent interacts
  deterministically without inventing CSS selectors or relying on screenshots.
- The browser agent now requires a vision-capable model. Models without image
  input support are rejected with guidance to choose a vision-capable model or
  inherit the default.

### Fixed

- Prevented `glob`, `search_codebase`, and LSP language detection from hanging
  on large or broad project directories by adding bounded, cancellable,
  timeout-limited workspace traversal.
- Normalized TUI transcript indentation for consistent rendering.

### Security

- Hardened browser URL validation to address CodeQL static-analysis findings.

## 0.16.1 - 2026-07-10

### Changed

- Rebuilt `web_fetch` as a fully local, content-type-aware pipeline with bounded
  HTTP retries, automatic quality-gated Trafilatura/Readability/DOM extraction,
  JSON/text/feed handling, and local PDF/Office conversion.
- `web_fetch` now returns grounded fast-model answers with verified page excerpts,
  long-content chunking, and a bounded extracted-content fallback when answering fails.

### Fixed

- `web_fetch` now reports HTTP, extraction, unsupported-content, scanned-document,
  and JavaScript-rendered SPA failures precisely instead of collapsing them into
  empty Trafilatura output, and UI progress failures no longer discard results.
- Removed the arbitrary 512-character answer clipping and first-100,000-character
  page truncation that could omit valid answers near the end of a resource.

## 0.16.0 - 2026-07-09

### Added

- Added support for xAI Grok 4.5 (`grok-4.5`): 500K-token context, vision input,
  and `low`/`medium`/`high` reasoning effort. Selectable in the Settings UI,
  `/model` picker, CLI flags, and env vars; now the default `xai` model.
- Send a stable `x-grok-conv-id` header on xAI Chat Completions requests so
  multi-turn agent loops pin to a cache-warm server (xAI prompt-caching guidance).
- Added session-scoped workspace snapshots for agent file mutations: `snapshot`
  (list/show/create/restore, including `snapshot_id='latest'` undo) and `resolve`
  for applying or discarding pending `lsp_edit` preview actions. Restore refuses
  on post-snapshot drift unless `force=true`.
- Improved TUI usability inside tmux/screen when Shift-modified keys never reach
  the app: `/attach` with no path pastes an image from the system clipboard,
  `Alt+V` is a portable image-paste binding alongside `Ctrl+Shift+V`, startup
  help highlights `Ctrl+J` / `/plan` / `/build` fallbacks, and a one-time
  startup hint appears under tmux. Documented optional tmux extended-keys config
  under Troubleshooting.

### Fixed

- Prevented a TUI crash when pasting long multi-line text into the composer
  (`OSError: File name too long` from treating paste content as a path).
- Stopped advertising host lifecycle `initialize` as a model-callable tool while
  keeping it available for CLI/TUI startup (LSP setup).
- Bumped `lxml-html-clean` to 0.4.5 (and transitive `lxml` to 6.1.1) to clear
  GHSA-4jhm-jv67-739f from the dependency audit.

## 0.15.0 - 2026-07-07

### Added

- Added Language Server Protocol (LSP) integration with an agent-callable
  read-only `lsp` tool (diagnostics, go-to-definition, references, hover,
  document/workspace symbols, and status) and a trusted `lsp_edit` tool for
  rename, formatting, and code actions. The `edit`, `multi_edit`, and `write`
  tools now append LSP diagnostics to their results, with a `/lsp` status
  command, detected-language status in the TUI wordmark, and a Settings toggle.
- Added bounded skill metadata rendering with a context-aware token budget.
  The prompt catalog now uses skill name and description only, descriptions are
  truncated before skills are omitted, and `list_skills` is queryable with
  `max_results`.
- Documented composable workflow shapes in the Gigacode orchestration guide.

## 0.14.0 - 2026-07-03

### Added

- Adopted Pyright static type checking (basic mode) across the codebase.
  Pyright runs in pre-commit and CI, catching type errors before runtime. The
  `[tool.pyright]` configuration lives in `pyproject.toml`. Run locally with
  `uv run pyright`.
- Added support for Anthropic Claude Fable 5 (`claude-fable-5`) and Claude Sonnet 5
  (`claude-sonnet-5`): 1M-token context, 128K max output, vision input, and
  adaptive thinking with `low`/`medium`/`high`/`xhigh`/`max` effort levels. Both
  are selectable in the Settings UI, `/model` picker, CLI flags, and env vars.
- Added a `/goal` slash command that sets an autonomous completion condition the
  agent works toward. After each turn, a read-only investigation sub-agent
  verifies whether the goal is met; if not, the agent is nudged to continue
  automatically until the goal is met, a turn cap is hit, or the user
  pauses/cancels. Also available as `kolega-code ask --goal <condition>` for
  run-to-completion from the CLI. Goal state persists with the session.

### Fixed

- Handled CRLF line endings in the edit, multi_edit, and write tools so diffs
  and patches apply correctly on Windows-originated files.
- Showed full diffs on the session changes screen instead of a capped preview.
- Kept the turn worker alive during goal verification so the agent does not
  stall while checking autonomous goal conditions.

## 0.13.0 - 2026-07-02

### Added

- Added first-class MCP (Model Context Protocol) support in the CLI and TUI,
  including server settings management.
- Persisted plan artifacts so they survive across CLI invocations.

### Changed

- Made session diff refreshes incremental and asynchronous for smoother TUI
  performance.

### Fixed

- Hid queued follow-up messages from the transcript view.
- Polished status card spacing and made the context-full note generic.
- Avoided tool dispatcher input name collisions and excluded internal tool
  collection methods from dispatch.
- Hardened MCP credential handling, status logging, config output, and server
  settings reliability.
- Preserved gigacode enabled state across session resume.
- Corrected the GPT-5.5 context window to 272K on the Codex backend.

## 0.12.0 - 2026-06-30

### Added

- Added local always-on diagnostics and watchdog support, including `/bug` output
  packaged as a single zip for issue reports.
- Made `search_codebase` regex-by-default and backed it with ripgrep for more
  capable code searches.

### Changed

- Consolidated file-editing tools into a single edit tool interface.
- Reduced per-session memory usage by deferring heavy LLM imports.
- Relicensed the project under the Apache License 2.0.

### Fixed

- Prevented token counting from freezing the UI during LLM activity.
- Improved sub-agent stream handling so long streams accumulate efficiently.
- Replayed reasoning through native provider fields for OpenAI-compatible
  providers.
- Cleaned up duplicate/conflicting footer shortcuts in the TUI.
- Hardened diagnostics crash-log handling and secret scrubbing.

## 0.11.1 - 2026-06-26

### Added

- Made images `@`-mentionable in the TUI and moved file-index walking off the
  event loop.

### Fixed

- Routed DeepSeek through the OpenAI-compatible `/v1` endpoint.
- Bounded LLM streaming timeouts and added retry handling for transport errors.
- Prevented DeepSeek stream freezes in the TUI.

## 0.11.0 - 2026-06-26

### Added

- Added queued follow-up messages in the TUI so users can submit additional
  prompts while an active turn is still running.

### Changed

- Moved task-list status into the sidebar and refined sidebar presentation.
- Updated documentation and positioning copy for gigacode and queued follow-up
  messages.

## 0.10.0 - 2026-06-25

### Added

- Added a session changes inspector to the TUI that shows git diffs for the
  current session, renders added files as diffs, presents an empty state, and
  hides captured edit events.
- Added project prompt overrides, including variable rendering, override status
  shown at startup, validation, and selective dump support.

### Fixed

- Preserved Ollama Cloud reasoning provider metadata.
- Ignored project `.dotenv` files when loading model config.
- Stabilized terminal rendering artifacts in the TUI.
- Restored the generated root CLI help.
- Surfaced prompt override render errors.

### Changed

- Split the LLM specs module into a package for maintainability.

## 0.9.0 - 2026-06-24

### Added

- Added Ollama Cloud as a supported provider, including its model catalog and reasoning-field capture.

### Fixed

- Clarified the disconnected state shown on first run when no provider is configured.

## 0.8.4 - 2026-06-24

### Added

- Added minimal GitHub issue templates for bug reports and feature requests.
- Added project links (homepage, documentation, changelog, security) to package metadata.
- Added pre-commit configuration and a repository coverage badge.
- Added Ruff lint/formatting checks and dependency vulnerability auditing to CI.
- Added coverage reporting and SBOM/provenance attestation to the release workflow.

### Changed

- Hardened local state file permissions for settings, sessions, and project permission files.
- Hardened the release workflow with lockfile-backed installs, version parity checks, and artifact smoke tests.
- Split and reformatted oversized test modules to keep the suite maintainable.
- Reduced the Logs and Terminal TUI scrollback caps to 2000 lines for better performance.
- Updated GitHub Actions to Node 24-compatible versions.

### Fixed

- Fixed the chat composer to auto-grow as text wraps across multiple lines.
- Fixed `ctrl-u` so it clears multiline composer drafts.
- Fixed composer select-all shortcuts.
- Fixed prompt-option focus handoff so focus returns from the composer correctly.
- Fixed chat focus restoration after the app resumes or a turn is cancelled.
- Fixed runtime output clearing when a planning thread is reset.
- Optimized planning sidebar markdown rendering to reduce lag.

## 0.8.3 - 2026-06-23

### Fixed

- Persisted TUI permission mode across sessions.
- Updated the `idna` dependency to a patched version.

### Changed

- Externalized the TUI stylesheet.
- Moved tests into the top-level `tests/` directory.

## 0.8.2 - 2026-06-22

### Added

- Improved gigacode workflow transcript artifacts.
- Documented branch and pull request naming guidance.
- Documented the optional logs sidebar flag.

### Fixed

- Fixed long TUI approval prompt layout.
- Fixed transcript jump-to-bottom locking.

### Changed

- Optimized sidebar terminal/log rendering and streaming render updates.
- Moved TUI session persistence off the event loop.
- Refactored the CLI TUI package layout and controller mixins.

## 0.8.1 - 2026-06-21

### Added

- Added an optional agent iteration cap.

### Changed

- Migrated the API-key OpenAI provider to the Responses API.
- Preserved OpenAI Responses reasoning continuity.
