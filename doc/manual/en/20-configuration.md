\newpage

# Configuration

`orangu` uses an INI configuration file.

## Interactive setup (`--init`)

Run `orangu --init` (short form `-i`) to generate the configuration
interactively instead of editing the file by hand:

```sh
orangu --init
```

The wizard:

1. Asks for the **Endpoint** (the server `endpoint`, default
   `http://localhost:8100`). An entry without a scheme, such as
   `localhost:8100`, gets `http://` prepended.
2. Queries the server's `/v1/models` endpoint and pre-fills the first
   advertised model as the **Model** value; if no model can be detected, the
   prompt has no default and you enter one yourself.
3. Walks every `[orangu]` and server option, showing its default in
   `[brackets]`. Press Enter to keep the default. Boolean options accept
   `Yes`/`Y`/`No`/`N` (case-insensitive).
4. Reports which [optional external tools](#optional-external-tools) it
   detects (`git lg`, `delta`, `bat`, `gh`, and `glab`). Each is shown as `No`
   when the tool is absent, `Yes (Used)` when it is installed and configured to
   be used, or `Yes (Not used)` when it is installed but not yet wired up — for
   example `delta` installed but not set as your Git diff pager. See
   [Optional external tools](#optional-external-tools) for how each one is
   activated.
5. Installs bundled skills into `~/.orangu/skills/` when they are not already
   present. At the moment this includes `debugging`. Likewise installs the
   comment templates into `~/.orangu/comments/`, leaving any that already
   exist untouched: the ones the committer merge flow posts — `merged.md`,
   `squashed-merged.md`, `rebased-merged.md`, `squashed-rebased-merged.md`,
   `please-rebase.md`, `please-squash.md`, `please-squash-rebase.md`, and
   `welcome.md` — and `crossport.md`.
6. Shows the resulting configuration and asks for confirmation before writing.

The server is `orangu-server`. Only values that differ from their
default are written, so the generated file stays minimal. It is written to
`~/.orangu/orangu.conf`, creating `~/.orangu/` if needed and overwriting any
existing file. Bundled skills are written to `~/.orangu/skills/<skill>/SKILL.md`
and are left untouched when the file already exists.

## Agent Skills

orangu supports Agent Skills: directories containing a `SKILL.md` file with
YAML frontmatter and markdown instructions. Skills are discovered from four
locations:

1. `~/.orangu/skills/`
2. `~/.agents/skills/`
3. `<workspace>/.orangu/skills/`
4. `<workspace>/.agents/skills/`

Project skills override user skills with the same name. The `/skills` command
lists the discovered skills. A skill can be invoked explicitly with
`/skill-name`; for example, the bundled `debugging` skill is typically
available after `--init`:

```text
/debugging reproduce the failing request path and identify the root cause
```

See the Skills chapter for how to write instruction-only skills, skills with
helper files, and skills that compile helper code.

## Startup connectivity

The terminal UI renders immediately on launch — it never waits on a network
check first. The header's `Server`/`Model` rows show a white dot while
connectivity is still being resolved in the background, turning green or red
within a moment.

If the default server (`[orangu] server = ...`) doesn't respond, orangu
automatically tries the other configured server sections in turn and
switches to the first one that does, printing "Switched to server: `<name>`"
to the output window. If none of them respond either, it stays on the
default (which then shows red, as usual). This happens once, at startup;
`/server` still switches on demand exactly as before.

## Log file

orangu appends timestamped warnings to `~/.orangu/orangu.log`. The banner shows
whether the server and model are available at startup; the log says why when they
are not, for example a refused connection or a rejected API key.

## Per-session server and model

Each workspace tab keeps its own active server, model, and endpoint. A `/server`
or `/model` command in one tab does not affect any other tab, and switching tabs
restores the server and model that were active there.

These choices are persisted automatically. When you run `/server` or `/model`,
the selected values are written to the session's settings file:

```
~/.orangu/sessions/<UUID>/settings
```

The next time that session is resumed — whether in a new run or after a tab
switch away and back — orangu restores the server and model from there. No
manual config files are needed.

\newpage

## `[orangu]`

The main section selects the default server and client-wide limits. The
`server` key names the server section that holds the host information:

```ini
[orangu]
server = main-server
model = ggml-org/gemma-4-E4B-it-GGUF
timeout = 1800
max_tool_rounds = 10
review_max_tokens = 512
code_max_tokens = 0
theme = classic
```

| Key | Required | Description |
| :-- | :-- | :-- |
| `server` | Yes, if multiple servers exist | Name of the default server section |
| `model` | No | General default model name. Used unless the selected server defines its own `model`, which takes precedence |
| `timeout` | No | Request timeout in seconds. The default is `1800` |
| `max_tool_rounds` | No | Maximum tool-calling turns before the client aborts the prompt |
| `review_max_tokens` | No | Response-token cap for each `/auto_review` request. Defaults to `512`; `0` disables the cap. Raise it (e.g. `2048`) when the review model thinks before answering |
| `code_max_tokens` | No | Response-token cap for normal chat and tool responses. Defaults to `0` (no cap) |
| `compile_workers` | No | Parallel job count `/build` passes to toolchains that support one (e.g. `make -j`, `meson compile -j`, `cargo --jobs`). Defaults to `0`, meaning unused: no job flag is passed and each toolchain falls back to its own default |
| `quotes` | No | Quote set shown while the model is thinking. Defaults to `none`. Options: `none`, `star_trek`, `star_wars`, `marco_pierre_white`, `gordon_ramsay`, `calvin_and_hobbes`, `sun_tzu_mandarin`, `sun_tzu_english`, `attila_the_hun`, `all` |
| `width` | No | Virtual terminal width in characters. Controls the layout canvas for `/show_file` output. Defaults to `512` |
| `banner` | No | Horizontal placement of the banner. Defaults to `left`. Options: `left`, `center`, `right` |
| `theme` | No | Global default UI theme. Defaults to `classic`. Built-ins are `classic`, `modern_dark`, `modern_light`, `oranguday`, `tokyonight`, `rosepine-moon`, `high_contrast` and `monochrome`; `random` draws one of the available themes at each launch. User themes are loaded from `~/.orangu/themes/*.theme` |
| `drop_down` | No | Enable the autocomplete dropdown for slash commands. Defaults to `on`. Options: `on`, `true`, `1`, `off`, `false`, `0` |
| `word_wrap` | No | Wrap long lines in the main TUI, `/show_file`, `/review`, and `/auto_review` windows. Defaults to `off`; set it to `on` to wrap at the visible width. Options: `on`, `true`, `1`, `off`, `false`, `0` |
| `mouse` | No | Enable mouse capture in the terminal. When `true` (the default), the TUI handles the mouse itself: the wheel scrolls, a drag selects text and copies it to the clipboard on release, and a double-click copies the word under the pointer or folds a collapsible section. Hold **Shift** while clicking/dragging to use the terminal's own selection instead. Set to `false` to disable all mouse handling and leave the mouse to the terminal. See the Terminal chapter |
| `workspaces` | No | Placement of the workspace tabs. Defaults to `top`. Options: `top`, `bottom`, `left`, `right`. See the Workspaces chapter |
| `feedback` | No | Show a green or red dot in the output window after each command to indicate success or failure, blink an `orangu ●` progress title and ring the terminal bell when a `/auto_review` finishes. Defaults to `off`. Options: `on`, `true`, `1`, `off`, `false`, `0` |
| `prime` | No | When a TUI tab opens a fresh session, send its opening — the system prompt and tool definitions every turn starts with, ~1900 tokens on `gemma-4-E2B` — to the server as a one-token request in the background, so the server has it prefilled by the time the first prompt is typed. Measured on the CIX P1: the first turn of a fresh server goes from a full prefill to the cached one. Defaults to `on`. Options: `on`, `true`, `1`, `off`, `false`, `0` |
| `speech_language` | No | Language you speak after `Ctrl+S`, as an ISO 639-1 code such as `en`. Defaults to `auto`, which detects it; a TinyASR model needs a code |
| `reply_language` | No | Language the model answers in, as an ISO 639-1 code. Defaults to `same`, which leaves it to the model |
| `output` | No | `speech` also reads each final answer aloud, on a server with a `tts` model. Defaults to `text` |
| `auto_send` | No | Send a spoken message as soon as it is transcribed. Defaults to `on`; `off` leaves it in the input to edit. Options: `on`, `true`, `1`, `off`, `false`, `0` |
| `auto_rebase` | No | Automatically rebase the branch before `/pull_request` if it is behind the base. Defaults to `off`. Options: `on`, `true`, `1`, `off`, `false`, `0` |
| `auto_squash` | No | Automatically squash commits before `/pull_request` if more than one commit is ahead of the base. Defaults to `off`. Options: `on`, `true`, `1`, `off`, `false`, `0` |
| `merge_commit` | No | Allow merge commits. Off: `/merge` only fast-forwards (and merges through the forge with `--rebase`), and `/push` refuses to publish a merge commit, so the history stays a straight line. On: `/merge` makes a merge commit when the branch cannot fast-forward, and `/push` lets merge commits through. Defaults to `off`. Options: `on`, `true`, `1`, `off`, `false`, `0` |
| `terminal` | No | Launch command used to open `$EDITOR` for terminal editors in a new window for `/open_file` (for example `xterm -e` or `kitty`). When unset, a terminal emulator is auto-detected |
| `platform` | No | Code-hosting platform driven for `/pull`, `/pull_request`, `/merge`, and `/comment`. Defaults to `github` (uses the `gh` CLI). Options: `github`, `gitlab` (uses the `glab` CLI) |
| `web_search` | No | Where `research_web` (and custom agents with `WebSearch`) search: a comma-separated list of SearXNG base URLs and the engines `duckduckgo`, `bing` and `google`, tried in order with every SearXNG instance first, for example `http://localhost:8888, duckduckgo, bing`. Defaults to `duckduckgo, bing, google`; `off` disables web search. See **Web research** in the Tools chapter |
| `compact_at` | No | Compact the conversation after a turn that leaves it at least this percent full of the model's context, 0 to 100: first the same pass as `/compact`, then, if it is still that full, a summary of the earlier turns in their place. Defaults to `85`; `0` never compacts. See **Context gauge** in the Terminal chapter |
| `subagent_depth` | No | How many levels of subagents may run below the main conversation, 1 to 10. Defaults to `3`; `1` lets no subagent start another. See **Agents that start agents** in the Tools chapter |
| `knowledge` | No | Knowledge bundles (Open Knowledge Format) to read besides the ones in `~/.orangu/knowledge/` and `<workspace>/.orangu/knowledge/`: a comma-separated list of directories, relative to the workspace unless absolute or starting with `~`. Empty by default. See the Knowledge chapter |
| `ssh` | No | Who approves the hosts `use_ssh` logs in to: `prompt` asks you once per host per conversation and refuses where nobody can answer, `auto` does not ask, `deny` does not offer the tool. Defaults to `prompt`. See **SSH** in the Tools chapter |
| `shell` | No | How a shell command the model writes may run: `auto` runs it at once with your own rights, `prompt` asks you first and refuses where nobody can answer, `sandbox` runs it in bubblewrap with only the workspace writable (Linux; elsewhere it asks), `deny` does not offer the tool. Scheduled jobs always use `auto`. Defaults to `auto`. See **Shell policy** in the Tools chapter |
| `shell_network` | No | Whether commands in the sandbox (`shell = sandbox`) reach the network. Defaults to `off`. Options: `on`, `true`, `1`, `yes`, `off`, `false`, `0`, `no` |
| `subagent_background` | No | `true` runs subagents in the background unless a call says `background: false`; their reports arrive later as messages of their own. Defaults to `false`: the model waits for each subagent unless it asks otherwise. Applies to interactive sessions. See **Background subagents and tasks** in the Tools chapter |
| `system_prompt` | No | Override the base system prompt sent to the model. When empty (the default) orangu uses its built-in coding-assistant prompt. The discovered Agent Skills index is appended to whichever prompt is in effect |
| `review_confidence_threshold` | No | Minimum confidence score (0–100) for `/auto_review` findings; findings below this threshold are silently dropped. Defaults to `80`. Set to `0` to disable filtering |
| `security_confidence_threshold` | No | Minimum confidence score (0–100) for `/auto_review` Security findings. Those below `review_confidence_threshold` but at or above this are kept and marked `needs verification`. Defaults to `50`; `0` keeps every one. See **Security checks** in the Core Tools chapter |
| `review_sanitize` | No | When `/auto_review` builds the reviewed C/C++ project with sanitizers and runs its tests: `deep` when a changed C/C++ file is reviewed in Deep mode, `always` whenever a C/C++ file is reviewed, `off` never. Defaults to `deep`. See **Memory checks for C and C++** in the Core Tools chapter |
| `review_sanitize_timeout` | No | Wall-clock limit for that sanitizer pass, in seconds. Defaults to `1800` |
| `review_sanitize_alloc_failures` | No | How many times the sanitizer pass reruns the tests with an allocation failing (rerun `n` fails the `n`th allocation of every test process). Defaults to `8`; `0` turns it off |
| `compression` | No | Enable the built-in compression layer: context deduplication, file-read stubbing, and shell-output compression. Defaults to `on`. Options: `on`, `true`, `1`, `off`, `false`, `0`. See the Compression chapter |
| `auto_downsample_lines` | No | Line count above which an unbounded file read is returned as signatures instead of the whole file, with a note saying so. Defaults to `300`; `0` reads every file in full. Only applies while `compression` is on, and never to a read that asked for a `mode` or a line range |
| `diff_file_cap` | No | Maximum number of files kept when a `git diff` is compressed. Defaults to `20`. See the Compression chapter |
| `world_state_max_bytes` | No | Ceiling on the `world_state_changes` fragment prepended to a turn when the working tree has changed, in bytes. Defaults to `8192`; `0` disables the cap. See [Workspace change budget](#workspace-change-budget) |
| `semantic_budget_tokens` | No | Token budget for the code chunks `/search` injects into a turn. Hits are added in rank order until the next one would exceed it, so the cap bounds what semantic search costs in context rather than the number of results. Defaults to `16384`; the top hit is always kept |
| `diagnostics` | No | After a round of tool calls that edited files, run the workspace's checker and show its errors to the model with that round's results. Defaults to `on`. Options: `on`, `true`, `1`, `off`, `false`, `0`. See [Diagnostics after edits](#diagnostics-after-edits) |
| `diagnostics_command` | No | Command to run instead of the detected checkers, through the shell, in the workspace. Its output is read as `file:line[:column]: message` lines. Unset by default |
| `diagnostics_timeout` | No | Seconds a check may take before it is stopped and the round reported as unchecked. Defaults to `120` |
| `diagnostics_lsp` | No | Collect errors for edited files from language servers found on PATH. Defaults to `on` |
| `diagnostics_lsp_<extension>` | No | Override a server executable for a supported extension, or set it to `off` |

### Diagnostics after edits

When a round of tool calls changes files, orangu runs the workspace's own
checker once and adds its errors to the last tool result of that round, so the
model sees what it broke before it moves on. Only checkers whose files were
edited run:

| Project | Edited files | Checker |
| :-- | :-- | :-- |
| `Cargo.toml` | `.rs`, `Cargo.toml` | `cargo check --all-targets` |
| `go.mod` | `.go`, `go.mod` | `go vet ./...` |
| `tsconfig.json` with a local `node_modules/.bin/tsc` | `.ts`, `.tsx`, `.mts`, `.cts` | `tsc --noEmit` |
| any | `.py` | a syntax check of the edited files, without writing bytecode |

Only errors are reported, errors in the edited files first, at most ten per
check. When the errors are the same as after the previous round, a one-line
note says so instead of repeating them. A checker that is not installed is
skipped. Set `diagnostics_command` to use your own checker (for example
`make check`), or `diagnostics = off` to turn the feature off.

Language server diagnostics supplement the compiler checks. Rust uses the
existing incremental `cargo check`; Orangu does not start rust-analyzer.
Orangu detects Python, Go, JavaScript, TypeScript, C and C++ by file extension
and looks for `pyright-langserver`, `gopls`,
`typescript-language-server` or `clangd` on PATH. Only errors for the edited
file are reported. Missing servers are skipped. A server that times out,
fails, or lacks the project's build context produces a `diagnostics
unavailable; file not checked` note, rather than a clean result. The
existing compiler checks still run.

With `shell = sandbox`, language servers use the same sandbox and
`shell_network` setting as the compiler checks. If the sandbox is
unavailable, language servers are skipped and the affected files are
reported as unchecked.

Each probe owns its server process, so a timed-out probe cannot contribute
diagnostics to a later edit. Background indexing progress does not block
diagnostics. JavaScript and TypeScript push reports wait for two seconds of
silence after the last report and are
marked potentially incomplete because the server does not signal completion.

C and C++ checks require `compile_commands.json` beside the file, in a
workspace ancestor, or in its `build` directory. `compile_flags.txt` beside
the file or in an ancestor is also accepted. Without build flags, clangd
is not started and missing-header diagnostics are not guessed.

Python checks require a project `.venv` or `venv`, or an active
`VIRTUAL_ENV` or `CONDA_PREFIX`. The environment is checked using its files and import directories. Its
interpreter is never launched or passed to Pyright. An explicit `venv` and `venvPath` in
a JSON `pyrightconfig.json` take precedence. Environment declarations that
cannot be resolved, including extended or non-JSON configurations, leave
the LSP check unavailable instead of falling back to a different environment.
Pyright can use a host Python from PATH outside the workspace to find
system paths. The existing Python syntax check still runs.

Build-context and Python-environment discovery is cached for the conversation,
including unavailable results, separately for each edited-file directory.
It is refreshed when a tool edits `compile_commands.json`, `compile_flags.txt`,
`pyrightconfig.json`, `pyproject.toml` or `pyvenv.cfg`. Changes made outside
Orangu require a new conversation to refresh this metadata. File contents and
diagnostic results are always checked again.

The LSP round uses `diagnostics_timeout`, capped at twenty seconds and
four server starts per round. Each file gets up to five seconds.
The report counts errors beyond the display limit and identifies files
skipped by these budgets.

Set `diagnostics_lsp = off` to keep compiler checks only, or use a setting
such as `diagnostics_lsp_py = off` to skip one extension. To replace a server,
use its executable name or path, with the same stdio arguments as the
default server. A custom `diagnostics_command` replaces both built-in checks.

The first `cargo check` of a large workspace can take longer than
`diagnostics_timeout`; later rounds are incremental.

### Workspace change budget

Every interactive turn taken after the working tree changed carries a
`world_state_changes` fragment describing the change. That fragment is
**prefilled by the server**, so its size is response latency, not just context:
on a small local model a few hundred bytes cost milliseconds and a few hundred
kilobytes cost minutes.

`world_state_max_bytes` is the hard ceiling on it. Raise it if you want the
model to see more of a large working diff without asking; lower it if the first
turn after each edit feels slow. Two lower limits apply before it — untracked
files above 4 KiB are announced rather than inlined, and smaller ones are cut to
80 lines — so the ceiling is rarely the binding constraint in an ordinary
workspace. The Compression chapter describes the whole path.

### Response-token caps

`review_max_tokens` and `code_max_tokens` bound how long a model response may
get. Each is sent to the server as the `max_tokens` field of the chat
completion request, so the server stops generating when the cap is reached —
the request does not fail, the response is simply cut off at that point. A
value of `0` disables the cap entirely: no `max_tokens` field is sent and the
server's own default applies. Like `timeout` and `max_tool_rounds`, both keys
are client-wide and apply to every configured server.

The two caps cover the two kinds of request the client makes:

- **`review_max_tokens`** applies to every `/auto_review` request — the
  per-file category reviews and the final whole-change pass. The default of
  `512` fits the requested format (a verdict plus at most five one-line
  findings) comfortably, and exists so a review can never generate unbounded
  output: a runaway or endlessly deliberating model is cut off rather than
  stalling the run.
- **`code_max_tokens`** applies to the normal conversation — prompts typed at
  the input window, including tool-calling turns. It defaults to `0` (no cap)
  because coding answers are open-ended: explanations, diffs, and file
  contents can legitimately be long. Set it only when a model tends to ramble
  or you want a hard latency bound per response. Note that `0` does not mean
  *unbounded* — it means the **server** chooses, and `orangu-server` answers
  with `8192` (see the HTTP chapter).

**A cut-off answer says so.** Whichever cap is reached, the server reports
`finish_reason: "length"` and `orangu` prints
`[answer cut off at the server's response-length cap …]` under the timings.
This matters most on a tool-calling turn: a file's contents travel *inside*
the tool call, and a call cut off mid-argument never closes, so it is not
recognised as a call at all — nothing runs, nothing is written, and the
half-finished file arrives as ordinary text. If you see that notice where you
expected a file, raise `code_max_tokens`.

**Reasoning ("thinking") models need a larger review cap.** A model's hidden
thinking tokens count against `max_tokens`, so with the default `512` a model
that deliberates at length can be cut off before it emits its verdict. Such a
truncated review is handled safely — a response with no verdict and no
findings is recorded under **Overall** as a failed category review and the
file keeps its white (unreviewed) box, so a truncation can never silently
approve a file — but the review is wasted. When reviewing with thinking
enabled, raise the cap so the answer survives the thinking:

```ini
[orangu]
review_max_tokens = 2048
```

Conversely, for the fastest reviews disable thinking on the server
(`orangu-server --reasoning-budget 0` together with
`--chat-template-kwargs '{"enable_thinking": false}'`) and keep the default
`512` — the cap then almost never binds and only guards against runaways.

### Themes

The global default theme is configured in `[orangu]`:

```ini
[orangu]
theme = classic
```

Built-in themes are shipped inside the binary: `classic`, `modern_dark`,
`modern_light`, `oranguday`, `tokyonight`, `rosepine-moon`, `high_contrast`
and `monochrome`. `modern` is accepted as a short name for `modern_dark`.
`monochrome` is what orangu uses when the `NO_COLOR` environment variable is
set (see **Accessibility** in the Terminal chapter).

`random` is not a palette of its own: it draws one of the available themes —
the shipped ones plus anything in `~/.orangu/themes` — when it is applied, and
holds it for the rest of the run, so the UI never reshuffles mid-session. The
configuration or session value stays `random`, so the next launch draws again.

A theme selects both a palette and a *chrome* — the screen furniture around
the content:

| `chrome` | Frame |
| :-- | :-- |
| `classic` (the default) | The boxed ORANGU banner pinned to the top of the screen, placed by the `banner` key; the output window directly below it at full width; and full-width separators above and below the input window |
| `modern` | The banner only on the empty landing screen; an inset output window; code blocks drawn in a box; and a rounded input box |

Both frames share the rest: the input window carries a bare `> ` prompt, and
closes with the same status line, which shows the branch on the left, a
centered `Graph:` / `Pending:` group, and the model name flush right.

`classic` and the `modern_*` themes differ only in this: they are the same UI
in the two frames, so `theme = modern_dark` is the way to keep the
Ratatui-native look while `theme = classic` reproduces the original one.

Custom themes live in:

```text
~/.orangu/themes/<name>.theme
```

A theme file is `key = value` lines. Colours are `#RRGGBB`, or `default` to
leave the terminal's own colour in place; styles accept `fg:`/`bg:` colours
plus `bold`, `italic`, `underlined` and `reversed`. The `chrome` key takes
`classic` or `modern`.

**Every key is optional, and `classic` is the base.** Whatever a file leaves
out keeps its classic value, so a theme that only wants a different link colour
is one line long:

```ini
highlight = fg:#66b2ff
```

That also means a palette-only theme never changes the layout by accident, and
that adding a key in a later release never invalidates the theme files already
on disk. A key that isn't recognized is an error rather than a silent no-op, so
a typo can't quietly fall back to the classic value.

You can switch the current session with `/theme <name>`. That writes a session override to:

```text
~/.orangu/sessions/<UUID>/theme
```

Naming the theme `orangu.conf` already asks for drops the session override instead of pinning a copy of it, so the session goes back to following the global `[orangu].theme`. The command completes built-in themes and user theme files. The startup option `-t`/`--theme <name-or-path>` applies a theme only for that process and takes precedence over the global and session settings.

### The session's licence

The licence generated files are written under is a session setting too, but it
is not configured here: it is read from the *workspace* — its manifest's
`license` field, then its `LICENSE`/`COPYING` file, then MIT as the default —
and overridden for the session with `/license <spdx> [<holder>]`. That writes:

```text
~/.orangu/sessions/<UUID>/settings
```

as `license` and `license_holder`, beside the session's `server` and `model`,
and is restored on resume or when you switch back to that workspace tab.
`/license auto` clears it and `/license none` turns headers off. See the
*Core tools* chapter.

## Server sections

Each server is a named section. The section name is what `[orangu].server`
points to, and it carries the host information for that server:

```ini
[main-server]
endpoint = http://localhost:8100/v1
model = ggml-org/gemma-4-E4B-it-GGUF
```

| Key | Required | Description |
| :-- | :-- | :-- |
| `endpoint` | Yes | `orangu-server` URL (its OpenAI-compatible API) |
| `model` | No | Model identifier used in chat completion requests. Overrides the general `[orangu].model` when set |
| `api_key` | No | API key sent as `Authorization: Bearer <key>` on every request to the server. Required when `orangu-server` runs with `--api-key` |
| `role` | No | A specific role this server fulfills. Valid roles are: `all` (default), `code`, `review`, `explorer`, and `embeddings`. If a specific subsystem needs a server and one is tagged with its role, it will use that server instead of the default. `embeddings` designates the server that embeds code for semantic `/search`; an `all` server also serves it, and search auto-enables when that endpoint responds at startup. Ignored behind a confirmed orangu-coordinator — it alone decides which model backs each role, so a single server section is enough there |
| `model_verbosity` | No | How chatty this server's model should be. Defaults to `normal`. Options: `terse`, `normal`, `verbose`. It is a per-server key: writing it in `[orangu]` has no effect |
| `speech` | No | The speech-to-text model's name, sent as `model` on `/v1/audio/transcriptions`. Set it when the server loads one; it turns on `Ctrl+S` (see _Speech recognition_) |

- At least one of `[orangu].model` or a server's own `model` must be set, so every server resolves to a non-empty model
- The endpoint may be configured either with or without `/v1`
- The client normalizes the endpoint internally before calling `/v1/chat/completions`
- Set `api_key` when the server requires authentication, for example `orangu-server --api-key <key>`. The key is sent as a bearer token on every request, including the `/v1/models` probe
- Each server section must use a unique `endpoint`; `http://x` and `http://x/v1` are treated as the same host
- Use `/server` to switch between the configured servers at runtime; Tab completion lists every server section
- Set `feedback = on` in `[orangu]` to show a green or red dot in the output window after each command completes, and to blink an `orangu ●` title and ring the terminal bell while/when a `/auto_review` runs and finishes

## Sample file

The distributed sample lives at:

```text
doc/etc/orangu.conf
```

It ships with `orangu-server` sections and a 30-minute timeout suitable for local tool-calling workloads.

## MCP servers

Use a `[mcp.<name>]` section for an already-running Streamable HTTP MCP
service (`endpoint`, which normally ends in `/mcp`) or for a stdio server that
orangu starts itself (`command`). Setting `mcp = true` in a section is a
shortcut for an HTTP service.

```ini
[mcp.weather]
endpoint = http://localhost:9000/mcp
timeout = 30
approval_mode = writes

[mcp.files]
command = npx
args = -y @modelcontextprotocol/server-filesystem .
approval_mode = writes
```

| Key | Required | Description |
| :-- | :-- | :-- |
| `endpoint` | One of `endpoint` or `command` | Streamable HTTP URL of the running service, normally ending in `/mcp` |
| `command` | One of `endpoint` or `command` | Program to start as a stdio server, such as `npx`, `uvx` or `docker`. On Windows, `.cmd` shims such as `npx.cmd` are found on `PATH` |
| `args` | No | Arguments for `command`, separated by spaces. `"…"` or `'…'` keeps spaces in one argument; a backslash is literal, so Windows paths need no escaping |
| `env` | No | Variables for `command`, as `KEY=value` words added to orangu's own environment |
| `cwd` | No | Directory to start `command` in, relative to the workspace. Defaults to the workspace |
| `mcp` | Only for the shortcut form | Set to `on` in a section that is not named `mcp.<name>` to read that section as an MCP service too. Options: `on`, `true`, `1`, `off`, `false`, `0` |
| `timeout` | No | Seconds allowed for initialization, tool discovery, and tool calls alike. Defaults to `30`, and supplies the default for the two keys below |
| `startup_timeout` | No | Seconds for connection and tool discovery alone. Defaults to `timeout`. Must be greater than zero |
| `tool_timeout` | No | Seconds for a single tool call. Defaults to `timeout`. Must be greater than zero |
| `enabled` | No | Whether the service is used at all. Defaults to `on`. Options: `on`, `true`, `1`, `off`, `false`, `0` |
| `required` | No | Make a failed connection abort workspace startup instead of disabling the service with a warning. Defaults to `off`. Options: `on`, `true`, `1`, `off`, `false`, `0` |
| `enabled_tools` | No | Comma-separated allowlist of tool names. Empty (the default) offers every discovered tool |
| `disabled_tools` | No | Comma-separated denylist of tool names. The denylist wins over `enabled_tools` |
| `approval_mode` | No | How tool calls are confirmed. Defaults to `auto`. Options: `auto` (or its alias `approve`), `prompt`, `writes`, `deny` |

The section name after `mcp.` is the service name used in the
`mcp__<server>__<tool>` prefix, and it accepts ASCII letters, digits, `_` and
`-`. Configuring the same name twice — once as `[mcp.<name>]` and once through
the `mcp = on` shortcut — is a startup error.

A stdio server is started when the workspace opens and runs in its own
process group (Unix) or job object (Windows). orangu ends the whole process
tree when it reconnects, refreshes, restarts or exits, and writes the server's
stderr to its log. `args`, `env` and `cwd` are only valid with `command`, and
the `mcp = on` shortcut is for HTTP servers only. `orangu-server` takes HTTP
MCP servers only, and refuses stdio ones in its configuration, console and API.

A custom agent can also define a stdio server of its own in its `mcpServers`
(`command`, `args`, `env`, `cwd`), started only while it runs. orangu asks
before starting one from an agent file in the workspace, and never starts it
where nobody can be asked; see **Custom agents** in the Tools chapter.

`approval_mode` controls MCP execution: `auto` runs tools directly, `prompt`
asks for each call, `writes` asks unless the MCP tool declares `readOnlyHint`,
and `deny` disables the service. In the interactive terminal,
an approval opens a panel with the call's arguments and, for a call that writes
a workspace file, its diff: allow it once, allow the tool or the whole server for
the rest of the session, deny it, or deny it with a reason for the model (see
**Tool approvals** in the Terminal chapter, and `/permissions`). Noninteractive
and review runs deny calls that require confirmation.

orangu connects to configured MCP services; it does not launch or manage MCP
processes. A failed service is disabled with a warning while the rest of the
session continues. MCP support is tools-only: resources, prompts, sampling,
elicitation, and tasks are deferred. Use `/mcp refresh` to rediscover tools
after a service changes them; an interrupted connection is retried once.
