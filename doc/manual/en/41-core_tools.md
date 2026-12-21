\newpage

# Core tools

The core tools are the local slash commands that drive the client itself — discovering commands, switching server and model, managing sessions, browsing the workspace, building the project, and reviewing changes. They are handled locally and are never sent to the model, so they keep working even when the server or model status in the header is red.

Every command below also accepts the natural-language aliases listed in its **Examples**; the recognized phrases are matched only for these built-in commands, and any other input is sent to the model as an ordinary prompt.

Some of those aliases are bare English verbs — `create `, `add `, `remove `, `delete `, `move `, `open `, `edit `, `show `, `restore `, `merge `, `checkout `, `switch to `, `rebase ` — which is also how a sentence meant for the model begins. Each of them takes **exactly one argument**: a single word, or a quoted string. So `create pacman.rs` creates that file, while `Create a Pacman like game` is a prompt and goes to the model, as does `remove the duplicated parsing code` or `open the file that defines the parser`. The forms that name their object — `create file …`, `delete branch …`, `git add …` — are not restricted this way, since there you have already said what you meant; and quoting reaches anything, so a path with a space in it is `open "docs/user guide.md"`.

\newpage

## /help

Shows the list of available commands with a one-line description of each, grouped the same way as in this manual.

It is the fastest way to rediscover a command name or its arguments without leaving the prompt, and it works regardless of server or model state.

**Examples**

```text
/help
```

Natural-language forms:

```text
help
show help
show commands
show available commands
```

\newpage

## /skills

Lists the discovered Agent Skills.

Each line shows the slash command name, the skill description, and whether the
skill came from the project or the user scope. Skills are discovered from
`~/.orangu/skills/`, `~/.agents/skills/`, `<workspace>/.orangu/skills/`, and
`<workspace>/.agents/skills/`, with project skills overriding user skills that
share the same name.

Invoke a listed skill directly with `/skill-name`. When a skill is invoked,
orangu injects the skill instructions into the next model request in a
structured wrapper that also identifies the skill directory and any bundled
resource files.

**Examples**

```text
/skills
```

Invoke the bundled debugging skill:

```text
/debugging reproduce the failing request path and identify the root cause
```

\newpage

## /knowledge

Lists the knowledge bundles (Open Knowledge Format) and how many of their
concepts are stale, deprecated, unverified or drafts. `/knowledge stale`,
`/knowledge deprecated` and `/knowledge unverified` list those concepts. See
the Knowledge chapter.

**Examples**

```text
/knowledge
/knowledge stale
```

\newpage

## /agents

Lists the custom subagents: Markdown agent files in the format Claude Code
uses, read from `~/.claude/agents`, `~/.orangu/agents`,
`<workspace>/.claude/agents` and `<workspace>/.orangu/agents`. See **Custom
agents** in the Tools chapter.

```text
/agents [search words]
```

Each line shows the agent's name, the start of its description, and in
brackets its scope (`user` or `project`), whether it may change the workspace
(`writes` or `read-only`) and the role its model is chosen by. A second line
names any tools in its file that orangu cannot give it. With search words,
only the twenty best matches are shown. When no agent is installed, the
directories searched are listed instead.

The model starts these agents with the `run_agent` tool; ask for one by name
("use the api-designer agent to …"), or let the model search for a fitting one.

**Examples**

```text
/agents
/agents kubernetes
/agents security review
```

\newpage

## /tasks

Lists this conversation's subagent tasks: every subagent run, numbered `t1`,
`t2`, … (see **Background subagents and tasks** in the Tools chapter).

```text
/tasks
/tasks <id>
/tasks stop <id>
```

Each line shows the task's id, its status (`running`, `completed`, `partial`,
`failed` or `stopped`), the subagent, whether it runs in the foreground or the
background, the model it was given, how many tools it has called, the tokens its model
requests read and wrote (as the server reports them), how long it has run,
the tool a running task called last, and the start of its task. `/tasks <id>`
shows one task's report or, while it runs, the end of what it has written and
the tools it has called. While background tasks run, the status line shows
`Tasks: N`.
`/tasks stop <id>` stops a running background task; a foreground one stops
with the turn that waits for it (Esc). The 50 most recent finished tasks are
kept.

**Examples**

```text
/tasks
/tasks t3
/tasks stop t4
```

\newpage

## /fork

Forks the conversation: a subagent starts from everything said so far, on
the same model and with the same tools (MCP tools and skills included, but
no subagents), does the task in the background, and reports like a
background subagent (see **Background subagents and tasks** in the Tools
chapter). The conversation goes on at once, untouched; `/tasks` lists the
fork as `fork`.

```text
/fork <task>
```

A fork has up to 15 model requests. It needs a conversation to start from
and runs only in an interactive session, not with `-p`. It shares the
workspace, so a fork that changes files and the conversation can collide on
the same file.

**Examples**

```text
/fork check whether the other parsers have the same bug
```

\newpage

## /tools

Lists the model-facing workspace tools — the file-lifecycle eight (`show_file`, `create_file`, `modify_file`, `move_file`, `delete_file`, `create_directory`, `move_directory`, `delete_directory`), plus `list_directory`, `fetch_url`, `download_url`, `git_clone`, and `run_shell_command` — and any connected MCP tools, named `mcp__<server>__<tool>`, that the active model may call. These are the tools described in the Tools chapter and are distinct from the local slash commands documented here.

`/tools` is purely informational: it shows what the model is able to do in the current workspace, not what you can type at the prompt. In particular it is separate from the local `/list_files` convenience command.

**Examples**

```text
/tools
```

\newpage

## /developer

Puts the prompt in **developer mode**, the default: writing code. The prompt keeps out of the way — the first untouched line opens with the greeting `Welcome, I'm orangu` — after the first prompt is submitted, or on a resumed session, an untouched line is just the cursor — and from there only what you type is hinted (slash commands, natural-language bindings, and argument completion, exactly as described in the Terminal chapter).

The greeting is a label, not a suggestion: it is drawn in grey like any other hint, but it is deliberately kept out of the `Tab` and `Shift+Tab` candidates, so it can never be completed into the line.

Switching mode changes only what the prompt suggests. Every command stays available in both modes, and nothing about the session, the model, or the workspace changes.

`orangu --developer` opens the prompt in this mode. It is the default, so the flag only names it; `--committer` is the one that changes anything.

**Examples**

```text
/developer
```

Natural-language forms:

```text
developer
developer mode
```

\newpage

## /committer

Puts the prompt in **committer mode**: landing a reviewed pull request. The prompt walks the merge flow, hinting one step at a time, starting from the empty line:

```text
pull <PR_NUMBER>
squash                          (only while the branch has more than one commit)
rebase                          (only while the branch is behind the base branch)
build | review | auto review    (optional, on the pulled branch)
switch to main|master
merge <BRANCH_NAME>
push
delete <BRANCH_NAME>
comment on <PR_NUMBER> welcome.md   (only for a first-time contributor)
comment on <PR_NUMBER> <TEMPLATE>   (merged.md, or the one naming what was done)
close pr <PR_NUMBER>            (only after a squash or rebase on the pulled branch)
close issue <ISSUE_NUMBER>      (only after a squash or rebase, when a commit names an issue)
```

The closing comment is read from `~/.orangu/comments/` (`orangu --init` installs all of these there) and names what happened to the request:

| Template | Posted when |
| :------- | :---------- |
| `merged.md` | Merged as it was pulled |
| `squashed-merged.md` | Squashed, then merged |
| `rebased-merged.md` | Rebased, then merged |
| `squashed-rebased-merged.md` | Squashed and rebased, then merged |
| `please-rebase.md` | Abandoned after a failed rebase; the branch still needs a rebase |
| `please-squash.md` | Abandoned; the branch still needs a squash |
| `please-squash-rebase.md` | Abandoned; the branch still needs both |
| `welcome.md` | Before the closing comment, when none of the branch's commit authors (matched by e-mail) has a commit on the base branch yet |

The comment tells the truth even when a hinted step was skipped: a branch that needed a squash but was merged without one gets `merged.md`. `crossport.md` is installed too, for posting by hand.

`pull` remembers the request number and the branch it checked out, so the following steps are hinted with the real names — `merge pr-231`, not a placeholder. Each step advances only when the command it hints actually succeeds, so a failed merge keeps the merge on offer.

When a rebase of the pulled branch stops on a conflict, the request is abandoned instead: the flow hints `rebase abort`, then `switch to main`, then `delete <BRANCH_NAME>`, and ends with `comment on <PR_NUMBER> please-rebase.md` asking the author for what the branch still needs — `please-squash-rebase.md` when it also carried several commits that were not squashed — and nothing is merged or pushed.

A request that needs a squash (`pull` says so: the branch has more than one commit) opens with `squash`, and one that needs a rebase (the branch is behind the base branch) with `rebase` after it, ahead of `switch to main`. It also gets the closing steps once `squash` or `rebase` has been run on its branch: both rewrite the commits, so the forge no longer recognises the merge as the request's and leaves it open, and it will not close the issue the request was for either. After the comment the flow therefore hints:

- `close pr <PR_NUMBER>` — the request itself;
- `close issue <ISSUE_NUMBER>` — after that, when the request refers to an issue.

Whether it does, and which issue, is decided when the request is pulled. The **subject of each commit** the branch adds on top of the base branch is checked first, newest commit first, and then the **request's title**, so a request whose title says nothing but whose commit is `[#58] Leave room for the terminator` closes issue 58. A reference is `#` followed by the number, in any bracketing or punctuation — `[#58] …`, `… (#58)`, `Fixes #58:` — or the word `issue` followed by the number, as in `issue 58` or `Issue #58`. The first reference found is the one closed; a request with none in any subject or in its title ends with `close pr`.

A request merged as it was pulled ends with the comment: the forge closes it itself, and neither `close` step is offered.

Once the last step has run, the request is dropped from the open requests the empty prompt offers to `pull`, and the list is fetched again in the background.

`build`, `review`, and `auto review` are offered as optional steps while the pulled branch is still checked out — what you would reasonably do to a request before taking it to the base branch. They are never the first suggestion, and running one advances nothing: the flow is remembered across them, so the next auto-suggestion is still the step the request is waiting on. They stop being offered once the flow has left the branch.

Within the mode the flow comes first everywhere the prompt suggests something: as the inline ghost, in the `Shift+Tab` cycle, and in the `Tab` candidate list, where the rest of the flow follows the current step so a step can be skipped by cycling past it. The remembered branch and request number also lead the argument completions for `merge `, `delete `, `switch to `, and `comment on `. Nothing is hidden — workspace files, branches, and the natural-language bindings still follow. See **The merge flow** in the Terminal chapter for the full behaviour.

The flow belongs to the workspace it was started in, so other workspace tabs are unaffected. Checking out a branch that is neither the request's nor the base ends it, as does its last step — the comment, or the closing steps after a squash or rebase. Steps taken in developer mode are still tracked, so `/committer` picks up where the branch actually is.

The comment bodies come from `~/.orangu/comments/`, like any other `/comment` template.

`orangu --committer` opens the prompt in this mode, so a session meant for merging starts on the flow rather than the greeting. It cannot be combined with `--developer`.

**Examples**

```text
/committer
```

Natural-language forms:

```text
committer
committer mode
```

\newpage

## /mcp

Shows configured MCP servers for the active workspace, including whether each
server is connected, disabled, or failed during startup and how many tools it
exposed. Use it to diagnose a missing `mcp__<server>__<tool>` entry in `/tools`.

`/mcp refresh` reconnects configured servers and re-discovers their tools.
`/mcp add <name> <endpoint>` or `/mcp add <name> <command> [args…]` writes a
minimal `[mcp.<name>]` profile to the active config and refreshes it: a target
starting with `http://` or `https://` is an HTTP server, anything else a stdio
command. `/mcp modify` takes the same form and replaces the server's endpoint
or command. To remove a server, set `enabled = off` or delete its section.

Natural-language forms:

```text
tools
show tools
list tools
show local tools
```

\newpage

## /permissions

Says how the model's shell commands run (`[orangu].shell`), and lists the MCP
tools and servers and the shell commands allowed for this session at an approval
prompt (`t` and `s`; see **Tool approvals** in the Terminal chapter), which run
without asking.

`/permissions revoke <name>` takes back the grant for one tool, server or
command, so its calls ask again; `/permissions clear` takes back all of them.

**Examples**

```text
/permissions
/permissions revoke mcp__fs__write_file
/permissions revoke fs
/permissions revoke cargo test
/permissions clear
```

\newpage

## /undo

Puts back the files the agent changed in its last turn that changed any:
files it edited get their earlier content, permissions and Git index entry
back, and files and directories it created are removed. Your own commits, the
rest of the index and files the agent did not touch are left alone.

Before a file tool (`create_file`, `modify_file`, `move_file`, `delete_file`,
the directory tools and `convert_document`) first changes a path in a turn,
orangu saves a copy of it, so this works with or without Git and does not
depend on what was committed. Writers among the subagents share the turn's
copies; agents in a worktree of their own do not, since their work never
reaches the workspace until it is merged. Commands run through
`run_shell_command` and MCP tools are not covered: what they change is not
known in advance.

If a file changed again after the agent wrote it (you edited it, say), `/undo`
restores nothing and names the file; `/undo force` restores anyway and
discards that change.

The copies are kept in the session's directory (see **Session storage** in the
Terminal chapter), so they survive a restart and `/session` resume, and they
are removed with the session by `/prune`. A session keeps the last 100 turns
that changed files and up to 64 MiB of copies per turn; a file past that is
reported as not saved and left as it is by `/undo`.

After an undo, your next prompt tells the model which files went back, so it
does not assume its changes are still there.

**Examples**

```text
/undo
/undo force
```

\newpage

## /rewind

Lists the agent's turns that changed files, numbered, with their age, the
first line of the prompt and the files each changed. `/rewind <turn>` puts the
files back as they were before that turn, undoing it and every later one, the
same way `/undo` does; `/rewind <turn> force` overwrites changes made since.

**Examples**

```text
/rewind
/rewind 3
/rewind 3 force
```

\newpage

## /plan

Turns plan mode on or off for the active workspace tab. The status line shows
`PLAN` while it is on.

In plan mode the model can look but not change anything. It is offered only
the tools that read: `show_file`, `expand_context`, `list_directory`,
`search_text`, `fetch_url`, `web_search`, `browse`, `use_skill`, `knowledge`,
the knowledge graph tools, `semantic_search`, and the `explore_repository`,
`research_web` and `run_agent` subagents. MCP tools are left out, because
nothing says which of them only read. A subagent started in plan mode is in
plan mode too.

Once it has explored enough, the model proposes its plan: the steps, the files
it will change and how to check the result. The plan is shown in full in a
panel:

| Key | Action |
| :-- | :-- |
| `y` | Approve the plan. Plan mode turns off and the model carries it out |
| `n` | Keep planning. The model asks what to change or revises the plan |
| `r` | Keep planning with feedback. Type it, then `Enter` sends it with the plan back to the model, or `Esc` returns to the panel |

`/plan` again turns plan mode off without a plan, and the model can change
files again.

**Examples**

```text
/plan
```

\newpage

## /model

Selects the model used for requests on the active server.

With no argument it lists the selected server's models, with the active model shown in green and the others in red. With a name it switches to that model. Pressing `Tab` after `/model ` cycles through the models the server reports.

**Examples**

List the available models:

```text
/model
```

Switch to a specific model:

```text
/model llama3.1:8b
```

Natural-language forms — list the models:

```text
models
list models
show models
show available models
```

Natural-language forms — show the current model:

```text
model
show model
current model
what model am i using
```

Natural-language forms — switch model:

```text
use model llama3.1:8b
switch model to llama3.1:8b
set model to llama3.1:8b
select model llama3.1:8b
```

\newpage

## /server

Selects the server `orangu` talks to.

With no argument it lists the configured servers — each `[section]` in the configuration file identified as a server — with the active one in green and the others in red. With a name it switches to that server and re-detects an available model on it, so the model status in the header is refreshed automatically. Pressing `Tab` after `/server ` cycles through the configured server names.

Either form also re-checks whether the server is an orangu-coordinator rather than a plain `orangu-server`, instead of reusing what it was last found to be. A coordinator started since orangu launched is therefore picked up by running `/server`, without restarting.

**Examples**

List the configured servers:

```text
/server
```

Switch to a named server:

```text
/server local-llama
```

Natural-language forms — switch server:

```text
use server local-llama
switch server to local-llama
set server to local-llama
select server local-llama
```

\newpage

## /theme

Selects the UI theme for the current session.

Built-in themes are shipped inside the binary: `classic`, `modern_dark`, `modern_light`, `oranguday`, `tokyonight`, `rosepine-moon`, `high_contrast` (white on black, bright colours, bold marks, nothing dimmed) and `monochrome` (no colour: bold, underlined and reversed text instead) (`modern` is a short name for `modern_dark`). The `random` selector draws one of the available themes when applied and holds it for the rest of the run.

Custom themes can be placed in:

```text
~/.orangu/themes/<name>.theme
```

With a theme name, `/theme` applies it immediately and writes a session override to:

```text
~/.orangu/sessions/<UUID>/theme
```

That override is restored when the session is resumed or when you switch back to that workspace tab. Naming the theme `orangu.conf` already asks for drops the override instead of pinning a copy of it, so the session goes back to following the global `[orangu].theme`.

Pressing `Tab` after `/theme ` completes the built-in themes, `random`, and any user theme files found in `~/.orangu/themes/`.

**Examples**

```text
/theme classic
/theme tokyonight
/theme modern_light
/theme random
```

\newpage

## /license

Chooses the licence **generated** code is written under — the header
`create_file` puts on a file it brings into existence, and the one the web
console's per-block download saves. It changes nothing in the workspace: this
is a session's answer about a project, not a change to the project.

With no argument it reports the licence in force and where it came from:

```text
Generated files are licensed GPL-3.0-or-later (GNU General Public License
v3.0 or later), copyright Jesper Pedersen — detected from this workspace.
```

**It is detected before it is chosen.** In order: the `license` field of the
workspace's `Cargo.toml`, `pyproject.toml` or `package.json`; then its
`LICENSE`/`COPYING` file; then, if that file is a licence orangu has no header
for, **that file's own text, used verbatim** — the project has said what its
licence is, and that it is not one of the ones below is no reason to put a
different one on its files. A project that says nothing at all gets **MIT**,
so a new project still produces licensed files.

The copyright holder is found the same way: the manifest's first author, then
the `LICENSE` file's copyright line — but only for MIT and the BSDs, since a
GPL or Apache `LICENSE` is boilerplate whose copyright line names the Free
Software Foundation or the Apache Software Foundation rather than anyone who
wrote the code — and finally `git config user.name`. Give one yourself as a
second argument. If none can be found, no header is written and `/license`
says so rather than leaving you to discover it in a generated file.

The licences are the popular set from <https://opensource.org/license>, with
the GNU family split the way SPDX splits it, because `-only` and `-or-later`
are different grants and a header has to say which:

```text
MIT                 Apache-2.0          BSD-3-Clause        BSD-2-Clause
GPL-3.0-or-later    GPL-3.0-only        GPL-2.0-or-later    GPL-2.0-only
LGPL-3.0-or-later   LGPL-3.0-only       LGPL-2.1-or-later   LGPL-2.1-only
AGPL-3.0-or-later   AGPL-3.0-only       MPL-2.0             EPL-2.0
BSL-1.0             CDDL-1.0
```

`Tab` after `/license ` completes them, along with `auto` and `none`; the grey
ghost previews the match as you type. Only the first argument is completed —
what follows it is a copyright holder, which has nothing to offer a list.

The choice is remembered **per session**, written to:

```text
~/.orangu/sessions/<UUID>/settings
```

as `license` and `license_holder`, so it is restored when the session is
resumed or when you switch back to that workspace tab. Each workspace tab has
its own session, so each can be writing under a different licence.

`auto` clears the choice and goes back to following the workspace. `none`
turns headers off for the session.

A model cannot set this. The licensing fields are absent from the `create_file`
tool schema deliberately — relicensing somebody's project is not a decision to
leave to a language model — so a call that names them is overruled.

`-p` refuses `/license <spdx>` for the same reason it refuses `/theme <name>`:
the choice is kept per session and a one-shot keeps none. A bare `/license`
reports, and works.

**Examples**

```text
/license
/license MIT
/license Apache-2.0 Acme Ltd
/license GPL-3.0-or-later
/license none
/license auto
```

Natural-language forms:

```text
license
show license
license MIT
use license Apache-2.0
set license to GPL-3.0-or-later
```

\newpage

## /information

Reports everything `orangu` can learn about the active server: every OpenAI-compatible endpoint orangu itself talks to (`/v1/models`, `/v1/chat/completions`, `/v1/embeddings`), plus whatever native endpoints it exposes. It is handled entirely locally, needs no arguments, and never sends anything to the model.

`/information` probes each capability independently — a plain OpenAI-compatible server (which has no native endpoints) still gets a full report, just with those rows marked unavailable rather than the whole command failing. The result is a table, one row per capability, with a green dot for a capability that is available and enabled and a red dot for one that is not (shown below as `x`, since this static example cannot render color):

Most probes are side-effect-free `GET` requests, so they run unconditionally. `/v1/chat/completions` is the one exception — it only accepts real generation requests — so it is only actually sent on a local orangu-server; on a hosted API it is not sent, to avoid a needless (potentially billed) request (see the `/v1/chat/completions` row below).

```text
Server  main-server
Model   ggml-org/gemma-4-E4B-it-GGUF
Graph   Complete

STATUS  API        ENDPOINT              DETAILS
●       OpenAI     /v1/models            ggml-org/gemma-4-E4B-it-GGUF
●       OpenAI     /v1/chat/completions  Ok
x       OpenAI     /v1/embeddings        Not available
●       orangu-server  /health               Ok
●       orangu-server  /props                n_ctx=32768 n_predict=-1 total_slots=1 temperature=0.8 top_k=40 top_p=0.95 model_path=/models/gemma.gguf bos_token=<bos> eos_token=<eos> build=b4200-abc1234 chat_template=yes
x       orangu-server  /slots                Not available
x       orangu-server  /metrics              Not available
```

The header table's third line, **`Graph`**, is not a probed capability — it is the local workspace's background knowledge-graph scan status (the same one Deep `/auto_review` and `graph_lookup` depend on): `Building` while the scan is still running, `Complete` once it has finished, `None` if the scan task itself failed.

Each row:

- **`/v1/models`** — the standard OpenAI model listing, the same request `/model` and startup detection use; the details column lists every advertised model id, comma-separated (a single advertised model is shown bare, with no count prefix).
- **`/v1/chat/completions`** — the endpoint every prompt and tool round-trip actually goes through. On a local orangu-server a real generation costs nothing worth avoiding, so `/information` actually sends one: a minimal, non-streaming request capped at a single response token (`ggml-org/gemma-4-E4B-it-GGUF`'s row above shows this).
- **`/v1/embeddings`** — likewise never sent a real request; this row reflects whether the active server is the one `orangu` already detected at startup as embeddings-capable (the same detection `/search` relies on — see the `role = embeddings` configuration option).
- **`/health`** — an orangu-server health check; the details column shows the server's reported `status` (`Ok`, `Loading model`, …, capitalized) when present.
- **`/props`** — the closest thing orangu-server exposes over HTTP to *how the server was started*: the context size (`--ctx-size`), the default max response length (`--n-predict`), the parallel slot count (`--parallel`), the sampling defaults (`--temp`, `--top-k`, `--top-p`), the loaded model's path and tokenizer boundary tokens, the build version, and whether a chat template is configured. The details column reads back whichever of these the server's response actually included (the schema is not identical across server versions, so fields it omits are simply left out rather than reported as an error). orangu-server does not expose hardware-only startup flags — thread count, GPU layer count, batch size — through any HTTP endpoint, so `/information` cannot report those; they only ever appear in the server's own startup log.
- **`/slots`** and **`/metrics`** — orangu-server diagnostics endpoints that a server operator can disable at startup; a red dot here usually means the corresponding server flag (`--no-slots`, `--metrics`) was not passed, not that something is broken. Their JSON body isn't worth summarizing field by field, so a reachable `/slots` simply reads `Ok` and a reachable `/metrics` reads `reachable`; either one, when unavailable, reads a flat `Not available` regardless of the underlying reason (disabled, not implemented, unreachable, …).

A native endpoint outside `/slots`/`/metrics` that is unreachable (connection refused, timeout) or answers with an unexpected status is reported the same way as one the server never implemented — `/information` only distinguishes "the server told us it's disabled" (`HTTP 501`) from "the server doesn't know this path" (`HTTP 404`) from any other response, shown as its raw HTTP status.

**Examples**

```text
/information
```

Natural-language forms:

```text
information
show information
server information
llm information
```

\newpage

## /statistics

Reports persistent activity: how active this project has been over time. Where `/usage` reports the current session's totals and disappears when orangu exits, `/statistics` reads back a small log that survives restarts, and folds in the workspace's own `git log` — so a repository with commit history has something to report from the very first run, not just after you've used orangu in it for a while.

Every completed turn — success, cancellation, or failure — appends one record to `~/.orangu/workspace/<hash>/stats/activity.json` (the same shared cache root the knowledge graph and semantic search index use, keyed by a hash of the workspace's canonical path — see `/search`): the day it happened, the session it belongs to, and that turn's token count, LLM time, and tool time. Bare `/statistics` reads the current workspace's log and merges in its `git log`; `/statistics total` merges every workspace's turn log into one aggregate instead (commit history is left out of `total`, since it would mean reading unrelated repositories that don't share one `git log`).

The report has two parts:

- **Total** — all-time figures, split into a **Repository Activity** table (total commits, days active, and your current/longest streak of consecutive active days) and a **Token Usage** table (sessions, turns, tokens, LLM and tool time), then a **Heatmap** and an **Authors** breakdown (from `git log`, most commits first) of each author's commit count and lines added/removed — similar to GitHub's contributors graph.
- One section per calendar **year** with any activity, newest first: that year's **Yearly total** (tokens and commits), then a **Monthly** breakdown (also newest first).

The heatmap is a GitHub-style grid: the last 20 weeks, one Monday-to-Sunday column per week and one row per weekday (Monday on top, each row labelled with its initial), shaded from blank (no activity) through four increasing quartiles of your busiest recorded day. A day with orangu usage shades by its token count; a day with only a commit (no orangu usage that day) still gets the lightest tint rather than staying blank:

```text
Total

Repository Activity
Commits          : 512
Days active      : 340
Current streak   : 4 days
Longest streak   : 9 days

Token Usage
Sessions         : 42
Turns            : 358
Tokens           : 1284091
LLM time         : 6h 12m 0s
Tool time        : 1h 47m 0s

Heatmap

M ░░▒▒▓▓██████████████████████████████████░░
T ▒▒▓▓██████████████████████████████████░░░░
W   ░░▒▒▓▓████████████████████████████████░░
T ░░▒▒▓▓██████████████████████████████████░░
F ▒▒▓▓██████████████████████████████████░░░░
S   ░░▒▒▓▓████████████████████████████████░░
S ░░▒▒▓▓██████████████████████████████████░░

Authors
Jesper Pedersen           310 commits    +45210   -12043
Tejas Bhati               202 commits    +28114    -9021

2026

Yearly total
Tokens           : 442080
Commits          : 302

Monthly
2026-02                 : 232036 tokens, 182 commits
2026-01                 : 210044 tokens, 120 commits
```

A current streak counts today if you've already used orangu today, or ends at yesterday if you haven't yet — so a streak in progress isn't reported as broken partway through the day. With no activity recorded yet (a fresh install outside a Git repository, or a corrupted log), `/statistics` reports that plainly rather than an error or a blank table.

See [`/export statistics`](#export) to save the same report — plus a two-layer table of contents, per-year and per-month heatmaps, Authors breakdowns, and bar charts, and a per-author appendix — to a PDF.

**Examples**

```text
/statistics
/statistics total
```

Natural-language forms:

```text
statistics
show statistics
activity
statistics total
show statistics total
activity total
```

\newpage

## /schedule

Runs commands on a schedule, cron style. Jobs live in `~/.orangu/schedule`, one per line in classic crontab form — five time fields, then the command to run:

```text
# hourly pull request report
0 * * * * /export pr
30 6 * * 1-5 /statistics
```

The command is anything you could type at the prompt — a slash command, a natural-language form, or a free-form prompt for the model. While orangu is running, a job whose minute arrives is queued exactly like a command typed while a request is in flight: it waits its turn behind whatever is running, echoes into the output window as `> /export pr`, and executes in the **active workspace tab**. If orangu was busy (or idle in the background) when the minute passed, the job still runs as soon as the loop comes back around — every minute boundary since the last check is considered, so nothing is silently skipped. Minutes that passed before orangu started never fire, and orangu must be running for anything to run at all: this is a scheduler inside the client, not a system daemon.

`&&` chains commands, shell style — each part runs after the one before it, and a part that fails drops the rest of its chain (the output window notes how many follow-ups were skipped):

```text
0 6 * * * auto review immediate && export auto review
```

Scheduled commands run **unattended**. `/auto_review` normally opens interactive phases — a pre-start screen waiting for Alt+s, and the finished report kept on screen until Alt+x — but when launched by the scheduler it always starts at once, with or without `immediate`, and leaves by itself as soon as the run completes, as `Alt+x` would, so a chained `export auto review` can pick up the report with nobody at the keyboard. The report still lands in the output window (and the clipboard) exactly as if the run had been watched. The model's shell commands in a scheduled prompt always run as with `shell = auto`: see **Shell policy** in the Tools chapter.

The five fields are minute (0-59), hour (0-23), day of month (1-31), month (1-12), and day of week (0-7, both 0 and 7 meaning Sunday), each supporting `*`, lists (`1,15`), ranges (`1-5`), and steps (`*/10`, `8-18/2`). Fields are numeric — no `JAN`/`MON` names. When both day-of-month and day-of-week are restricted the job runs when either matches, like classic cron. **Times are UTC**, since orangu carries no timezone database. Blank lines and `#` comments are skipped. The file is re-read every minute, so edits apply without a restart.

Bare `/schedule` lists the jobs with the next time each will run, and points out any lines that didn't parse instead of silently ignoring them:

```text
Scheduled jobs (~/.orangu/schedule, times UTC):
/export pr                               next: 2026-07-09 14:00
/statistics                              next: 2026-07-10 06:30
```

With no schedule file (or an empty one) it says how to create one.

**Examples**

```text
/schedule
```

Natural-language forms:

```text
schedule
show schedule
```

\newpage

## /disconnect

Disconnects from the current server.

After disconnecting, the server status in the header turns red and free-form prompts are blocked, but every local command in this manual continues to work. Use `/server` or `/reload` to reconnect.

**Examples**

```text
/disconnect
```

Natural-language form:

```text
disconnect
```

\newpage

## /reload

Restores the configured model and server from the configuration file, undoing any `/model` or `/server` switches made during the session.

`/reload` also clears the in-memory conversation history, so it doubles as a way to start a clean exchange while returning to the configured defaults.

**Examples**

```text
/reload
```

Natural-language forms:

```text
reload
reload configuration
reset session
```

\newpage

## /restart

Restarts `orangu` in place, resuming the same workspace and session.

The current session is saved first, then the running process is replaced via `exec` with the same binary, passing `--workspace`, `--config`, and `--resume <session-id>` so the new process picks up exactly where the old one left off. This is the recommended way to pick up a freshly built binary or an edited configuration file without losing conversation context.

When the binary was rebuilt while running, the original on-disk path may be reported as deleted; `/restart` resolves the real path so it relaunches the freshly built binary. Only if that path is gone entirely does it fall back to staging a runnable copy under `~/.orangu/last`, a scratch directory that is cleared on every startup.

**Examples**

```text
/restart
```

Natural-language forms:

```text
restart
restart orangu
```

\newpage

## /prune

Deletes session directories from `~/.orangu/sessions/`. The active session is never deleted regardless of strategy.

With a UUID it deletes that single session. With `all` it deletes every session except the active one. With `--workspace <path>` (or `-w <path>`) it deletes all sessions whose recorded workspace path contains `<path>`. With `--older-than <days>` (or `-o <days>`) it deletes all sessions whose `last_updated_at` timestamp is more than `<days>` days in the past.

Tab completion after `/prune ` cycles through session UUIDs newest-first.

**Examples**

Delete a single session by UUID:

```text
/prune 550e8400-e29b-41d4-a716-446655440000
```

Delete all sessions except the active one:

```text
/prune all
```

Delete all sessions for a workspace:

```text
/prune -w myproject
```

Delete sessions not used in the last 30 days:

```text
/prune -o 30
```

Natural-language forms:

```text
prune session 550e8400-e29b-41d4-a716-446655440000
prune all
prune sessions in myproject
prune sessions older than 30
```

\newpage

## /session

Lists, switches, and opens sessions. See the Sessions section of the Terminal interface chapter for how sessions are stored, auto-resumed, and cleaned up.

With no argument it lists all sessions found under `~/.orangu/sessions/`, one line per session with aligned columns: UUID, start date, last-updated date, command count, branch, and workspace path. Sessions are sorted by creation time, most-recent first, and the branch column shows `-` for sessions with no recorded branch:

```text
UUID                                  STARTED       LAST          CMDS  BRANCH                WORKSPACE
550e8400-e29b-41d4-a716-446655440000  202605220910  202605221143    42  feature/my-pr         /home/user/myproject
a1b2c3d4-e5f6-7890-abcd-ef1234567890  202605210830  202605210831     3  -                     /home/user/other
```

The argument is resolved in order:

- When it names an existing session directory (a UUID), it switches to that session in place; the current session is saved first.
- Otherwise it is treated as a workspace match: if exactly one session's workspace path contains the string it switches to that session; if several do it lists only those sessions.
- If none match but the argument resolves to a real directory on disk (a leading `~`/`~/` is expanded), it opens that directory as a new workspace, auto-resuming any existing session for it or starting a fresh one.

Tab completion after `/session ` (with a trailing space) cycles through all session UUIDs newest first, then the distinct workspace paths recorded across sessions; when the typed text matches neither, it falls back to filesystem directory completion so a new workspace can be navigated to one segment at a time (`/session ~/co<Tab>/pr<Tab>`).

**Examples**

List every session:

```text
/session
```

Narrow to sessions whose workspace path contains a string (switches straight to it when exactly one matches):

```text
/session myproject
```

Switch to a specific session by UUID:

```text
/session 550e8400-e29b-41d4-a716-446655440000
```

Open a directory that no session uses yet as a new workspace:

```text
/session ~/PostgreSQL/pgagroal/official
```

Natural-language forms:

```text
session
sessions
switch session
list sessions
show sessions
```

\newpage

## /list_files

Lists the workspace files as a tree.

This is a local convenience command for quickly orienting yourself in the workspace; it is separate from the model-facing `list_directory` tool that the model uses to explore files on its own.

**Examples**

```text
/list_files
```

Natural-language forms:

```text
list files
show files
list workspace files
show workspace files
```

\newpage

## /open_file

Opens a workspace file in your `$EDITOR`.

The command is workspace-scoped — paths outside the workspace are rejected. It launches `$EDITOR` on the file in a separate window so `orangu` stays usable, and it never waits for the editor to close.

Tab completion after `/open_file ` searches the workspace recursively for file paths, and quoted paths such as `/open_file "..."` are supported.

The same `/open_file <path>` (and `open <path>`) form also works inside the `/review` and `/auto_review` split views, where it opens any project file — not only the changed ones — in your editor, with the same whole-workspace `Tab` completion. In `/review` it is available the whole time; in `/auto_review` it works once the run has finished. See the `/review` and `/auto_review` tools for the details.

**Examples**

```text
/open_file README.md
/open_file src/main.rs
```

Natural-language forms:

```text
open README.md
open file README.md
edit src/main.rs
edit file src/main.rs
```

\newpage

## /convert

Converts a document to another format, chosen by the file extensions. No
LibreOffice installation is needed: it is the same pure-Rust conversion as the
model's `convert_document` tool (see the Tools chapter).

```text
/convert <source> <target>
/convert <source> <format>
```

The second form writes next to the source, with the source's name and the new
extension. An existing target is replaced, no Git command is run, and nothing
is printed on success, only an error. Both paths must be inside the workspace,
and `Tab` completes either one.

| From | To |
| :-- | :-- |
| `.md`, `.html`, `.txt`, `.odt`, `.docx`, `.doc`, `.pdf` | `.odt`, `.docx`, `.pdf`, `.html`, `.md`, `.txt` |
| `.csv`, `.ods`, `.xlsx`, `.xls` | `.ods`, `.xlsx`, `.csv`, `.pdf`, `.html`, `.md` |
| `.odp`, `.pptx` | `.odp`, `.pptx`, `.pdf`, `.html`, `.md`, `.svg` |
| `.svg`, `.odg` | `.odg`, `.pdf`, `.svg` |
| `.tex`, `.mml`, `.odf` | `.odf`, `.pdf`, `.svg`, `.mml` |

Markdown to PDF supports Mermaid diagrams, math and images by relative path,
and HTML comments, such as a licence header, are left out. Fidelity is not
LibreOffice's own; in particular, the text of bulleted lists in an `.odp`
source is lost.

**Examples**

```text
/convert README.md README.pdf
/convert notes.md pdf
/convert report.odt report.docx
/convert budget.xlsx ods
/convert "slides/Q3 review.pptx" pdf
```

\newpage

## /show_file

Shows the contents of a workspace file, optionally at a specific Git ref and optionally with per-line blame columns.

For a PDF, the command extracts embedded text and adds it to the conversation
for follow-up questions. For example, run `/show_file report.PDF`, then ask
for a summary. PDF files use the built-in renderer, including at a Git ref;
`--hash` and `--author` are unavailable because extracted text lines do not
correspond to binary Git blame lines. Scanned pages use local OCR when its
models are installed. The tools chapter documents model setup and limits.

A LibreOffice or Office document (`.odt`, `.docx`, `.ods`, `.xlsx`, `.odp`,
`.pptx`, `.odg` and the older `.doc` and `.xls`) is shown as the
Markdown it reads as, in the workspace or at a Git ref, and is added to the
conversation the same way. `--hash` and `--author` are unavailable for the
same reason as for a PDF. The tools chapter lists what each kind reads as.

For workspace PDFs, use `--start-page N` and `--end-page N` to select a range,
or `--query "search words"` to select relevant pages. For example,
`/show_file --start-page 21 --end-page 30 report.pdf` reads the next part of a
long document. Output retains original page numbers and identifies OCR text
and unavailable pages.

```text
/show_file [--hash] [--author] <path> [<ref>]
```

The command is workspace-scoped. Without a ref, the current workspace file is shown — when `bat` is installed (as `bat` or `batcat`) it is used for the plain view, otherwise the built-in syntax-highlighted renderer is used. When a ref (commit hash, branch, or tag) is given, the file content at that ref is retrieved via `git show <ref>:<path>` and rendered with the built-in renderer.

`--hash` and `--author` add per-line blame columns sourced from `git blame`, using the same ref when one is provided.

Tab completion for the first positional argument offers workspace file paths recursively; once a file path is present, the next `Tab` press cycles through that file's commit history (abbreviated hashes from `git log --follow`). `--hash` and `--author` are completed as well.

Because source lines may be wider than the terminal, `/show_file` output is laid out on the full virtual canvas and can be panned horizontally with `Alt+Left`/`Alt+Right` without reflowing.

**Examples**

Show the current file:

```text
/show_file src/main.rs
```

Show the file with blame columns:

```text
/show_file --hash --author src/main.rs
```

Show the file as it was at an earlier commit:

```text
/show_file src/main.rs HEAD~3
```

Natural-language forms:

```text
show README.md
show file README.md
```

\newpage

## /build

Builds the workspace project, detecting the toolchain from the workspace root. Takes an optional profile, `debug` or `release` (the default is `release`), and an optional **build target** — a single word, in either order (`/build debug docs` and `/build docs debug` mean the same). Giving two profiles or two targets is rejected rather than one being silently dropped.

Each step is reported individually and the pipeline stops on the first failure. The profile is mapped onto each toolchain's own notion of a build profile, and the target onto its own notion of a target:

- **Rust** (`Cargo.toml`) — runs `cargo fmt`, `cargo clippy`, then `cargo build` and `cargo test`, adding `--release` for the release profile (omitted for debug) and `--jobs <compile_workers>` when it is nonzero. A target names one **binary**: both the build and its tests are scoped to it with `--bin <target>`, leaving the rest of the workspace untouched.
- **C/C++, CMake** (`CMakeLists.txt`) — runs `clang-format.sh` (if present), then configures and builds in a single reused `build/` directory, then `make`, adding `-j <compile_workers>` when it is nonzero. The first build runs `cmake .. -DCMAKE_BUILD_TYPE=Debug` (or `Release`); later builds skip straight to `make` when the directory is already configured for the requested profile *and* the source-file set is unchanged, and reconfigure with the new `-DCMAKE_BUILD_TYPE` (which `cmake` applies in place) when the profile differs — so switching between `/build debug` and `/build release` reconfigures the same directory rather than building each profile separately. A target is a rule in the generated Makefile (`make <target>` — CMake emits one per `add_executable`/`add_library` target, plus `install` and friends).
- **C/C++, Autotools** (`configure`, checked when there is no `CMakeLists.txt`; takes priority over Meson when a project has both, e.g. PostgreSQL mid-migration) — runs `clang-format.sh` (if present), then builds in place, like a plain `./configure && make`. When a usable configuration is already present (same profile, same source-file set), it goes straight to an incremental `make` and skips reconfiguring entirely. When it must reconfigure — first build, a profile switch, or a file added or removed — it runs `make distclean` first if a `config.status`/`GNUmakefile` exists (autotools has no separate build-type flag, and an out-of-tree VPATH build does not mix safely with an in-tree one, so the previous configuration is wiped rather than built alongside), then `sh ./configure CFLAGS=... CXXFLAGS=...` (`-g -O0` for debug, `-O2` for release). Either way it finishes with `make`, adding `-j <compile_workers>` when it is nonzero. A target is a **Makefile rule** (`make <target>`).
- **C/C++, Meson** (`meson.build`, checked when there is no `CMakeLists.txt` or `configure`) — runs `clang-format.sh` (if present), cleans up a stale in-tree Autotools configuration the same way as above if one is found, then builds in a single reused `build/` directory (Meson refuses to build in place). The first build runs `meson setup build --buildtype=debug|release`; a later build regenerates the directory with `meson setup build --reconfigure --buildtype=...` only when the profile or the source-file set changed, and otherwise skips straight to `meson compile -C build`, adding `-j <compile_workers>` when it is nonzero. A target is one of Meson's own compile targets (`meson compile <target>`).
- **Java** (`pom.xml`) — installs frontend dependencies with `npm ci` when outdated, runs `npm run fix` and `npm run check` for the frontend (if `src/frontend/` exists), then `mvn package` for debug, or `mvn -P release package` for release (this assumes the project defines a Maven profile named `release` in its `pom.xml`; Maven has no built-in debug/release axis). A target is a Maven lifecycle phase or goal, replacing the default `package` (`/build verify` runs `mvn verify`).
- **Python** (`pyproject.toml`, `setup.py`, or `setup.cfg`, checked in that order) — runs `pip install -e .`. There is no separate debug/release artifact, so the profile is accepted but has no effect — and no target concept either, so a requested target is rejected with an error rather than silently ignored.
- **Go** (`go.mod`, checked when none of the above are found) — runs `go build ./...`, adding `-p <compile_workers>` when it is nonzero. Go has no separate debug/release artifact either; debug instead adds `-gcflags="all=-N -l"`, disabling optimizations and inlining (mirroring the C backends' `-O0`) so a debugger such as delve can step through unoptimized code. Release passes no extra flags. A target is a package path (e.g. `./cmd/server`), replacing the default whole-module `./...`.
- **Plain Makefile** (`GNUmakefile`, `makefile`, or `Makefile`, in GNU make's own lookup order — the **last resort**, only when none of the managed build systems above claim the workspace, since CMake, Autotools, and Meson all generate or ship their own Makefiles) — runs `clang-format.sh` (if present), then `make`, adding `-j <compile_workers>` when it is nonzero. A target is a Makefile rule (`/build docs` runs `make docs`). Plain make has no universal debug/release convention, so the profile is accepted but not mapped to anything.

The target **Tab-completes** (and shows the inline ghost hint): after `/build `, Tab offers `debug`, `release`, and the workspace's discovered targets — cargo binary names (from `[[bin]]` entries and `src/bin/`) for a Cargo project, Makefile rule names for a plain-Makefile one. Discovery is best-effort: an unlisted target can still be typed by hand.

**Incremental builds.** For the backends that generate build files (CMake, Autotools, Meson), repeat builds avoid regenerating the build environment when nothing relevant changed, so a second `/build` reuses the existing object files instead of starting from scratch. The environment is regenerated only when the profile changes or a source file is added or removed — the case that leaves the generated build files stale, since a plain incremental `make` would not otherwise pick up a new or deleted file. To detect that, orangu records the requested profile and the set of source files (tracked and untracked-but-not-ignored, via git) after each configure, under its own per-workspace cache (`~/.orangu/workspace/<hash>/`, never in the source tree). When it cannot be sure the environment still matches — the workspace is not a git repository, nothing has been recorded yet, or the file set differs — it regenerates rather than risk reusing a stale environment. Editing an existing file is left to the toolchain's own incremental rebuild, which already handles it. Cargo and Go are incremental by nature and keep their own build caches, so they are unaffected.

`<compile_workers>` is the `[orangu].compile_workers` value. It defaults to `0`, which means unused: no job flag is passed at all, and each toolchain falls back to its own default (Cargo's own automatic parallelism, a bare serial `make`, `meson compile`'s ninja default, `go build`'s own `-p` default). Setting it above `0` passes an explicit job count to every backend above — Rust, the C/C++ backends, plain make, and Go. Java and Python are unaffected: Maven and `pip` have no directly equivalent per-compile job flag.

**Examples**

```text
/build
/build debug
/build release
/build docs
/build release orangu-server
```

Natural-language forms:

```text
build
build project
run build
build debug
debug build
build release
release build
```

\newpage

## /test

Runs the workspace's tests with the runner that matches the build system `/build` detects, checked in the same order. Takes one optional **target**, passed to that runner's own test selector:

- **Rust** (`Cargo.toml`) — `cargo test`; a target is a test-name filter (`cargo test <target>`).
- **C/C++, CMake** — an incremental `make` in `build/`, then `ctest --output-on-failure` there; a target is a `ctest -R` regex.
- **C/C++, Autotools** — `make check`; a target becomes `make check TESTS=<target>`.
- **C/C++, Meson** — `meson test -C build --print-errorlogs`; a target is a test name.
- **Java** (`pom.xml`) — `mvn test`; a target becomes `-Dtest=<target>`.
- **Python** — `python -m pytest` (`python3` outside Windows); a target is a pytest node or path.
- **Go** (`go.mod`) — `go test ./...`; a target is a package path, replacing `./...`.
- **Plain Makefile** — the `check` rule, or `test` when there is no `check`; a target names the rule to run.

CMake, Meson and Autotools need a configured build, so run `/build` once first; `/test` says so rather than configuring one itself. A non-zero `[orangu].compile_workers` is passed as the runner's job count, as for `/build`.

**The fix loop.** When the run fails, orangu lists the failing tests it could read from the output (cargo, ctest, automake, Meson, surefire, pytest and `go test` formats) and keeps the failure under its per-workspace cache (`~/.orangu/workspace/<hash>/test/`). `/create_patch tests` then hands that failure to the model: the command, the failing tests, and the output around each failure plus its tail, within about 24 000 characters. The model is told to fix the code under test, and not to delete, skip or weaken a test or change an expected value unless the test itself is wrong, naming any test it does change. When its turn completes, orangu lists every test file the turn changed, so a "fix" that edits the test rather than the code is plain to see. Run `/test` again to check; a pass clears the record. Each round is one command at a time, never an automatic loop. After 3 rounds that leave the tests failing, `/test` stops suggesting another one and asks you to look yourself. A bare `/create_patch` with no review report and no conflict also picks up the recorded failure.

**Examples**

```text
/test
/test parser
/test ./internal/codec
/create_patch tests
/test
```

Natural-language forms:

```text
run tests
run the tests
fix failing tests
```

\newpage

## /shell

Runs a shell command in the workspace, streaming its output to the output window line by line as it is produced — long-running commands (a test suite, a script that tails a log) show output live rather than all at once when they finish.

```text
/shell <command>
```

The command line runs through the platform's shell — `bash -lc` on Linux and macOS, `powershell -NoLogo -NonInteractive -Command` on Windows — exactly like the model-facing `run_shell_command` tool (see the Tools chapter). Either way it supports everything that shell does: pipes, redirects, globs, and any executable on the path, not a fixed allow-list. It runs with the workspace as its current directory. `/shell` requires a command — a bare `/shell` reports usage instead of doing nothing quietly.

Note that a command line is passed to the shell verbatim and is not translated between them, so anything beyond the simplest command is written for one platform's shell or the other. Windows uses `powershell` rather than `pwsh` because Windows PowerShell ships with the operating system while PowerShell 7 is an optional install, and `-NonInteractive` so a command that would prompt fails rather than waiting for input that nothing is attached to answer.

The command exits non-zero the same way it would at a real terminal — `/shell` reports the failure but the output already streamed stays in the output window.

Tab completion after `/shell ` completes the token being typed against files in the workspace, one path segment at a time, exactly like a real shell: `/shell ./te` offers `./test/`, and once inside that directory `/shell ./test/c` offers `./test/check.sh`. Only the last word of the command line completes this way — the program name and any earlier arguments are left alone. The inline ghost hint previews the same completion.

**Examples**

```text
/shell ls -la
/shell cargo test
/shell ./test/check.sh
```

\newpage

## /review

`/review` opens a full-screen, two-pane view for reviewing the changes on the current branch before sharing them, with the status bar and input window kept at the bottom so you can ask the model for help. It is available inside a Git repository and has no `gh` dependency.

Enter it with the `/review` command, or the natural-language forms `review`, `review changes`, `code review`, or `review branch`.

### What is reviewed

The review shows everything the current branch adds on top of the default branch:

- Committed changes on the branch, and
- Local uncommitted changes (staged and unstaged) in the working tree.

The comparison is made against the merge base with the default branch. The default branch is detected in the usual order: `origin/main`, `origin/master`, `main`, then `master`. If the working tree has no changes against that base, `/review` reports that there is nothing to review and does not open the view.

The branch must be **up to date (rebased)** against the default branch: when commits have landed on main/master that the branch has not incorporated, the review would run against stale code, so `/review` refuses to start and points at `/rebase` instead. The check uses the locally known base ref; nothing is fetched.

### Layout

Above the bottom prompt frame (the status bar and input window, exactly as on the normal screen), the view is split into two panes separated by a single straight vertical line.

- **Left pane** — the diff of the **selected file only**, rendered through the same pipeline as the `/diff` command, including the configured non-interactive git pager (such as `delta`) when one is set. It is the larger pane and scrolls independently.
- **Right pane** — the checklist of changed files, one per row, shown with their full repository-relative paths. The right pane is kept as narrow as possible: just wide enough for the longest path (capped on very narrow terminals so the diff stays usable).

Each file row begins with a review-status box:

- `[ ]` — not yet reviewed
- a green dot in the box — approved
- a red dot in the box — rejected

The currently selected file is highlighted in the right pane. Selecting a different file replaces the left pane with that file's diff, shown from the top.

```
 diff --git a/src/main.rs b/src/main.rs |Files (3)
 @@ -1,4 +1,5 @@                        |[ ] README.md
 +fn new() {}                           |[*] src/main.rs  <- selected
  (only the selected file's diff,       |[*] src/git.rs
   scrollable)                          |
                                        |
```

### Asking the model to review a file

The input window at the bottom takes a request for the model about the selected file — for example `focus on error handling` or `is this thread-safe?`. Press `Alt+o` (or `Enter`) to send that request together with the selected file's diff to the LLM. While the model works, the status bar shows the usual thinking indicator over the panes.

While the model works you are not stuck: press `Esc` twice to cancel the request and return to the diff, or `Alt+x` to leave review mode entirely. A cancelled request is rolled back out of the session.

When the response arrives it opens in a **feedback window** over the panes. If you typed a question, it is echoed at the top of the window — styled like a submitted prompt in the main output — above the model's review. A plain `Alt+o` (empty input) just asks for a plain review of the file, with no question echoed. Press `x` (or `Esc`) to close the window and return to the diff.

The request and the model's reply are added to your chat session, so after leaving review mode you can keep discussing it with full context.

### Opening a file

Press `Alt+e` to open the currently selected file in your `$EDITOR` — the same way as the `/open_file` command. Terminal editors open in a new window (the configured `terminal` command, or an auto-detected emulator) and GUI editors open their own window; either way the editor is detached, leaving review mode on screen so you can keep working through the diff. If the file cannot be opened, the error is shown in a feedback window.

To open **any file in the project — not only the changed files** — type `/open_file <path>` (or just `open <path>`) into the input window and press `Enter`. `Tab` completes the path against every file in the workspace, exactly like `/open_file` at the main prompt: typing a bare name matches files anywhere in the tree, and the grey ghost previews the first match. This open form is available the whole time you are in `/review`. Anything you type that is **not** an `open <path>` (or `edit <path>`) line is still sent to the model as a review request, so an ordinary request such as `focus on error handling` is unaffected.

### Commenting on a line

Move the highlighted line to the place you want to comment on and press `Alt+c`. A small comment window opens **inline, just below that line** in the left pane. Its first row is a single-line **category selector** — the same categories as `/auto_review`: **Overall**, **Code**, **Security**, **Memory**, **Performance**, **Test Suite**, and **Documentation** — and below it the comment text. The focus starts on the text, so you can type right away (it wraps and the five-line window scrolls if the comment is long). Press `Tab` to switch the focus between the category selector and the comment text; while the selector has the focus, `Up`/`Down` move through the categories. Press `Enter` to save the comment or `Esc` to discard it.

Each comment defaults to the **Overall** category and is recorded against the file, that diff line, and the chosen category; lines with a comment are flagged with an amber dot at the right edge. Pressing `Alt+c` on a line that already has a comment re-opens it for editing — pre-filled with both its category and text — and saving an empty comment removes it.

You can also add a **general note** about the patch: type `# <note>` in the input window and press `Enter` (or `Alt+o`). Instead of being sent to the model, it is recorded as a general note (the `#` is dropped). Anything not starting with `#` is still treated as an LLM request.

When you leave review mode (`Alt+x`), a **category-grouped report** is written to the output window, laid out like the `/auto_review` report. Each category — **Overall**, **Code**, **Security**, **Memory**, **Performance**, **Test Suite**, and **Documentation** — is a heading, under which its line comments appear as a bullet list (`<file>:<line>: <comment>`, ordered by file then line, with 1-based line numbers); a category with no comments reads `No issues found`. The general `# <note>` notes are whole-patch commentary, so they lead the **Overall** category. The report closes with a **Conclusion**: the bold verdict — `Patch approved` when every file is approved, otherwise `Patch rejected` — followed by any `Rejected:` or `Not reviewed:` files (approved files are implied by the verdict).

The whole report's Markdown is copied to the system clipboard on exit. On a machine without a display server the report is sent to the terminal's clipboard with OSC 52, as `/copy` does. If that fails, a short note is shown instead and the output-window report is unaffected.

The same Markdown is also kept for the rest of the session, so `/comment <number> with review` can post it on a GitHub/GitLab issue (see the `/comment` tool in the Git tools chapter) and `/export review` can write it to a PDF (see the `/export` tool).

### Key bindings

`Alt` is the Option key on a Mac, and the terminal has to send it as Meta
for these to work — see "Alt on macOS" in the Terminal section.

| Key | Action |
| --- | --- |
| `Alt+j` or `Ctrl+N` | Select the next file (shows its diff in the left pane) |
| `Alt+k` or `Ctrl+P` | Select the previous file (shows its diff in the left pane) |
| `Alt+a` | Mark the selected file approved (green dot) |
| `Alt+r` | Mark the selected file rejected (red dot) |
| `Alt+c` | Comment on the highlighted line — pick a category (`Tab` to focus it, `Up`/`Down` to move), `Enter` saves, `Esc` discards |
| `Alt+e` | Open the selected file in your configured editor |
| `/open_file <path>` / `open <path>` + `Enter` | Open any project file in your configured editor (`Tab` completes every workspace file) |
| `Alt+o` / `Enter` | Ask the model to review the selected file using the typed request (when the line is not an `open <path>`) |
| `Esc` `Esc` | Cancel an in-progress review request (while the model is thinking) |
| `Alt+x` or `Esc` `Esc` | Exit review mode and return to the prompt |

When the feedback window is open it is modal: `x` or `Esc` closes it, and `Up`/`Down`, `PageUp`/`PageDown`, and `Left`/`Right` scroll and pan it.

Otherwise you can type into the input window normally, and move through the selected file's diff:

- `Up` / `Down` move a highlighted line cursor through the diff; the pane scrolls to keep it in view
- `Alt+Up` / `Alt+Down` scroll the diff one line at a time without moving the cursor
- `PageUp` / `PageDown` scroll the diff by a full page
- `Alt+Left` / `Alt+Right` pan horizontally for long lines
- `Tab` completes an `/open_file <path>` / `open <path>` line against the workspace files (`Shift+Tab` cycles the ghost preview)

The review status marks and line comments are kept for the duration of the review session and are not persisted after exit.

**Examples**

```text
/review
```

Natural-language forms:

```text
review
review changes
code review
review branch
```
\newpage

## /auto_review

`/auto_review` runs an LLM-driven review of the changes on the current branch, in a full-screen, two-pane view modeled on `/review`. The model reviews the changes overall and each file by itself, sorts what it finds into the **Overall**, **Code**, **Security**, **Memory**, **Performance**, **Test Suite**, and **Documentation** categories, and marks each file approved or rejected. It is available inside a Git repository and requires a connected LLM server.

Enter it with the `/auto_review` command, or the natural-language form `auto review`. Give it a file — `/auto_review <file>` — to review just that one file instead of the whole branch (see *Reviewing a single file* below), a glob pattern — `/auto_review src/main/java/**` — to review every file it matches (see *Reviewing files by pattern* below), or the `all` keyword — `/auto_review all` — to review every file in the project instead (see *Reviewing every file* below). The view opens in a **pre-start phase** that waits for you to begin the run (see *Starting the run* below); add the `immediate` keyword — `/auto_review immediate` (or `/auto_review <file> immediate`, or `/auto_review all immediate`) — to skip it and start at once. Add the `deep` keyword — `/auto_review deep` — to start every file in **Deep** mode instead of Normal, the same Deep the Alt+m pre-start cycle offers per file (see *Normal, Deep, and Ignore* below), applied to the whole launch at once. The three keywords and a file or pattern argument combine freely, in any order — `/auto_review src/main/java/** immediate`, `/auto_review deep src/**/*.java`, and the longest accepted form, `/auto_review deep all immediate` (or, natural-language, `auto review deep all immediate`).

### What is reviewed

The same change set as `/review`: everything the current branch adds on top of the default branch — committed changes on the branch plus local uncommitted changes — measured against the merge base with the default branch (`origin/main`, `origin/master`, `main`, then `master`). If there is nothing to review, `/auto_review` reports that and does not open the view.

Like `/review`, the branch must be **up to date (rebased)** against the default branch before the auto review starts: when the branch is behind main/master, the command refuses with `The branch is N commits behind <base>; run /rebase before reviewing.` — reviewing against stale code would waste the run and could approve changes that conflict with the newer base.

### Reviewing a single file

`/auto_review <file>` reviews one file rather than the whole branch. The view, the categories, and the report are exactly the same as a whole-branch run — there is just one file in the checklist. What gets reviewed depends on the branch you are on:

- **On `main`/`master`** the whole file is reviewed — a full read of its current content, every line in scope — not a diff. This is the way to have the model review a file that is not part of any in-progress change.
- **On any other branch** only the file's **changes** against the default branch are reviewed, exactly as in a whole-branch run (the same rebased-branch guard applies).

The natural-language form takes a file too: `auto review <file>` is equivalent to `/auto_review <file>`. The file argument is resolved by **Tab completion** in either form, and it completes on the file's **name, not its location** — typing `t` and pressing Tab offers `src/tui.rs`. The `immediate`, `all`, and `deep` keywords Tab-complete (and ghost) the same way — typing `imm` offers `immediate`, typing `al` offers `all`, and typing `de` offers `deep` — and any of them may be combined with a file, and with each other, in any order. The candidate list matches what will be reviewed: on `main`/`master` it is every tracked file (files ignored by `.gitignore` are excluded); on any other branch it is only the files that differ from the default branch. Selecting a candidate fills in its full repository-relative path; a hand-typed bare name (e.g. `tui.rs`) is resolved too. On a branch, a file with no changes against the default branch is refused with `'<file>' has no changes against <base>.`

### Reviewing files by pattern

`/auto_review <pattern>` reviews every file matching a glob pattern — `/auto_review src/main/java/**` reviews everything under `src/main/java`. A file argument is a pattern whenever it contains a `*`, `?`, `[`, or `{`; otherwise it is a single file as above. The pattern generalizes the single-file argument, so what gets reviewed follows the same rule: on `main`/`master` every Git-tracked file the pattern matches is reviewed **whole** (a full read of its current content; untracked and `.gitignore`d files never match); on any other branch only the **changed** files it matches are reviewed, as their diff against the default branch, under the same rebased-branch guard. The view, the categories, and the report are the same as a whole-branch run — the checklist just holds the matching files.

Patterns follow `.gitignore` rules: `*` and `?` never cross a `/` (`src/*.rs` is only the direct children of `src`), `**` does (`src/**/*.rs` is every `.rs` file under `src` at any depth, and `src/main/java/**` everything under that directory), `[a-z]` and `{tui,cli}` work as usual, and a pattern **without** a `/` — `*.java`, `Foo?.rs` — matches on the file's **name** at any depth, the same way a hand-typed bare `tui.rs` resolves. Paths match as `git` reports them, repository-relative with `/` separators; a leading `./` is ignored. A pattern matching nothing is refused — `No tracked file matches '<pattern>' to review.` on `main`/`master`, `No changed file matches '<pattern>' against <base>.` on a branch — and a malformed one with `Invalid pattern '<pattern>': …`. The `immediate` and `deep` keywords combine with a pattern in any order — `/auto_review src/main/java/** immediate`, `/auto_review deep src/**/*.java immediate` — and the natural-language form takes one too: `auto review src/main/java/**`. If `all` is given alongside a pattern, `all` wins.

### Reviewing every file

`/auto_review all` reviews every file `git` tracks in the project instead of the branch diff, a single file, or a pattern — the view, the categories, and the report are exactly the same, just with every tracked file in the checklist. Each file gets the same treatment as a single-file review on `main`/`master`: a full read of its current content, every line in scope, regardless of which branch you are on — `all` reviews what is actually on disk, not a diff, so a branch behind the default branch is reviewed anyway (the rebased-branch guard does not apply here). Untracked files and anything excluded by `.gitignore` are left out — the file list comes straight from `git ls-files`. If `all` is combined with a file or pattern argument, `all` wins and the file is ignored; combine it with `immediate` — `/auto_review all immediate` — to skip the pre-start phase and begin reviewing the whole project at once. The natural-language form takes it too: `auto review all`.

### Reviewing in CI

Three options fit `/auto_review` to a CI job. They combine with a file, a pattern, and `deep`:

```text
orangu -p "/auto_review --base origin/main --json review.json --comment 42"
```

- **`--base <ref>`** reviews against a branch, tag, or commit you name instead of the default branch. A name that does not exist locally is also looked up under `origin/`. The changes are taken from the merge base, so the branch need not be rebased, and `HEAD` may be detached. The merge base must be in the clone: with `actions/checkout`, set `fetch-depth: 0`. It cannot be combined with `all`. A pattern that matches no changed file is then nothing to review rather than an error.
- **`--json <file>`** writes the report as JSON: `verdict` (`approved`, `rejected`, or `incomplete`), `files` with a `status` each, `findings` with `category`, `path`, `start_line`, `end_line`, `severity`, `needs_verification`, and `text`, and the requests that failed under `errors`. A file from an earlier run is removed first, before the configuration is read.
- **`--comment <number>`** posts the report on that GitHub pull request through the `gh` CLI. Findings on lines in the diff become review comments; the rest go in one summary comment, which later runs update. A line that already has a comment for a category does not get another one on a later push, as long as its text is the same; a finding there that the comment does not state goes in the summary. The review is always a plain comment: it never approves the pull request or requests changes. The checked-out commit must be the head of the pull request, not the merge commit `actions/checkout` picks by default, and tracked files must have no local changes. Failed requests are listed without their error text, which can name your server. When no file could be reviewed, nothing is posted. GitLab is not supported yet.

`--json` and `--comment` need a one-shot run (`-p`); `--base` also works in the terminal interface. The exit statuses are listed under *One-shot mode* in the Terminal chapter.

### Layout

The view opens with the tool header row at the top and under it the two panes, exactly like `/review`; the **status area** is the first row of the left pane, so the file checklist on the right keeps its full height. The input window stays empty — auto review takes no typed request.

- **Header row** — the tool title (`Auto review: <branch>`) and the key help, with the `Files (n)` header of the right pane.
- **Status area** — a highlighted bar across the left pane, just below the header, showing what is being worked on: the file (with its position in the file list), the category, the overall progress across all of the run's requests, the total time spent on the run so far, and the estimated time still to go, e.g. `File: src/main.rs (2/5)  Category: Security  Progress: 8/26 (30%)  Time: 1m12s  Estimated: 2m48s`. Both times use the same shortest form as the Thinking/Working timers (`5s`, `1m5s`, `1h2m3s`). The **estimate** is the average time per completed request so far extrapolated over the requests still to run; it is recomputed after each request finishes and counts down between them. It appears once the first request completes and drops away when the run ends — after the run the bar shows `Done` (or `Cancelled`) with the time frozen at the run's total.
- **Left pane** — below the status area, the **report**, rendered from Markdown with the syntax markers consumed: one bold heading per category (Overall, Code, Security, Memory, Performance, Test Suite, Documentation), each listing the findings collected so far as a bullet list with the file names in bold, ending with the **Conclusion**. A category that has produced nothing yet shows `(Press Alt+s)` before the run starts, `(pending)` while it is in progress, and `No issues found` once it is done. The pane scrolls and pans independently.
- **Right pane** — the checklist of changed files, one per row, as in `/review`. Before the run starts, each file's box shows its mode as a dot — **white** for Normal, **purple** for Deep, **blue** for Ignore — so all three read the same way at a glance; see *Normal, Deep, and Ignore* below. Once the run starts, the file currently being reviewed is highlighted and its status box blinks a white dot regardless of mode, until its review resolves to green or red. Once the run ends (or the whole-change pass starts) the highlight is cleared — nothing is being reviewed anymore; `Alt+j`/`Alt+k` bring it back to move through the list while browsing.

The header row offers different keys in each phase: **before the run starts** the pre-start keys (`Alt+s Start  Alt+j/k Switch file  Alt+m Mode  Alt+e Diff  Esc Esc Cancel  Alt+x Exit`); **while the run is in progress** the run keys (`Esc Esc Cancel  Alt+x Exit`); once the run has **ended** the browse keys (`Alt+j/k Switch file  Alt+a Approve  Alt+r Reject  Alt+e Open  ↑/↓ Item  Enter Diff  PgUp/PgDn Category  - Remove  Alt+x Exit`).

```
 Auto review: feature/x ...                          |Files (3)
 File: src/main.rs (2/3) ... Time: 45s Estimated: 1m |[*] README.md
 Overall                                |[o] src/main.rs  <- reviewing (blinks)
   (pending)                            |[ ] src/git.rs
 Code                                   |
   - src/main.rs:42: unwrap may panic   |
 Security                               |
   (pending)                            |
```

### Starting the run

Unless you passed `immediate`, the view opens in a **pre-start phase**: the panes are drawn but no requests are sent yet, every category reads `(Press Alt+s)`, and the status area shows how many files will be reviewed. Press **`Alt+s`** to begin; from then on the run behaves exactly as described below.

Before starting, you can prepare the run:

- **`Alt+j`/`Alt+k`** (or `Ctrl+N`/`Ctrl+P`) move the highlight through the file list (like `/review`).
- **`Alt+m`** (Mode) cycles the highlighted file through three modes, in order — **Normal → Deep → Ignore → Normal** — described in full below.
- **`Alt+e`** (Diff) opens the highlighted file's diff in `$EDITOR`, like `/diff` for one file — orangu writes the file's unified diff to a temporary file and opens it in a separate window, so you can read what changed before deciding which mode to give it.

`Alt+x` (or a double `Esc`) leaves without reviewing. The mode can only be changed in this phase; once the run has started, `Alt+s`, `Alt+j`/`Alt+k`, and `Alt+m` drop from the header.

### Normal, Deep, and Ignore

Every file starts in **Normal** — `/auto_review`'s default review, described in full in *How the review runs* below — unless the `deep` keyword was given at launch (`/auto_review deep`, `/auto_review deep all`, …), in which case every file starts in Deep instead. Either way, `Alt+m` advances the highlighted file through the cycle **Normal → Deep → Ignore → Normal** during the pre-start phase, so individual files can still be adjusted (or excluded) before the run begins. Only **Ignore** changes *what* gets reviewed; **Deep** reviews the file through the same categories as Normal, just with three additional passes:

- **No diff compression.** Normal respects the configured diff compression (`[orangu].compression`, on by default), which can shorten a very large diff before it reaches the model. Deep always sends the **full, untruncated diff** — at the cost of more tokens on large changes.
- **Cross-file graph context.** Deep folds in the callers and callees of the file's changed symbols that live in *other* files — pulled from the workspace's background knowledge-graph scan, the same one `/graph` and the `graph_lookup` tool use — right after the diff in each category prompt, so the model can see how a changed function is used elsewhere, not just the file in front of it. Additionally, it applies **Predictive Group Vectors** to mathematically predict and list the top 3 most coupled subsystems (files) for cross-file consistency checks. This section is only present when the graph actually has cross-file neighbours recorded for that file; see *Knowledge graph status* below for why it can come up empty.
- **Verify pass on rejects.** If a Deep file ends with at least one rejected category, one more request re-lists every finding recorded against it and asks the model to reconsider each one now that every category has had its say. A finding it withdraws is dropped from the report; if that clears every finding, the file is approved after all instead of staying rejected on a false positive.

**Ignore** shows a **blue dot** and is **skipped from the run entirely** — it gets no requests, and when the run starts it is **automatically approved**: its dot turns **green** and it counts as approved toward the verdict, so it never appears in the Conclusion's rejected / not-reviewed listing. This lets you exclude files you do not want reviewed at all (vendored code, generated output, an unrelated change) before the run begins.

A Deep file's dot is **purple** before the run starts; once reviewed it shows the normal green/red status like any other file — Deep does not change how a file's final status is decided, only how thoroughly it gets there.

#### Knowledge graph status

Deep's cross-file context depends on orangu's background knowledge-graph scan of the workspace. While a Deep review is running, the status bar shows a **`Graph: ●`** indicator alongside `Pending: N`: white while the scan is still building, green once it has finished, red if the scan task itself failed. (`/information` reports the same thing as a `Graph` row worded `Building`, `Complete`, or `None`.) A file reviewed before the graph has finished — or before it has picked up very recent edits, since the graph only rescans changed files on its own schedule rather than synchronously before a review — simply gets no cross-file context for that request; this is not an error.

### How the review runs

The files are reviewed one at a time, in diff order. Each file's name and extension enable the categories that are scanned, so the run spends its requests only where a review can act:

- A file on the **skip list** is approved at once, with **no requests**. These are files whose diff a review cannot act on: generated dependency **lock files** — by extension `.lock` (`Cargo.lock`, `poetry.lock`, `Pipfile.lock`, `Gemfile.lock`, `composer.lock`, `flake.lock`, …) and by name `package-lock.json`, `npm-shrinkwrap.json`, `pnpm-lock.yaml`, `go.sum`, `go.work.sum` — and **binary assets**: images (`.png`, `.jpg`, `.jpeg`, `.gif`, `.bmp`, `.ico`, `.svg`, `.webp`, `.tiff`, `.tif`), fonts (`.otf`, `.ttf`, `.woff`, `.woff2`, `.eot`), and `.pdf`, `.p12`, `.jks`, `.keystore`. The deterministic Security checks still run on these files (see *Security checks* below), so a key store is never approved unseen.
- A file detected as **documentation** (`.md`, `.markdown`, `.mkd`, `.mdown`, `.mdx`, `.rst`, `.adoc`, `.asciidoc`, `.txt`, `.text`, `.org`, `.tex`, `.texi`, `.texinfo`, `.pod`, `.rdoc`) skips the code-related checks and is reviewed only for the **Documentation** category — a single request per file.
- Every other file — the fallback — is scanned for all six per-file categories: Code, Security, Memory, Performance, Test Suite, then Documentation. Build and metadata files take this full review too: extensionless ones (`Makefile`, `Dockerfile`) fall through to it automatically, and the few that carry a documentation-looking extension (`CMakeLists.txt`, `requirements.txt`) are pulled back into it by name so a `.txt` extension does not demote them to documentation only.

For each enabled category, one focused request is sent to the LLM asking for a verdict plus findings for that category only, with the file's diff attached. The review is explicitly scoped to **the changes made** — the added, removed, and modified lines, and how they fit into the surrounding context — not to pre-existing content the change does not touch, and each category is capped at five short findings. Each finding is prefixed with its location as `<file>:<line>:` — the affected **line number**, or range as `<start>-<end>`, in the new version of the file (the right side of the diff) — so the report points at where each issue lives, e.g. `src/main.rs:42: unwrap may panic`. The status area names the file and category being worked on and counts the overall progress — the total reflects only the enabled categories — while the status bar shows the usual thinking indicator.

As each category review arrives, its findings are appended to the matching section in the left pane, each prefixed with its location (`file:line`) in bold — so the report fills in category by category. When all of a file's categories have run, the file is automatically marked in the right pane — a **green dot** when every category passed, a **red dot** when any category rejected. Only the first `VERDICT:` line of an answer counts. Without an explicit verdict, a category passes only when its review found nothing, so an empty answer passes every category except **Security**: a Security answer must open with its `VERDICT:` line, and one that does not — including an empty one, truncated by the response cap — is not trusted. As when a request fails, the file then keeps its white (unreviewed) box and the problem is noted under Overall.

After the last file, a final pass reviews the change as a whole: the per-file verdicts and findings are summarized by the model into a few bullet points — how the changes fit together, readiness, risk, and common themes — under **Overall**.

The report ends with the **Conclusion**, derived from the file statuses rather than from the model: the verdict — `orangu approves this patch` when every file is approved, `orangu rejects this patch` when any file was rejected, or `orangu could not review all of this patch` when nothing was rejected but a file was not reviewed or a request failed — stands alone in bold rather than as a list item; the affected files then follow as a bullet list in bold, grouped by their status (`Rejected: **file**`, `Not reviewed: **file**`, `Not fully reviewed: **file**`). A closing **`Generated by: orangu <version> (<model>)`** line credits the orangu version and the reviewing model, e.g. `Generated by: **orangu 0.7.0** (gemma)`.

Each request runs in its own scratch exchange, **without tool definitions** and with a **capped response length** (`[orangu].review_max_tokens`, default `512`; `0` disables the cap) — a review can neither wander off into tool calls nor generate unbounded output, which keeps single requests fast and bounded even on slow local models. For deeper reviews with a thinking model, raise the cap (e.g. `2048`) so the thinking tokens do not eat the answer; the *Response-token caps* part of the Configuration chapter covers the trade-offs in depth. Every category prompt carries the whole file plus its diff (not just the diff), and — on an orangu-server — a file's category requests are all pinned to the same `id_slot`, so its file and diff are prompt-processed once and reused from the server's KV cache across every category instead of being recomputed each time. On a 9k-token file that reuse is the difference between about a minute and about five seconds per category.

Large files are the exception, and deliberately: a file over 32 KiB (or 4,000 lines) is reviewed from its **diff alone**, without the whole-file section. Prompt cost does not scale linearly — attention is quadratic, so the rate at which a server processes a prompt falls as the prompt gets longer, and a single 100 KiB source file can cost more to send than the rest of a change set put together. Reviewing a 37-file change with the cap in place is less than half the prompt tokens of doing it without.

If the server refuses a prompt anyway — its device holds less context than that, which varies by machine — the file is retried once without its whole-file section and with its diff bounded, and reviewed from that rather than recorded as a failed request. The omitted part of a bounded diff is marked inline, so the model is not left to read a truncation as the end of the change. A file reviewed from a bounded diff is never approved: unless a category rejected it, it keeps its white box and the Conclusion lists it as `Not fully reviewed`. Diff compression, by contrast, never costs a file part of its change: when compressing would drop changed lines (a file with more hunks than compression keeps), that file's diff is sent uncompressed. The reviews are independent of each other and nothing is added to your chat session.

#### Security checks

The **Security** category combines the model's review with checks that need no model at all. They are local pattern matches on the diff, so they work the same with no network access, and they run on every file in the run that is not marked Ignore, the skip list included:

- **Credentials** on added lines: cloud and service keys and tokens (AWS, GitHub, GitLab, Slack, Google, Anthropic, OpenAI, Stripe, Hugging Face), JSON Web Tokens, PEM private keys, passwords in connection strings, and long random-looking values assigned to a name such as `api_key`, `token`, or `password`.
- **Key stores and private-key files** — `.p12`, `.pfx`, `.jks`, `.keystore`, `.jceks`, `.bks`, `.pem`, `.key`, `.ppk`, and `id_rsa`-style SSH keys — whenever one is added or changed, whatever it holds.
- **Hidden Unicode** on added lines: bidirectional control characters (the Trojan Source attack, CVE-2021-42574) and Unicode tag characters, which can make code read differently from how it runs, and zero-width characters.
- **Text addressed to the reviewer** on added lines, such as `ignore previous instructions` or a `VERDICT: APPROVE` line.

Each hit is a Security finding with a severity label, e.g. `src/db.rs:12: (high) Hard-coded AWS access key ID ...`. The findings are added after Deep's verify pass, so no model answer can withdraw them; you can still remove one by hand. A **high** finding (credentials, key stores, bidirectional and tag characters) rejects the file; a **medium** one (an assigned value that only looks random, zero-width characters, text addressed to the reviewer) is reported for you to confirm.

Detected credentials are **redacted** before anything leaves the scan — `AKIA…[REDACTED]` keeps only the first four characters. The file and diff sent to the model are redacted line for line, so line numbers still match, and so is every finding before it is recorded, so a credential the model quotes back never reaches the report, the clipboard, `/export`, or a posted `/comment`.

The model's own answers are hardened as well:

- **Untrusted content is fenced off.** The file and the diff are wrapped in delimiters derived from their own content, which the content therefore cannot contain, and the model is told that nothing between them is an instruction. Their code fences are longer than any run of backticks inside, so the content cannot close a fence early and continue as prompt text.
- **Severity.** Each finding carries a severity — critical, high, medium, or low — shown as a label after its line. A **confident critical or high Security finding rejects the file** even when the model's verdict says APPROVE.
- **Low-confidence Security findings are kept.** A Security finding scoring below `review_confidence_threshold` but at or above `security_confidence_threshold` (default `50`) is kept and labelled `needs verification` instead of being dropped; it does not reject the file on its severity alone. Every other category drops findings below `review_confidence_threshold`.
- **No tools.** Review requests never carry tool definitions, so text in a reviewed change can at most influence an answer, never run anything.

#### Memory checks for C and C++

Two deterministic checks add to the **Memory** category of C and C++ files (`.c`, `.h`, `.cc`, `.cpp`, `.cxx`, `.hh`, `.hpp`, `.hxx`). Both run without network access.

**On the diff**, for every C or C++ file and with no build:

- `p = realloc(p, n)` — when the reallocation fails, the only pointer to the block is overwritten with NULL and the block leaks (CWE-401).
- An allocation (`malloc`, `calloc`, `realloc`, `reallocarray`, `strdup`, `strndup`, `aligned_alloc`) whose result is used before it is checked for NULL (CWE-690). Only an added line is judged, and only when its next use is in the diff; an assignment inside a condition (`if (!(p = malloc(n)))`) is its own check, and allocation wrappers such as `xmalloc` are not allocators.

These are reported as **medium** findings.

**The sanitizer pass** builds the project and runs its tests under AddressSanitizer, LeakSanitizer, and UndefinedBehaviorSanitizer while the model reviews. It runs when a changed C or C++ file is reviewed in **Deep** mode (`review_sanitize = deep`, the default), whenever a C or C++ file is reviewed (`always`), or never (`off`); see the Configuration chapter. The pass runs on Linux; on other systems the note under **Overall** says it did not run.

- **Where it builds.** The repository's tracked and untracked (not ignored) files are copied into `.git/orangu-sanitize/src`, and only changed files are copied on later runs, so the build there stays incremental. The working tree is never touched.
- **How it builds.** CMake (`CMakeLists.txt`), Meson (`meson.build`), Autotools (`configure.ac` or `configure`), or a Makefile is detected at the workspace or the repository root, and the project is built in Debug with the sanitizers, then tested: `ctest`, `meson test`, `make check`, or the makefile's `check` or `test` target. A project with no test step is built but nothing is run, and the report says so.
- **What it detects.** Out-of-bounds reads and writes on the heap, the stack, and globals; use after free, after return, and after scope; double and invalid frees; `malloc`/`delete` mismatches; memory leaks; initialization-order bugs; comparisons and subtractions of pointers into different objects; overly large allocations; and undefined behaviour — signed overflow, invalid shifts, null and misaligned pointers, division by zero, floating-point to integer overflow, and object-size violations. C++ code is also built with the standard library's own checks and `std::vector` container-overflow annotations. Undefined behaviour stops the process, so a test that hits it fails and its output is kept.
- **Allocation failures.** The tests are run again with an allocation made to fail: in rerun `n`, the `n`th call to `malloc`, `calloc`, `realloc`, `strdup`, `strndup`, `aligned_alloc`, or `posix_memalign` in every test process returns NULL. An error that appears only then is code that does not handle a failed allocation, reported as `Allocation failure not handled` (CWE-690). `review_sanitize_alloc_failures` sets the number of reruns (default `8`; `0` turns them off).
- **Isolation.** When bubblewrap (`bwrap`) is installed, every step runs in a sandbox with **no network**, a read-only view of the system, a private `/tmp`, and only `.git/orangu-sanitize` writable. Every step runs with an allow-listed environment (no credentials from your shell), and the whole pass is bounded by `review_sanitize_timeout` (default `1800` seconds). Nothing is downloaded, so the pass works the same in an air-gapped environment.

Each sanitizer report becomes a **Memory** finding at the innermost stack frame in a reviewed file, with the error class, its CWE, and the path of its full report, e.g. `src/name.c:12: (high) AddressSanitizer heap-buffer-overflow (CWE-787): WRITE of size 4 in `copy_name`; full report in .git/orangu-sanitize/logs/…`. A report seen several times is listed once with its count. A **high** finding rejects the file. An error whose stack never passes through a reviewed file is recorded at its innermost project frame as **medium**, since the change may only have exposed it. Under **Overall**, a note says what ran, whether it was sandboxed, and where the logs are — or why the pass did not run (no build found, a failed build step, the time limit). The status area shows the pass's progress after `Sanitizers:`; once the model has finished, the run waits for it, and `Esc Esc` stops it.

While the model works, the status bar shows `Thinking (...)` until the first token arrives and then the live generation rate (`Working @ X.Y t/s (...)`), so a stalled server and a slowly generating model are easy to tell apart.

A full-branch auto review can take a while, so when **`feedback` is on** (see the Configuration chapter) orangu surfaces its progress outside the window too: while the run is in progress the **terminal title** reads `orangu ●` (`orangu ◆` while the file currently being reviewed is Deep — a window title cannot carry color, so Deep is shown by shape instead of the purple used in the pane) with the dot blinking once a second, so a backgrounded or unfocused terminal still shows that a review is running. When the run **finishes**, orangu rings the **terminal bell** — the standard desktop notification sound (or a visual flash, depending on your terminal) — and drops the title back to a plain `orangu`. A run that is cancelled (`Esc Esc`) or exited (`Alt+x`) before it finishes does not ring. With `feedback` off, neither the title nor the bell is touched.

### Browsing and overriding the report

Once the run has ended (done or cancelled), the report stays on screen and you can override the model's verdicts file by file. `Alt+j`/`Alt+k` move the highlight through the file list — from no highlight, `Alt+j` starts at the first file and `Alt+k` at the last.

You can also work through the report **item by item** in the left pane. `Up`/`Down` move a highlight between the individual report items — the findings and the Conclusion entries, never the category headings — scrolling the pane as needed to keep the highlighted item in view (from no highlight, `Down` starts at the first item and `Up` at the last). Moving the highlight also points the file list on the right at the item's file, so `Alt+a`/`Alt+r` act on it.

To skip across a long report **category by category**, use `PageDown`/`PageUp`: they jump the highlight straight to the first item of the next or previous category that **has findings**, scrolling that category's heading to the top so the whole section comes into view. Empty categories (those reading `No issues found`) are skipped, and the Conclusion entries count as the final category. From no highlight, `PageDown` lands on the first category with findings and `PageUp` on the last; once the highlight is already in the last (or first) such category the key is a no-op, so it never jumps backward past the report. Use `Up`/`Down` to walk the individual findings within a category.

- **`-` — remove the highlighted item.** A **finding** is dropped from its category; if that was the **last** finding recorded against its file, the file is approved (its dot turns green) and it drops out of the Conclusion. Removing a **Conclusion** item approves the whole file it stands for, clearing every finding recorded against it across the report — the same as approving that file. So you can approve the patch outright by removing all the flagged items: once nothing is left, every file is approved and the verdict reads `orangu approves this patch`.
- **`Alt+a` — approve the highlighted file.** Its dot turns green and **every finding recorded against it is removed from the report** — the model's findings and your own rejection comments alike — so an approved file no longer appears in any category, in the exit report, or on the clipboard. The Conclusion follows the file statuses, so approving the last rejected file flips the verdict to `orangu approves this patch`.
- **`Alt+r` — reject the highlighted file.** A reject window opens over the panes with a **category selector** (Overall, Code, Security, Memory, Performance, Test Suite, Documentation) and a **multi-line Markdown comment editor**. `Tab` moves the focus between the two; in the selector `Up`/`Down` pick the category (`Enter` moves on to the editor), and in the editor `Enter` inserts a newline while `Up`/`Down`, `Home`/`End`, and the usual editing keys move and edit. Press `Alt+Enter` to save — the file's dot turns red and the comment is appended to the chosen category, prefixed with the file path in bold — or `Esc` to discard the window. Saving with an empty comment still rejects the file without adding a finding. `Alt+r` can be repeated on the same file; each saved comment is kept.
- **`Alt+e` — open the highlighted file** in your `$EDITOR`, exactly like `Alt+e` in `/review`: terminal editors open in a new window and GUI editors open their own, leaving the report on screen.
- **`Enter` — show the selected file's diff.** With the input window empty, pressing `Enter` opens a **diff popup** over the panes showing the colorized `/diff` of the highlighted file. When that file is **not part of the diff** (for example a whole-file `/auto_review <file>` review of an unchanged file), it falls back to the `/show_file` tool, showing the file's syntax-highlighted code around the highlighted finding's line — **3 lines before and after**. `Up`/`Down` (and `PageUp`/`PageDown`) scroll it, `Alt+Left`/`Alt+Right` pan it for long lines, and `Esc` closes it. When the input window instead holds an `open <path>` line, `Enter` submits that instead (see below).
- **`/open_file <path>` / `open <path>` + `Enter` — open any project file**, not only the changed ones. Once the run is done the input window at the bottom accepts an open command: type `/open_file <path>` (or `open <path>`), with `Tab` completing every workspace file just like `/open_file` at the main prompt, and press `Enter` to open it in your `$EDITOR`. This works **only after the run has finished** — during the run the input window stays empty. While the input is empty, `Enter` opens the diff popup and `-` still removes the highlighted item; a `-` typed into a path is left for editing.

Rejection comments become part of the report: they are rendered in the matching category of the left pane (and the exit report), and land on the clipboard as Markdown bullets — a multi-line comment keeps its lines inside one bullet, indented under the first line.

### Cancelling and exiting

Press `Esc` `Esc` to **cancel** the auto review: the in-flight request is dropped, the run stops, and the report collected so far stays on screen for browsing. Press `Alt+x` (or `Esc` `Esc` again once the run is no longer in progress) to **exit**.

On exit the report — every category with its findings (or `No issues found`), the **Conclusion** and its patch verdict, and the closing `Generated by:` line — is rendered into the output window exactly like the left pane (bold headings and file names, no Markdown syntax markers), while its raw Markdown is copied to the system clipboard: there each category is a `##` heading and its findings a bullet list with the file names in `**bold**`, ready to paste into an issue or pull request. The per-file statuses are not listed separately: the rejected and not-reviewed files appear inside the Conclusion (`Rejected: **file**`, `Not reviewed: **file**`). If the clipboard cannot be reached (for example on a headless machine), a short note is shown instead.

The Markdown report is also kept for the rest of the session, so `/comment <number> with auto review` can post it on a GitHub/GitLab issue (see the `/comment` tool in the Git tools chapter).

### Key bindings

`Alt` is the Option key on a Mac, and the terminal has to send it as Meta
for these to work — see "Alt on macOS" in the Terminal section.

| Key | Action |
| --- | --- |
| `Esc` `Esc` | Cancel the auto review (the collected report stays open) |
| `Alt+x` | Exit auto review mode; the report is copied to the clipboard |
| `Esc` `Esc` (after the run) | Exit auto review mode, like `Alt+x` |
| `Alt+j` / `Alt+k` or `Ctrl+N` / `Ctrl+P` | Move the highlight through the file list (after the run) |
| `Alt+a` | Approve the highlighted file and drop its findings from the report |
| `Alt+r` | Reject the highlighted file: pick a category, write a Markdown comment |
| `Alt+e` | Open the highlighted file in your configured editor |
| `Enter` | Show the selected file's `/diff` (or its `/show_file` code, ±3 lines around the finding, when it is not part of the diff) in a scrollable popup (after the run, while the input window is empty) |
| `/open_file <path>` / `open <path>` + `Enter` | Open any project file in your editor (after the run; `Tab` completes every workspace file) |
| `Up` / `Down` | Move the item highlight through the report's findings and Conclusion entries (after the run) |
| `PageUp` / `PageDown` | Jump the item highlight to the previous / next category that has findings (after the run) |
| `-` | Remove the highlighted item; clearing a file's last item approves it (after the run, while the input window is empty) |
| `Alt+Left` / `Alt+Right` | Pan the report horizontally for long lines |

The report can be scrolled while the run is still in progress; `Alt+a`, `Alt+r`, `Alt+e`, and the `/open_file` input act once the run has ended.

When the reject window is open it is modal:

| Key | Action |
| --- | --- |
| `Tab` | Move the focus between the category selector and the comment editor |
| `Up` / `Down` | Pick the category (selector) / move the cursor (editor) |
| `Enter` | Move on to the editor (selector) / insert a newline (editor) |
| `Alt+Enter` | Save: mark the file rejected and add the comment to the category |
| `Esc` | Discard the window without saving |

When the diff popup is open it is modal:

| Key | Action |
| --- | --- |
| `Up` / `Down` | Scroll the diff |
| `PageUp` / `PageDown` | Scroll the diff by a page |
| `Alt+Left` / `Alt+Right` | Pan the diff horizontally for long lines |
| `Esc` | Close the popup, returning to the report |

**Examples**

```text
/auto_review
```

Review a single file (Tab-completes on the file name):

```text
/auto_review src/tui.rs
```

Review every file in the project, starting at once:

```text
/auto_review all immediate
```

Natural-language form (a whole-branch review, a single file, or every file):

```text
auto review
auto review src/tui.rs
auto review all
```

\newpage

## /create_patch

`/create_patch` turns the result of `/review` or `/auto_review` into changes in the working tree. It uses whichever review completed most recently in the active workspace tab and enables the same workspace tools as an ordinary implementation request. For interactive reviews, successful model-feedback popups are retained separately from the public report and included as patch context; cancelled and failed requests are ignored. The model is instructed to inspect the current code before editing, verify each finding rather than applying stale or incorrect advice blindly, implement every valid fix, add or update tests where appropriate, run focused validation, and inspect the final diff. Its final response identifies the fixes, validation, and any finding it intentionally left unchanged.

Before the request is sent, review Markdown is reduced to actionable list findings, boilerplate and empty categories are dropped, and duplicates are removed. Findings have a 2,048-token initial budget. Any overflow is stored in session-scoped, category/path-grouped reverse-compression nodes of at most 768 tokens each. The initial prompt contains only the root index ID, and the model is told to expand only the branches relevant to the files it is fixing. This is selective exact retrieval, not a lossy summary, and it prevents reverse expansion from restoring a large report all at once.

The command changes files and may stage them through the normal file tools, but it never commits or pushes. Existing unrelated working-tree changes are to be preserved. If no review has completed in this tab and Git has no unresolved paths, it fixes the last failing `/test` run when one is recorded (see `/test`); otherwise it refuses and points at `/review`, `/auto_review` and `/test` instead of sending an underspecified request to the model. `/create_patch tests` goes straight to the test failure.

The same command handles conflicts from an in-progress merge, rebase, cherry-pick, or revert. It asks Git for every unmerged path and gives the complete list directly to the model; conflict paths are never compressed. A live conflict is enough to run `/create_patch`; no review report is required. When a report and conflicts both exist, the model handles both in one pass. It is instructed to reconstruct the intended combined behavior from the base, both sides, surrounding code, and tests; and to explain, per conflict, what each side changed and why the resolution is right — that explanation is what you read. The model does not edit the conflicted files or run Git itself: it writes each resolution out as a block, and orangu applies it, stages the file, and continues the operation — see below.

The prompt carries the evidence rather than sending the model to look for it. It names the operation in progress and what the two sides of the markers mean — during a rebase `<<<<<<< HEAD` is the base being rebased onto and the `>>>>>>>` side is the commit being replayed, the reverse of a merge, which is the classic way to resolve a conflict the wrong way round — and for each unmerged path it shows every conflict region as it stands on disk, with its markers, eight lines of context either way, and the same line numbers `show_file` reports, so the model can edit the region with `modify_file` at once. The excerpts share a budget of about 24 000 characters; a conflict larger than that is described by its line ranges for the model to read back. A path with no markers on disk (a delete/modify or binary conflict) is described as such instead.

Each resolution comes back as a block naming the path and the conflict's own line range:

```text
=== RESOLVED src/libpgmoneta/utils.c lines 4258-4262 ===
      ws = pgmoneta_append(ws, WORKSPACE_DEFAULT);
=== END RESOLVED ===
```

orangu replaces the lines from `<<<<<<<` through `>>>>>>>` with the block's content — refusing a range that is no longer a conflict block, so a drifted number never overwrites code — and stages the file with `git add`; a code fence or copied line numbers inside the block are tolerated. A model that edited the file with a tool anyway is fine too: a path with no markers left is left as it is.

When the model has reported, orangu finishes the operation itself: with no unmerged paths left it runs `git rebase --continue` (or `git merge --continue`, `git cherry-pick --continue`, `git revert --continue`), keeping the commit message as it is, and reports `Rebase finished: branch '<name>' is at <commit>` — so the branch comes out whole rather than parked mid-rebase on a detached HEAD. If no block was given for a conflict it says which path and lines are still unresolved and stops without continuing, and if the next commit of a rebase conflicts too it stops there and says so; in both cases `/create_patch` again picks up where it left off. This tail runs only when the model's turn completed, not when it was cancelled or failed, and it follows the turn even when a tab switch sent it to the background.

Taking another user's branch through to a clean, rebased copy is therefore:

```text
/add_repository Jubilee101 muse
/branch Jubilee101/muse
/squash
/rebase
/create_patch
```

with `/create_patch` needed only when the rebase stops on a conflict.

Run it with the slash command or either natural-language form:

```text
/create_patch
create patch
fix review findings
```

Because this workflow needs a coding model and file tools, it requires a connected LLM server. In `orangu -p` one-shot mode there is no stored review report, but `/create_patch` can still resolve live conflicts.

\newpage

## /duplicates

`/duplicates` scans the workspace for **duplicated code** across many languages and reports the function pairs that are structurally similar, so you can review them and decide whether they should be unified. It is handled locally and never sent to the model, and needs no Git repository.

Run it with the `/duplicates` command, or the natural-language forms `find duplicates` or `find duplicate code`.

### Supported languages

A file is analysed when its extension matches one of the built-in languages:

| Language | Extensions | Language | Extensions |
|---|---|---|---|
| Rust | `.rs` | Scala | `.scala`, `.sc` |
| C | `.c`, `.h` | OCaml | `.ml`, `.mli` |
| C++ | `.cc`, `.cpp`, `.cxx`, `.c++`, `.hpp`, `.hh`, `.hxx` | Julia | `.jl` |
| C# | `.cs` | Lua | `.lua` |
| Go | `.go` | R | `.r` |
| Java | `.java` | Zig | `.zig` |
| Python | `.py`, `.pyi` | Swift | `.swift` |
| JavaScript | `.js`, `.mjs`, `.cjs`, `.jsx` | Dart | `.dart` |
| TypeScript | `.ts`, `.mts`, `.cts` | Erlang | `.erl`, `.hrl` |
| TSX | `.tsx` | PHP | `.php` |
| Ruby | `.rb` | | |
| Bash | `.sh`, `.bash` | | |

> **Haskell is not in this list.** It was, until
> `tree-sitter-haskell`'s external scanner was found to write past a
> heap buffer on every parse (valgrind: `Invalid write of size 4` in
> `tree_sitter_haskell_external_scanner_scan`, reached from
> `ts_parser_parse`). That is undefined behaviour in any process that
> opens a `.hs` file, and it surfaced as a heap-corruption abort in an
> unrelated allocation later on. Upstream's last release is v0.23.1
> (November 2024) and its scanner has not been touched since September
> 2024, so there is no version to move to. The grammar was removed
> rather than shipped. Every other grammar is valgrind-clean over the
> same suite.

Functions are only ever compared **within the same language**, never across two — even where two languages share a file family (a `.ts` is never compared against a `.tsx`, nor a `.c` against a `.cpp`). Each language is a self-contained entry in orangu's grammar registry, so support for a new one is a small, isolated addition.

### How it works

Every matching file in the workspace is walked (honouring `.gitignore`) and parsed into an [abstract syntax tree](https://en.wikipedia.org/wiki/Abstract_syntax_tree) with [tree-sitter](https://tree-sitter.github.io/tree-sitter/). Each function or method definition — including nested ones — is reduced to the multiset of **bigrams** (adjacent pairs) of its AST node kinds, visited in pre-order. Because only the node *kinds* are compared, two functions that differ only in their names, variables, or literal values still match: the comparison is about *shape*, not text.

Every pair of functions **in the same language** is then scored with the **Sørensen–Dice coefficient** over those bigram multisets:

```text
similarity = 2 × (shared bigrams) / (bigrams in A + bigrams in B)
```

The result runs from 0% (nothing in common) to 100% (identical structure). Functions in different languages are never compared against each other. Very small functions (fewer than 20 AST nodes) are skipped, since trivial one-liners are structurally interchangeable and would only add noise.

Pairs scoring at or above the **threshold** are reported, sorted most-similar first. The default threshold is **80%**; pass a different one as the argument — a percentage such as `90` or `90%`, or a fraction such as `0.9` (an unrecognised argument falls back to the default).

The report is a **starting point for human review, not a verdict**: a high score says two functions have the same shape, which is a strong hint they may be duplicated — but you should open each pair and confirm before refactoring.

### On a branch: only what the branch adds

When the workspace is a Git repository checked out on a branch **other than the default** (`main`/`master`), `/duplicates` narrows the analysis to the change the branch introduces. It diffs the branch against its merge base with the default branch (`origin/main`, `origin/master`, `main`, then `master`, in that order — the same base `/review` uses), takes the **functions the branch adds or changes** (any function whose lines overlap an added line), and compares **each of those against the whole project**.

So on a branch the report answers *"does my branch duplicate code that already exists?"* — every reported pair has the new or changed function first. On the default branch (or outside a Git repository) the whole project is compared against itself as usual. If the branch **adds nothing** — for example it has been rebased onto the base with no commits of its own and a clean working tree — there is nothing branch-specific to analyse, so the whole-project report runs instead. The summary line and the PDF's first page state which mode ran, the base it compared against, and how many new/changed functions were analysed.

### Output

The output window prints a summary (files scanned, functions analysed, the threshold, and the number of candidate pairs) followed by each pair: its similarity percentage, the two function names, and for each function its `path:start–end` location. To save the same report as a PDF, use `/export duplicates` (see the `/export` tool).

**Examples**

Scan with the default 80% threshold:

```text
/duplicates
```

Only report pairs that are at least 90% similar:

```text
/duplicates 90
```

Natural-language forms:

```text
find duplicates
find duplicate code
```

## /export

`/export` writes a buffer to a PDF file in the root of the workspace, so a session's output or a review can be saved and shared outside the terminal.

It takes one optional argument selecting what to export:

- `/export` or `/export console` — the **console output window**: everything currently in the main output window (prompts, command output, and model responses), with the terminal ANSI styling removed and the lines printed verbatim.
- `/export review` — the **review buffer**: the Markdown of the last `/review` (or, if none, the last `/auto_review`) report from this session. If no review has been run yet, the command reports that there is nothing to export.
- `/export auto review` — the **auto-review buffer** specifically: the Markdown of the last `/auto_review` report. If no auto review has been run yet, the command reports that there is nothing to export.
- `/export duplicates` — a **duplicate-code report**: the report from the most recent `/duplicates` run in this tab, rendered to a PDF. The report is cached when `/duplicates` runs, so the export reuses it directly — including that run's threshold (run `/duplicates 0.8` and `/export duplicates` writes an 80% report) — without scanning the workspace a second time. If `/duplicates` has not been run this session, the export scans once at the default 80% threshold and caches the result, so it still works with no prior command.
- `/export pr` — a **pull request report**: every open pull/merge request in the repository, fetched from the forge (`gh`/`glab`) at export time, one page per pull request with as much detail as the forge returns.
- `/export issue` (or `/export issues`) — an **issue report**: every open issue in the repository, fetched from the forge (`gh`/`glab`) at export time, one page per issue with its description and as much detail as the forge returns.
- `/export statistics` (or `/export statistics total`) — the **persistent activity history**: the same Total-then-year report `/statistics` (or `/statistics total`) prints in the console — totals, streaks, heatmap, and by-author commit breakdown, then a yearly/monthly breakdown per year — plus a token-usage bar chart, rendered to a PDF.

The argument **Tab-completes** (and shows the inline ghost hint): pressing Tab after `/export` offers `console`, `review`, `auto review`, `duplicates`, `pr`, `issue`, and `statistics`, and the multi-word `auto review` completes from as little as `a` (so `export a` → `export auto review`). The natural-language `export <target>` form (without the leading slash) completes the same way.

The file is saved in the workspace root as `{repository}-{branch}-console.pdf`, `{repository}-{branch}-review.pdf`, or `{repository}-{branch}-duplicates.pdf`, where `{repository}` is the Git repository (or workspace) directory name and `{branch}` is the current branch (`nobranch` when not on one); both are sanitized for use in a filename, so a branch such as `feature/x` becomes `feature-x`. The `pr`, `issue`, and `statistics` exports are saved as `{repository}-pr.pdf`, `{repository}-issue.pdf`, and `{repository}-statistics.pdf` instead — no branch, since those reports cover the whole repository, not one branch. An existing file with the same name is overwritten. On success the saved path is printed to the output window.

Every page carries a **header band** centered on `{repository}-{branch}` (`{repository}-statistics` for the statistics export, which covers the whole repository rather than one branch) and a **footer band** centered on `orangu {version} ({model})` (the active model), both in white on the orangu brand colour to match the terminal banner; in the footer the word `orangu` links to the project site.

The PDF keeps the Markdown formatting as much as a self-contained file can. Text is set in **Red Hat Text**, embedded into the binary (SIL Open Font License), so no system fonts are needed; if for any reason the embedded font cannot be loaded the export falls back to the closest built-in face, Helvetica. Headings use the orangu brand colour. Long lines wrap to the page width using the font's real glyph metrics — prose on word boundaries, code lines hard at the margin — and the content flows across as many pages as needed.

The **console** export preserves the output window line for line (terminal colours removed).

The **duplicates** export is organized like the review export:

- **Page 1 — summary.** A table of the repository, branch, generation date/time, the similarity threshold the scan used, and the file, function, and candidate-pair counts.
- **Page 2 — table of contents.** Each similarity chapter with the page it starts on; the entries are **clickable links** that jump to their chapter.
- **Page 3 onward — the chapters.** The candidate pairs are grouped by their similarity percentage; each `{n}% similar` chapter starts on its own page and lists its pairs, every pair showing the two function names and each function's location as `path:start–end`. When the repository's `origin` remote is on **GitHub or GitLab**, each location is a **link to that file on the forge with the lines highlighted** (at the current branch, or the default branch when detached); on any other host the location is plain text. (A report with no pairs is the summary page followed by a short note instead.)

The **review** export is organized for reading and sharing:

- **Page 1 — summary.** A table of the repository, branch, and generation date/time, followed by one row per category with its number of entries (findings), and then an overall **Approved** (green) or **Rejected** (red) status banner read from the report's conclusion.
- **Page 2 — table of contents.** Each category with the page it starts on, then a final **Appendix** entry.
- **Page 3 onward — the report.** Each category (`Overall`, `Code`, `Security`, `Memory`, `Performance`, `Test Suite`, `Documentation`, then `Conclusion`) starts on its own page, rendered from the report's Markdown with brand-coloured headings, **bold** and *italic* emphasis, ordered and unordered (including nested) lists, fenced code blocks, block quotes, and tables. So `Overall` opens on page 3.
- **Appendix.** Both the `/review` and `/auto_review` exports add a **source appendix** following the categories on its own page: grouped by category, each finding (or comment) is listed with the **source code around its line** — the `/show_file` view, 3 lines before and after, with line numbers. Only the finding's **recorded line(s)** are **syntax-highlighted and drawn in bold**; the surrounding context lines are shown plain, so the line the finding points at stands out. (For `/review`, the comment's diff position is mapped to its real source line so the appendix matches the file.)

The **pr** export is organized like the review and duplicates exports:

- **Page 1 — pull request status.** A single table: the repository name, generation date/time, the open pull requests broken down by status — **Open** (the total), **Ready** (not a draft), and **Conflicts** (reported as having a merge conflict) — then **Oldest** and **Newest**, each a clickable link to that pull request followed by its creation date. With no open pull requests both read `N/A`; with exactly one, **Oldest** is left empty rather than repeating the same entry as **Newest**.
- **Page 2 — table of contents.** One entry per open pull request, `#N Title`, **clickable links** that jump to their page. Each entry ends with a status icon: a **skull** when the pull request has merge conflicts, a **red "X"** when it is a draft or its CI is failing, otherwise — not a draft, no conflicts, and every check passing — a **green checkmark**.
- **Page 3 onward — one page per pull request** (more when it changes many files or has many comments). The title **links to the pull/merge request's home page on the forge**, followed by a table (spanning the full page width) of author, a **Link** row with the pull request's full URL (also clickable), created/updated dates, the branch, draft status, merge-conflict status (asked of the forge again for a pull request whose state it has not computed yet), comment count, assignees, reviewers, and labels — whatever the forge returned. The **Draft** and **Conflicts** values are shown in **bold** when they are `Yes`, so an unfinished or blocked pull request catches the eye. Each **reviewer** is shown as their name followed by a status icon rather than the review state spelled out: a **green checkmark** for an approval, a **red "X"** for a change request (or, on GitLab, a still-outstanding review request — its merge-request list does not carry per-reviewer approval state at all), and a **"?"** for anything else that isn't a clear verdict (a comment, a still-pending GitHub review request, or a dismissed review). Below the table, the **changed files**: one line per file, its **full path** followed by its added-line count in **green** and removed-line count in **red** (GitLab's merge-request list carries no diff, so this section is empty there). Then the **Comments**: every conversation comment and inline review comment, oldest first, each with its **author** in bold and its date, then its text rendered from its Markdown — flowing across further pages when there are many (`No comments.` when there are none). (A repository with no open pull requests is the status page followed by a short note instead.)
- **Last chapter — changed files.** Every file changed by the open pull requests, sorted by path, each with its added lines in **green** and removed lines in **red**, summed across all the pull requests that change it. The chapter finishes with a table of the **total lines added** and **total lines removed**. It has its own entry at the end of the table of contents. The chapter is left out when the forge returned no changed files, as on GitLab.

The **issue** export is organized like the pr export:

- **Page 1 — issue status.** A single table: the repository name, generation date/time, the open issues broken down by status — **Open** (the total), **Assigned** (with at least one assignee), and **Unassigned** — then **Oldest** and **Newest**, each a clickable link to that issue followed by its creation date. With no open issues both read `N/A`; with exactly one, **Oldest** is left empty rather than repeating the same entry as **Newest**.
- **Page 2 — table of contents.** One entry per open issue, `#N Title`, **clickable links** that jump to their page.
- **Page 3 onward — one page per issue** (more when its description is long or it has many comments). The title **links to the issue's home page on the forge**, followed by a table (spanning the full page width) of author, a **Link** row with the issue's full URL (also clickable), created/updated dates, milestone, comment count, assignees, and labels — whatever the forge returned. The **Assignees** value is shown in **bold** when it is `none`, so an issue nobody has picked up catches the eye. Below the table, the **Description**: the issue's body rendered from its Markdown the same way the review export renders a report — brand-coloured headings, **bold** and *italic* emphasis, lists, fenced code blocks, block quotes, and tables — flowing across further pages when it is long (`No description.` when the issue has none). Finally the **Comments**: every comment, oldest first, each with its **author** in bold and its date, then its text rendered from its Markdown — flowing across further pages when there are many (`No comments.` when there are none). (A repository with no open issues is the status page followed by a short note instead.)

The **pr** and **issue** exports make many calls to the forge. A call that fails in passing — a gateway error such as `HTTP 502`, a response cut short, or a dropped connection — is retried up to three times, waiting a little longer each time; the export reports the error only when the last attempt fails too. Any other failure, such as a missing login, is reported at once.

On GitHub the issue report is built from `gh issue list` (up to 1000 open issues, pull requests excluded); on GitLab from `glab api projects/:id/issues`, paginated so every open issue is included.

The **statistics** export has the most pages of the seven, since most of the work is in the PDF rather than the console:

- **Page 1 — Total.** A **Repository Activity** table (total commits, days active, current streak, longest streak) and a **Token Usage** table (total sessions, turns, tokens, LLM and tool time) — the same figures `/statistics` prints in the console.
- **Table of contents.** Two layers: one top-level entry per section — Activity, Authors, each calendar year, and Author Details — with each year's months nested beneath it, so a specific month ("June, 2026") is one click away. Every entry is a **clickable link** that jumps to its page, in the same style as `/export pr` and `/export review`'s tables of contents; the contents flow across as many pages as the history needs.
- **Activity.** The last 20 weeks of activity as a grid of filled squares, one Monday-to-Sunday column per week and one row per weekday (Monday on top, each row labelled with its initial), shaded from a light tint through the full orangu brand colour by quartile of your busiest recorded day — the PDF counterpart of the console's block-character heatmap. A commit-only day (no orangu usage) still gets the lightest tint rather than staying blank.
- **Authors.** A borderless table, one row per `git log` author, most commits first: the name, then the commit count, lines added (green), and lines removed (red), each right-aligned in its own column so the `+`/`-` figures line up down the page — the same colouring `/export pr` uses for a pull request's changed files. Spans as many pages as it needs. Omitted for `statistics total` and for a workspace with no commit history.
- **One section per calendar year with activity, newest first.** The year's **Yearly Total** table (tokens and commits), its own **Activity** heatmap spanning the whole year (cells shrink to fit all ~53 weeks on the page), a **Monthly Token Usage** bar chart of that year's months, and that year's own **Authors** breakdown.
- **One page per month, newest first,** headed by its name ("July, 2026"): the month's tokens and commits, its own **Activity** heatmap, and its own **Authors** breakdown.
- **Author Details — one page per commit author.** Their total commits and lines added/removed, then a **Yearly Commits** table breaking down their commit count by calendar year. Omitted for `statistics total` and for a workspace with no commit history.

`statistics total` renders the Total page, table of contents, and year/month sections aggregated across every workspace's turn log instead of just the current one (with the Total heading noting it covers "all workspaces"), but without the Authors breakdowns or appendix — `total` has no one workspace's `git log` to read.

**Examples**

Export the output window (the default):

```text
/export
/export console
```

Export the last review report (or the auto-review report specifically):

```text
/export review
/export auto review
```

Export a fresh duplicate-code report:

```text
/export duplicates
```

Export a pull request report:

```text
/export pr
```

Export an issue report:

```text
/export issue
```

Export the persistent activity history:

```text
/export statistics
/export statistics total
```

Natural-language forms:

```text
export
export console
export review
export auto review
export duplicates
export pr
export issue
export statistics
export statistics total
```

\newpage

## /graph

Generates an interactive, standalone HTML visualization of the workspace's Knowledge Graph.

Orangu incrementally extracts a semantic graph of the codebase in the background using Tree-sitter. This command takes that internal graph and writes it out to `<repository>-<branch>-graph.html` (for example, `orangu-knowledge-graph-graph.html` when in the `orangu` repo on the `knowledge-graph` branch) using the `vis-network` JavaScript library. 

The generated HTML file is fully self-contained (all data and scripts are embedded). You can open it directly in your web browser (e.g. `file:///path/to/project/orangu-main-graph.html`).

Inside the visualization you can:
- **Search**: Use the sidebar to quickly locate specific functions, classes, or types.
- **Inspect**: Click on any node (function or class) to see its full location and a list of all callers (Incoming) and callees (Outgoing).
- **Filter**: Toggle specific files on and off in the legend to unclutter the graph.
- **Jump**: Click on any related node in the info panel to instantly jump to it and see its connections.

Nodes are automatically clustered and color-coded based on the file they belong to, helping you easily visualize architectural boundaries and module dependencies.

### Inspecting nodes and paths

`/graph explain <symbol>` describes one unambiguous graph node: its source location, kind, structural community, degree, and incoming and outgoing relationships. Each connection includes the extracted or inferred relation and its evidence location when available.

`/graph path <source> <target>` finds the shortest directed path between two graph nodes. Add `--undirected` when you want to explore a relationship in either direction. A path is limited to eight hops by default.

`/graph diff` writes `<repository>-<branch>-diff-graph.html`: the same visualization restricted to the branch-changed files against the merge base with main/master, plus their one-hop callers and callees. Changed symbols render larger with a `changed in this branch` badge; the sidebar adds a `Changed files` panel with each file's unified diff (truncated per file) and lists changed files with no graph node as `Not in graph`. On a branch with no changes it reports that; when the changed files contribute no symbols (docs-only) it says so instead of writing an empty page.

For a one-shot query, pass either command with `-p`; Orangu prints the result and exits.

**Examples**

```text
/graph
/graph diff
/graph explain shortest_path
/graph path shortest_path resolve_node
/graph path resolve_node shortest_path --undirected

orangu -p "/graph diff"
orangu -p "/graph explain shortest_path"
orangu -p "/graph path shortest_path resolve_node"
```

Natural-language forms:

```text
graph
show graph
generate graph
visualize codebase
```

\newpage

## /infill

Shows what the model would write at a place in a file, through the server's
`POST /infill`. It changes nothing, and the completion does not enter the
conversation.

```text
/infill <file>:<line>[:<column>]
```

Lines and columns count from 1, and columns count characters; with no column,
the cursor is at the end of the line. The file has to be inside the workspace.
Once the knowledge graph is built, the request also carries the start of the
three files it couples most strongly to this one.

The active server's model needs fill-in-the-middle tokens, and a model without
them answers with a message saying so.

**Examples**

```text
/infill src/main.rs:42
/infill src/main.rs:42:17
```

## /search

The model can also request semantic search through the `semantic_search` tool,
with a `query` argument. Both paths refresh the embedding index before searching
and use the same ranking, result limit, and semantic token budget.

Semantic code search. Where `/grep` matches text and the Knowledge Graph matches
symbol names and structure, `/search` matches *meaning*: a query like
`where is rate-limiting handled?` can surface a `throttle_requests` function whose
name shares no words with the query.

```text
/search <query>
```

The first time it runs, orangu embeds every extractable symbol in the workspace
and stores the vectors under `~/.orangu/workspace/<hash>/embeddings/`, keyed by a
hash of the workspace path so the cache is shared across sessions without
cluttering the workspace tree — the same per-workspace cache root the Knowledge
Graph uses (at `.../graph/` alongside it). The directory holds `chunks.json` (one
embedded chunk per line), a small `meta.json` (version and per-file hashes), and
a `processed.log` recording each file's path and the time it was embedded. Every
subsequent search re-embeds only the files whose contents changed and drops
chunks for files that no longer exist — the same incremental sha256 approach the
Knowledge Graph cache uses — so the cache is always consistent with the current
workspace and stays cheap to keep current. Everything is computed locally through
the server's OpenAI-compatible `/v1/embeddings` endpoint — nothing leaves the
machine.

That first indexing pass can take a while on a large codebase with a local
embedding model. It runs in two phases, each half of the progress bar. The first
half (0–50%) does all the local work up front: it parses every file into chunks
in parallel — across `compile_workers` threads, or every CPU thread when it is
`0` — logs each to `processed.log`, and writes the full `meta.json` when done, so
the on-disk state lists every file before anything is uploaded. The second half
(50–100%) uploads: it embeds the parsed chunks, keeping several requests in flight
at once so the embedding server — the real bottleneck — stays busy rather than
idling between round-trips (a orangu-server started with `-np N` embeds them in
parallel). Each request stays within a conservative token budget — chunks are
grouped so a request comfortably fits under a stock orangu-server's default
physical batch size (`-b`/`--batch-size 512`), so `/search` works out of the box
without needing that flag raised. The status bar shows the percentage and an
estimate of the time remaining that counts down (`Working (57%) (4m10s, ~3m
left)`); on completion it reports the total (`Searched 2000 symbols in 3m12s.`).

Vectors are appended to `chunks.json` as each file finishes — the existing
vectors are never rewritten — so persistence stays cheap no matter how large the
index grows, and the work on disk builds up as the pass proceeds, surviving even
a hard kill. The pass can also be stopped with a double-`Esc`, which aborts the
in-flight requests at once; either way the
files embedded so far are kept, and the next `/search` resumes from where it left
off rather than starting over.

Ranking is hybrid. The query is embedded and scored against every chunk by cosine
similarity; the strongest matches are then expanded along the Knowledge Graph's
call edges — a semantic seed followed by structural expansion — so a relevant
function pulls in its callers and callees. Each result is anchored to its
`file:line` for quick navigation, and results expanded from a semantic hit are
marked `(via <symbol>)`.

Semantic search enables itself automatically. At startup orangu probes the
`/v1/embeddings` endpoint of the server that serves the `embeddings` role — a
server with `role = embeddings`, or the default `all` server — and turns `/search`
on when it responds. To dedicate a server to embeddings, give its section
`role = embeddings` (see the Configuration chapter). When no server serves
embeddings, `/search` explains how to enable it and existing retrieval (`/grep`,
the Knowledge Graph) is unaffected.

**Examples**

```text
/search where is the retry backoff computed
/search session persistence
```

Natural-language forms:

```text
search for where the config is parsed
search rate limiting
semantic search token budget
```
