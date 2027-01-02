\newpage

# Terminal interface

`orangu` is an interactive terminal client with a persistent header and a prompt area anchored to the bottom of the terminal.

The individual commands you can type at the prompt are documented in the Core tools, Git tools, and Usage tools chapters. This chapter covers the terminal itself: startup, the header and prompt, sessions, input editing, completion, and scrolling.

## Startup

When started inside a Git repository, **orangu** fast-forwards the local default branch (`main`/`master`) to `origin` so it is in sync with upstream. If you are on the default branch it fast-forwards your working tree (`git pull --ff-only`); on any other branch it fast-forwards the local default ref in place (`git fetch origin <branch>:<branch>`) without touching your current branch or working tree. It never creates a merge commit or rebases.

The sync runs in the background so it never delays startup. Its progress and result appear on the left of the status bar — `Syncing with origin…` while it runs, then `Synced <branch> with origin` (or `Sync failed: …`) for a few seconds. It is skipped silently when there is no `origin` remote, and a diverged branch or an unreachable `origin` is reported only on the status bar; startup continues normally regardless.

### Command-line options

| Short | Long          | Description                                                   |
| ----- | ------------- | ------------------------------------------------------------- |
| `-c`  | `--config`    | Path to the configuration file. Without it, `./orangu.conf`, then `~/.orangu/orangu.conf`. |
| `-w`  | `--workspace` | Workspace root the local tools operate on. Defaults to `.`.   |
| `-r`  | `--resume`    | Resume a stored session by UUID, or pick one from a list.     |
| `-a`  | `--all`       | Reopen the workspace tabs that were open at the end of the last run. |
|       | `--developer` | Open the prompt in developer mode, the default — what `/developer` does. |
|       | `--committer` | Open the prompt in committer mode, on the merge flow — what `/committer` does. The two are mutually exclusive. |
| `-t`  | `--theme`     | Apply a theme to the terminal interface for this run. Built-in names and paths to `.theme` files are accepted. |
| `-p`  | `--prompt`    | Run a single prompt or command and exit — no terminal UI and no session on disk. See One-shot mode below. |
|       | `--plain`     | Chat in plain lines, one prompt after another, without the full-screen interface. See Accessibility below. |
|       | `--agent NAME` | Run the conversation as the custom agent NAME: its prompt joins the system prompt and its `tools` limit the tools. See Custom agents in the Tools chapter. |
|       | `--agents JSON` | Define custom agents for this run, as JSON. See Custom agents in the Tools chapter. |
|       | `--workflow FILE` | Validate and execute every job in a YAML workflow. |
|       | `--dry-run FILE` | Validate a YAML workflow completely without executing it or loading configuration. |
| `-q`  | `--quiet`     | Print nothing on success — the exit code is the result. Applies to the modes that print and exit, including workflows. |
| `-l`  | `--list`      | List all stored sessions as a `SESSION WORKSPACE BRANCH DATE` table and exit. |
| `-i`  | `--init`      | Interactively create `~/.orangu/orangu.conf` and exit (see the Configuration chapter). |
| `-s`  | `--shell-completions` | Print the shell completion script for the detected shell (`$SHELL`; bash, zsh, or fish) and exit. |

### Accessibility

- **`NO_COLOR`.** When the `NO_COLOR` environment variable is set to anything
  but an empty string, orangu writes no colour: it uses the `monochrome` theme,
  which marks with bold, underlined and reversed text what other themes mark
  with colour, over the configured and session themes. A theme named with `-t`
  overrides `NO_COLOR` and brings colour back
- **Status without colour.** Every status mark has its own shape as well as its
  colour: in the header and the status line `●` is up, `✗` is down and `○` is
  still being checked; a workspace tab whose branch is gone shows `✗`; an
  auto-reviewed file that was rejected shows `✗` where an approved one shows `●`
- **High contrast.** The `high_contrast` theme is white on black, with bright
  colours, bold marks and nothing dimmed: `-t high_contrast`, `/theme
  high_contrast`, or `theme = high_contrast` in the configuration
- **Plain mode.** `orangu --plain` is the conversation as plain lines, for a
  screen reader or a terminal that redraws poorly. It prints `> `, reads a
  prompt, streams the answer to stdout and asks again; a line ending in `\`
  goes on to the next line, and `/quit`, `exit` or `Ctrl+D` leaves. Notes (the
  server, each tool call, the timings) go to stderr. The conversation is kept
  for the whole run, the tools are the same as in the full-screen interface,
  and an MCP call that needs approval asks on the terminal: `y` once, `t` for
  that tool from then on, `n` to refuse, with any words after it given to the
  model as the reason. A shell command that needs approval asks the same way.
  Commands that need the full-screen interface are not
  available, as in one-shot mode

### One-shot mode

`-p` runs one line and exits, with no terminal interface and no session on disk. The line is offered to the same parser and dispatcher the prompt area uses, so it behaves the way it would if you had typed it:

```text
orangu -p "Hello"                 # a prompt for the model
orangu -p "/export pr"            # a command, run locally
orangu -p "show git status"       # the natural-language form of a command
orangu -p "/code-review auth"     # a skill, whose expansion goes to the model
```

`-r <UUID>` together with `-p` continues a stored session: the prompt is sent with that session's conversation, and the conversation is saved back once it is answered, so the next `-r` run (or the terminal interface) picks up where it left off. Like `-r` on its own, it runs in the session's workspace unless `--workspace` names another. `-r` without a UUID opens a picker, so with `-p` it is an error.

```text
orangu -r 3f2a…c91 -p "Now fix the failing test"
```

A command is handled locally and never reaches the server, so it works while the model is unavailable. Command output goes to stdout and a failed command exits non-zero, which makes `-p` usable from scripts and from `~/.orangu/schedule`. For a prompt, the answer is streamed to stdout and the timings (total, time to first token, and the server's prompt/prefill/decode figures when it reports them) go to stderr, so `orangu -p "Hello"` tells a slow server from a slow prompt.

Two groups of commands are refused rather than run, with a message saying which group they fall in:

- Commands whose only effect is on the running session — `/model`, `/server`, `/theme <name>`, `/license <spdx>`, `/verbosity`, `/disconnect`, `/reload` — since a one-shot exits before the change could matter. (`/license` with no argument still reports; it is only *setting* one that a one-shot cannot keep.) Select the server and model in `orangu.conf`, or point `--config` at a different file.
- Commands that need the terminal interface — `/review`, `/manual`, `/pending`, `/clear`, `/copy`, `/quit`, `/restart`, and the forms of `/workspace`, `/create_workspace`, and `/session` that switch tab or session. The reporting forms still work: a bare `/workspace` prints the active workspace, and a bare `/session` lists the stored sessions.

`/auto_review` runs unattended, the way a `/schedule` run does: it starts at once, draws nothing, and prints the report as Markdown on stdout. The exit status is the verdict, so a CI job can gate on it:

```text
orangu -p "/auto_review" > review.md
```

| Status | Meaning |
| --- | --- |
| `0` | Approved, or nothing to review |
| `1` | Rejected |
| `2` | The review was not completed: the server did not answer, a file or the change as a whole was left unreviewed, or the report could not be posted |

An error before the review starts, such as a missing configuration file, exits `1` like any other command; with `--json` no report is written then, which tells it apart from a rejection. `--base`, `--json` and `--comment` are described under *Reviewing in CI* in the `/auto_review` section of the Core tools chapter.

`/create_patch` is not in either group: a one-shot has no stored review report, but it still resolves the conflicts of an in-progress merge, rebase, cherry-pick, or revert, which is what makes `orangu -p "/create_patch"` usable from a script that hits one.

`/export` covers the targets that are computed at export time: `pr`, `issue`, `statistics`, and `duplicates`. `console`, `review`, and `auto review` export what an interactive session accumulated, and report that there is nothing to export.

### Quiet mode

`-q` prints nothing on success — no answer, no command output, no diagnostics — and leaves the exit code as the whole result. A failure still prints on stderr and exits non-zero, so `-q` can silence a success without ever hiding a problem:

```text
orangu -q -p "/export pr"    # writes the PDF, says nothing
echo $?                      # 0, or 1 with the reason on stderr
```

That is what makes it suit a crontab or a `~/.orangu/schedule` job: silent until the day it fails. It applies to the modes that print and exit — `-p`, `-l`, `-s`, and `--workflow` (including `--dry-run`). Combining it with `-i` or with the terminal interface is an error rather than a no-op, since neither has diagnostics to separate from its output.

`-t`/`--theme` is the other way round: a theme paints the interface — including the terminal's own background and foreground — so it takes effect only when there is an interface. A one-shot ignores it rather than repainting the terminal it printed into.

## Header

The top banner displays:

- Current version
- Workspace status
- Server status
- Model status
- `/help` reminder

While no request is active, server and model status are rechecked once per minute.

The banner is boxed and stays on screen under the default `classic` theme, placed by the `banner` configuration key. Under `theme = modern` it is shown centered on the empty landing screen and gives way to the output window once the conversation starts. See the Configuration chapter.

## Prompt area

The prompt area stays at the bottom of the terminal window.

- The input window carries a bare `> ` prompt; the branch is not part of it
- Below it, the status line shows the current branch on the left, `Graph:` and `Pending:` centered, and the active model flush right
- In front of the model, the context gauge shows how much of the model's context the conversation fills, for example `ctx 18k/32k` (see **Context gauge** below)
- Long input wraps upward
- Submitted input moves directly into the output area
- The banner and prompt stay fixed while the output window scrolls independently
- Markdown in assistant output is rendered with terminal styling when possible, including emphasis, strong text, lists, headings, links, and code
- Fenced code blocks with a language tag such as ```c use syntax highlighting in the terminal when the language is supported by the bundled highlighter

All slash commands are handled locally and are never sent to the model, so they continue to work even when the model is unavailable. Free-form prompts, by contrast, are blocked when the server or model status in the header is red.

## Mentioning files with @

A word in a prompt that starts with `@` attaches what it names, so the model has
it without searching for it:

- `@src/main.rs` attaches the file's content (up to 256 KiB; a longer file is
  cut and the model is told to read the rest itself)
- `@src/` attaches a listing of the folder, three levels deep, without what Git
  ignores
- `@ChatSession` attaches the definition of a symbol the Knowledge Graph knows
  by exactly that name, once the graph has been built

Typing `@` at the start of a word opens a list of the workspace's files and
folders, each file with its approximate size in tokens; `Tab` or `Enter`
takes the highlighted one, and a folder stays open so you can go on into it.
After the prompt is sent, the output window names what was attached and its
approximate size, for example `Attached src/main.rs (~1.2k tokens), src/
(listing, ~300 tokens)`, which you can weigh against the context gauge.

A mention that names no file, folder or symbol stays plain text, as do e-mail
addresses (`me@example.com`) and `@agent-<name>`, which asks for a subagent
instead.

## Waiting state

While the model is generating a response, the left side of the footer shows a rolling:

```text
Thinking (2s)
```

status indicator.

You can keep typing and submitting commands while a response is pending. Submitted commands are queued and executed in order after the active response finishes.

The footer starts with `Thinking (<CLOCK>)` and switches to `orangu-server`'s native generation throughput once tokens are streaming, for example `Working @ 42.5 t/s (2s)`.

Press `Esc` twice within 2 seconds during the waiting state to cancel the active request without exiting the client. Queued commands are preserved.

## Sessions

Each run of `orangu` creates or resumes a session identified by a UUID. The `/session` command (see the Core tools chapter) lists and switches between them; this section describes how they are stored and resumed.

### Automatic resume

On startup, `orangu` checks whether a session already exists for the current workspace path and Git branch. If exactly one matching session with conversation history is found, it is resumed automatically. The status bar lower-left shows:

```text
Resuming session 550e8400-e29b-41d4-a716-446655440000
```

for five seconds or until the first command is run. No `--resume` flag is needed for normal branch-based workflows.

If more than one session matches the current workspace and branch, a fresh session is started instead. Use `--resume <uuid>` to target a specific session explicitly.

### Manual resume

To resume a specific session regardless of workspace or branch, pass `--resume <uuid>` (short form `-r`) when starting:

```text
orangu --resume 550e8400-e29b-41d4-a716-446655440000
```

This restores the previous conversation context and per-session readline history.

### Picking a session

Without a UUID, `--resume` (or `-r`) opens a full-screen list of every stored
session, most recently updated first, with the same columns `--list` prints,
closed by a `New` row:

```text
Resume a session  ↑/↓ Move  Enter Select  Esc Quit
SESSION                               WORKSPACE           BRANCH         DATE
550e8400-e29b-41d4-a716-446655440000  /home/user/project  main           2026-06-26 11:04
6ba7b810-9dad-11d1-80b4-00c04fd430c8  /home/user/other    feature/login  2026-06-26 03:27
New                                   Start a new session
```

`Up`/`Down` (or `k`/`j`), `PageUp`/`PageDown`, `Home`/`End` and the mouse
wheel move the highlight; `Enter` takes the highlighted row and `Esc` (or
`q`) exits without starting anything. A session opens in the workspace it
was started in unless `--workspace` names another, as `/session <uuid>`
does. `New` skips resuming altogether — the automatic workspace-and-branch
resume included — and starts a fresh session in the current (or
`--workspace`) directory. With no stored sessions, `New` is the only row.

### Listing sessions

To see every stored session without starting a run, pass `--list` (short form `-l`):

```text
orangu --list
```

This prints a table of all sessions, newest first, with the columns sized to the
widest value in each:

```text
SESSION                               WORKSPACE           BRANCH         DATE
550e8400-e29b-41d4-a716-446655440000  /home/user/project  main           2026-06-26 11:04
6ba7b810-9dad-11d1-80b4-00c04fd430c8  /home/user/other    feature/login  2026-06-26 03:27
```

The `DATE` column is the session's last-updated timestamp (`YYYY-MM-DD HH:MM`).

`orangu` then exits. To list and switch between sessions from inside a running
session, use the `/session` command (see the Core tools chapter).

### Session cleanup on exit

When you exit, the resume command is printed:

```text
orangu --resume 550e8400-e29b-41d4-a716-446655440000
```

Sessions that had no LLM interaction (zero tokens generated) and are on `main`, `master`, or a workspace with no Git repository are deleted automatically on exit. No resume command is printed for deleted sessions. Sessions on feature branches are always kept even when empty, so that returning to the branch triggers auto-resume correctly.

### Session storage

Session data is stored under `~/.orangu/sessions/<uuid>/`:

```text
history      per-session command history (readline)
messages     full conversation turn history (JSON array of role/content objects)
metadata     session metadata (JSON)
checkpoints  copies of the files each agent turn changed, for /undo and /rewind
```

The `messages` file preserves the complete conversation so that resuming restores the exact context the model had when the session was last active.

The `metadata` file records when the session was created, last used, which workspace it belongs to, and which Git branch was active:

```json
{
  "started_at": 1748000000,
  "last_updated_at": 1748003600,
  "workspace": "/home/user/myproject",
  "branch": "feature/my-pr"
}
```

`branch` is an empty string for sessions started outside a Git repository or in a detached HEAD state. Timestamps are Unix seconds (UTC).

## Context gauge

After the first answer of a conversation the status line shows how full the
model's context is, in front of the model name:

```text
main                         Graph: ●                 ctx 18k/32k   gemma-4-E2B-it
```

- The first number is what the conversation holds: the tokens the last answer's request read and wrote, as the server counted them. During a turn that uses tools it follows each round
- The second is the context one request gets on the server, from its `/props`. A server without `/props` gives no limit, and the gauge shows the count alone, for example `ctx 18k`
- From 80% the gauge turns the theme's warning colour, and the output window says once that the context is filling up, suggesting `/compact` (drop old tool output) or `/clear` (start a new conversation). The notice comes back only after the conversation has dropped below 80% and filled up again
- After `/compact` the count is scaled to what was removed and shown with a `~`, for example `ctx ~9.0k/32k`, until the next answer counts it again
- After a turn that leaves the conversation `compact_at` percent full (85 unless the `[orangu]` section says otherwise), it compacts by itself: old tool output goes first, as with `/compact`, and when that is not enough the model writes a summary of the earlier turns that takes their place. The latest turns that fit a quarter of the context stay word for word, and the output window says how far the count fell. See the Configuration chapter

Each workspace tab has its own conversation and its own gauge. A resumed
session shows its gauge after its first answer.

## Tool approvals

An MCP tool call that asks for approval (`approval_mode = prompt`, or `writes`
for a tool not marked read-only; see the Configuration chapter) stops the turn
and opens a panel under the answer:

```text
MCP tool call needs approval: mcp__fs__write_file on server fs
{
  "path": "notes.txt",
  "content": "one\nthree\n"
}
--- a/notes.txt
+++ b/notes.txt
@@ -1,2 +1,2 @@
 one
-two
+three
y allow once · t always this tool · s always this server · n deny · r deny with a reason
```

- The arguments are shown as formatted JSON. Past 12 lines they are folded; `e` shows them in full and folds them again
- A call that writes a workspace file — a path with the whole new content, a path with old and new text, or a path with a list of such edits — also shows what it would change, as a diff against the file as it is now
- `y` runs this call
- `t` runs it, and every later call of this tool in this session without asking
- `s` runs it, and every later call of any tool of this server in this session without asking
- `n` refuses it; the model is told the user denied the call
- `r` asks for a reason: type it and press `Enter` to refuse the call with it, so the model reads why; `Esc` goes back to the choices
- The choice is recorded in the output window, for example `[MCP mcp__fs__write_file: allowed for this session]`

With `[orangu].shell = prompt`, and with `sandbox` where there is no sandbox, a
shell command asks the same way (see **Shell policy** in the Tools chapter):

```text
Shell command needs approval for write_tests in /home/me/project
$ cargo test --lib 2>&1 | tail -20
y allow once · t always cargo test, tail · n deny · r deny with a reason
```

- The panel names the subagent that asks, if it is one, and the directory. Requests that wait at the same time are shown one after another; a background subagent's also comes up between turns
- `t` allows the programs the panel names, whatever their arguments, for the rest of the session. For a program with subcommands that is the one subcommand: `cargo test` does not cover `cargo publish`
- A line made of several commands (`&&`, `||`, `;`, `|`) needs every one of them allowed
- For anything more, such as an expansion, a redirection to a file or a background job, and for programs that run whatever they are given, such as `bash`, `python3`, `find` or `sudo`, `t` allows exactly that command line and nothing else. On Windows it always does
- Control characters and other text that would not show as itself is spelled out, for example `\u{1b}`
- The panel takes a key only after the keyboard has been still for half a second, so what you were typing does not answer it

What `t` and `s` allowed lasts until the client exits; `/permissions` lists it
and takes it back. Subagents never run an MCP tool that asks for approval,
whatever was allowed; their shell commands ask you. Other keys keep going to the input line, where commands can be
queued as usual.

## History and navigation

Command history is stored per session in:

```text
~/.orangu/sessions/<uuid>/history
```

Use:

- `<ARROW_UP>` to move backward in history
- `<ARROW_DOWN>` to move forward in history
- `Ctrl+R` to search backward through history for the last command starting with the letters entered (`Tab` completes it)

## Natural-language command aliases

Local commands can also be entered in plain language — for example `open README.md`, `show status`, `create pull request`, or `switch model to <name>`. The phrases recognized for each command are listed under its **Examples** in the Core tools, Git tools, and Usage tools chapters.

Natural-language forms are recognized only for the built-in local command phrases. Ordinary prompts continue to go to the model.

## Comments and ignored input

- If the first non-whitespace character is `#`, the line is treated as a local comment, shown in the transcript, and not sent to the LLM
- If the first non-whitespace character is `\`, the line is ignored

## Shortcuts and keys

### Alt on macOS

Every `Alt+…` binding below is pressed with the **Option (⌥)** key on a
Mac — it is the same key. What differs is what the terminal sends for it:
by default macOS treats Option as a character modifier, so `⌥S` types `ß`,
`⌥J` types `∆`, `⌥X` types `≈`, and orangu never sees a key it can act on.
Tell the terminal to send Option as Meta (an Escape-prefixed key, which
orangu reads as `Alt`), once, in its settings:

| terminal | setting |
| :-- | :-- |
| Terminal.app | Settings → Profiles → Keyboard → **Use Option as Meta key** |
| iTerm2 | Settings → Profiles → Keys → General → Left Option key → **Esc+** |
| Ghostty | `macos-option-as-alt = true` (or `left`) in its config |
| Alacritty | `option_as_alt = "Both"` (or `"OnlyLeft"`) under `[window]` |
| kitty | `macos_option_as_alt yes` (or `left`) in `kitty.conf` |
| WezTerm | `send_composed_key_when_left_alt_is_pressed = false` |

Setting it for the **left** Option key alone is the usual choice: the
bindings work, and the right Option key still types accented characters.
The bindings that need it are the ones on this page and in the interactive
tools — the manual viewer's `Alt+S`/`Alt+J`/`Alt+K`/`Alt+X`, the review
screens' `Alt+…` keys, the prompt's `Alt+Backspace`/`Alt+D`/`Alt+Enter`, and the scrolling
and panning keys. `Ctrl+…` bindings are unaffected.

Until the setting is changed, orangu helps in two ways:

- The keys used most have a `Ctrl` twin that needs no setting:

  | Alt key | Ctrl twin | where |
  | :-- | :-- | :-- |
  | `Alt+Enter` | `Ctrl+J` | prompt: line break |
  | `Alt+Backspace` | `Ctrl+W` | prompt: delete the word before the cursor |
  | `Alt+D` | `Ctrl+Delete` | prompt: delete the word after the cursor |
  | `Alt+,` / `Alt+.` | `Ctrl+PageUp` / `Ctrl+PageDown` | prompt: previous / next workspace tab |
  | `Alt+Up` / `Alt+Down` | `Ctrl+Up` / `Ctrl+Down` | prompt and manual: scroll one line |
  | `Alt+J` / `Alt+K` | `Ctrl+N` / `Ctrl+P` | manual: next / previous section; review screens: next / previous file |
  | `Alt+S` | `Ctrl+F` | manual: search |
  | `Alt+X` | `Esc` `Esc` | manual and review screens: leave |

- Where a screen expects a key rather than text, the character Option types is
  read as the `Alt` key it came from: `ß` as `Alt+S`, `∆` as `Alt+J`, `≈` as
  `Alt+X`, and so on for the US layout's letters, `≤` as `Alt+,` and `≥` as
  `Alt+.`. That is everywhere in the manual viewer outside its search window,
  in the review screens while nothing is typed in the input line and no
  window is open, and for `≤`/`≥` on an empty prompt. The first time it
  happens, the output window names the setting for the terminal in use.

`orangu --init` mentions the setting when it runs on a Mac.

### Prompt editing

The prompt can hold several lines. `Enter` submits all of them; the keys below
break the line instead:

- `Alt+Enter` or `Ctrl+J` inserts a line break at the cursor; `Ctrl+J` works in every terminal without configuration
- `Shift+Enter` inserts a line break in terminals that report it as a key of its own (kitty, WezTerm, foot, Ghostty)
- `Ctrl+X Ctrl+E` opens the prompt in `$VISUAL`, or `$EDITOR`, or `vi`, on this terminal, as in bash. Saving and quitting submits what was saved; quitting without saving, or saving an empty file, leaves the prompt as it was
- Pasted text is inserted at the cursor as it is, line breaks included, and never submits the prompt

The input window grows with the prompt up to half the screen and then scrolls
to keep the cursor in view. A multi-line prompt is one entry in the history.

- `Ctrl+A` or `Home` moves the cursor to the start of the current line
- `Ctrl+E` or `End` moves the cursor to the end of the current line
- `Left` moves the cursor one character left
- `Right` moves the cursor one character right
- `Ctrl+Left` moves one word left using bash-style word boundaries
- `Ctrl+Right` moves one word right using bash-style word boundaries
- `Backspace` deletes the character to the left of the cursor
- `Delete` deletes the character under the cursor
- `Ctrl+D` behaves like `Delete`; when the input is empty it exits the client immediately
- `Ctrl+K` deletes from the cursor to the end of the line
- `Ctrl+U` deletes from the start of the line to the cursor
- `Ctrl+W` deletes from the cursor to the previous whitespace
- `Ctrl+R` searches backward through the command history (see below)
- `Ctrl+S` records a message from the microphone; a second `Ctrl+S` or 1.5 seconds of silence stops it and `Esc` cancels. `Esc` also stops an answer being read aloud. See _Speech recognition_
- `Alt+Backspace` or `Ctrl+W` deletes backward using bash-style word boundaries
- `Alt+D` or `Ctrl+Delete` deletes forward using bash-style word boundaries

### History and completion

- `<ARROW_UP>` moves backward through command history; on a prompt of several lines it first moves the cursor up a line, and reaches the history from the first line
- `<ARROW_DOWN>` moves forward through command history; on a prompt of several lines it first moves the cursor down a line, and reaches the history from the last line
- History navigation preserves the current unfinished line as a draft and restores it when you move back out of history
- `Ctrl+R` searches the command history backward, like the bash key of the same name, and does nothing when the history is empty:
  - The last command starting with the letters entered is previewed as grey ghost text after them, and `Tab` completes it into the line — the same key that accepts a command hint
  - The letters already typed are the search, so `car` followed by `Ctrl+R` previews the last `cargo …` command straight away
  - The status line under the input shows the search prompt, for example ``(reverse-i-search)`car': ``
  - Typing more letters narrows the search, `Backspace` widens it again
  - `Ctrl+R` again steps to the next older match, skipping repeats of the command on offer; when nothing older matches, the prompt becomes ``(failed reverse-i-search)`car': `` and the last match stays on offer
  - `Enter` submits the previewed command, `Esc` (or `Ctrl+C`, `Ctrl+G`) leaves the search with the line as typed, and any other key — a cursor move, an edit, `<ARROW_UP>` — leaves the search and acts on the line as typed

### Inline command hints (ghost text)

As you type, a grey inline hint previews the command your input is growing into, drawn just after the cursor. It covers both slash commands and the natural-language bindings:

- Typing `/q` shows `/q``uit`, with `uit` greyed; typing `c` shows `c``urrent model`.
- Press `Tab` to accept the hint, filling in the rest of the command (for an argument-taking form such as `diff against `, the cursor lands after the trailing space, ready for the argument).
- When several commands share your prefix (for example `c` matches `current model`, `code review`, `checkout`, `commit`, and more), `Shift+Tab` cycles the hint through them in priority order, wrapping back to the first. `Tab` then accepts whichever candidate is currently shown.
- The hint only appears while the cursor is at the end of the line, and disappears once your input already spells a complete command (so `status` and `diff` show no hint, even though `diff against ` shares the latter's prefix).
- Editing the line, moving the cursor, or pasting resets the `Shift+Tab` cycle back to the first candidate.

The natural-language hint takes priority over generic filename completion, so `c` + `Tab` completes to `current model` rather than a same-prefixed file such as `contrib/`. Slash-command and argument completion (branches, files, commit hashes, and so on) continue to use the cycling `Tab` behavior described next.

### The merge flow

The prompt has two modes, selected with `/developer` and `/committer` (see the Core tools chapter), or at startup with `--developer` and `--committer`. In **developer mode** — the default — the first untouched line opens with the greeting `Welcome, I'm orangu` and nothing else is suggested until you type; once the first prompt has been submitted (or a session is resumed, which was greeted when it was first opened), an untouched line shows just the cursor. Everything in this section is what **committer mode** adds.

Merging a reviewed pull request is the same six commands every time, so in committer mode the prompt hints them for you, in order, starting from the empty line:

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

- Before a request is checked out, the empty prompt hints `pull <PR_NUMBER>` for the open pull/merge requests fetched at startup; `Shift+Tab` cycles through them.
- While the pulled branch is still checked out, `build`, `review`, and `auto review` are offered too — the things worth doing to a request before taking it to the base branch. They are never the first suggestion and they never advance anything: the flow is remembered across them, so after a build or a review the prompt still opens with `squash`, `rebase`, or `switch to main`, whichever the request is waiting on. They drop off the list once the flow has left the branch.
- `pull` remembers the request number and the branch it checked out. When it reports more than one commit on the branch, the first step hinted is `squash`; when it reports the branch as behind the base branch, `rebase` follows (or comes first, with a single commit). Each is done once it succeeds, or skipped by switching to the base. From then on the empty prompt hints the next step — `switch to main`, then `merge <BRANCH_NAME>`, `push`, `delete <BRANCH_NAME>`, `comment on <PR_NUMBER> welcome.md` for a first-time contributor, and finally the closing comment from the table above.
- Each step advances only when the command it hints actually succeeds, so a failed merge keeps the merge on offer.
- When a rebase of the pulled branch stops on a conflict, the request is abandoned instead: the flow hints `rebase abort`, then `switch to main`, then `delete <BRANCH_NAME>`, and ends with `comment on <PR_NUMBER> please-rebase.md` asking the author for what the branch still needs — `please-squash-rebase.md` when it also carried several commits that were not squashed — and nothing is merged or pushed. A rebase that fails without starting (a dirty worktree, say) leaves the flow as it was.
- Running `squash` or `rebase` on the pulled branch — whether hinted or not — adds the closing steps: the forge cannot tie a merge of rewritten commits to the request, so after the comment the flow hints `close pr <PR_NUMBER>`, and then `close issue <ISSUE_NUMBER>` when the request refers to an issue. The issue is read when the request is pulled, from the subject of each commit the branch adds on top of the base branch (newest first) and then from the request's title: `#58` in any bracketing or punctuation (`[#58] …`, `… (#58)`), or `issue 58` / `Issue #58`. The first reference found wins; with none, `close pr` is the last step. Without a squash or rebase the comment is the last step.
- When the last step has run, the request is dropped from the `pull <PR_NUMBER>` suggestions at once and the open requests are fetched again in the background, so the empty prompt never offers to pull a request that has just been merged.
- The steps come first everywhere the prompt suggests something: as the inline ghost, in the `Shift+Tab` cycle, and in the `Tab` candidate list — where the rest of the flow follows the current step, so a step can be skipped by cycling past it. Nothing is hidden: workspace files and the natural-language bindings still follow.
- While a request is being merged, its branch also leads the argument completions — `merge `, `delete `, and `switch to ` offer the remembered branch and the base branch first, and `comment on ` and `close pr ` offer the request number (and the template the step needs) first. Every other candidate is still listed, just after them.
- The flow belongs to the workspace it was started in, so other workspace tabs are not hinted at its branches. Checking out a branch that is neither the request's nor the base ends it, as does its last step.
- Steps run in developer mode are still tracked, so `/committer` picks up where the branch actually is instead of starting over.

### Tab completion

`Tab` uses context-sensitive completion. The first `Tab` inserts the first match. Repeated `Tab` presses cycle through the remaining matches for the same completion range.

Completion cycling is reset as soon as you edit the line, move the cursor, paste text, or otherwise change the input.

The completion modes are checked in order:

1. If the line starts with `/branch `, `/checkout `, or with the natural-language prefixes `checkout ` or `git checkout `, complete branch names first (from `git branch --all`), then workspace file paths. Branch names always appear before file names in the candidate list. If the line starts with the natural-language prefix `switch to `, complete branch names and tag names (from `git tag`), sorted together; workspace file paths are excluded.
2. If the line starts with `/create_file `, or with the natural-language prefixes `create `, `create file `, `add `, `add file `, or `git add `, complete untracked directories first (from `git ls-files --others --directory`), then untracked files. Already-tracked content is excluded.
3. If the line starts with `/delete_file `, or with the natural-language prefixes `delete file `, `remove `, `remove file `, or `git rm `, complete tracked directories first (from `git ls-files`), then tracked files. Untracked content is excluded.
4. If the line starts with `/move_file `, or with the natural-language prefixes `move `, `move file `, or `git mv `, complete the first argument from tracked directories and files; complete the second argument from all workspace paths.
5. If the line starts with `/cherry_pick `, or with the natural-language prefixes `cherry pick `, `cherry-pick `, or `git cherry-pick `, complete abbreviated commit hashes from the default branch (`origin/main`, `origin/master`, `main`, or `master`, tried in that order), then `abort`.
6. If the line starts with `/revert `, or with the natural-language prefixes `git revert `, `revert commit `, or `revert `, complete the abbreviated hashes of the latest commits on the current branch, newest first — so the latest commit is previewed as the inline ghost — then `abort`.
7. If the line starts with `/fetch `, or with the natural-language prefixes `fetch ` or `git fetch `, complete the configured remotes (from `git remote`), with `origin` floated to the front so the default is offered first and previewed as the inline ghost.
8. If the line starts with `/add_repository `, or with the natural-language prefix `add repository ` (checked ahead of the bare `add ` form in 2), complete the first word from the users already added (every configured remote but `origin`) and the second from the branches already fetched from that user's copy, then `main` and `master`.
9. If the line starts with `/rebase `, or with the natural-language prefixes `rebase ` or `git rebase `, complete the rebase target in priority order: local branch names first (from `git branch`), then the configured remotes (from `git remote`, `origin` floated to the front), then the remote-tracking branches (from `git branch --all`, e.g. `origin/main`), then `abort`. The first local branch is previewed as the inline ghost.
10. If the line starts with `/merge `, or with the natural-language prefixes `merge ` or `git merge `, complete local branch names first (from `git branch`), then remote-only branch names (from `git branch --all`), then `abort`.
11. If the line starts with `/branch -d `, or with the natural-language prefixes `delete `, `delete branch `, or `git branch -D `, complete local branch names (from `git branch`) excluding `main` and `master`.
12. If the line starts with `/session ` (with a trailing space), complete session UUIDs sorted newest-first by last-modified time.
13. If the line starts with `/model `, complete the models available on the selected server, cycling through them. If the line starts with `/server `, complete the names of all INI sections identified as servers; selecting one switches the active server.
14. If the line starts with `/open_file ` or `/show_file `, complete workspace file paths recursively for the first positional argument. `/show_file` also completes `--hash` and `--author`. When a file path is already present, the next Tab press cycles through that file's commit history (abbreviated hashes from `git log --follow`).
15. If the line starts with the natural-language prefixes `open `, `open file `, `edit `, or `edit file `, complete workspace file paths recursively.
16. If the line starts with `/`, complete built-in slash commands and any
    discovered Agent Skills. Examples include `/help`, `/skills`, `/model`,
    `/server`, `/list_files`, `/show_file`, `/tools`, `/quit`, and a discovered
    skill such as `/debugging`. When the `drop_down` option is enabled in
    `orangu.conf` (the default), this completion is also visualized as an interactive
    dropdown menu that intercepts the Up/Down arrow keys. `Enter` takes the
    highlighted entry into the line; when the line already holds it, typed out
    in full, `Enter` runs the command instead.
17. Otherwise, complete filesystem entries from the current token relative to the workspace, using the token before the cursor. In committer mode, while the first word is being typed — the empty line included — the merge flow's remaining steps are offered before those entries.

In modes 5, 6, 9, and 10, `abort` moves to the front — and becomes the inline ghost — while that operation (cherry-pick, revert, rebase, or merge) is in progress and stopped on conflicts.

Path-completion details:

- General filesystem completion lists entries from the matching directory level and appends `/` to directories
- `/open_file`, `/show_file`, and the natural-language open/edit forms search recursively through the workspace
- Recursive file completion matches either the full relative path or, when no `/` is present in the token, the file name
- Quoted file completion is supported for `/open_file "..."`, `/show_file "..."`, and `open "..."`; the inserted completion keeps the opening quote
- Completion skips `.git`, `build`, and `target` content
- Completion also skips paths ignored by the workspace `.gitignore`

### Output scrolling

- `Shift+PageUp` scrolls backward through the output window by a full page
- `Shift+PageDown` scrolls forward through the output window by a full page
- `Alt+Up` or `Ctrl+Up` scrolls backward one line at a time
- `Alt+Down` or `Ctrl+Down` scrolls forward one line at a time
- `Ctrl+Home` jumps to the start of the output; `Ctrl+End` jumps back to the end, where new output appears
- A scrollbar runs down the right edge of the output window whenever there is more output than fits; its thumb shows where the visible rows sit in the whole
- The output scrollback buffer keeps the most recent 10,000 lines
- Scrolling is limited to the output window; it does not replace the header or prompt area

### Mouse

With the `mouse` configuration key on (the default) the terminal hands the mouse to `orangu`, which does with it what the terminal would have done — plus a few things of its own:

- The wheel scrolls the output window
- A left-button drag selects text: the cells between the press and the pointer are highlighted in reverse video, and releasing the button copies them to the system clipboard. The selection runs across rows like a terminal's, not as a rectangle, and it is made of what is on screen, so it copies exactly what you see — wrapped, panned, or clipped as drawn, one line per screen row with trailing blanks trimmed. `Copied N lines to the clipboard` appears on the status line for a few seconds
- A double-click on a word selects and copies the word. Letters, digits, and the characters paths and identifiers are made of (`_`, `-`, `.`, `/`, `~`, `@`) count as part of a word, so a double-click on `src/tui/screen.rs` takes the whole path
- A double-click on a collapsible section (a tool call, a reasoning block) folds or unfolds it instead
- A single click drops the highlight, as does any key, the wheel, or a resize — the content under it may have moved

The selection and its copy work on every screen: the main window, `/review`, `/auto_review`, and `/manual`. The text lands on the clipboard the same way `/copy` and the review reports do, so it can be pasted anywhere. Hold **Shift** while clicking or dragging to bypass `orangu` and use the terminal's own selection; set `mouse = off` to leave the mouse to the terminal altogether.

### Horizontal panning

`orangu` maintains a virtual canvas that can be wider than the visible terminal. Source files shown with `/show_file` may contain lines longer than the terminal width; those lines are laid out on the full virtual canvas and can be panned horizontally without reflowing.

- `Alt+Right` pans the output window right (reveals content that extends past the right edge)
- `Alt+Left` pans the output window left (back toward the start of the line)

The header, status bar, and input window always occupy the full visible terminal width and are not affected by panning.

The virtual canvas width is set by the `width` key in the `[orangu]` config section (default `512`). When the terminal is resized to a width larger than the configured virtual width, the virtual width grows to match so that content is never clipped unexpectedly. The virtual width never shrinks below its initial value during a session.

With `word_wrap = on`, LLM, tool, and `/show_file` output wraps to the visible terminal width and does not pan. By default `word_wrap` is `off`, so long lines remain on the virtual canvas and can be inspected with horizontal panning.

### Waiting and exit control

- `Esc` twice within 2 seconds cancels the active request without exiting and keeps queued commands
- `Ctrl+B` while a subagent runs in the foreground moves it to the background: the request goes on without waiting for it, and its report arrives later (see **Background subagents and tasks** in the Tools chapter)
- `Ctrl+C` once arms quit mode, shows a warning in the transcript, and clears the current input line
- `Ctrl+C` again within 2 seconds exits the client
- `Enter` submits the prompt, every line of it

## Built-in manual

Type `/manual` at the prompt (or the natural-language forms `manual`, `show manual`, or `open manual`) to open this manual inside the client. The manual text is embedded into the binary at compile time, so no external files are read — the manual is always available, even offline.

The viewer uses the same full-screen, two-pane layout as `/review`, with the status bar and an (inactive) input window kept at the bottom:

- **Left pane** — the text of the selected section, rendered with the same Markdown styling as model output in the console (bold, italics, headings, lists, links, and tables). Fenced code blocks are shown syntax-highlighted according to their language tag, without the ``` fence lines, and links are shown as their underlined labels only. It is the larger pane and scrolls independently.
- **Right pane** — the table of contents, one entry per section. The sections follow the page breaks of the printed manual (one entry per `\newpage`-delimited page): chapter entries are flush left and their sections are indented beneath them. The pane is kept as narrow as possible while still fitting the longest entry. The selected entry is highlighted, and selecting a different entry replaces the left pane with that section's text, shown from the top.

```
 # Core tools                           |Contents (56)
                                        |Introduction
 The core tools are the local slash     |Quickstart
 commands that drive the client ...     |Core tools    <- selected
 (only the selected section's text,     |  /help
  scrollable)                           |  /server
```

### Searching

Press `Alt+S` to open a search window at the top of the text pane. Type the text to find and press `Enter` to jump to its next occurrence: the search is case-insensitive, scans forward from the highlighted line through the **entire manual** — continuing past the end of the current section into the following ones and wrapping around to the beginning — and highlights the matching line. Press `Enter` again to jump to the next instance. If the text is not found anywhere, `No match for '<text>'` is shown on the status bar.

Press `Esc` to close the search window; the highlighted line stays on the last match, so you can keep reading from there.

### Key bindings

| Key | Action |
| --- | --- |
| `Alt+J` or `Ctrl+N` | Select the next section (shows its text in the left pane) |
| `Alt+K` or `Ctrl+P` | Select the previous section |
| `Alt+S` or `Ctrl+F` | Open the search window (`Enter` next match, `Esc` close) |
| `Up` / `Down` | Move the highlighted line through the text, view following |
| `Alt+Up` / `Alt+Down` or `Ctrl+Up` / `Ctrl+Down` | Scroll the text one line at a time |
| `PageUp` / `PageDown` | Scroll the text by a full page |
| `Left` / `Right` | Pan long lines horizontally |
| `Alt+X` or `Esc` `Esc` | Leave the manual and return to the prompt |

## Footer behavior

- The left side of the footer shows `Thinking (<CLOCK>)` while waiting for a response to start, and `Working @ X.Y t/s (<CLOCK>)` while tokens are streaming
- The center side of the footer shows `Pending: X` to show how many queued commands are waiting
- The right side of the footer shows the model name used
