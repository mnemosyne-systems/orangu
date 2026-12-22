# Optional tools

None of these are required. When one is installed **and** configured, orangu
uses it by itself — `orangu -i` reports each as `No`, `Yes (Used)` or
`Yes (Not used)`.

| Command | What it does |
| --- | --- |
| `git lg` | A graph-formatted `/log`. Used when the `lg` alias is in `~/.gitconfig`: `git config --global alias.lg "log --color --graph --abbrev-commit"`. |
| `delta` | A syntax-highlighted, side-by-side `/diff`. Used when it is your Git diff pager (`pager.diff`, then `core.pager`). |
| `bat` | A syntax-highlighted `/show_file`. Used as soon as it is installed (as `bat` or `batcat`). |
| `gh` | `/pull_request`, `/comment`, `/close` and `/issue` need it; `/pull`, `/merge` and `/rebase` improve with it. Used when `[orangu].platform = github`. |
| `glab` | The same, for GitLab. Used when `[orangu].platform = gitlab`. |

## MCP servers

Tools from an MCP server, offered to the model beside the built-in ones:
a running Streamable HTTP service, or a stdio server orangu starts.

| Command | What it does |
| --- | --- |
| `[mcp.<name>]` | A configured server: `endpoint` (HTTP) or `command`/`args` (stdio), filters and approval in `orangu.conf`. |
| `/mcp` `/mcp refresh` | Show and reconnect; `/mcp add` / `modify` manage one. `/tools` lists `mcp__<server>__<tool>`. |

## The model's shell

`[orangu].shell` in `orangu.conf` says how the model's shell commands run.

| Setting | What it does |
| --- | --- |
| `shell = auto` | At once, with your rights. The default. |
| `shell = prompt` | You are asked: `y` once, `t` always this command, `n` no, `r` no with a reason. |
| `shell = sandbox` | In bubblewrap (Linux): only the workspace is writable, and no network unless `shell_network = on`. |
| `shell = deny` | Not at all. |
| `/permissions` | What is allowed for this session; `revoke <name>` or `clear` takes it back. |

## Workflow files

| Command | What it does |
| --- | --- |
| `orangu --workflow run.yaml --dry-run` | Validate every job without executing. |
| `orangu --workflow run.yaml` | Run the jobs in order. |
| `orangu --workflow run.yaml` `status` `pause` `resume` `clear` | Inspect/pause/resume/clear the saved job state. |

## The rest of the stack

| Command | What it does |
| --- | --- |
| `orangu-coordinator` | An HTTP proxy that swaps `orangu-server` models on demand — one GPU, a different model per role. |
| `orangu-server` | `list` what is installed — `delete`, `refresh`, `-d` detached; `bundle` ships server and model as one file. |
| `orangu-bench` | Benchmark a model or a server — throughput, latency, and quality. |
| `orangu-gguf` | Build a model: train one from a manifest, or re-quantize one you have. |
| Web console | `orangu-server -i` offers it on port 8200: models, load and requests, in a browser. `[web].password` opens it to other machines. |
| GPU backends | Vulkan, Metal, CUDA, ROCm, OpenCL — or plain CPU. Pure Rust either way. |

## When something looks off

| Command | What it does |
| --- | --- |
| `/information` `/server` | What the server is, and what it can actually do. |
| `/tools` | The tools the model is offered. A model whose template has no tool support will say it has none. |
| `/disconnect` `/reload` `/prune` | Drop the connection; restore the configured server and model; clear out old sessions. |

## Where to read more

| Command | What it does |
| --- | --- |
| `/manual` | The full manual, offline, with search. `orangu-en.pdf` is the same, in the release archive. |
| `mnemosyne-systems.github.io/orangu` | Documentation, releases and the installers. |
| `github.com/mnemosyne-systems/orangu` | Source, issues and discussions. GPL v3, with commercial support at `mnemosyne-systems.ai`. |
