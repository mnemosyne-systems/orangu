# orangu

**orangu** is a local, workspace-aware, tool-driven coding environment for your terminal.

**100% private and offline:** after downloading `orangu-server` and your models, no internet connection is required.

**A complete, self-contained AI coding stack:** It ships all three layers, written end-to-end in Rust:
1. **`orangu`** - Terminal coding environment, review workstation, and tool coordinator.
2. **`orangu-coordinator`** - On-demand model manager and server proxy.
3. **`orangu-server`** - Native, pure-Rust GGUF inference engine (**no llama.cpp, no ggml, no Python**).

Every layer communicates over OpenAI-compatible APIs.

![orangu terminal interface](doc/images/orangu-terminal.png)

## Key Strengths

- **Pure-Rust End-to-End Stack** - Single toolchain from CLI to transformer forward pass. Fast startup, small footprint, and zero Python/C++ runtime headaches.
- **100% Local & Private** - Zero telemetry. Your code, diffs, and prompts never leave your hardware.
- **Dual-Mode Code Review** - Built-in interactive two-pane diff review (`/review`) and automated LLM-driven rubric review with confidence scoring (`/auto_review`), turning findings into working code with `/create_patch`.
- **Model Context Protocol (MCP)** - Seamless integration with Streamable HTTP and stdio MCP servers for extensible tooling and system integration.
- **Subagents & Custom Agents** - Delegate exploration, tests, docs, web research and SSH file transfers to subagents, run them in the background (`/tasks`), and load custom agents in Claude Code's format.
- **Text, Image, Video & Speech** - Native serving of chat, completion, embedding, text-to-image models (`Qwen-Image` via `/v1/images/generations`), text-to-video with sound (`LTX-2.5` via `/v1/videos`), text-to-speech (`Qwen3-TTS` via `/v1/audio/speech`), and speech recognition (Whisper and TinyASR via `/v1/audio/transcriptions`, with a microphone in the console and the terminal).
- **One Model over Several Machines** - `orangu-server` nodes on a network find each other, route each request to the fastest node, and divide a model too large for one machine across several.
- **Offline Knowledge Graph & Search** - Incremental Tree-sitter symbol graphs (`/graph`) and semantic code retrieval (`/search`) powered by local embeddings.
- **Built-in Build & Git Automation** - Full Git loop directly inside the prompt, plus `/build` detecting Cargo, CMake, Autotools, Meson, Make, Go, Maven, and Python, and `/test` running the matching test runner with a `/create_patch tests` fix loop.

---

## Install

**Linux / macOS** (via `curl` or `wget`):
```sh
curl -fsSL https://mnemosyne-systems.github.io/orangu/install.sh | sh
```

**Windows** (PowerShell):
```cmd
curl -fsSL https://mnemosyne-systems.github.io/orangu/install.cmd -o install.cmd && install.cmd
```

This installs the full stack (`orangu`, `orangu-coordinator`, `orangu-server`, `orangu-bench`, and `orangu-gguf`) into `~/.local/bin` (Linux/macOS) or `%USERPROFILE%\.local\bin` (Windows), and warns if the directory is not in your `PATH`.

The archive is checked against the release's `SHA256SUMS` before anything is installed. Release files are also signed; see [Getting started](doc/manual/en/03-getting_started.md) for how to check the signature.

**Custom install directory:** set `INSTALL_DIR` before running the script:
```sh
# Linux / macOS
curl -fsSL https://mnemosyne-systems.github.io/orangu/install.sh | INSTALL_DIR=/usr/local/bin sh
```
```cmd
:: Windows
set "INSTALL_DIR=C:\Tools" && install.cmd
```

---

## Shell Completions

Run `orangu -s` to print completion scripts for bash, zsh, fish, or PowerShell (supported by all binaries: `orangu`, `orangu-server`, `orangu-coordinator`, `orangu-bench`, and `orangu-gguf`):

```sh
# bash
SHELL=bash orangu -s >> ~/.bashrc && source ~/.bashrc

# zsh
mkdir -p ~/.zsh/completions
SHELL=zsh orangu -s > ~/.zsh/completions/_orangu

# fish
env SHELL=fish orangu -s | source

# PowerShell (Windows)
orangu -s | Out-String | Invoke-Expression
```

For Zsh, add the directory to `fpath` before running `compinit`. See the
[shell completions guide](doc/manual/en/74-completions.md) for the startup setup.
Use the same steps for each binary.

---

## Configure

Run the interactive setup wizard:
```sh
orangu --init
```
The wizard prompts for your server endpoint (default `http://localhost:8100`), auto-detects running models, configures defaults, and writes `~/.orangu/orangu.conf`.

Alternatively, copy the sample configuration:
```sh
cp doc/etc/orangu.conf ./orangu.conf
```

for each of the binaries.

---

## Launch

```sh
# Start in the current repository
orangu

# Or point to a specific project directory
orangu -w /path/to/project
```

---

## The Stack at a Glance

Most local AI workflows cobble together disparate clients and engines. **orangu** unifies the entire workflow into a cohesive Rust architecture:

![The orangu stack: orangu -> orangu-coordinator -> orangu-server](doc/images/orangu-architecture.png)

| Component | Role | Documentation |
| :--- | :--- | :--- |
| **`orangu`** | Terminal UI, Git & workspace tools, `/review`, knowledge graph, context compression | [Terminal Reference](doc/manual/en/40-terminal.md) · [Core Tools](doc/manual/en/41-core_tools.md) |
| **`orangu-coordinator`** | On-demand proxy that boots/stops `orangu-server` and swaps models to fit single-GPU VRAM | [Coordinator Guide](doc/COORDINATOR.md) |
| **`orangu-server`** | Native GGUF inference engine (CPU, Vulkan, Metal, DX12, CUDA, OpenCL, ROCm, Rockchip NPU), OpenAI and Anthropic APIs, web console, multi-machine workers | [Server Manual](doc/manual/en/46-server.md) |
| **`orangu-bench`** | Throughput & latency benchmarking harness across OpenAI-compatible servers | [Benchmarking Manual](doc/manual/en/79-bench.md) |
| **`orangu-gguf`** | Model pretraining, LoRA fine-tuning, Hugging Face conversion, and GGUF quantization (`BF16` down to `IQ1_S`) | [GGUF Manual](doc/manual/en/47-gguf.md) · [Model Building Guide](doc/BUILD_MODEL.md) |

---

## Core Features

### In-Terminal Code Review Workflows

orangu turns your terminal into a complete code-review workstation against your merge base:

- **`/review` (Interactive Review)**: Full-screen two-pane reviewer (diff vs. checklist). Mark files approved/rejected, add comments categorized by Code, Security, Memory, or Performance, and query the LLM inline on any diff line.
- **`/auto_review` (LLM-Driven Review)**: Automated pass applying a strict **Confidence Scoring Rubric (0-100)** to eliminate hallucinations and nitpicks. Generates category breakdowns and approve/reject verdicts. Supports single files (`/auto_review <file>`), deep cross-file knowledge-graph context (`deep`), or immediate runs (`immediate`).
- **`/create_patch` (Turn Findings into Code)**: Feeds verified review findings back to the model to generate and apply working patches in your tree without auto-committing. Also resolves Git merge/rebase conflicts.

*Read more in the [Review Workflows Manual](doc/manual/en/45-workflows.md) and [Core Tools Reference](doc/manual/en/41-core_tools.md).*

### Native GGUF Inference Engine (`orangu-server`)

A high-performance inference engine built entirely in Rust:
- **Broad Architecture Coverage**: Runs 27 servable model families, including Llama, Mistral (3 and Large 4), Qwen (dense, MoE, Qwen3-Next and the Qwen4 preview), Gemma (including Gemma 4 MoE), DeepSeek-V4/V4.1, GLM-5, Kimi-K3, MiniMax-M3, Flint, Inkling, Muse-Glimmer, Muse-Spark, Phi, Nemotron-H, NemoChonk, Ling, text-to-image diffusion models (`Qwen-Image`, `FLUX.2-klein` and others), the `LTX-2.5` audio-video model, and the `Qwen3-TTS` speech model, plus Whisper and TinyASR for speech recognition.
- **Hardware Acceleration**: CPU, **Vulkan** (AMD, NVIDIA, Intel), **Metal** (macOS Apple Silicon native), **DX12**, **CUDA**, **OpenCL**, **ROCm**, and the Rockchip **NPU** for prefill.
- **Quantization Support**: Native dequantization for `F32`/`F16`/`BF16`, `F8_E4M3`/`MXFP8`, `Q4_0`-`Q8_0`, `MXFP4`/`NVFP4`, K-quants (`Q2_K`-`Q6_K`), I-quants (`IQ4_XS` to sub-1.5-bit `IQ1_XXXS`), and Prism's ternary `PQ2_0`/`PTQ1_0`.
- **Text, Image, Video & Speech**: Serves `/v1/chat/completions`, `/v1/embeddings`, `/v1/images/generations` (with the `--image` deployment role) via Qwen-Image (with transparency support), `/v1/videos` (with the `--video` deployment role) via LTX-2.5: MP4 clips of AV1 video with a FLAC sound track, and `/v1/audio/speech` (a `tts` model beside the chat model, or one alone) via Qwen3-TTS: speech in a voice from a voice pack, as WAV, FLAC or raw PCM, and `/v1/audio/transcriptions` (a `speech` model beside the chat model) via Whisper or TinyASR.
- **Code Completion and the OpenAI Surface**: `/infill` completes code at a cursor on models with fill-in-the-middle tokens. `/v1/responses` serves OpenAI's Responses API, with stored responses and `previous_response_id`, for clients such as Codex CLI, and `/v1/messages` serves Anthropic's Messages API. The chat and completion endpoints honour `stop`, `n`, `logprobs`, `logit_bias`, the penalties and `tool_choice`, stream tool arguments as they are written, and refuse a field they do not honour instead of ignoring it.
- **Workers**: Servers sharing a `[workers]` channel route each request to the node that serves it fastest, and divide a model over several machines when that decodes faster or no machine holds it alone.
- **Single-File Bundles**: Package the server and a model into a standalone binary with `orangu-server bundle <model>`.
- **Built-in Web Console**: Optional browser chat interface with live tokens/sec, syntax highlighting, copy buttons, HTML and SVG preview, and model switching.

*See [doc/manual/en/46-server.md](doc/manual/en/46-server.md), [doc/manual/en/48-image.md](doc/manual/en/48-image.md), [doc/manual/en/49-video.md](doc/manual/en/49-video.md), [doc/manual/en/50-audio.md](doc/manual/en/50-audio.md), [doc/manual/en/51-speech.md](doc/manual/en/51-speech.md), and [doc/manual/en/52-workers.md](doc/manual/en/52-workers.md) for architecture internals, image, video and speech generation, speech recognition, workers, and backends.*

### Extensibility: MCP, Agents, Skills & Knowledge

- **Model Context Protocol (MCP)**: Native client for Streamable HTTP and stdio MCP servers, dynamically exposing remote tools to the model with configurable user approval policies (`prompt`, `writes`, `auto`, `deny`).
- **Shell Policy**: `[orangu].shell` decides how the model's shell commands run: at once (`auto`, the default), after you approve them (`prompt`), inside a bubblewrap sandbox on Linux (`sandbox`), or not at all (`deny`).
- **Agent Skills (`SKILL.md`)**: Automatically discovers and registers modular domain skills from `~/.orangu/skills/`, `~/.agents/skills/`, and workspace folders.
- **Cross-Session Memory (`AGENTS.md`)**: Persistent project rules and instructions automatically loaded from `AGENTS.md` in the workspace or home directory.
- **Subagents**: Exploration, test and doc writing, document writing, web research and SSH transfers each run in a fresh subagent that returns only its answer; `/fork` starts a background one and `/tasks` follows them. Custom agents and hooks in Claude Code's format load as they are (`/agents`).
- **Knowledge Bundles (`/knowledge`)**: Reads Open Knowledge Format bundles for the model to look things up in.

*See the [Skills Manual](doc/manual/en/32-skills.md), [Knowledge Manual](doc/manual/en/33-knowledge.md) and [Tools Reference](doc/manual/en/30-tools.md).*

### Workspace & Git-Centric Tooling

- **Prompt-Driven Git Loop**: Commit, amend, rebase, squash, stash, branch, cherry-pick, revert, and bisect without leaving the prompt.
- **Forge Integration**: Interact with GitHub and GitLab issues, PRs, and review comments directly (`/pull_request`, `/comment`, `/issue`).
- **Unified Build Engine (`/build`, `/test`)**: Auto-detects toolchains (Cargo, CMake, Autotools, Meson, Make, Maven, Go, Python) and runs format, lint, build, and test pipelines; after each round of edits the workspace's own checker reports what the model broke.
- **Checkpoints & Plan Mode**: `/undo` and `/rewind` restore the files the agent changed; `/plan` toggles plan mode, where the agent proposes a plan for approval before it edits.
- **Codebase Knowledge Graph (`/graph`)**: Tree-sitter AST dependency graph to map function calls, classes, and hierarchy; inspect symbols (`/graph explain`), trace dependency paths (`/graph path`), or export interactive HTML diagrams.
- **Semantic Search (`/search`)**: Hybrid vector embeddings + call-graph ranking to find code by meaning rather than exact string matches.
- **Context Compression Engine**: AST-aware file downsampling, smart diff compaction, and token window preservation ([Compression Manual](doc/manual/en/75-compression.md)).

---

## orangu vs. Cloud Coding Assistants

| Feature / Aspect | **orangu** | **Typical Cloud Coding Assistant** |
| :--- | :--- | :--- |
| **Where your code goes** | Stays on your machine - zero telemetry | Sent to third-party cloud servers |
| **Offline operation** | First-class; fully functional without Internet | Requires continuous Internet access |
| **Model choice** | Any local GGUF model via pure-Rust `orangu-server` | Vendor-restricted models & API keys |
| **Running cost** | Free forever on your own hardware | Monthly subscriptions or per-token fees |
| **Footprint** | Single fast Rust binary, instant startup | Heavy editor plugins or electron wrappers |
| **Code review** | In-terminal interactive (`/review`) & LLM auto-review | Often outsourced to browser PR views |
| **Git integration** | Full Git & forge cycle directly in the prompt | Varies; often limited or external |
| **Security & Privacy** | Ideal for air-gapped, regulated, or sensitive repos | Subject to cloud provider data policies |

---

## Common Commands & Shortcuts

```text
/help              List all commands and shortcuts
/review            Start interactive 2-pane code review
/auto_review       Run automated LLM review with confidence scoring
/create_patch      Apply review fixes or resolve merge conflicts
/build             Run auto-detected build pipeline
/test              Run the tests, with a /create_patch tests fix loop
/plan              Toggle plan mode
/rewind            Restore the files the agent changed since a turn
/tasks             List and stop background subagent tasks
/graph             Generate interactive codebase architecture graph (/graph explain, /graph path)
/search <query>    Perform semantic code search
/mcp               Show connected MCP servers and discovered tools
/skills            List available agent skills
/status            Display Git status and workspace context
/usage             View token consumption and session timings
/theme <name>      Switch themes (e.g. tokyonight, modern_dark, classic)
```

Useful CLI switches:
- `orangu -p "prompt"`: Run single prompt or slash command headless and exit.
- `orangu -w <path>`: Launch with a specific workspace root.
- `orangu -r [uuid]`: Resume a previous session (or launch interactive picker if omitted).
- `orangu -a`: Reopen all workspace tabs from your previous session.
- `orangu -s`: Output shell completion script for Bash, Zsh, Fish, or PowerShell.

---

## Building from Source

### Dependencies

- **Fedora / RHEL:** `sudo dnf install -y git rust cargo`
- **Debian / Ubuntu:** `sudo apt-get install -y git curl && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`
- **macOS:** `brew install rust`.
  See the [Rust version requirements](doc/BUILDING.md#rust-version).

### Compilation

```sh
git clone https://github.com/mnemosyne-systems/orangu.git
cd orangu
cargo build --release
sudo install -Dm755 target/release/orangu /usr/local/bin/orangu
```

`release` builds incrementally. The published binaries use the `dist`
profile, which adds whole-program optimisation and takes much longer to
build from scratch: `cargo build --profile dist` puts them in
`target/dist/`.

---

## Documentation & Manuals

orangu includes an **embedded offline manual** accessible anytime directly from the terminal via `/manual` (with full-text search using `Alt+S`).

Additional documentation and guides:
- [Getting Started Guide](doc/GETTING_STARTED.md)
- [Configuration Reference](doc/CONFIGURATION.md) · [Configuration Manual](doc/manual/en/20-configuration.md)
- [Server Manual](doc/manual/en/46-server.md) · [Developer map of the server](doc/SERVER.md) · [Server Internals](doc/manual/en/78-server.md)
- [Image Generation Manual](doc/manual/en/48-image.md) · [Video Generation Manual](doc/manual/en/49-video.md) · [Speech Generation Manual](doc/manual/en/50-audio.md) · [Speech Recognition Manual](doc/manual/en/51-speech.md)
- [Workers Manual](doc/manual/en/52-workers.md): one model over several machines
- [Coordinator Guide](doc/COORDINATOR.md) · [Coordinator Manual](doc/manual/en/44-coordinator.md) · [Coordinator Internals](doc/manual/en/76-coordinator.md)
- [Container Image Manual](doc/manual/en/53-container.md): the coordinator, the server and your models in one Podman or Docker image
- [IDE Manual](doc/manual/en/54-ide.md): orangu in Visual Studio, VS Code, IntelliJ and Emacs
- [Virtual Models Manual](doc/manual/en/55-virtual.md): a directory, a PostgreSQL database, an MCP server's search or Prometheus metrics attached to every request · [Internals](doc/manual/en/82-virtual.md)
- [Model Building & Quantization](doc/BUILD_MODEL.md) · [GGUF Manual](doc/manual/en/47-gguf.md) · [Corpus Manifest](contrib/orangu-model/README.md)
- [Core Tools Reference](doc/manual/en/41-core_tools.md) · [Git Tools](doc/manual/en/42-git_tools.md) · [Workspaces](doc/manual/en/31-workspaces.md) · [Skills](doc/manual/en/32-skills.md) · [Knowledge](doc/manual/en/33-knowledge.md)
- [Context Compression Details](doc/manual/en/75-compression.md)
- [HTTP API Reference](doc/manual/en/80-http.md) · [Engine Contributor's Map](doc/ENGINE.md)
- [Developer Information](doc/manual/en/70-dev.md) · [Benchmarking Manual](doc/manual/en/79-bench.md)

---

## Tested Platforms

CI verifies builds and runs tests on every push across:

| Operating System | CI Runner |
| :--- | :--- |
| Linux | `ubuntu-latest` |
| macOS | `macos-latest` (Apple Silicon) |
| Windows | `windows-latest` |

Day-to-day development happens on [Fedora](https://getfedora.org/).

---

## Community & Contributing

- **Discussions:** [GitHub Discussions](https://github.com/mnemosyne-systems/orangu/discussions)
- **Issues & Requests:** [GitHub Issues](https://github.com/mnemosyne-systems/orangu/issues)
- **Pull Requests:** [GitHub Pull Requests](https://github.com/mnemosyne-systems/orangu/pulls)
- Please review our [Code of Conduct](CODE_OF_CONDUCT.md) before contributing.

## Sponsors

- [mnemosyne systems](https://www.mnemosyne-systems.ai/)

## License

[GNU General Public License v3.0](https://www.gnu.org/licenses/gpl-3.0.en.html)
