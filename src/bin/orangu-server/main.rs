// Copyright (C) 2027 The orangu community
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

//! `orangu-server <model>`: loads a GGUF model and serves a llama.cpp-
//! compatible HTTP API. Also the machine's one-stop GGUF inventory tool —
//! `system`/`suggest`/`list`/`show`/`download`/`delete`/`refresh` answer the
//! questions that matter when *getting*, *choosing*, and *keeping current* a
//! model to run, before any serving starts (formerly the separate
//! `orangu-gguf` binary, folded in here so
//! there's one tool, one config file, and one shell-completion script to
//! keep in sync with the models directory convention both jobs share).

// The `Send`/`Sync` proof for the web UI's SSE stream walks the whole wgpu
// type graph the Vulkan backend pulls in, which sits right at the default
// 128-step auto-trait recursion limit — deep enough that adding a single
// field to `web::WebState` overflows it (in the test build only, where the
// stream type is monomorphized again). Raising it is rustc's own suggested
// remedy and costs nothing but a deeper proof search.
#![recursion_limit = "256"]

// Each request runs under `catch_unwind` (`engine::generate`), as do the
// document, cache and device paths: a panic ends that request with an
// error and the server keeps serving. With `panic = "abort"` none of them
// catch anything, and one bad request ends every request in the process.
#[cfg(panic = "abort")]
compile_error!(
    "orangu-server needs `panic = \"unwind\"`: its requests are isolated by catch_unwind"
);

mod best;
mod bundle;
mod config;
mod daemon;
use orangu::device_lost;
#[cfg(test)]
mod doc_tables;
mod encrypt;
use orangu::engine;
#[cfg(test)]
mod fuzz_targets;
#[cfg(test)]
#[allow(dead_code)]
#[path = "../../fuzzing.rs"]
mod fuzzing;
mod http;
mod init;
mod npu_tool;
use orangu::panic_capture;
mod prune;
mod reexec;
mod refresh;
mod shell;
mod speed;
mod suggest;
mod verify;
mod virtual_models;
use orangu::tls;
mod web;
mod workers;

use anyhow::{Context, Result, anyhow, bail};
use clap::{Parser, Subcommand, ValueEnum};
use config::{
    BackendPreference, ServerConfiguration, default_server_config_path, load_server_configuration,
};
use engine::arch::ModelForward;
use engine::backend::device;
use engine::backend::device::DeviceClass;
use engine::backend::vulkan_shaders::KvStorage;
use engine::backend::{
    Backend, CpuBackend, CudaBackend, DeviceCandidate, DeviceError, DeviceErrorKind, DeviceRequest,
    MetalBackend, MultiDeviceBackend, VulkanBackend,
};
use engine::footprint::DeviceFootprint;
use engine::generate::Engine;
use engine::kv_cache::KvCache;
use engine::loader::LoadedModel;
use engine::placement::{self, SplitMode, SplitPlan};
use engine::scheduler::SlotPool;
use engine::tokenizer::Tokenizer;
use orangu::gguf::{GgufFile, GgufValue, ggml_type_name};
use orangu::shell_completions;
use std::{
    io::{IsTerminal, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    sync::Arc,
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Metadata arrays longer than this print a truncated preview instead of
/// every element — `tokenizer.ggml.tokens` routinely holds 100,000+ entries.
/// Pass `--full` to disable the cap.
const DEFAULT_ARRAY_PREVIEW: usize = 8;

const TERMINAL_TITLE: &str = "orangu-server";

/// The terminal title for one mode of this binary: `orangu-server <mode>`
/// — `orangu-server download` while a model is being fetched,
/// `orangu-server prune` while sessions are being cleaned up, and so on. A
/// single binary that both serves and manages an inventory of models is
/// otherwise indistinguishable from itself in a tab bar; the mode is what a
/// glance at a backgrounded terminal actually needs to answer. Serving
/// itself has no mode word — it isn't a subcommand — and keeps the plain
/// [`TERMINAL_TITLE`].
fn terminal_title(mode: &str) -> String {
    format!("{TERMINAL_TITLE} {mode}")
}

/// Sets the terminal window/tab title via the standard OSC 0 escape
/// sequence (supported by essentially every modern terminal emulator), and
/// restores it (clears it back) on drop. Mirrors `orangu`'s and
/// `orangu-coordinator`'s own `TerminalTitleGuard`.
struct TerminalTitleGuard;

impl TerminalTitleGuard {
    /// `None` — nothing printed, nothing to restore — when stdout isn't a
    /// terminal: `orangu-server list > models.txt` and `... show | grep`
    /// would otherwise take the raw escape bytes into the file or the pipe,
    /// and there's no title to set in the first place.
    fn new(title: &str) -> Option<Self> {
        if !std::io::stdout().is_terminal() {
            return None;
        }
        print!("\x1b]0;{title}\x07");
        // The sequence ends in BEL, not a newline, so a line-buffered stdout
        // would otherwise hold the title back until the command's own first
        // line of output — which for `download` is only after the fetch it
        // was meant to announce.
        let _ = std::io::stdout().flush();
        Some(Self)
    }
}

impl Drop for TerminalTitleGuard {
    fn drop(&mut self) {
        print!("\x1b]0;\x07");
        let _ = std::io::stdout().flush();
    }
}

/// The mutually exclusive role flags, as one reusable block. A speech model
/// has no flag: its role comes from the configuration and the model itself.
///
/// Shared rather than written twice because `bundle` needs exactly the same
/// set: the role a bundle is built with is the role its server comes up in,
/// so it is chosen the same way and spelled the same way. Flattening keeps
/// them a set clap enforces the exclusivity of, in both places at once.
#[derive(clap::Args, Debug, Default)]
#[group(required = false, multiple = false)]
struct RoleFlags {
    /// General-purpose. The default role.
    #[arg(long)]
    all: bool,
    /// Coding.
    #[arg(long)]
    code: bool,
    /// Code review — suppresses reasoning.
    #[arg(long)]
    review: bool,
    /// Exploration — tuned for broader, more varied output.
    #[arg(long)]
    explorer: bool,
    /// Embedding only.
    #[arg(long)]
    embedding: bool,
    /// Picture generation (qwen_image, qwen_image_2_1, flux2_klein, moss_image, minimax_h3_image).
    #[arg(long)]
    image: bool,
    /// Video generation (ltxv).
    #[arg(long)]
    video: bool,
}

impl RoleFlags {
    /// The flag that was actually given, if any — `None` when none was, so
    /// the caller can fall back to a config file's own `role` key (or a
    /// bundle's) rather than silently assuming `--all` was meant.
    fn role(&self) -> Option<config::Role> {
        if self.all {
            Some(config::Role::All)
        } else if self.code {
            Some(config::Role::Code)
        } else if self.review {
            Some(config::Role::Review)
        } else if self.explorer {
            Some(config::Role::Explorer)
        } else if self.embedding {
            Some(config::Role::Embedding)
        } else if self.image {
            Some(config::Role::Image)
        } else if self.video {
            Some(config::Role::Video)
        } else {
            None
        }
    }
}

/// Where to listen, as three flags — the other block shared between serving
/// and `bundle`, for the same reason [`RoleFlags`] is.
///
/// Serving, they override the config file for this run. Bundling, they are
/// recorded *in* the bundle and become its defaults, exactly as the role is:
/// a bundle is a server somebody will run without a config file, so the
/// address it comes up on has to be decidable when it is built, not only when
/// it is started.
#[derive(clap::Args, Debug, Default, Clone)]
struct ListenFlags {
    /// Address to bind: "all" (or "*") for every network interface, or a
    /// literal address such as 0.0.0.0 or 127.0.0.1. Serving, it overrides
    /// [orangu-server].host (and [web].host unless that is set explicitly);
    /// on `bundle`, it is the address the bundle binds by default.
    #[arg(long)]
    host: Option<String>,
    /// Port the HTTP API listens on. Serving, it overrides
    /// [orangu-server].port; on `bundle`, it is the bundle's own default
    /// (8100 either way).
    #[arg(short, long)]
    port: Option<u16>,
    /// Port the web console listens on, or 0 to disable it. Serving, it
    /// overrides [web].port; on `bundle`, it is the bundle's own default
    /// (8200).
    #[arg(long)]
    web: Option<u16>,
    /// Port a dedicated /metrics listener binds to, or 0 to disable it (the
    /// default). Serving, it overrides [prometheus].port; on
    /// `bundle`, it is the bundle's own default.
    #[arg(long)]
    metrics: Option<u16>,
}

impl ListenFlags {
    /// These flags as the record a bundle stores, or `None` per field where
    /// nothing was given.
    fn bundled(&self) -> config::BundledListen {
        config::BundledListen {
            host: self.host.clone(),
            port: self.port,
            web: self.web,
            metrics: self.metrics,
        }
    }

    /// `self` where it names something, falling back to `other` field by
    /// field — how a flag after the subcommand wins over the same flag
    /// before it without either one having to be all-or-nothing.
    fn or(&self, other: &ListenFlags) -> ListenFlags {
        ListenFlags {
            host: self.host.clone().or_else(|| other.host.clone()),
            port: self.port.or(other.port),
            web: self.web.or(other.web),
            metrics: self.metrics.or(other.metrics),
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "orangu-server",
    version = orangu::build_info::id(),
    about = "Serve a GGUF model over a llama.cpp-compatible HTTP API",
    // Without this, `--help` promotes the `Command` enum's doc comment — an
    // internal note about subcommand parsing — into the top-level long help.
    long_about = None
)]
struct Args {
    /// A local .gguf path, an NR/MODEL label already under the configured
    /// models directory, or a <user>/<model>[:quant] Hugging Face repo
    /// (fetched first if not already cached). Omit it to list the models
    /// under the configured models directory and pick one interactively.
    /// Ignored when a subcommand is given.
    model: Option<String>,
    /// Path to orangu-server.conf. Defaults to ./orangu-server.conf, then
    /// ~/.orangu/orangu-server.conf.
    #[arg(short, long)]
    config: Option<PathBuf>,
    #[command(flatten)]
    listen: ListenFlags,
    /// Root directory this server is allowed to operate in. Defaults to the
    /// current working directory.
    #[arg(short, long)]
    workspace: Option<PathBuf>,
    /// GPU device to use exclusively: an index, part of its name, or `auto`.
    #[arg(long, value_name = "DEVICE")]
    device: Option<String>,
    /// Spread the model's layers across the selected devices: off, auto, all, cpu, or shares like 3,1.
    #[arg(long = "device-split", value_name = "MODE")]
    device_split: Option<String>,
    /// Context (tokens) one request must fit on the device; layers move to the host to make room.
    #[arg(long, value_name = "TOKENS")]
    context: Option<usize>,
    /// Worker threads for every CPU path. Defaults to one per logical core.
    #[arg(long, value_name = "N")]
    threads: Option<String>,
    /// Interactively create ~/.orangu/orangu-server.conf.
    #[arg(short, long)]
    init: bool,
    /// Print the shell completion script for the detected shell and exit.
    #[arg(short = 's', long = "shell-completions")]
    shell_completions: bool,
    /// Run in the background, detached from the terminal.
    #[arg(short, long)]
    daemon: bool,
    #[command(flatten)]
    roles: RoleFlags,
    #[command(subcommand)]
    command: Option<Command>,
}

/// GGUF-inventory subcommands: everything that matters when *getting* and
/// *choosing* a model, before serving one — no model is loaded, no HTTP
/// listener is bound. Serving itself isn't one of these; it stays the
/// struct's own positional `model` argument (with or without no subcommand
/// at all), exactly as before this enum existed, so `orangu-server
/// <model>` keeps working unchanged. The one collision this admits: a local
/// `.gguf` file whose bare name is exactly `system`/`suggest`/`list`/
/// `show`/`download`/`refresh`/`verify`/`bundle` would be parsed as that subcommand
/// instead of a model spec — resolvable by passing a path (`./system`)
/// instead of the bare name.
///
/// `bundle` is the odd one out: it neither loads a model nor binds a
/// listener either, but what it produces is a *server* — see
/// [`crate::bundle`].
#[derive(Subcommand, Debug)]
enum Command {
    /// Detect the machine's CPU, GPU(s) and NPU and print their statistics.
    System,
    /// Suggest a GGUF model size (not yet a specific model) likely to run
    /// comfortably on this machine's detected hardware.
    Suggest {
        /// Rank the installed models for this machine and print the top 10.
        #[arg(long, value_enum, value_name = "FIELD")]
        sort: Option<SuggestSort>,
    },
    /// List every .gguf file found under the configured models directory.
    List {
        /// Order rows by size (largest first), last use (most recent first)
        /// or best for this machine (fits first, then newest). NR remains the model's number in the default alphabetical listing.
        #[arg(long, value_enum, value_name = "FIELD")]
        sort: Option<ListSort>,
    },
    /// Report what a model would need to run here — **without loading it**.
    ///
    /// Reads only the GGUF tensor tables, so a plan for a model far larger
    /// than this machine costs seconds rather than a thirty-minute load.
    Plan {
        /// A path to a .gguf file, a bare name resolved against the
        /// configured models directory, an NR from `list`, or a MODEL name.
        file: Option<String>,
        /// Also check that every shard is present and readable, and that the
        /// architecture is one this build implements.
        #[arg(long)]
        deep: bool,
        /// Print the verdict as JSON (for orangu-coordinator).
        #[arg(long)]
        json: bool,
    },
    /// Print a GGUF file's full metadata.
    Show {
        /// A path to a .gguf file, a bare name resolved against the
        /// configured models directory, an NR from `list`'s first column, or
        /// a MODEL name from its second. Omit it to pick one interactively
        /// from the same table `list` prints.
        file: Option<String>,
        /// Print every array element instead of a truncated preview.
        #[arg(long)]
        full: bool,
        /// Also list each tensor's name, shape, type, and offset.
        #[arg(long)]
        tensors: bool,
        /// Print only the model's file path(s) — every shard of a split
        /// model, one per line — for scripts, such as contrib/docker's
        /// Makefile, that copy a model chosen from `list`.
        #[arg(long, conflicts_with_all = ["full", "tensors"])]
        path: bool,
    },
    /// Compile a model's feed-forward blocks for the NPU into a cache.
    ///
    /// Hidden, and run by the server on itself rather than by anyone: NPU
    /// preparation runs on a background thread
    /// (`npu_tool::prepare_in_background`) and needs no decision from the
    /// operator. It exists as a subcommand
    /// only because compiling and executing cannot share a process — the two
    /// vendor stacks corrupt each other's symbol bindings — so the work has
    /// to be reachable in a child.
    #[command(hide = true)]
    NpuCompile {
        /// A path to a .gguf file, a bare name resolved against the
        /// configured models directory, an NR from `list`, or a MODEL name.
        file: Option<String>,
        /// Token count to compile for. A graph has one static shape, so this
        /// is part of a block's identity; 196 is a 224x224 image at patch 16.
        #[arg(long, default_value_t = 196, value_name = "N")]
        tokens: usize,
        /// Only blocks whose name contains this, e.g. `v.blk` for the vision
        /// tower alone.
        #[arg(long, value_name = "SUBSTRING")]
        blocks: Option<String>,
        /// Compile at most this many blocks, in file order. What
        /// `precompile_at_startup` uses to keep a cache budget.
        #[arg(long, value_name = "N")]
        limit: Option<usize>,
        /// Recompile blocks that are already cached.
        #[arg(long)]
        force: bool,
    },
    /// Run a model's cached NPU blocks and report what they achieve.
    ///
    /// Hidden for the same reason, and kept because it is how the NPU path
    /// is measured on a real model without a test harness.
    #[command(hide = true)]
    NpuRun {
        /// The same model whose blocks were compiled.
        file: Option<String>,
        /// Token count to run. Must match what was compiled.
        #[arg(long, default_value_t = 196, value_name = "N")]
        tokens: usize,
        /// Only blocks whose name contains this.
        #[arg(long, value_name = "SUBSTRING")]
        blocks: Option<String>,
        /// Inferences per block; the reported figure is the median.
        #[arg(long, default_value_t = 20, value_name = "N")]
        repeats: usize,
        /// Bind at most this many blocks, in file order. How many graphs
        /// are resident is itself a variable on this device — see
        /// `npu_tool::run`.
        #[arg(long, value_name = "N")]
        limit: Option<usize>,
    },
    /// Measure this model's attention projections on the NPU.
    ///
    /// Hidden, and a measurement rather than a feature: compiling and
    /// executing cannot share a process, so this is run twice — once to
    /// compile `Q`/`K`/`V` against the captured `attn_norm(x)`, once with
    /// `--run` to bind them and report how far the device lands from `f32`.
    /// It answers whether offloading them is worth building before any of it
    /// is built.
    #[command(hide = true)]
    NpuAttn {
        /// The model whose attention projections to measure.
        file: Option<String>,
        /// Token width to compile and run.
        #[arg(long, default_value_t = 128, value_name = "N")]
        tokens: usize,
        /// Which layer.
        #[arg(long, default_value_t = 0, value_name = "N")]
        layer: usize,
        /// Bind and measure the artifact instead of compiling it.
        #[arg(long)]
        run: bool,
        /// Where the compiled artifact is written and read.
        #[arg(
            long,
            default_value = "/tmp/orangu-attn-probe.bin",
            value_name = "PATH"
        )]
        artifact: String,
    },
    /// Measure the vocabulary projection on the NPU.
    ///
    /// Hidden, and a measurement rather than a feature, exactly as
    /// [`Command::NpuAttn`] is: run once to compile `output.weight`, once
    /// with `--run` to time it and report how far it lands from `f32`.
    #[command(hide = true)]
    NpuHead {
        /// The model whose vocabulary projection to measure.
        file: Option<String>,
        /// Token width to compile and run. One is a decode step, which is
        /// where this projection's cost actually falls.
        #[arg(long, default_value_t = 1, value_name = "N")]
        tokens: usize,
        /// Bind and measure the artifact instead of compiling it.
        #[arg(long)]
        run: bool,
        /// Where the compiled artifact is written and read.
        #[arg(
            long,
            default_value = "/tmp/orangu-head-probe.bin",
            value_name = "PATH"
        )]
        artifact: String,
    },
    /// Download a GGUF model from Hugging Face into the configured models
    /// directory, planning it against this machine first.
    Download {
        /// A Hugging Face repo, `<user>/<model>[:quant]`. Without `:quant`,
        /// a catalogue model's own quantization, otherwise Q4_K_M then Q8_0.
        repo: String,
        /// Download without confirming a model this machine cannot run.
        #[arg(short = 'y', long)]
        yes: bool,
        /// Also download the drafter the catalogue pairs with this model.
        #[arg(long)]
        with_drafter: bool,
    },
    /// Delete a GGUF model (every shard) from the configured models
    /// directory, reclaiming its Hugging Face hub-cache blob(s) too when
    /// nothing else still references them.
    Delete {
        /// A path to a .gguf file, a bare name resolved against the
        /// configured models directory, an NR from `list`'s first column, or
        /// a MODEL name from its second. Omit it to pick one interactively
        /// from the same table `list` prints.
        model: Option<String>,
        /// Skip the confirmation prompt.
        #[arg(short = 'y', long)]
        yes: bool,
    },
    /// Delete a GGUF model and download it again, picking up a newer
    /// revision of its Hugging Face repo.
    Refresh {
        /// An NR from `list`, a MODEL name (with `:QUANT` when the repo has
        /// more than one on disk), a bare name, or a path. Omit it to pick
        /// one interactively.
        #[arg(conflicts_with = "all")]
        model: Option<String>,
        /// Refresh every model that is behind its Hugging Face repository.
        #[arg(long)]
        all: bool,
        /// Accepted for compatibility; refresh no longer prompts.
        #[arg(short = 'y', long)]
        yes: bool,
    },
    /// Check a model's files on disk against the digests Hugging Face
    /// publishes for them.
    Verify {
        /// An NR from `list`, a MODEL name, a bare name, or a path. Omit it
        /// to pick one interactively.
        #[arg(conflicts_with = "all")]
        model: Option<String>,
        /// Check every downloaded file, companions of other models included.
        #[arg(long)]
        all: bool,
    },
    /// Write a single executable carrying both this server and a model,
    /// which then runs with no models directory and no configuration file.
    Bundle {
        /// The model to embed: a local .gguf path, an NR/MODEL label from
        /// `list`, or a <user>/<model>[:quant] Hugging Face repo (fetched
        /// first if not already cached). Omit it to pick one interactively.
        model: Option<String>,
        /// Where to write the bundle. Defaults to
        /// ./orangu-server-bundle-<ARCH>, naming the architecture the
        /// bundled binary was built for (plus .exe for a Windows one).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// The executable to bundle the model into. Defaults to this one;
        /// pass a build for another platform to bundle that instead.
        #[arg(long)]
        binary: Option<PathBuf>,
        /// Skip the confirmation prompt, and take the default role rather
        /// than asking for one.
        #[arg(short = 'y', long)]
        yes: bool,
        /// The role the bundle comes up in. Also accepted before the
        /// subcommand (`orangu-server --code bundle ...`); omit both to be
        /// asked for one.
        #[command(flatten)]
        roles: RoleFlags,
        /// Where the bundle listens by default, baked into it. Also accepted
        /// before the subcommand (`orangu-server --host all bundle ...`).
        #[command(flatten)]
        listen: ListenFlags,
    },
    /// Delete chat sessions from ~/.orangu/server/sessions/. Every
    /// invocation, regardless of its own argument, first removes any
    /// non-active session with an empty chat history.
    Prune {
        /// An NR from this command's own listing, a full session id, or
        /// "all" for every non-active session. Omit it to list sessions and
        /// pick one interactively. A session currently in use by a running
        /// orangu-server is never pruned, even if named explicitly.
        identifier: Option<String>,
        /// Skip the confirmation prompt.
        #[arg(short = 'y', long)]
        yes: bool,
    },
    /// Encrypt a data source's password or token for the configuration.
    Encrypt {
        /// The PostgreSQL URL without its password, or the server's address.
        url: String,
    },
    /// Transcribe a WAV file with a speech-to-text model (proof of concept).
    #[command(hide = true)]
    Transcribe {
        /// A path to a speech-to-text .gguf file.
        model: PathBuf,
        /// A WAV file to transcribe.
        audio: PathBuf,
        /// The spoken language (`en`, `de`, ...); detected when omitted, if the model can.
        #[arg(long)]
        language: Option<String>,
        /// Encode full thirty-second windows, not only the sound.
        #[arg(long)]
        full_window: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ListSort {
    Size,
    LastUsed,
    Best,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum SuggestSort {
    Best,
}

impl Command {
    /// This subcommand's name as the user typed it, for the terminal title
    /// (see [`terminal_title`]). Kept in step with the variants' clap names
    /// by [`terminal_title_names_every_subcommand`].
    fn mode(&self) -> &'static str {
        match self {
            Command::System => "system",
            Command::Suggest { .. } => "suggest",
            Command::List { .. } => "list",
            Command::Plan { .. } => "plan",
            Command::Show { .. } => "show",
            Command::NpuCompile { .. } => "npu-compile",
            Command::NpuRun { .. } => "npu-run",
            Command::NpuAttn { .. } => "npu-attn",
            Command::NpuHead { .. } => "npu-head",
            Command::Download { .. } => "download",
            Command::Delete { .. } => "delete",
            Command::Refresh { .. } => "refresh",
            Command::Verify { .. } => "verify",
            Command::Bundle { .. } => "bundle",
            Command::Prune { .. } => "prune",
            Command::Encrypt { .. } => "encrypt",
            Command::Transcribe { .. } => "transcribe",
        }
    }
}

impl Args {
    /// The CLI role flag that was actually given, if any — see
    /// [`RoleFlags::role`].
    fn role(&self) -> Option<config::Role> {
        self.roles.role()
    }
}

/// This binary's three completion scripts, for the shared
/// `-s`/`--shell-completions` detection in `orangu::shell_completions`.
const COMPLETION_SCRIPTS: shell_completions::Scripts = shell_completions::Scripts {
    bash: shell::BASH,
    zsh: shell::ZSH,
    fish: shell::FISH,
    powershell: shell::POWERSHELL,
};

fn main() -> ExitCode {
    panic_capture::install();
    engine::generate::on_request_started(|| {
        Box::pin(async {
            workers::node::request_started_async()
                .await
                .map(|guard| Box::new(guard) as engine::generate::RequestGuard)
        })
    });
    // Backtraces normally need `RUST_BACKTRACE=1` from whoever launched
    // the process — set unconditionally instead, so both a captured panic
    // (`panic_capture`) and every `anyhow::Error` created from here on
    // (`?`/`anyhow!`/`bail!`, which capture a backtrace themselves when
    // this is set) carry one regardless of how the server was started.
    // Safe here specifically: this is the very first statement in `main`,
    // on the only thread that exists yet, before any other code — this
    // process's own or a dependency's — could read the environment
    // concurrently.
    unsafe {
        std::env::set_var("RUST_BACKTRACE", "1");
        // Same window, same reason: `reexec` reads the two variables a
        // handover sets and takes them back out of the environment, so
        // nothing later — a child process, a second handover — can act on a
        // stale value. Everything afterwards reads the parsed results.
        reexec::take_inherited();
    }

    let mut args = Args::parse();

    if args.shell_completions {
        return match shell_completions::print("orangu-server", &COMPLETION_SCRIPTS) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("error: {err:#}");
                ExitCode::FAILURE
            }
        };
    }

    if args.init {
        let _terminal_title_guard = TerminalTitleGuard::new(&terminal_title("init"));
        return match init::run_init() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("error: {err:#}");
                ExitCode::FAILURE
            }
        };
    }

    if let Some(command) = args.command.take() {
        // A subcommand is a terminal conversation and logs to it. Installed
        // before anything can log, so a warning raised along the way (a
        // rejected `ORANGU_*` value, say) isn't dropped on the floor for
        // want of a logger.
        if let Err(err) = orangu::logging::install(
            &orangu::logging::LogTarget::Console,
            orangu::logging::Console::Everything,
            "orangu_server",
        ) {
            eprintln!("error: {err:#}");
            return ExitCode::FAILURE;
        }
        let _terminal_title_guard = TerminalTitleGuard::new(&terminal_title(command.mode()));
        // Only `bundle` reads these — it is the one subcommand that decides
        // how the server it writes will start, so the role and the address
        // are settings it records rather than settings for this run.
        let cli_role = args.role();
        let cli_listen = args.listen.clone();
        return match run_command(args.config, cli_role, &cli_listen, command) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("error: {err:#}");
                ExitCode::FAILURE
            }
        };
    }

    // Serving is not a subcommand — it's the bare `orangu-server <model>`
    // invocation — so it keeps the plain binary name as its title. Installed
    // here rather than inside `serve`, so the title is already up during the
    // slowest part of starting up: resolving, possibly downloading, and
    // loading the model. Skipped under `--daemon`: the title would outlive
    // this process's hold on the terminal, since `prepare` detaches before
    // returning and the guard's restore would then run against the daemon's
    // own (redirected) stdout.
    let _terminal_title_guard = (!args.daemon)
        .then(|| TerminalTitleGuard::new(TERMINAL_TITLE))
        .flatten();

    // Before anything opens a descriptor: an NPU runtime holds one per
    // device buffer, and the soft default runs out before the listeners
    // bind. Inherited by a handover's image and the coordinator's children.
    orangu::os::raise_open_files_limit();

    // `config`/`workspace` are needed again below if this start fails and a
    // fallback has to be exec'd, and `prepare` consumes `args`.
    let config_arg = args.config.clone();
    let workspace_arg = args.workspace.clone();
    let role_arg = args.role().unwrap_or_default();
    // The model this start is for, named to the fallback when it fails to
    // load (`reexec::REFUSED_MODEL_VAR`).
    let model_arg = args.model.clone();
    let listen_arg = reexec::Listen {
        host: args.listen.host.clone(),
        api: args.listen.port,
        web: args.listen.web,
        metrics: args.listen.metrics,
    };
    // The fork, while this is still the only thread: everything `prepare`
    // starts — thread pools, a `[workers]` node — must be the daemon's own
    // (see `daemon`).
    if args.daemon
        && let Err(err) = daemon::begin()
    {
        eprintln!("error: failed to start as a daemon: {err:#}");
        return ExitCode::FAILURE;
    }
    let prepared = match prepare(args) {
        Ok(prepared) => prepared,
        Err(err) => {
            eprintln!("error: {err:#}");
            // This image was exec'd by a handover whose model has just
            // turned out not to load — a GPU backend with no kernel for one
            // of its tensor types, a model too large for the machine, or
            // anything else only a real load can discover. Go back to the
            // model that *was* working rather than leaving the pid dead with
            // its port still bound.
            if let Some(fallback) = reexec::fallback_model() {
                eprintln!("falling back to '{fallback}'");
                // In the role the fallback was working in, when the handover
                // said — this image's own flag was chosen for the model that
                // just failed, and may be the one the fallback refuses.
                let role = reexec::fallback_role().unwrap_or(role_arg);
                match reexec::Handover::new(
                    config_arg,
                    listen_arg,
                    workspace_arg.unwrap_or_else(|| PathBuf::from(".")),
                    role,
                    fallback.to_string(),
                    reexec::inherited(),
                ) {
                    // `None` as the fallback of the fallback: one retry, so a
                    // pair of models that both fail can't loop forever.
                    Ok(handover) => eprintln!(
                        "error: {:#}",
                        handover.exec_refusing(fallback, role, None, model_arg.as_deref())
                    ),
                    Err(err) => eprintln!("error: {err:#}"),
                }
            }
            return ExitCode::FAILURE;
        }
    };

    let runtime = match tokio::runtime::Runtime::new() {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("error: failed to start async runtime: {err}");
            return ExitCode::FAILURE;
        }
    };

    match runtime.block_on(serve(prepared)) {
        Ok(()) => ExitCode::SUCCESS,
        // Through the logger: by now a daemon's stderr is `/dev/null`, and a
        // serving failure is exactly the line a log file exists to hold. On
        // the console it lands on stderr as before.
        Err(err) => {
            log::error!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

/// Everything [`serve`] needs, resolved synchronously in [`prepare`] —
/// config, model, and both listeners are all bound *before* daemonizing (see
/// [`prepare`]'s doc comment), so `serve` itself only ever converts already-
/// bound `std` listeners to their `tokio` counterparts and runs the request
/// loop.
struct Prepared {
    engine: Arc<Engine>,
    /// `[orangu-server].api_key` / `ORANGU_API_KEY`, resolved once — the
    /// bearer token `http::require_api_key` checks. `None` leaves the server
    /// open.
    api_key: Option<String>,
    /// The console's password (`ServerConfiguration::web_password`), and the
    /// names it answers to (`[web].allowed_hosts`).
    web_password: Option<String>,
    web_keycloak: Option<config::KeycloakConfiguration>,
    web_allowed_hosts: Vec<String>,
    /// The names the metrics listener answers to — see
    /// [`metrics_allowed_hosts`].
    metrics_allowed_hosts: Vec<String>,
    /// `[orangu-server].api_data`, for [`http::AppState::api_data`].
    api_data: PathBuf,
    /// The virtual models served beside this one, for
    /// [`http::AppState::virtual_models`].
    virtual_models: Vec<Arc<http::attach::Virtual>>,
    /// `[orangu-server].web_search`, for [`http::AppState::web_search`].
    web_search: String,
    /// `[orangu-server].code_execution`, for
    /// [`http::AppState::code_execution`].
    code_execution: String,
    /// `[orangu-server].tls_cert`/`tls_key`, resolved once. `None` serves
    /// plain HTTP.
    tls: Option<(PathBuf, PathBuf)>,
    /// Where to write the prefix-cache snapshot on the way out, and the model
    /// identity that snapshot is only valid for. `None` unless
    /// `ORANGU_PREFIX_CACHE_DIR` asked for it — carried here rather than
    /// re-derived at shutdown so the fingerprint that reads a snapshot back is
    /// provably the one that wrote it.
    prefix_cache_snapshot: Option<(PathBuf, String)>,
    /// The prefixes to prefill in the background once serving has started
    /// (`engine::warm_prefixes`) — `None` when `prefix_warmup` is off or
    /// this role generates nothing.
    warm_prefixes: Option<Vec<Vec<u32>>>,
    model_label: String,
    /// The quantization the resolved file is stored at
    /// ([`orangu::model_spec::quantization_for_file`]), for the startup
    /// banner's `MODEL:QUANT` line. `None` when `model_label` already carries
    /// a `:tag` of its own (the label was named that way), or when the file
    /// says nothing about its scheme.
    quantization: Option<String>,
    architecture: String,
    backend_label: String,
    /// The `.gguf` this server loaded — the first shard, for a multi-part
    /// model. The web UI's model manager marks this row as the loaded one,
    /// and refuses to delete it: the weights are mapped by the running
    /// engine, so removing the file would leave this process reading
    /// something that no longer has a name.
    model_path: PathBuf,
    /// `[orangu-server].models`, the directory the model manager lists,
    /// downloads into and deletes from.
    models_dir: PathBuf,
    /// `--config` as given, or `None` when the default search found it —
    /// see [`reexec::Handover`], which has to reproduce the same choice.
    config_path: Option<PathBuf>,
    /// `--host`/`--port`/`--web` as given, for the same reason `config_path`
    /// is kept: a handover has to come back up on the same addresses this run
    /// chose, not on the ones its config file names.
    listen_override: reexec::Listen,
    /// The role this process actually resolved to, flag or prompt.
    role: config::Role,
    /// `[web].reexec`: whether the web console may load a different model
    /// into this server.
    reexec: bool,
    /// `[web].delete`: whether the web console may delete models.
    delete: bool,
    /// `[web].download`: whether the web console may download models.
    download: bool,
    /// The model inside this executable, when that is what is being served
    /// — for the startup banner, and for naming this model to a handover
    /// that has to fall back to it (see [`bundle::EMBEDDED_SPEC`]). `None`
    /// both for an ordinary build and for a bundled one that was pointed at
    /// a model on disk instead.
    bundle: Option<&'static bundle::Bundle>,
    /// MCP profiles captured at startup for the web console's read-only view.
    mcp_servers: Vec<config::McpConfiguration>,
    /// The GPU kernel/tuning selection this device came up with, and its
    /// one-line form for the startup banner — see [`AppState::gpu_tuning`]
    /// and `VulkanBackend::tuning_report`. Both `None` only for
    /// `CpuBackend`: a GPU backend with no kernel selection to report
    /// carries `Backend::reduced_surface` here instead, so neither the
    /// banner nor `/props` goes silent on a device that is running a
    /// narrower path than the one every published number was taken on.
    /// Captured in [`prepare`], where the concrete backend is still in hand
    /// rather than a `dyn Backend`.
    gpu_tuning: Option<serde_json::Value>,
    gpu_tuning_summary: Option<String>,
    /// The backend, when it is the `wgpu` engine — see
    /// [`http::AppState::wgpu_backend`].
    wgpu_backend: Option<Arc<dyn Backend>>,
    /// Absolute, normalized root directory the server operates in — from
    /// `-w`/`--workspace`, else the current working directory. Resolved in
    /// [`prepare`], i.e. *before* `--daemon` detaches (daemonizing moves the
    /// process to `/`), so a relative value still means what it meant in the
    /// launching shell.
    workspace: PathBuf,
    api_listener: std::net::TcpListener,
    web_listener: Option<std::net::TcpListener>,
    /// Bound when `[prometheus].port` (or `--metrics`) names a
    /// non-zero port; `None` — the default — otherwise.
    metrics_listener: Option<std::net::TcpListener>,
    /// The banner's `Workers` row (see [`workers_banner`]); `None` when this
    /// server runs no worker listener.
    workers_banner: Option<String>,
}

/// Which model this process is about to serve, and where its bytes are.
///
/// The two cases differ in exactly one place — the file that gets mapped and
/// how far into it the model starts — so everything past [`prepare`] is
/// written against the result rather than against this.
enum ModelSource {
    /// A `.gguf` on disk: a path given on the command line, named by the
    /// config file, or picked at the prompt.
    File(PathBuf),
    /// The model inside this executable. See [`crate::bundle`].
    Embedded(&'static bundle::Bundle),
}

impl ModelSource {
    /// The file the weights are read out of — the model itself, or the
    /// executable carrying it. This is what the web console shows as the
    /// loaded model's path and refuses to delete; for a bundle that is this
    /// binary, which is both true and the right thing to refuse.
    fn path(&self) -> &Path {
        match self {
            ModelSource::File(path) => path,
            ModelSource::Embedded(bundle) => &bundle.exe,
        }
    }

    /// The model's header: metadata, tokenizer, and tensor directory.
    fn gguf(&self) -> Result<GgufFile> {
        match self {
            ModelSource::File(path) => GgufFile::open(path),
            ModelSource::Embedded(bundle) => {
                let offset = *bundle
                    .shard_offsets
                    .first()
                    .ok_or_else(|| anyhow!("the embedded model has no shards"))?;
                GgufFile::open_at(&bundle.exe, offset)
            }
        }
    }

    /// The mapped weights.
    fn load(&self) -> Result<LoadedModel> {
        match self {
            ModelSource::File(path) => LoadedModel::open(path),
            ModelSource::Embedded(bundle) => {
                LoadedModel::open_bundled(&bundle.exe, &bundle.shard_offsets)
            }
        }
    }
}

/// Merges `[orangu-server].text_lora` into the chat model's weights, before
/// any architecture is built over them.
fn apply_text_lora(
    loaded: &mut LoadedModel,
    models_dir: &Path,
    model: &Path,
    spec: &str,
) -> Result<()> {
    let started = std::time::Instant::now();
    let path = engine::text_lora::resolve(models_dir, spec)?;
    let lora = engine::text_lora::TextLora::open(&path, &loaded.config)
        .with_context(|| format!("text_lora {}", path.display()))?;
    let merged = lora
        .merge(
            loaded,
            Some(engine::text_lora::CacheKey {
                models_dir,
                model,
                lora: &path,
            }),
        )
        .with_context(|| format!("text_lora {}", path.display()))?;
    log::info!(
        "orangu-server: [text] LoRA {} ({} linears, {} in {:.1}s)",
        path.display(),
        merged.tensors,
        if merged.from_cache {
            "merge read from cache"
        } else {
            "merged"
        },
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Resolves a model spec — whatever was passed on the command line, or read
/// from `[orangu-server].model` — to the model it names.
///
/// [`bundle::EMBEDDED_SPEC`] is the one spec not resolved against the models
/// directory: it names the model already in this file. In a binary with no
/// bundle it isn't reserved at all and resolves like any other name, which
/// is the honest outcome — there is nothing embedded for it to mean.
///
/// The label handed back is the resolved group's own `MODEL` name, not the
/// spec as typed: an `NR` from `list`'s first column is a position in a
/// listing, and carrying it forward would make `orangu-server 84` call
/// itself `84` in the banner, on `/v1/models`, in every response's `model`
/// field, and in the web console's header. A spec naming nothing on disk
/// (a Hugging Face repo to fetch) keeps the spelling it was given.
fn resolve_model_spec(
    models_dir: &Path,
    spec: &str,
    bundled: Option<&'static bundle::Bundle>,
) -> Result<(ModelSource, String)> {
    if spec == bundle::EMBEDDED_SPEC
        && let Some(bundle) = bundled
    {
        return Ok((ModelSource::Embedded(bundle), bundle.model.clone()));
    }
    let (path, label) = orangu::model_spec::resolve_load_target(models_dir, spec)
        .with_context(|| format!("resolving model '{spec}'"))?;
    Ok((ModelSource::File(path), label))
}

/// [`resolve_model_spec`], except on a `[workers]` node with `download =
/// range` whose model is not on disk: there it is fetched in part
/// (`workers::fetch`), and the partial file is what runs.
fn resolve_worker_model(
    conf: &ServerConfiguration,
    spec: &str,
    bundled: Option<&'static bundle::Bundle>,
) -> Result<(ModelSource, String)> {
    if conf.workers.as_ref().is_some_and(|w| w.download_range)
        && orangu::model_spec::resolve_show_target(&conf.models, spec).is_err()
    {
        let reach = workers_reach(conf.workers.as_ref().expect("a [workers] section"))?;
        let partial = workers::fetch::open(&conf.models, spec, &reach)
            .with_context(|| format!("fetching '{spec}' in part ([workers].download = range)"))?;
        let path = partial.path().to_path_buf();
        workers::fetch::set(partial);
        return Ok((ModelSource::File(path), spec.to_string()));
    }
    resolve_model_spec(&conf.models, spec, bundled)
}

/// Redirects a **draft sidecar** named as the model to the model it drafts
/// for.
///
/// Two kinds reach here and neither is servable on its own: a `dflash`/DSpark
/// file, which has no token embeddings or output projection at all, and a
/// multi-token-prediction head (`MTP/mtp-*.gguf`), which is one decoder block
/// and no trunk. A `dflash` file turns up in `list`, and a head — a companion
/// `download` fetched beside a model, kept out of `list` like an mmproj — can
/// still be typed as a path; serving the paired model is the only thing
/// either request can sensibly mean, and it is what happens.
fn auto_pair_dflash_target(
    models_dir: &Path,
    source: ModelSource,
    label: String,
) -> Result<(ModelSource, String)> {
    let ModelSource::File(path) = &source else {
        return Ok((source, label));
    };
    let gguf = GgufFile::open(path)?;
    let kind = match metadata_string(&gguf, "general.architecture").as_deref() {
        Some("dflash") => "dflash draft",
        _ if is_mtp_head_file(path) => "multi-token-prediction",
        _ => return Ok((source, label)),
    };
    let repo = orangu::model_spec::hf_repo_for_path(path).ok_or_else(|| {
        anyhow!(
            "{kind} sidecar {} is not under a Hugging Face cache repo, so its paired target model cannot be resolved automatically",
            path.display()
        )
    })?;
    if let Ok(models) = orangu::model_spec::scan_models_dir(models_dir) {
        let groups = orangu::model_spec::group_models(&models);
        if let Some(target) = groups.iter().find_map(|group| {
            (group.hf_repo.as_deref() == Some(repo.as_str()) && group.representative_path != *path)
                .then_some(group.representative_path.clone())
        }) {
            return Ok((ModelSource::File(target), repo));
        }
    }
    let target = orangu::model_download::download_model(models_dir, &repo).with_context(|| {
        format!(
            "selected {kind} sidecar {}, but failed to fetch its paired target model from {repo}",
            path.display()
        )
    })?;
    Ok((ModelSource::File(target), repo))
}

/// Resolves the config and model, builds the engine, and binds both
/// listeners — all synchronously (no tokio runtime yet) and, when
/// `--daemon` is set, all *before* [`daemon::ready`] detaches from the
/// terminal (the fork itself came first, in `main`). Mirrors
/// `orangu-coordinator --daemon`'s own reasoning: a bad config, an
/// unresolvable model, or a "address already in use" bind error needs to
/// reach the invoking terminal, not vanish into a detached daemon with its
/// stdout/stderr redirected to `/dev/null`.
fn prepare(args: Args) -> Result<Prepared> {
    let cli_role = args.role();
    let config_path = args.config.clone();
    // Read before `args` is consumed below; applied at `select_backend`,
    // where the device list it names actually exists.
    let device_flag = args.device.clone();
    let split_flag = args.device_split.clone();
    let threads_flag = args.threads.clone();
    let daemon = args.daemon;
    let conf = load_config(args.config, cli_role, args.daemon)?;
    // The logger, as soon as there is a config to say where it goes and
    // before anything worth logging happens. A `--daemon` with the console
    // as its log has nowhere to write — detached, its stdout is `/dev/null`
    // — and logs nothing at all; a file is written exactly as an attached
    // run would write it, which is what a daemon with a log file is for. An
    // unwritable `log_path` fails here, on the terminal, like every other
    // config error.
    let console = if args.daemon {
        orangu::logging::Console::Nothing
    } else {
        orangu::logging::Console::Everything
    };
    orangu::logging::install(&conf.log, console, "orangu_server")?;
    let mut role = conf.role;
    let reasoning_effort = conf.reasoning_effort.clone();
    let workspace = resolve_workspace(args.workspace.clone())?;
    let bundled = bundle::embedded();

    let (source, model_label) = if args.daemon {
        // The positional argument first, then `[orangu-server].model`: a
        // spec that was typed is not a spec to ignore, and a bundled
        // `--daemon` start with neither would otherwise have no way to be
        // pointed at a different model at all.
        match (args.model.clone().or_else(|| conf.model.clone()), bundled) {
            (Some(spec), _) => resolve_worker_model(&conf, &spec, bundled)?,
            // A bundle answers the question `--daemon` otherwise has no way
            // to answer: which model, with no terminal to ask on and no
            // config file required to have been written.
            (None, Some(bundle)) => (ModelSource::Embedded(bundle), bundle.model.clone()),
            (None, None) => bail!(
                "--daemon requires [{}].model to be set in the config file (see --init); \
                 there is no attached terminal to prompt on",
                config::SERVER_SECTION
            ),
        }
    } else {
        match args.model {
            Some(spec) => resolve_worker_model(&conf, &spec, bundled)?,
            // A bundled binary serves what it carries. There is nothing to
            // choose between — that is what was downloaded — so nothing is
            // asked, which is what lets a bundle start on a double-click.
            // Naming a model on the command line still overrides it, above.
            None if bundled.is_some() => {
                let bundle = bundled.expect("checked in the guard");
                (ModelSource::Embedded(bundle), bundle.model.clone())
            }
            None => {
                let selected =
                    select_model_interactively(&conf.models, conf.model.as_deref(), cli_role)?;
                // Only when no `--all`/`--code`/`--review`/`--explorer`/
                // `--embedding`/`--image` flag was given — an explicit flag
                // already settled `role`, and shouldn't be second-guessed
                // by a prompt — and only for a language model: a picture
                // generator's role is `image`, decided by the file rather
                // than asked (`Role::fixed_by_model`), which the check on
                // the header further down settles for every way of naming
                // a model at once. `conf.slots` was already resolved
                // against `Role::default()` by `load_config` above (role
                // isn't known interactively until now), so a role picked
                // here that has a different `default_slots()` than `all`'s
                // won't retroactively change `slots` unless `slots` is
                // also set explicitly in the config — the same scoping
                // `--code`/`--review`/etc. already have when combined with
                // an interactively-prompted model.
                if cli_role.is_none() && !selected.generator {
                    // Pre-selected from `[orangu-server].role` when the
                    // config names one, so a configuration that already says
                    // how this server is meant to run is one Enter away
                    // rather than something to retype. An explicit CLI flag
                    // never reaches here at all.
                    // Pre-selected as the ghost alone, matching the model
                    // prompt just above it — no `[review]` after the label
                    // as well, which would print the same value twice.
                    let default = conf.role_key.unwrap_or_default();
                    role = init::prompt_role("Role: ", default)?;
                    init::echo_answer("Role: ", role.label());
                }
                (ModelSource::File(selected.path), selected.label)
            }
        }
    };

    // A bundled server comes up in the role its bundle was built with,
    // unless this run says otherwise — an explicit flag (handled by
    // `load_config`, which never reaches here), or the config file's own
    // `role` key, which a bundle-only start has as `Some(bundle.role)`
    // anyway (`config::bundled_configuration`). A config file that names a
    // role therefore still wins over the bundle, which is the right way
    // round: one was written for this machine, the other was baked in
    // wherever the bundle was made.
    if let ModelSource::Embedded(bundle) = &source
        && cli_role.is_none()
    {
        role = conf.role_key.unwrap_or(bundle.role);
    }
    let (source, model_label) = auto_pair_dflash_target(&conf.models, source, model_label)?;
    let path = source.path().to_path_buf();

    let gguf = source.gguf()?;
    // What the virtual models read is checked before the weights are: a path
    // or a query that is wrong stops the start in seconds.
    let virtual_models = virtual_models::load(&conf, &path, &model_label, &gguf)?;
    let quantization = match &source {
        // Recorded when the bundle was made, from the file it was made from
        // — the executable it now lives in says nothing about quantization,
        // and there is no file name left to read one off.
        ModelSource::Embedded(bundle) => bundle.quantization.clone(),
        // Only when the label doesn't already name a tag itself (`-m
        // user/model:Q4_K_M`), so the banner never reads `...:Q4_K_M:Q4_K_M`.
        ModelSource::File(path) => (!label_carries_tag(&model_label))
            .then(|| orangu::model_spec::quantization_for_file(path, &gguf))
            .flatten(),
    };
    // A `qwen_image` file is a diffusion transformer, not a language model:
    // the *served* `ModelForward` and tokenizer are its **text encoder**, a
    // `qwen2vl` GGUF found beside it, and the file itself is loaded further
    // down into `engine::image::Pipeline`. Everything between here and there
    // — backend selection, placement, the footprint report — runs on the
    // encoder, which is the part of the pipeline that is a language model.
    // See `engine::image` for the whole shape.
    // A file without metadata (Qwen-Image 2.1's) is named by its tensors.
    let architecture_key = orangu::model_spec::architecture_of(&gguf);
    role = fix_role_for_model(
        role,
        cli_role,
        daemon.then_some(conf.role_key).flatten(),
        &model_label,
        architecture_key.as_deref(),
    )?;
    if role.fixed_by_model() && cli_role.is_none() && !daemon {
        // The prompt this run would otherwise have answered, in its shape,
        // so the transcript still says which role the server came up in.
        println!("Role: {}", role.label());
    }
    // A `qwen3tts` or speech-to-text file is no language model: nothing
    // below — the language model's placement, probes, KV pool and warm-up —
    // applies to it. See `prepare_audio`.
    if architecture_key.as_deref().is_some_and(|arch| {
        orangu::model_spec::is_audio_architecture(arch)
            || engine::speech::is_speech_architecture(arch)
    }) {
        return prepare_audio(AudioStart {
            listen: &args.listen,
            daemon,
            threads_flag: threads_flag.as_deref(),
            conf,
            source,
            path,
            model_label,
            quantization,
            config_path,
            role,
            reasoning_effort,
            workspace,
        });
    }
    // The speech and text-to-speech models are read on threads of their
    // own while the language model's devices are set up, and joined before
    // the first timed probe, which they would otherwise share the cores
    // with.
    let speech_load = spawn_load("orangu-speech-load", {
        let conf = conf.clone();
        move || load_speech(&conf)
    })?;
    let tts_load = spawn_load("orangu-tts-load", {
        let conf = conf.clone();
        move || load_tts(&conf)
    })?;
    let image_variant = architecture_key
        .as_deref()
        .and_then(engine::image::Variant::from_architecture);
    let image_companions = match image_variant {
        Some(variant) => {
            let arch = variant.architecture();
            if let ModelSource::Embedded(_) = &source {
                bail!(
                    "a {arch} model cannot be bundled: it needs its text encoder and VAE \
                     beside it, and a bundle carries one file"
                );
            }
            let companions = engine::image::Companions::locate(
                &conf.models,
                variant,
                conf.text_encoder.as_deref(),
                conf.vae.as_deref(),
                conf.vision.as_deref(),
            )?;
            log::info!(
                "orangu-server: {arch} text encoder {}",
                companions.text_encoder.display()
            );
            log::info!(
                "orangu-server: {arch} VAE {} ({})",
                companions.vae.display(),
                conf.vae_precision.label()
            );
            if variant == engine::image::Variant::QwenImage21 {
                match &companions.vision {
                    Some(path) => log::info!(
                        "orangu-server: {arch} vision {} — an attached picture is edited",
                        path.display()
                    ),
                    None => log::info!(
                        "orangu-server: {arch} has no vision projector — an attached picture is \
                         drawn over, not edited; `orangu-server download {}:{}` fetches one",
                        orangu::model_download::QWEN_IMAGE_21_TEXT_ENCODER_REPO,
                        orangu::model_download::QWEN_IMAGE_21_VISION_FILE,
                    ),
                }
            }
            Some(companions)
        }
        None => None,
    };
    // An `ltxv` file is a video diffusion transformer: like a picture model
    // it is served through its text encoder (LTX's Gemma 4, a `gemma4`
    // GGUF), with the transformer, the VAEs and the upscaler loaded into
    // `engine::video::Pipeline` further down.
    let video_companions = if architecture_key
        .as_deref()
        .is_some_and(orangu::model_spec::is_video_architecture)
    {
        if let ModelSource::Embedded(_) = &source {
            bail!(
                "an ltxv model cannot be bundled: it needs its text encoder and VAEs beside \
                 it, and a bundle carries one file"
            );
        }
        let companions = engine::video::Companions::locate(
            &conf.models,
            conf.text_encoder.as_deref(),
            conf.vae.as_deref(),
            conf.audio_vae.as_deref(),
            conf.upscaler.as_deref(),
        )?;
        log::info!(
            "orangu-server: ltxv text encoder {}",
            companions.text_encoder.display()
        );
        log::info!(
            "orangu-server: ltxv video VAE {} ({})",
            companions.vae.display(),
            conf.vae_precision.label()
        );
        match &companions.audio_vae {
            Some(path) => log::info!("orangu-server: ltxv audio VAE {}", path.display()),
            None => log::info!(
                "orangu-server: ltxv has no audio VAE — clips are silent; `orangu-server \
                 download {}:{}` fetches it",
                orangu::model_download::LTX_COMPANION_REPO,
                orangu::model_download::LTX_AUDIO_VAE_FILE,
            ),
        }
        match &companions.upscaler {
            Some(path) => log::info!("orangu-server: ltxv latent upscaler {}", path.display()),
            None => log::info!(
                "orangu-server: ltxv has no latent upscaler — clips are drawn in one stage at \
                 their full size; `orangu-server download {}:{}` fetches it",
                orangu::model_download::LTX_COMPANION_REPO,
                orangu::model_download::LTX_UPSCALER_FILE,
            ),
        }
        Some(companions)
    } else {
        None
    };
    // What the language-model engine loads: the text encoder for a picture
    // or video model, the model itself otherwise.
    let encoder_path = image_companions
        .as_ref()
        .map(|c| c.text_encoder.clone())
        .or_else(|| video_companions.as_ref().map(|c| c.text_encoder.clone()));
    let weights_source = match (&source, &encoder_path) {
        (_, Some(encoder)) => ModelSource::File(encoder.clone()),
        (ModelSource::Embedded(bundle), None) => ModelSource::Embedded(bundle),
        (ModelSource::File(path), None) => ModelSource::File(path.clone()),
    };
    let weights_gguf = match &encoder_path {
        Some(_) => weights_source.gguf()?,
        None => gguf,
    };
    let tokenizer = Arc::new(Tokenizer::from_gguf(&weights_gguf).context("building tokenizer")?);
    let chat_template_source = metadata_string(&weights_gguf, "tokenizer.chat_template");

    // Before the weights are mapped, so the compile step's child process
    // does not run alongside this one holding several gigabytes. It is a
    // no-op without an NPU, without a companion projector, or once the cache
    // is warm — which is every start after the first.
    // Returns at once: compiling a block takes seconds and a model has
    // dozens, so the whole of it happens on its own thread and the device
    // joins in when it is ready. See `npu_tool::prepare_in_background`.
    // **Probed before preparation starts**, not where it is printed.
    // `prepare_in_background` opens the vendor driver on its own thread, and
    // `detect_npu` opens it too; asking both to `dlopen` and initialise a
    // context at once is a race with a C library that has one global of
    // everything. Detecting here keeps it to the main thread before any of
    // that begins, and the line is held until the device report.
    // A node in a `[workers]` tree runs only the layers its plan gives it,
    // and which those are is not known until it has planned — or a parent
    // has assigned it some. So nothing here may run, read or place the
    // whole model: the probes that time a decode step, the host preload,
    // the NPU's precompile of every block, the automatic split of an
    // oversized model between device and host, and the prefix warm-up are
    // all skipped. Weights are read, and uploaded
    // to a device, on first use; what a node never runs it never holds.
    // The kernel choices are the exception: one kept in the probe cache is
    // taken as it is, and one that is not is timed, which reads the model
    // once — a node that plans layers away lets go of them after. Not for
    // a model fetched in ranges, where reading it is a download.
    let partial = conf.workers.is_some();
    let ranged = conf.workers.as_ref().is_some_and(|w| w.download_range);
    // A video model's text encoder reads one prompt a clip, so the NPU has
    // nothing to win there; and whether it is used at all was decided by a
    // race against whatever else had the cores at startup, while every
    // hidden state of the encoder conditions the clip and the NPU's
    // reduced-precision blocks are not exact.
    let npu_precompile = conf.npu_precompile && !partial && video_companions.is_none();
    let npu_line = npu_inventory(if npu_precompile {
        "— preparing feed-forward blocks"
    } else if video_companions.is_some() {
        "— not used (a video model: the encoder runs once a clip)"
    } else {
        "— not used (npu_precompile = off)"
    });
    // Told before it prepares, because the slot count decides whether the
    // decode width is worth compiling at all — see `npu_tool::decode_enabled`.
    npu_tool::set_slots(conf.slots);
    npu_tool::prepare_in_background(
        weights_source.path(),
        npu_precompile,
        (conf.npu_cache_gb * (1u64 << 30) as f64) as u64,
    );

    // Before anything parallel runs — the loader itself reaches for rayon,
    // and `build_global` can only be called once.
    let threads = configure_cpu_threads(threads_flag.as_deref(), conf.threads)?;
    engine::prefill_backend::set(conf.prefill_backend);
    engine::image::transformer21::set_weights(conf.image_weights);
    engine::image::stepcache::set(conf.image_cache);
    engine::image::set_reference_cap(conf.image_reference);
    // Before the model is opened, because the loader is the first thing that
    // can read a weight through an explicit route.
    engine::expert_read::set_read_size(conf.read_size);
    let mut loaded = weights_source.load().context("loading model weights")?;
    if let Some(spec) = &conf.text_lora {
        apply_text_lora(&mut loaded, &conf.models, weights_source.path(), spec)?;
    }
    // Before the first device comes up, because bringing one up compiles the
    // attention shaders against whichever storage this names — the choice
    // cannot be revisited afterwards without rebuilding them.
    engine::backend::vulkan::set_kv_cache_preference(conf.kv_cache);
    engine::backend::vulkan::set_kv_values_preference(conf.kv_cache_values);
    engine::backend::vulkan::set_kv_row_shape(loaded.config.n_head_kv, loaded.config.head_dim);
    // Same reason, and the same window: `mlp_unroll` decides which decode
    // kernels get *built*. Unset leaves the choice to the startup
    // cross-check against the CPU.
    engine::backend::vulkan::set_mlp_unroll_override(conf.mlp_unroll);
    let (mut backend, mut backend_label): (Arc<dyn Backend>, String) = select_backend(
        conf.backend,
        &requested_device(device_flag.as_deref(), &conf.device),
    )?;
    // A video model's encoder reads the prompt once a clip, and the
    // transformer, which runs every step, is on the CPU and needs the
    // memory: under `backend = auto` the encoder stays on the CPU too, rather
    // than taking a share of RAM an integrated device would hold it in.
    if video_companions.is_some()
        && matches!(conf.backend, config::BackendPreference::Auto)
        && backend.as_wgpu().is_some()
    {
        backend = Arc::new(engine::backend::CpuBackend);
        backend_label = "CPU (a video model: the encoder runs once a clip)".to_string();
    }
    // A picture pipeline under `backend = auto` is committed to a GPU only
    // when the GPU actually beats the CPU at prefill-shaped work — measured
    // on one of the transformer's own linears, now, before the encoder is
    // uploaded. An explicit `backend =` is honoured as given. See
    // `engine::image::calibrate` for the board that made this necessary.
    let mut transformer_opened = None;
    let mut image_rate = None;
    if image_companions.is_some() {
        let transformer =
            LoadedModel::open(&path).context("loading the picture model's weights")?;
        // The device half only under `auto` with a device in hand; the CPU
        // half always, since it also seeds the wait estimate.
        let candidate = match conf.backend {
            config::BackendPreference::Auto => backend.as_wgpu().map(|w| w as &dyn Backend),
            _ => None,
        };
        let cal = engine::image::calibrate(&transformer, candidate)?;
        match cal.device {
            Some(device) => {
                let verdict = if cal.cpu_wins() {
                    "the CPU: the whole pipeline runs there"
                } else {
                    "the device"
                };
                log::info!(
                    "orangu-server: [image] calibration {}x{} x {} tokens: device {:.0} ms, cpu {:.0} ms — {verdict}",
                    cal.in_dim,
                    cal.out_dim,
                    cal.n_tokens,
                    device.as_secs_f64() * 1e3,
                    cal.cpu.as_secs_f64() * 1e3,
                );
                if cal.cpu_wins() {
                    backend = Arc::new(engine::backend::CpuBackend);
                    backend_label =
                        "CPU (calibrated: faster than the device for pictures)".to_string();
                }
            }
            None => log::info!(
                "orangu-server: [image] calibration {}x{} x {} tokens: cpu {:.0} ms",
                cal.in_dim,
                cal.out_dim,
                cal.n_tokens,
                cal.cpu.as_secs_f64() * 1e3,
            ),
        }
        image_rate = Some(engine::image::RateModel::from_calibration(
            cal.token_passes_per_second(),
        ));
        transformer_opened = Some(transformer);
    }
    // Before any prompt is prefilled: the chunker's sizer aims at a driver
    // timeout, and on a backend that has none it reads the clock as a
    // per-token rate that a streamed model does not have.
    engine::generate::set_chunk_policy(
        backend.has_submission_timeout(),
        engine::arch::prefill_in_full_width(&loaded),
    );
    // A `PTQ1_0` file is served to a Vulkan device as `PQ2_0`: the same
    // trits in the layout its kernel reads 1.3× faster, for 21% more
    // bytes. Decided here, with the backend final and before anything
    // reads the tensor table, so the footprint, the placement and the
    // banner all describe what the device will hold.
    let repack = backend.as_wgpu().is_some()
        && engine::env::flag_on_unless_disabled("ORANGU_TERNARY_REPACK")
        && loaded.has_ternary_ptq1_0();
    engine::loader::ternary_repack::set(repack);
    if repack {
        eprintln!(
            "orangu-server: [vulkan] PTQ1_0 weights repacked as PQ2_0 for the device (lossless, 21% more bytes; ORANGU_TERNARY_REPACK=0 keeps the file's format)"
        );
    }
    // The split decision needs only the *weight* side of the footprint,
    // which is readable straight from the loaded tensor table — the KV side
    // needs a built model, and the model cannot be built until placement is
    // decided, since building it is what stamps each tensor's device.
    let (weights_device_bytes, _) =
        engine::backend::device_resident_split(loaded.resident_tensor_sizes());
    let per_layer_bytes =
        engine::footprint::DeviceFootprint::weights_per_layer(&loaded, loaded.config.n_layer);
    // What device 0 is charged with no matter how the layers are placed:
    // `LoadedModel::device_for_tensor` pins the embeddings, the output norm
    // and `lm_head` there. On a large-vocabulary model at `BF16` that alone
    // is gigabytes, and if it exceeds the head device nothing a placement can
    // do will make the model fit a GPU.
    let non_layer_bytes = weights_device_bytes.saturating_sub(per_layer_bytes.iter().sum::<u64>());
    // **The last rung of the ladder: dGPU, then iGPU, then the CPU.** The
    // embeddings, the output norm and `lm_head` are pinned to device 0 by
    // `LoadedModel::device_for_tensor` whatever the placement, so if they
    // alone exceed device 0 no split rescues the model — the GPU path will
    // over-commit the card and run out of memory mid-request. Run it on the
    // host instead, which is bounded by RAM and the page cache rather than by
    // a card.
    //
    // Checked here, before the split, because afterwards the backend is a
    // `MultiDeviceBackend` and `as_wgpu` is `None` by design — there is no
    // head device left to ask.
    //
    // Loud rather than silent, and only where the device choice was
    // automatic: an explicit `--device`/`device` is a decision to respect.
    // A tensor larger than the device's maximum buffer size cannot be
    // uploaded at all — not "slowly", not "paged", not at all: `wgpu` fails
    // `create_buffer` validation and the request panics. Bigger than any
    // capacity question, because no split and no eviction changes it.
    let oversized_tensor = backend.as_wgpu().and_then(|wgpu| {
        let limit = wgpu.max_buffer_size();
        loaded
            .resident_tensor_sizes()
            .filter(|&(name, bytes)| {
                let (device_bytes, _) =
                    engine::backend::device_resident_split(std::iter::once((name, bytes)));
                device_bytes > limit
            })
            .map(|(name, bytes)| (name.to_string(), bytes))
            .max_by_key(|&(_, bytes)| bytes)
            .map(|(name, bytes)| (name, bytes, limit))
    });
    if let Some((name, bytes, limit)) = &oversized_tensor {
        log::warn!(
            "orangu-server: tensor `{name}` is {} and this device will not create a buffer \
             larger than {} — no placement changes that, so the model runs on the CPU.",
            orangu::format::format_bytes(*bytes),
            orangu::format::format_bytes(*limit),
        );
    }

    let head_cannot_hold_pinned = backend
        .as_wgpu()
        .and_then(|wgpu| {
            wgpu.device_in_use()
                .vram_total_bytes
                .map(|total| (wgpu.device_in_use().name.clone(), total))
        })
        .filter(|(_, total)| non_layer_bytes > *total)
        .filter(|_| {
            matches!(
                requested_device(device_flag.as_deref(), &conf.device),
                engine::backend::device::DeviceRequest::Auto
            )
        });
    let (backend, backend_label) = match head_cannot_hold_pinned {
        _ if oversized_tensor.is_some() => {
            let cpu: Arc<dyn Backend> = Arc::new(engine::backend::CpuBackend);
            let label = if is_x86_feature_detected() {
                "CPU/AVX2"
            } else {
                "CPU"
            };
            (cpu, label.to_string())
        }
        Some((name, total)) => {
            log::warn!(
                "orangu-server: {name} has {total_h} and this model pins {pinned} of embeddings \
                 and output weights to it before a single layer is placed — no split can make \
                 that fit, so the model runs on the CPU. Choose a device explicitly with \
                 `--device` to override.",
                total_h = orangu::format::format_bytes(total),
                pinned = orangu::format::format_bytes(non_layer_bytes),
            );
            let cpu: Arc<dyn Backend> = Arc::new(engine::backend::CpuBackend);
            let label = if is_x86_feature_detected() {
                "CPU/AVX2"
            } else {
                "CPU"
            };
            (cpu, label.to_string())
        }
        None => (backend, backend_label),
    };

    // **Every model has to run, even slowly.** When nothing was asked for and
    // the weights will not fit the selected device, fill the devices in their
    // ranked order — discrete first, then integrated — and run the remainder
    // on the CPU, rather than loading a model this device cannot serve.
    //
    // Escalating here rather than refusing later is the difference between a
    // slow server and no server. The alternative was measured: a 57.18 GiB
    // model on a 4.00 GiB card uploaded weights into an arena that never
    // evicts until `radv` could not allocate for a command submission, lost
    // the device, and exited 75 — which a supervisor restarts into the same
    // wall on the next request.
    //
    // Only when the caller expressed no preference. An explicit
    // `device_split` — including `off` — is a decision, and this must not
    // quietly overrule it.
    let requested = requested_split(split_flag.as_deref(), &conf.device_split)?;
    // A requested context (`--context`, `ORANGU_CONTEXT`, `[orangu-server]
    // .context`): the KV cache it needs, in the device's own width, is
    // taken out of the head card's budget before the layers are placed —
    // so a model that fits the card with no room for that context has
    // layers moved to the host until there is. The reserve beside it is
    // the prefill's transient scratch, the same the pool keeps clear.
    // How wide this file's prefill chunks may be — asked here because the
    // KV estimate just below and the sliding-window ring are both sized
    // from it. See `generate::CHUNK_CEILING`.
    if let Some(width) = engine::arch::prefill_chunk_tokens_for(&loaded) {
        engine::generate::set_chunk_ceiling(width);
    }
    let context_kv_bytes = requested_context(args.context, conf.context).and_then(|context| {
        let wgpu = backend.as_wgpu()?;
        let per_token = engine::kv_pool::device_bytes_for(
            engine::arch::kv_elements_per_token(&loaded),
            wgpu.kv_storage(),
        );
        let fixed = engine::kv_pool::device_bytes_for(
            engine::arch::kv_fixed_elements(&loaded, context),
            wgpu.kv_storage(),
        );
        Some((context, per_token * context as u64 + fixed))
    });
    let fits_weights_beside = |kv: u64| -> bool {
        let Some(wgpu) = backend.as_wgpu() else {
            return true;
        };
        let (budget, _) = wgpu
            .device_local_budget()
            .or_else(|| {
                wgpu.device_in_use()
                    .vram_total_bytes
                    .map(|t| (t * 9 / 10, 0))
            })
            .unwrap_or((u64::MAX, 0));
        weights_device_bytes + kv <= budget
    };
    let fits_context = |kv: u64| fits_weights_beside(kv + kv_pool_scratch_reserve_bytes());
    // A requested context that does not fit beside the weights is served at
    // the largest tier below it that does, with every layer still on the
    // card, rather than moving layers to the host for room — see
    // `context_tiers_below`. `ORANGU_CONTEXT_TIERS=0` keeps the context and
    // moves the layers.
    let context_kv_bytes = match context_kv_bytes {
        Some((context, kv))
            if !fits_context(kv)
                && engine::env::flag_on_unless_disabled("ORANGU_CONTEXT_TIERS") =>
        {
            let kv_at = |tokens: usize| {
                let wgpu = backend.as_wgpu()?;
                Some(
                    engine::kv_pool::device_bytes_for(
                        engine::arch::kv_elements_per_token(&loaded),
                        wgpu.kv_storage(),
                    ) * tokens as u64
                        + engine::kv_pool::device_bytes_for(
                            engine::arch::kv_fixed_elements(&loaded, tokens),
                            wgpu.kv_storage(),
                        ),
                )
            };
            match context_tiers_below(context).find_map(|tier| {
                kv_at(tier)
                    .filter(|&kv| fits_context(kv))
                    .map(|kv| (tier, kv))
            }) {
                Some((tier, tier_kv)) => {
                    log::warn!(
                        "orangu-server: [kv] a context of {context} tokens needs {} of KV cache \
                         beside the weights, more than the selected device has — serving a \
                         {tier}-token context tier with every layer on the device \
                         (`ORANGU_CONTEXT_TIERS=0` keeps the context and moves layers to the host)",
                        orangu::format::format_bytes(kv)
                    );
                    engine::generate::set_context_tier(Some((context, tier)));
                    Some((tier, tier_kv))
                }
                // Not even the least usable context fits beside every layer:
                // layers move to the host, but only until that context fits,
                // not the one asked for, whose cache could take most of the
                // model off the card.
                None => match kv_at(MIN_USABLE_CONTEXT) {
                    Some(least) if MIN_USABLE_CONTEXT < context => {
                        log::warn!(
                            "orangu-server: [kv] a context of {context} tokens needs {} of KV \
                             cache, and not even {MIN_USABLE_CONTEXT} tokens fit beside the \
                             weights — serving a {MIN_USABLE_CONTEXT}-token context tier, with \
                             layers moved to the host until it fits",
                            orangu::format::format_bytes(kv)
                        );
                        engine::generate::set_context_tier(Some((context, MIN_USABLE_CONTEXT)));
                        Some((MIN_USABLE_CONTEXT, least))
                    }
                    _ => Some((context, kv)),
                },
            }
        }
        other => other,
    };
    // A picture model's transformer runs every step and its text encoder
    // once a picture, so where both want the selected device the
    // transformer is served first: the encoder is split as though the
    // transformer's weights and its working regions were already on it,
    // and plans against the rest. `None` when the pictures run on the CPU
    // (no device in hand).
    let transformer_reserve_bytes: Option<u64> = transformer_opened
        .as_ref()
        .filter(|_| backend.as_wgpu().is_some())
        .map(|t| {
            engine::backend::device_resident_split(t.resident_tensor_sizes()).0
                + engine::image::transformer21::STREAM_MARGIN_BYTES
        });
    // With no context asked for, the least a model has to leave room for. A
    // model that fills the card would otherwise load, and refuse every prompt.
    let usable_context_kv = backend.as_wgpu().map(|wgpu| {
        let context = MIN_USABLE_CONTEXT.min(loaded.config.n_ctx_train.max(1));
        let per_token = engine::kv_pool::device_bytes_for(
            engine::arch::kv_elements_per_token(&loaded),
            wgpu.kv_storage(),
        );
        let fixed = engine::kv_pool::device_bytes_for(
            engine::arch::kv_fixed_elements(&loaded, context),
            wgpu.kv_storage(),
        );
        (context, per_token * context as u64 + fixed)
    });
    let mut escalated_for_context = false;
    let fits_whole_model = !overflows_selected_device(
        backend.as_ref(),
        weights_device_bytes + transformer_reserve_bytes.unwrap_or(0),
    ) && context_kv_bytes.is_none_or(|(_, kv)| fits_context(kv))
        && usable_context_kv.is_none_or(|(_, kv)| fits_weights_beside(kv));
    let split_mode = if partial && requested.is_off() && fits_whole_model {
        // Whether this node's share fits its device is the plan's question
        // (`workers::plan`), not the whole model's. A model the device cannot
        // hold whole still moves layers to the host below: the plan only
        // warns about a share over budget, and a node with no worker to take
        // the rest would otherwise put every layer on the card and have no
        // room left for a single token.
        requested
    } else if requested.is_off()
        && split_flag.is_none()
        && conf.device_split.is_off()
        && overflows_selected_device(
            backend.as_ref(),
            weights_device_bytes + transformer_reserve_bytes.unwrap_or(0),
        )
    {
        log::warn!(
            "orangu-server: the weights are larger than the selected device — spreading \
             them across every device in order and running the remainder on the CPU \
             (`device_split = cpu`). Set `device_split` explicitly to choose differently."
        );
        SplitMode::Cpu
    } else if requested.is_off()
        && let Some((context, kv)) = context_kv_bytes
        && !fits_context(kv)
    {
        log::warn!(
            "orangu-server: the weights leave no room on the selected device for a context of \
             {context} tokens ({} of KV cache) — moving layers to the host until there is \
             (`device_split = cpu`)",
            orangu::format::format_bytes(kv)
        );
        SplitMode::Cpu
    } else if requested.is_off()
        && split_flag.is_none()
        && conf.device_split.is_off()
        && context_kv_bytes.is_none()
        && let Some((context, kv)) = usable_context_kv
        && !fits_weights_beside(kv)
    {
        log::warn!(
            "orangu-server: the weights leave no room on the selected device for even {context} \
             tokens of context ({} of KV cache), so no prompt could be served — moving layers \
             to the host until there is (`device_split = cpu`)",
            orangu::format::format_bytes(kv)
        );
        escalated_for_context = true;
        SplitMode::Cpu
    } else {
        requested
    };
    // A picture model's text encoder reads one prompt a picture, at a width
    // where a slow device — an integrated GPU, typically — can lose to the
    // cores outright. Under `device_split = cpu` each device is timed on one
    // of the encoder's own linears first, and one slower than the CPU gets
    // no layers: they run on the host instead. A separate mapping of the
    // file, so the model's own tensors are not stamped by the probe.
    let encoder_probe = match (&image_companions, image_variant) {
        (Some(companions), Some(variant)) => LoadedModel::open(&companions.text_encoder)
            .ok()
            .map(|weights| (weights, variant.encoder_tokens())),
        _ => None,
    };
    let encoder_worth_layers = encoder_probe.as_ref().map(|(weights, n_tokens)| {
        move |name: &str, device: &dyn Backend| -> bool {
            let Some((on_device, on_cpu)) =
                engine::image::time_encoder_linear(weights, device, *n_tokens)
            else {
                return true;
            };
            let worth = on_device < on_cpu;
            log::info!(
                "orangu-server: [image] text encoder linear x {n_tokens} tokens: {name} {:.1} ms, \
                 cpu {:.1} ms — {}",
                on_device.as_secs_f64() * 1e3,
                on_cpu.as_secs_f64() * 1e3,
                if worth {
                    "layers may go there"
                } else {
                    "no layers there, the CPU takes them"
                }
            );
            worth
        }
    });
    // A language model's layers face the same question under the same
    // mode: a device sharing the host's memory, or a slow one, can lose to
    // the cores at the width a decode runs at, and then its layers only add
    // a boundary to every token. Timed on the model's own largest layer
    // linear, from a separate mapping as above.
    let layer_probe = (encoder_probe.is_none() && matches!(split_mode, SplitMode::Cpu))
        .then(|| weights_source.load().ok())
        .flatten()
        .and_then(|weights| {
            let name = largest_layer_linear(&weights)?;
            let w = weights.matrix(&name).ok()?;
            Some((weights, name, w))
        });
    let layer_worth_layers = layer_probe.as_ref().map(|(_, tensor, w)| {
        move |name: &str, device: &dyn Backend| -> bool {
            let (on_device, on_cpu) = time_linear_best(w, device, 1);
            let worth = on_device < on_cpu;
            log::info!(
                "orangu-server: [split] {tensor} x 1 token: {name} {:.2} ms, cpu {:.2} ms — {}",
                on_device.as_secs_f64() * 1e3,
                on_cpu.as_secs_f64() * 1e3,
                if worth {
                    "layers may go there"
                } else {
                    "no layers there, the CPU takes them"
                }
            );
            worth
        }
    });
    let worth_layers: Option<&WorthLayers<'_>> = encoder_worth_layers
        .as_ref()
        .map(|f| f as &WorthLayers<'_>)
        .or(layer_worth_layers.as_ref().map(|f| f as &WorthLayers<'_>));
    let (backend, backend_label, split) = apply_device_split(
        backend,
        backend_label,
        &split_mode,
        &per_layer_bytes,
        weights_device_bytes,
        loaded.host_read_table_bytes(),
        head_reserve(
            context_kv_bytes
                .or(usable_context_kv.filter(|_| escalated_for_context))
                .map(|(_, kv)| kv + kv_pool_scratch_reserve_bytes()),
            transformer_reserve_bytes,
        ),
        worth_layers,
    )?;
    // A model with layers on the host is never prefilled narrower than the
    // width at which those layers stream to the card — see `CHUNK_FLOOR`.
    if split.as_ref().is_some_and(|s| s.plan.runs_on_host()) {
        engine::generate::set_chunk_floor(engine::backend::multi::host_stream_min_tokens());
    }

    log::info!(
        "{}",
        cpu_inventory(
            match &split {
                Some(split) if split.plan.runs_on_host() => "— overflow tier",
                _ if backend.as_wgpu().is_none() && split.is_none() => "<- in use",
                _ => "— not running layers",
            },
            threads
        )
    );
    // Beside the CPU and the GPU, because it is one of the machine's
    // processors and a reader counting them should find it here rather than
    // inferring it from a line that may arrive minutes later. Detected well
    // above, before the background preparation opened the same driver.
    if let Some(line) = &npu_line {
        log::info!("{line}");
    }
    // Before the model is built: `LoadedModel::matrix` is what stamps each
    // tensor's device, and every architecture calls it during construction.
    if let Some(split) = &split {
        loaded.set_layer_devices(split.plan.layer_device.clone());
    }
    // After the model is built — `LoadedModel::matrix` has stamped every
    // tensor by then — and before the first token, so the sweep sees a
    // complete table on its first pass.
    engine::dense_residency::register(loaded.layer_weight_spans(loaded.config.n_layer));
    // Two caveats belong in the message rather than in a doc nobody reads at
    // 2am. The release hook lives in `CpuBackend::matmul_into` and nowhere
    // else, so on layers a device executes this knob does exactly nothing —
    // silence there would read as "it is working". And it was measured at
    // three windows and never won: stating that here is cheaper than an
    // operator re-deriving it.
    if engine::dense_residency::enabled() {
        log::info!(
            "orangu-server: dense residency: releasing each layer's weights once the sweep is \
             past it (ORANGU_DENSE_WINDOW). Applies only to layers the CPU executes. \
             Measured at windows 1, 4 and 32: none beat leaving residency to the kernel."
        );
    }
    let expert_tier_active = plan_expert_tier(&mut loaded, backend.as_ref(), weights_device_bytes);
    // Captured here, while the concrete backend is still in hand, because the
    // `wgpu` engine is the only thing that knows which of its kernels feature
    // negotiation and the `ORANGU_*` flags actually left live — and that
    // answer travels with every benchmark result through `/props`. `None` for
    // `CpuBackend`; on the CUDA/OpenCL/ROCm backends, which have no such
    // selection to report, a `surface` naming what they run instead. See
    // `VulkanBackend::tuning_report` and `Backend::reduced_surface`.
    let mut gpu_tuning = backend
        .as_wgpu()
        .map(engine::backend::VulkanBackend::tuning_report)
        .or_else(|| {
            // Not a `tuning_report`: these backends have no flags, no
            // geometry and no per-type kernel table to report. What they do
            // have is a surface, and `/props.gpu` reading `null` for them
            // makes a CUDA run indistinguishable from a CPU one to anything
            // reading this endpoint — `orangu-bench`'s header included.
            backend
                .reduced_surface()
                .map(|surface| serde_json::json!({ "surface": surface, "kernels": null }))
        });
    // The banner reports the kernels *this* model's own weights decode
    // through, most-common type first. A file named for a K-quant is often
    // mostly something else — `unsloth/Qwen3.8-27B-GGUF:IQ2_XXS` has no
    // `Q4_K` tensor at all — so naming a fixed pair of types would answer a
    // question nobody asked. Floats are excluded: they carry the norms and
    // biases, never the weight bytes decode throughput is made of.
    let dominant_types = dominant_tensor_types(loaded.tensor_types());
    // On a `wgpu` backend, the kernels this model's weights actually decode
    // through. On `CudaBackend`/`RocmBackend`/`OpenClBackend`, which have no
    // kernel *selection* to report, what they have instead of one — see
    // `Backend::reduced_surface` for why an absent row was the wrong answer
    // there.
    let gpu_tuning_summary = backend
        .as_wgpu()
        .map(|v| v.tuning_summary_for(&dominant_types))
        .or_else(|| backend.reduced_surface().map(str::to_string));
    // The backend itself, when it is a `wgpu` one, so `/gpu-timings` can drain
    // its accumulated timestamp breakdown. Kept as the `dyn Backend` the state
    // already holds rather than a second concrete handle: `as_wgpu` is how
    // every other GPU-specific path reaches through, and one way in is easier
    // to keep honest than two.
    let wgpu_backend: Option<Arc<dyn Backend>> =
        backend.as_wgpu().is_some().then(|| backend.clone());
    // Every GPU backend covers fewer `ggml_type`s than `engine::quant` reads
    // on the CPU, so a file this build can decode can still be one the
    // selected device has no kernel for. Caught here, against the tensor
    // directory alone, rather than as a panic from inside `matmul` partway
    // through the first request.
    let unsupported = engine::backend::unsupported_tensor_types(loaded.tensor_types(), &*backend);
    if !unsupported.is_empty() {
        bail!(
            "backend {backend_label} has no kernel for tensor type(s) {}; only backend = cpu \
             reads every type this build supports, so re-run with that (or pick a \
             quantization of this model without those types)",
            unsupported.join(", ")
        );
    }
    let architecture = match image_variant {
        Some(variant) => variant.architecture().to_string(),
        None if video_companions.is_some() => orangu::model_spec::LTXV_ARCHITECTURE.to_string(),
        None => loaded.config.architecture.clone(),
    };
    // The device's weight arena cuts its chunks to what is coming.
    if let Some(wgpu) = backend.as_wgpu() {
        let largest = loaded
            .resident_tensor_sizes()
            .filter(|(name, _)| !engine::backend::is_cpu_only_tensor(name))
            .map(|(_, bytes)| bytes)
            .max()
            .unwrap_or(0);
        wgpu.plan_weight_bytes(weights_device_bytes, largest);
    } else if let Some(split) = split.as_ref().filter(|_| loaded.packs_split_card()) {
        // On a split, each device's arena to what the plan put there.
        let plans = DeviceFootprint::weight_plan_per_device(&loaded, split.device_names.len());
        for (device, (total, largest)) in plans.into_iter().enumerate() {
            if let Some(wgpu) = backend.as_wgpu_on(device) {
                wgpu.plan_weight_bytes(total, largest);
            }
        }
    }
    // Whether the routed experts can live in memory at all decides how they
    // are read — see `engine::expert_store::set_streaming_regime`. Decided
    // before anything decodes: the probes below run real steps, and the
    // first expert read fixes the store for the life of the process.
    let speech_loaded = join_load(speech_load, "the speech-to-text model")?;
    let tts_loaded = join_load(tts_load, "the text-to-speech model")?;
    let streaming_experts = {
        let (device_bytes, host_bytes) =
            engine::backend::device_resident_split(loaded.resident_tensor_sizes());
        let total_ram = orangu::hardware::detect_cpu().total_memory_bytes;
        // One token's share of the routed experts, from the file's own counts;
        // a model that does not state them is taken to want none.
        let token_expert_bytes = match (
            loaded.metadata_u64("expert_used_count"),
            loaded.metadata_u64("expert_count"),
        ) {
            (Some(used), Some(count)) if count > 0 => host_bytes / count * used,
            _ => 0,
        };
        engine::expert_store::set_streaming_regime(
            host_bytes,
            device_bytes,
            token_expert_bytes,
            total_ram,
        )
    };
    // Before the build: an architecture may make a run-wide choice while it
    // loads (where prompts run), and keeps it under this model's key.
    engine::probe_cache::set_model(&path);
    let model = build_model(&loaded, &backend)?;
    // Behind a picture or video pipeline the model is a text encoder: it
    // reads one prompt to hidden states on a cache of its own and never
    // decodes, so nothing that exists for generated text applies to it.
    let encoder_only = image_variant.is_some() || video_companions.is_some();
    if !ranged && image_variant.is_none() && role.allows_generation() {
        // A model's first start with most of its host weights still on
        // storage: every timed probe below would read them in and time the
        // disk, so they take their defaults (`probe_cache::cold_start`)
        // without reading a byte. Only the first: weights read on demand,
        // as streamed experts are, stay mostly on storage start after start,
        // and the next start times the probes whatever is resident.
        const SEEN: &str = "cold-start-seen";
        let key = engine::probe_cache::model_key();
        let seen = key
            .and_then(|k| engine::probe_cache::count(SEEN, k))
            .is_some();
        if !seen
            && let Some(share) = loaded.resident_share(engine::backend::is_cpu_only_tensor)
            && share < engine::probe_cache::COLD_RESIDENT_SHARE
        {
            if let Some(k) = key {
                engine::probe_cache::keep_count(SEEN, k, 1, &[]);
            }
            engine::probe_cache::note_cold_start();
            engine::adapt::note(
                "probes",
                "untimed".to_string(),
                format!(
                    "{:.0}% of the host-resident weights are in memory on this model's first \
                     start; the next start times the kernels",
                    share * 100.0
                ),
            );
        }
        choose_integer_dot(&model, &path);
        choose_q4k_short_rows(&model, &path);
        choose_mmq_toks_cap(&model, &path);
    }
    // The vocabulary projection's probe runs on its own decode steps, on a
    // node that holds part of a model as on one that holds all of it.
    if image_variant.is_none()
        && role.allows_generation()
        && let Some(key) = engine::backend::tuning_profile::device_key()
            .and_then(|device| engine::probe_cache::key(device, &path))
    {
        engine::backend::keep_tail_choice_under(key);
    }
    // Where a token is decoded, measured (`engine::decode_backend`): under
    // `backend = auto` on one GPU, the same model on the CPU backend — a
    // view of the mapped weights — and a few one-token decode steps timed
    // on each; the cores take decode only when clearly faster. Not where a
    // CPU build would copy the weights (the ternary repack), for a picture
    // model, or for a role that generates nothing.
    let probe_wanted = !partial
        && matches!(conf.backend, config::BackendPreference::Auto)
        && backend.as_wgpu().is_some()
        && image_variant.is_none()
        && video_companions.is_none()
        && role.allows_generation()
        && !engine::loader::ternary_repack::on()
        && engine::decode_backend::enabled();
    // A device win measured at an earlier start of this build, on this
    // device, for this file, is taken as it stands — `engine::probe_cache`.
    // A cores win is measured again: it releases the device, and is decided
    // by a prompt pass as well.
    let probe_key = engine::backend::tuning_profile::device_key()
        .and_then(|device| engine::probe_cache::key(device, &path));
    let kept_probe = probe_key
        .as_deref()
        .filter(|_| probe_wanted)
        .and_then(engine::probe_cache::decode_probe)
        .filter(|p| !engine::decode_backend::cpu_wins(p.device_s, p.cpu_s));
    let (backend, backend_label, model, decode_on_cpu, cpu_step) = if let Some(kept) = kept_probe {
        engine::adapt::note(
            "decode",
            format!("on the device ({backend_label})"),
            format!(
                "a one-token decode step took {:.1} ms on the device, {:.1} ms on the cpu \
                 (measured at an earlier start, kept in {}); the cores must be {}× faster",
                kept.device_s * 1e3,
                kept.cpu_s * 1e3,
                engine::backend::tuning_profile::dir()
                    .map(|d| d.join("probes.json").display().to_string())
                    .unwrap_or_default(),
                engine::decode_backend::min_gain()
            ),
        );
        (backend, backend_label, model, false, None)
    } else if probe_wanted {
        let cpu: Arc<dyn Backend> = Arc::new(engine::backend::CpuBackend);
        let probe_started = std::time::Instant::now();
        let cpu_model = build_model(&loaded, &cpu).ok();
        // **Both arms, alternating, best of two rounds each.**
        //
        // Measured one after the other, the two arms do not share their
        // conditions: a server shutting down on the same machine, or
        // anything else transient, lands on whichever window it happens
        // to overlap. That is not hypothetical — the cores' reading has
        // been seen to swing by half between starts of the same binary
        // while the card's held steady, and since the decision turns on
        // a ratio of the two, the placement went with it.
        //
        // Alternating shares the conditions the way
        // `step_probe::ArmProbe` does for the vocabulary projection, and
        // for the same stated reason. The *minimum* of each arm's rounds
        // is taken rather than the mean: a contended round is slow, never
        // fast, so the fastest round is the one least polluted by
        // something that is not this model.
        //
        // Two rounds, not more: each is a settled probe of its own and
        // the pair already costs a second or so of start-up.
        let mut device_step: Option<f64> = None;
        let mut cpu_step: Option<f64> = None;
        let reads = engine::probe_cache::ReadWatch::start();
        let keep_faster = |slot: &mut Option<f64>, s: Option<f64>| {
            if let Some(s) = s {
                *slot = Some(slot.map_or(s, |b: f64| b.min(s)));
            }
        };
        for _ in 0..2 {
            keep_faster(
                &mut device_step,
                engine::decode_backend::seconds_per_token(&model),
            );
            // The cores at their best: in each CPU pool when there are
            // two (`engine::cpu_pools`), which also decides the decode
            // pool.
            keep_faster(
                &mut cpu_step,
                cpu_model.as_ref().and_then(decode_seconds_in_best_pool),
            );
        }
        match (device_step, cpu_model, cpu_step) {
            (Some(device_s), Some(cpu_model), Some(cpu_s)) => {
                let because = format!(
                    "a one-token decode step takes {:.1} ms on the device, {:.1} ms on the \
                         cpu (measured in {:.1} s)",
                    device_s * 1e3,
                    cpu_s * 1e3,
                    probe_started.elapsed().as_secs_f64()
                );
                // **A decode probe cannot decide prompts.** Giving the
                // cores decode releases the device copy, and prompts go
                // with it — but the two run different kernels at
                // different widths and can point opposite ways: measured
                // on a delta-net mixture whose cores win decode by
                // 1.05–1.22× while the card wins prefill by 1.9×. So
                // before releasing anything, time a prompt-shaped pass on
                // each as well, and keep the device unless the cores win
                // that too. Only on this branch, because it is the only
                // one that would throw the device away, and a prompt pass
                // is not free.
                let prompt_pass = engine::decode_backend::cpu_wins(device_s, cpu_s).then(|| {
                    (
                        engine::prefill_backend::seconds_per_prompt_pass(&model),
                        engine::prefill_backend::seconds_per_prompt_pass(&cpu_model),
                    )
                });
                let cores_lose_prompts = matches!(
                    prompt_pass,
                    Some((Some(device_pp), Some(cpu_pp))) if cpu_pp > device_pp
                );
                let prompts_because = match prompt_pass {
                    Some((Some(device_pp), Some(cpu_pp))) => format!(
                        "; a prompt pass takes {:.0} ms on the device and {:.0} ms on the cpu",
                        device_pp * 1e3,
                        cpu_pp * 1e3
                    ),
                    _ => String::new(),
                };
                if cores_lose_prompts {
                    engine::adapt::note(
                        "decode",
                        format!("on the device ({backend_label})"),
                        format!(
                            "{because}{prompts_because}, so the device keeps the model \
                                 rather than give up the prompts with it"
                        ),
                    );
                    (backend, backend_label, model, false, None)
                } else if engine::decode_backend::cpu_wins(device_s, cpu_s) {
                    engine::adapt::note(
                        "decode",
                        "on the cpu",
                        format!("{because}{prompts_because}; the device's copy released"),
                    );
                    drop(model);
                    engine::prefill_backend::force_prompts_on_cpu();
                    let label = if is_x86_feature_detected() {
                        "CPU/AVX2"
                    } else {
                        "CPU"
                    };
                    (cpu, label.to_string(), cpu_model, true, Some(cpu_s))
                } else {
                    engine::adapt::note(
                        "decode",
                        format!("on the device ({backend_label})"),
                        format!(
                            "{because}; the cores must be {}× faster",
                            engine::decode_backend::min_gain()
                        ),
                    );
                    if let Some(key) = &probe_key {
                        reads.keep_if_warm("decode", || {
                            engine::probe_cache::keep_decode_probe(
                                key,
                                engine::probe_cache::DecodeProbe { device_s, cpu_s },
                            )
                        });
                    }
                    (backend, backend_label, model, false, None)
                }
            }
            _ => (backend, backend_label, model, false, None),
        }
    } else {
        (backend, backend_label, model, false, None)
    };
    // A model that decodes on the cores from the start (`backend = cpu`, or
    // no GPU): its decode pool, measured the same way.
    if backend.is_cpu()
        && !partial
        && !decode_on_cpu
        && image_variant.is_none()
        && video_companions.is_none()
        && role.allows_generation()
        && engine::cpu_pools::available()
    {
        let _ = decode_seconds_in_best_pool(&model);
    }
    engine::cpu_pools::set_decode_on_cpu(backend.is_cpu());
    // Decode left a GPU idle: the output head shared with a fresh backend on
    // it, where the two read memory faster than the cores alone — measured
    // on the model's own head (`engine::head_split`). A fresh backend, so
    // the device holds the head's rows and not the model it just released.
    if decode_on_cpu
        && engine::head_split::enabled()
        && let Some(head) = model.output_head()
    {
        match select_backend(
            conf.backend,
            &requested_device(device_flag.as_deref(), &conf.device),
        ) {
            Ok((device, _)) if device.as_wgpu().is_some() => {
                engine::cpu_pools::for_request(|| {
                    engine::head_split::choose(backend.as_ref(), device, &head, &model, cpu_step)
                });
            }
            _ => {}
        }
    }
    // What was derived from the device before the build no longer applies
    // when decode left it.
    let wgpu_backend = if decode_on_cpu { None } else { wgpu_backend };
    let gpu_tuning_summary = if decode_on_cpu {
        None
    } else {
        gpu_tuning_summary
    };
    // Where prompts run is known now — the NPU's install waits for it
    // before it measures its blocks against the CPU.
    engine::prefill_backend::settle(backend.as_ref());
    // What this machine's cores are, and what the CPU's prompt path runs on
    // because of it — each layer's choice in one set of `[adapt]` lines.
    let classes = orangu::hardware::core_classes();
    if !classes.is_empty() {
        engine::adapt::note(
            "cores",
            format!("{} worker threads", rayon::current_num_threads()),
            orangu::hardware::describe_core_classes(&classes),
        );
    }
    if engine::prefill_backend::prompts_on_cpu() == Some(true) {
        let kernel = if engine::attention_tiled::mixed_available(256) {
            (
                "int8 scores, bf16 values (smmla + bfmmla)",
                "the cores have i8mm and bf16",
            )
        } else if engine::attention_tiled::enabled() {
            (
                "f32 tiles",
                "no i8mm or bf16 on these cores, or ORANGU_ATTENTION_MIXED=0",
            )
        } else {
            ("the one-query loop", "ORANGU_ATTENTION_TILED=0")
        };
        engine::adapt::note("prompt attention", kernel.0, kernel.1);
    }
    // A `[workers]` node copies only the layers a plan gives it, by its tree's
    // top-level decision (`workers::node`).
    if conf.workers.is_none() {
        // A video model's encoder is one prompt a clip: copies of its
        // weights would save seconds a clip and cost the transformer the
        // memory it runs in, so `auto` keeps the file's.
        let prompt_weights = match (conf.prompt_weights, video_companions.is_some()) {
            (engine::prompt_weights::PromptWeights::Auto, true) => {
                engine::prompt_weights::PromptWeights::File
            }
            (chosen, _) => chosen,
        };
        engine::prompt_weights::prepare(&loaded, prompt_weights);
    }
    engine::prefill_backend::mark_cpu_path_ready();
    // A mixture whose routed experts reached the card reserved a streaming
    // region while it loaded, and is never prefilled narrower than the width
    // that path needs — see `CHUNK_FLOOR`.
    if engine::arch::expert_region_reserved() {
        engine::generate::set_chunk_floor(engine::arch::expert_gemm_min_tokens());
    }

    // The diffusion transformer and the VAE, on the same backend as the
    // text encoder. The transformer's tensor types are checked against the
    // backend exactly as the encoder's were above: a device with no kernel
    // for one of its quantizations must fail here, not on the first step of
    // the first picture.
    // Whether this model's weights are read through their mappings while it
    // serves rather than all copied to a device at load: a picture model
    // (its encoder and transformer reach their devices on the first
    // picture), a model on the CPU, a split's host layers. Those are read
    // ahead once the server is ready — see `page_cache::prefetch_registered`.
    let reads_through_mappings = image_companions.is_some()
        || video_companions.is_some()
        || split.as_ref().is_some_and(|s| s.plan.runs_on_host())
        || (split.is_none() && backend.as_wgpu().is_none());
    let image = match &image_companions {
        Some(companions) => {
            let mut transformer = match transformer_opened.take() {
                Some(transformer) => transformer,
                None => LoadedModel::open(&path).context("loading the picture model's weights")?,
            };
            let device_is_auto = matches!(
                requested_device(device_flag.as_deref(), &conf.device),
                engine::backend::device::DeviceRequest::Auto
            );
            // On a split the transformer goes whole to the device that runs
            // its linears fastest, measured now on each of the split's GPUs
            // and the CPU. The split itself was planned for the text
            // encoder, which runs once a picture; the transformer runs every
            // step, and which device serves it best is a property of this
            // machine — not of the device order, and not of which one it
            // fits on (a device it overflows can still be the fastest).
            let mut transformer_on_cpu = false;
            if device_is_auto
                && matches!(conf.backend, config::BackendPreference::Auto)
                && let Some(split) = &split
            {
                let choice = choose_image_device(&transformer, backend.as_ref(), split)?;
                match choice.device {
                    Some(index) => transformer.set_default_device(index),
                    None => transformer_on_cpu = true,
                }
                image_rate = Some(engine::image::RateModel::from_calibration(
                    choice.token_passes_per_second,
                ));
            }
            let unsupported =
                engine::backend::unsupported_tensor_types(transformer.tensor_types(), &*backend);
            if !unsupported.is_empty() {
                bail!(
                    "backend {backend_label} has no kernel for the picture model's tensor \
                     type(s) {}; only backend = cpu reads every type this build supports",
                    unsupported.join(", ")
                );
            }
            // The transformer is 12–40 GiB of weights on top of the encoder,
            // and a device that cannot hold both would be lost mid-picture
            // rather than refuse. The footprint machinery above sized the
            // device for the encoder alone, so the sum is checked here, and
            // a transformer that does not fit runs on the CPU — slowly, but
            // to completion — while the encoder keeps the device. Only an
            // automatic device choice is second-guessed.
            let (transformer_device_bytes, _) =
                engine::backend::device_resident_split(transformer.resident_tensor_sizes());
            let too_large_for_device = backend
                .as_wgpu()
                .and_then(|wgpu| wgpu.device_in_use().vram_total_bytes)
                .is_some_and(|total| weights_device_bytes + transformer_device_bytes > total)
                && device_is_auto;
            let image_backend: Arc<dyn Backend> = if transformer_on_cpu {
                Arc::new(engine::backend::CpuBackend)
            } else if too_large_for_device {
                log::warn!(
                    "orangu-server: the picture transformer ({}) and its text encoder ({}) \
                     together exceed the selected device — the transformer and VAE run on the \
                     CPU. Choose a device explicitly with `--device` to override.",
                    orangu::format::format_bytes(transformer_device_bytes),
                    orangu::format::format_bytes(weights_device_bytes),
                );
                Arc::new(engine::backend::CpuBackend)
            } else {
                backend.clone()
            };
            // The adapter: named, or the Lightning file found under the
            // models directory (fetched with the model — the base model's
            // own fifty guided steps are hours on a CPU), or none. With one,
            // the steps and guidance the config leaves unset are the
            // adapter's, so the picture is the one it was made to draw.
            let variant = image_variant.expect("companions are found for a picture model");
            let lora_path = match &conf.image_lora {
                config::ImageLora::Spec(spec) => {
                    Some(engine::image::resolve_lora(&conf.models, spec)?)
                }
                // No step distillation is published for Qwen-Image 2.1 or
                // FLUX.2 [klein] as an adapter, and Qwen-Image's Lightning
                // adapters fit neither transformer: `auto` finds nothing.
                config::ImageLora::Auto if variant != engine::image::Variant::QwenImage => None,
                config::ImageLora::Auto => {
                    let found = orangu::model_spec::find_qwen_image_lightning(&conf.models);
                    if found.is_none() {
                        log::warn!(
                            "orangu-server: [image] no Lightning adapter under {} — the base \
                             model's {} guided steps per picture; `orangu-server download {}:{}` \
                             fetches the adapter, which is then served by default",
                            conf.models.display(),
                            conf.image.steps,
                            orangu::model_download::QWEN_IMAGE_LIGHTNING_REPO,
                            orangu::model_download::QWEN_IMAGE_LIGHTNING_FILE,
                        );
                    }
                    found
                }
                config::ImageLora::None => None,
            };
            let (lora, merged_cache) = match &lora_path {
                Some(lora_path) => {
                    let lora = engine::image::lora::Lora::open(lora_path)?;
                    log::info!(
                        "orangu-server: [image] LoRA {} ({} linears adapted{})",
                        lora_path.display(),
                        lora.len(),
                        if conf.image_lora == config::ImageLora::Auto {
                            "; found under models — image_lora = none runs the base model"
                        } else {
                            ""
                        }
                    );
                    let cache = conf.image_lora_merge.then(|| {
                        engine::image::lora::MergedCache::open(&conf.models, &path, lora_path)
                    });
                    (Some(lora), cache)
                }
                None => (None, None),
            };
            let turbo = path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| variant.is_step_distilled(name));
            let image_defaults = conf.image_defaults_under(variant, lora_path.as_deref(), turbo);
            let mut pipeline = engine::image::Pipeline::load(
                &transformer,
                companions.clone(),
                model.clone(),
                engine::image::EncoderPlacement {
                    backend: backend.clone(),
                    layer_devices: split
                        .as_ref()
                        .map(|s| s.plan.layer_device.clone())
                        .unwrap_or_default(),
                },
                tokenizer.clone(),
                image_backend,
                image_defaults.clone(),
                image_rate,
                lora,
                conf.image_lora_merge,
                merged_cache,
                conf.vae_precision,
            )?;
            pipeline.adapter = lora_path.clone();
            pipeline.turbo = turbo;
            let (read, encoded, read_bytes) = engine::image::encoded_cache::take_counts();
            if read + encoded > 0 {
                log::info!(
                    "orangu-server: [image] re-encoded weights: {read} read back ({}), {encoded} \
                     encoded and kept",
                    orangu::format::format_bytes(read_bytes)
                );
            }
            // What the defaults cost on this machine, said once, up front —
            // with the knobs that bring it down, when it is long enough
            // that somebody would otherwise conclude the server hung.
            if let Some(seconds) = pipeline.estimated_default_seconds() {
                let d = pipeline.defaults();
                let mut line = format!(
                    "orangu-server: [image] a picture at the defaults ({}x{}, {} steps, guidance {}) \
                     takes about {} here",
                    d.width,
                    d.height,
                    d.steps,
                    if d.cfg_scale > 1.0 { "on" } else { "off" },
                    orangu::format::format_duration_rough(seconds),
                );
                if seconds > 15.0 * 60.0 {
                    // Under an adapter the schedule is already the short one
                    // and the size is the knob left; without one, all three.
                    let (steps, passes, knobs) = if lora_path.is_some() {
                        let passes = if d.cfg_scale > 1.0 { 2.0 } else { 1.0 };
                        (d.steps, passes, "image_size = 512x512")
                    } else {
                        (
                            20,
                            1.0,
                            "image_size = 512x512, image_steps = 20, image_cfg_scale = 1",
                        )
                    };
                    let quick = pipeline
                        .rate_model()
                        .map(|m| m.seconds_for(512, 512, steps, passes))
                        .unwrap_or(0.0);
                    line.push_str(&format!(
                        "; {knobs} would be about {}",
                        orangu::format::format_duration_rough(quick)
                    ));
                }
                log::info!("{line}");
            }
            let tc = pipeline.transformer_config();
            log::info!(
                "orangu-server: {} transformer: {} blocks, {} heads of {}, {} wide; \
                 defaults {}x{}, {} steps, cfg {}",
                variant.architecture(),
                tc.n_layer,
                tc.n_head,
                tc.head_dim,
                tc.dim,
                image_defaults.width,
                image_defaults.height,
                image_defaults.steps,
                image_defaults.cfg_scale,
            );
            Some(Arc::new(pipeline))
        }
        None => None,
    };
    let video = match &video_companions {
        Some(companions) => {
            let transformer =
                LoadedModel::open(&path).context("loading the video model's weights")?;
            // The video pipeline runs on the CPU: its transformer is 13 GiB
            // and more at the quantizations that keep it watchable, past
            // what a card holds beside the encoder, and its convolutions
            // and attention are the CPU kernels' anyway. The encoder keeps
            // the device it was placed on.
            let video_backend: Arc<dyn Backend> = Arc::new(engine::backend::CpuBackend);
            let pipeline = engine::video::Pipeline::load(
                &transformer,
                companions.clone(),
                model.clone(),
                tokenizer.clone(),
                video_backend,
                conf.video.clone(),
                conf.vae_precision,
            )?;
            let d = pipeline.defaults();
            let request = engine::video::VideoRequest::from_defaults("", &d);
            // Defaults no request could be built from (a size that fits one
            // stage while two are configured, a clip over the limit) are
            // refused now rather than by every request.
            let plan = engine::video::Plan::new(&request, pipeline.has_upscaler())
                .context("the video_* defaults in the configuration")?;
            if let Ok(seconds) = pipeline.estimate(&request) {
                log::info!(
                    "orangu-server: [video] a clip at the defaults ({}x{}, {} frames at {} fps, \
                     {}, {}) takes about {} here",
                    d.width,
                    d.height,
                    plan.frames,
                    d.fps,
                    if plan.two_stage {
                        "two stages"
                    } else {
                        "one stage"
                    },
                    if d.audio && pipeline.has_audio() {
                        "with sound"
                    } else {
                        "silent"
                    },
                    orangu::format::format_duration_rough(seconds),
                );
            }
            let tc = pipeline.transformer_config();
            log::info!(
                "orangu-server: ltxv transformer: {} blocks, video {} wide ({} heads), audio {} \
                 wide ({} heads); runs on the CPU",
                tc.n_layer,
                tc.dim,
                tc.heads,
                tc.audio_dim,
                tc.audio_heads,
            );
            Some(Arc::new(pipeline))
        }
        None => None,
    };

    // What this model puts on the chosen device, against what that device
    // has — reported here, where both are finally known, and before the
    // first request rather than after somebody notices the throughput.
    //
    // The KV geometry comes from a one-token probe cache, the same trick
    // the slot-persistence fingerprint below uses: the per-layer shape is
    // fixed model geometry, so it can be read from a cache that allocates
    // nothing and then scaled to a context far too large to build.
    // How the routed experts are read was decided before the model was built
    // (`streaming_experts`); reported here, with the footprint.
    {
        let (_, host_bytes) =
            engine::backend::device_resident_split(loaded.resident_tensor_sizes());
        let total_ram = orangu::hardware::detect_cpu().total_memory_bytes;
        if streaming_experts {
            log::info!(
                "[experts] {} of routed experts against {} of memory — streamed from the \
                 disk; each layer's selection is {}",
                orangu::format::format_bytes(host_bytes),
                orangu::format::format_bytes(total_ram),
                if engine::expert_read::source() == engine::expert_read::Source::Direct {
                    "read with O_DIRECT, leaving the page cache to the rest of the model \
                     (ORANGU_EXPERT_READ=mmap reads through it)"
                } else if engine::expert_store::read_ahead_on() {
                    "read ahead (ORANGU_EXPERT_WILLNEED=0 turns that off)"
                } else {
                    "faulted in as it is used (ORANGU_EXPERT_WILLNEED=0)"
                }
            );
        } else if host_bytes > 0
            && !partial
            && engine::env::flag_on_unless_disabled("ORANGU_HOST_PRELOAD")
        {
            // A model that fits is read into the page cache now, before the
            // first request finds it by demand faults — see
            // `LoadedModel::touch_tensors`. `ORANGU_HOST_PRELOAD=0` leaves the
            // first request to do it.
            let t = std::time::Instant::now();
            let touched = loaded.touch_tensors(engine::backend::is_cpu_only_tensor);
            log::info!(
                "orangu-server: [experts] {} of host-resident weights read into memory in {:.1}s",
                orangu::format::format_bytes(touched),
                t.elapsed().as_secs_f64()
            );
        }
    }
    // A split model has no single device to measure, so it reports what
    // each device holds instead — the same question, answered per device.
    if let Some(split) = &split {
        // One probe cache for every device: the shape is the model's, and
        // each device's share of it is selected by layer inside
        // `for_split_device`.
        let footprints = split.footprints(&loaded, &model.new_kv_cache(1), conf.slots);
        for line in split.lines(&footprints) {
            log::info!("{line}");
        }
        // `as_wgpu` is `None` on a split, so the ordinary tuning report was
        // never built. Standing this in its place keeps `/props` describing
        // the run rather than going silent on the configuration that most
        // needs describing.
        let (_, weights_host_bytes) =
            engine::backend::device_resident_split(loaded.resident_tensor_sizes());
        gpu_tuning = Some(split.to_json(&footprints, weights_host_bytes));
    }
    // A `dflash` draft is no model of its own: it drafts from the served
    // model's layer inputs, so it attaches the way a multi-token-prediction
    // head does, below.
    let dflash_head = match &conf.draft_model {
        Some(spec) => {
            let (path, _) = orangu::model_spec::resolve_load_target(&conf.models, spec)
                .with_context(|| format!("resolving draft model '{spec}'"))?;
            let gguf = GgufFile::open(&path)?;
            (metadata_string(&gguf, "general.architecture").as_deref() == Some("dflash"))
                .then_some(path)
        }
        None => None,
    };
    let (draft, draft_footprint) = match conf.draft_model.as_ref().filter(|_| dflash_head.is_none())
    {
        Some(spec) => {
            let (draft, footprint) = load_draft_model(
                &conf.models,
                spec,
                draft_tokens(conf.draft_tokens),
                &tokenizer,
                &backend,
                &backend_label,
            )
            .with_context(|| format!("loading draft model '{spec}'"))?;
            // Loaded before the KV pool is sized, which charges the draft's
            // weights and its share of every context against the same card.
            // Both halves are probed before anything is served, because
            // `forward_all_logits` is optional on `ModelForward` and the
            // architectures that implement it are a minority. Discovering
            // that on the first request would mean a server that starts,
            // reports a draft on its banner, and then fails every generation.
            supports_multi_position(model.as_ref(), &architecture)?;
            supports_multi_position(draft.model.as_ref(), &draft.label)?;
            // A draft's cache follows the served model's by truncating it,
            // which a recurrent state cannot; such a draft would only take
            // memory. Prompt lookup drafts instead.
            if draft.model.new_kv_cache(1).has_recurrent() {
                log::warn!(
                    "orangu-server: [speculative] draft model {} has recurrent layers, whose \
                     state a rejected draft cannot be cut back from; not used — prompt lookup \
                     drafts instead",
                    draft.label
                );
                (None, None)
            } else {
                (Some(Arc::new(draft)), footprint)
            }
        }
        None => (None, None),
    };
    // Prompt lookup verifies through the same multi-position forward, so a
    // model without one drafts nothing rather than failing its first
    // request that finds a match. A recurrent model is decided per request.
    // A model fetched in part is not probed: the probe runs every layer,
    // and the layers not fetched yet are holes; such a node drafts nothing.
    if draft.is_none()
        && !encoder_only
        && engine::generate::speculation_enabled()
        && !model.new_kv_cache(1).has_recurrent()
    {
        // An architecture with its own multi-position path declares it; for
        // any other the probe's pass is kept per model, device and build: it
        // is a forward over every layer, which on a model streamed from disk
        // reads gigabytes.
        const WHAT: &str = "multi-position";
        let key = engine::probe_cache::model_key();
        let probed = if workers::fetch::incomplete() {
            Err(anyhow!("the model is only partly downloaded"))
        } else if model.has_multi_position()
            || key.and_then(|k| engine::probe_cache::choice(WHAT, k)) == Some(true)
        {
            Ok(())
        } else {
            let probed = supports_multi_position(model.as_ref(), &architecture);
            if let (Some(k), Ok(())) = (key, &probed) {
                engine::probe_cache::keep_choice(WHAT, k, true, 0.0, 0.0);
            }
            probed
        };
        if let Err(err) = probed {
            log::info!("orangu-server: [speculative] prompt lookup off: {err:#}");
            engine::generate::disable_prompt_lookup();
        }
    }

    let footprint = backend.as_wgpu().map(|wgpu| {
        let mut footprint = engine::footprint::DeviceFootprint::measure(
            &loaded,
            &model.new_kv_cache(1),
            Some(wgpu.kv_storage()),
            conf.slots,
        );
        footprint.reserved_device_bytes =
            wgpu.stream_region_bytes() + wgpu.device_in_use().vram_used_at_start.unwrap_or(0);
        footprint
    });
    if let (Some(footprint), Some(wgpu)) = (&footprint, backend.as_wgpu()) {
        for line in footprint.report(wgpu.api_tag(), wgpu.device_in_use()) {
            log::info!("{line}");
        }
        // Here rather than during the self-check that found them: the check
        // runs before a model is chosen, so it can only say what is wrong
        // with the *device*, and what an operator needs is what is wrong
        // with the model they just loaded.
        for line in wgpu.quantization_notes_for(&loaded.quantization_types()) {
            log::info!("{line}");
        }
        // Beside the tuning report rather than in it: `tuning_report` is a
        // property of the device and its kernels, this is a property of the
        // device *and this model*, and a reader of `/props` wants both in
        // one place regardless.
        if let Some(object) = gpu_tuning.as_mut().and_then(|value| value.as_object_mut()) {
            object.insert(
                "footprint".to_string(),
                footprint.to_json(wgpu.device_in_use()),
            );
        }
        // On a MoE model, what a device expert tier in that headroom would
        // be worth. A projection, printed because the question otherwise
        // can only be answered by building the tier first — see
        // `engine::expert_tier`.
        for line in expert_tier_projection(&loaded, footprint, wgpu, expert_tier_active) {
            log::info!("{line}");
        }
        // No refusal here, deliberately. A device with no headroom left is a
        // reason to place layers somewhere else — which the overflow split
        // above has already done — not a reason to decline the model. See
        // `DeviceFootprint::serves_no_tokens_on`, which still exists so the
        // report can say plainly what the numbers are.
    }

    let kv_sizing = KvSizing::of(
        backend.as_wgpu(),
        footprint.as_ref(),
        draft_footprint.as_ref(),
    );
    let kv_serves = KvServes {
        slots: conf.slots,
        rings: footprint.as_ref().map_or(0, |f| f.kv_fixed_bytes),
        context: footprint
            .as_ref()
            .zip(context_kv_bytes)
            .map_or(0, |(f, (context, _))| {
                f.kv_bytes_for(context.next_multiple_of(engine::kv_pool::page_tokens()))
            }),
        steps: (
            footprint.as_ref().map_or(0, |f| f.kv_bytes_per_step),
            draft_footprint.as_ref().map_or(0, |f| f.kv_bytes_per_step),
        ),
    };
    let mut speech = speech_loaded;
    let speech_device_bytes = speech.as_mut().map_or(0, |speech| {
        place_speech_encoder(
            speech,
            &backend,
            &backend_label,
            kv_sizing.as_ref(),
            &kv_serves,
        )
    });
    // The device's KV budget, before the slot count is settled: every slot
    // holds its windowed layers' rings whatever its context, so a slot count
    // whose rings take the whole budget leaves no request any context.
    let kv_device_budget = kv_sizing.as_ref().map(|kv| {
        kv.report(speech_device_bytes);
        kv.budget(speech_device_bytes)
    });
    let mut conf = conf;
    let mut footprint = footprint;
    let fitted = slots_that_fit(
        conf.slots,
        footprint.as_ref().map_or(0, |f| f.kv_fixed_bytes),
        kv_device_budget,
    );
    if fitted < conf.slots {
        log::warn!(
            "orangu-server: [kv] {fitted} slot{} rather than {}: each slot's windowed-layer \
             rings take {} of the device's {} KV budget",
            if fitted == 1 { "" } else { "s" },
            conf.slots,
            orangu::format::format_bytes(footprint.as_ref().map_or(0, |f| f.kv_fixed_bytes)),
            orangu::format::format_bytes(kv_device_budget.unwrap_or(0)),
        );
        conf.slots = fitted;
        if let Some(footprint) = footprint.as_mut() {
            footprint.slots = fitted;
        }
    }
    let slots = SlotPool::with_queue_limit(conf.slots, conf.queue_limit);
    // Cross-request KV-cache prefix reuse (`engine::prefix_cache`),
    // **off by default; opt in with `ORANGU_PREFIX_CACHE=1`**. Unlike
    // every other opt-in-then-promoted flag in this codebase (`wide_load`,
    // `packed_dot_f16`, `subgroup_reduce`), the risk here isn't a modest
    // performance regression on some adapter — a bug in prefix matching
    // or reuse would silently produce a *wrong* generation, not just a
    // slow one, so this starts opt-in on general principle even though
    // nothing has actually been measured to regress. `PREFIX_CACHE_
    // ENTRIES` is a small fixed pool size, not exposed as its own env
    // var, the same way `ATTN_SPLIT_K`/`ARGMAX_SPLIT_N`
    // (`engine/backend/vulkan.rs`) are fixed constants rather than
    // per-deployment tuning knobs — each entry holds a whole `KvCache`'s
    // worth of `f32` K/V buffers (easily hundreds of MB at real context
    // lengths), so this is sized to stay well within ordinary system RAM,
    // not tuned per-deployment. A `[workers]` top-level node serving through
    // its tree has a pool of its own, on unless `ORANGU_PREFIX_CACHE=0` (see
    // below).
    const PREFIX_CACHE_ENTRIES: usize = engine::prefix_cache::ENTRIES;
    let prefix_cache = crate::engine::env::flag_on("ORANGU_PREFIX_CACHE")
        .then(|| Arc::new(engine::prefix_cache::PrefixCache::new(PREFIX_CACHE_ENTRIES)));

    // The paged KV pool (on unless `ORANGU_PAGED_KV=0`), and the index that gives its
    // pages a content identity. Both or neither: a pool without an index pages
    // without sharing, which is the cost of paging for none of the benefit.
    //
    // Sized from the same headroom figure the startup report already prints,
    // but **not divided by the slot count** — that division is what a shared
    // pool exists to remove. See `KvPool::sized_for`.
    // On unless disabled — and not built at all where the selected attention
    // kernels have no paged form, because a paged cache under those would keep
    // the shared pages *and* the per-request mirror.
    if let Some(wgpu) = backend.as_wgpu() {
        kv_values_fit_device(kv_values(&conf), wgpu.kv_storage())?;
    }
    // Beside a device, host pages keep the device's own format: the bytes are
    // the ones it was given or gave back, and nothing is lost that the device
    // had not already dropped.
    let host_formats = match backend.as_wgpu() {
        Some(wgpu) => device_kv_formats(wgpu.kv_storage()),
        None => host_kv_formats(&conf, backend.is_cpu()),
    };
    let host_formats = host_formats.filter(|_| {
        let reads = model.reads_rows_only_through_attention();
        if !reads && backend.is_cpu() {
            log::warn!(
                "orangu-server: [kv] kv_cache has no effect here: this architecture keeps its \
                 cached rows as f32"
            );
        }
        reads
    });
    let paged_supported = backend
        .as_wgpu()
        .is_none_or(engine::backend::vulkan::VulkanBackend::supports_paged_kv);
    if encoder_only && engine::kv_pool::paged_kv_enabled() {
        log::info!(
            "orangu-server: [kv] no paged cache — the text encoder reads each prompt on a \
             cache of its own"
        );
    }
    let host_kv_budget = engine::backend::env_tuning_value(
        "ORANGU_KV_POOL_BYTES",
        default_host_kv_pool_bytes(orangu::hardware::detect_cpu().total_memory_bytes),
        "a positive byte count",
        |v: u64| v > 0,
    );
    let paged_kv = (engine::kv_pool::paged_kv_enabled() && paged_supported && !encoder_only)
        .then(|| {
            let page_tokens = engine::kv_pool::page_tokens();
            let probe = model.new_kv_cache(1);
            // A page holds positional rows and nothing of a recurrent layer's
            // state, so a hybrid model could share no prefix through the pool.
            // Such a model keeps the contiguous cache, whose slot store reuses
            // a prefix only where the retained state ends exactly.
            if probe.has_recurrent() {
                log::info!(
                    "orangu-server: [kv] no paged cache — the model has recurrent layers, \
                     whose state a page cannot hold"
                );
                return None;
            }
            let layers = engine::kv_pool::LayerGeometry::of(&probe);
            // **Host** bytes, and only host bytes. This used to read the
            // device headroom, on the reasoning that VRAM is what a KV cache
            // competes for — which is true of the device *mirror* and false of
            // this pool. The pool holds its rows in system memory; the mirror
            // is a separate, per-request allocation the pool does not replace.
            // Sizing one from the other's budget gave a plausible number for
            // the wrong reason, and would have been wrong in either direction
            // on a machine whose card and RAM are differently proportioned.
            let budget = host_kv_budget;
            // Bounded by *both* budgets. The pool holds its rows on the host and
            // again on the device, and it allocates the device
            // side up front where the per-request mirror grew on demand — so a
            // page count derived from host bytes alone will happily claim
            // headroom the weights need.
            //
            // A **quarter** of the headroom, and the fraction is measured
            // rather than chosen. The startup report's "room for N tokens of
            // KV" describes memory the mirror would have taken *as it grew*;
            // the pool takes its share at once and keeps it, so the same figure
            // is not available to it. On a 4 GiB card with a 1.9 GiB model
            // (2.13 GiB headroom), device pages of 1.06 GiB cost 47% of decode
            // with a spread fourteen times the contiguous path's, while 0.54
            // GiB and below ran at parity — so the usable share is under half
            // and a quarter clears it with margin. The headroom now has the
            // streaming region and other processes taken out first
            // (`reserved_device_bytes`); a third of what is left was tried
            // on a 26B-A4B file that fills the card and put the card at its
            // last page during every prefill — a 512-token chunk's scratch
            // is ~300 MiB on top of what is resident — after which decode
            // ran 20% slower at every depth. The quarter is what leaves
            // that room.
            //
            // The quarter is the floor. Where the driver reports what this
            // process may still allocate without eviction (the memory
            // budget), the pool takes what that leaves after the planned
            // weights, the streaming region and a reserve for the prefill's
            // transient scratch — on a card the weights half fill, that is
            // two to three times the quarter, and the ceiling with it. The
            // budget is the driver's own figure and knows the other tenants
            // and the heap's real size, which no fraction of a nominal
            // capacity does. A pool sized this way leaves the driver's usage
            // under its budget through a long prompt with nothing moved to
            // host memory and decode unchanged; a pool past the budget has
            // part of the process moved into host memory, read across the
            // bus, and every kernel slows with it.
            let device_budget = kv_device_budget;
            // A draft model's cache follows every context the pages hold,
            // row for row, in a mirror of its own: the pages take the
            // served model's share of each token's bytes.
            let device_budget = device_budget.map(|budget| {
                let (Some(target), Some(draft)) = (&footprint, &draft_footprint) else {
                    return budget;
                };
                let pair = target.kv_bytes_per_step + draft.kv_bytes_per_step;
                if pair == 0 {
                    return budget;
                }
                (budget as u128 * target.kv_bytes_per_step as u128 / pair as u128) as u64
            });
            // The ring layers' mirrors are per request, not per page: every
            // slot holds its own whatever the pool's size, so they come out
            // of the pages' budget first.
            let device_budget = device_budget.map(|budget| {
                let rings = footprint
                    .as_ref()
                    .map_or(0, |f| f.kv_fixed_bytes.saturating_mul(conf.slots as u64));
                if rings > 0 {
                    log::info!(
                        "orangu-server: [kv] {} of the device pages' budget goes to the windowed \
                         layers' rings ({} slot{}); the pages hold the rest",
                        orangu::format::format_bytes(rings),
                        conf.slots,
                        if conf.slots == 1 { "" } else { "s" },
                    );
                }
                budget.saturating_sub(rings)
            });
            // `F32` when there is no device: the width only matters for the
            // device bound, which is `None` in that case and never consulted.
            let storage = backend.as_wgpu().map_or(
                engine::backend::vulkan_shaders::KvStorage::F32,
                |w| w.kv_storage(),
            );
            let pages = engine::kv_pool::KvPool::pages_within(
                budget,
                device_budget,
                &layers,
                page_tokens,
                host_formats,
                storage,
            );
            if pages == 0 {
                return None;
            }
            let mut pool = engine::kv_pool::KvPool::with_formats(
                pages,
                page_tokens,
                layers,
                engine::kv_pool::policy_from_env(),
                host_formats,
            );
            if let Some(formats) = host_formats {
                log::info!(
                    "orangu-server: [kv] sealed pages hold keys as {:?} and values as {:?}",
                    formats.k,
                    formats.v
                );
            }
            // Device pages, once for the process. This is what makes a shared
            // prefix cost one mirror instead of one per request — the per-slot
            // mirrors it replaces were the reason a four-slot server advertised
            // a quarter of the context.
            //
            // The block table is sized for every sequence holding a full
            // pool's worth of pages at once, which cannot happen (they draw on
            // one pool) but is the bound that cannot be exceeded, and it is
            // four bytes an entry. A slot holds two sequences: the request it
            // runs and the conversation it retained from its last one, which
            // stays until the request ends. A sequence the table has no room
            // for is declined from the pool and runs on a cache of its own.
            if let Some(wgpu) = backend.as_wgpu() {
                let (device, queue) = wgpu.device_and_queue();
                let entries = pool.num_pages() * conf.slots * 2;
                if pool.attach_device(device, wgpu.kv_storage(), entries) {
                    pool.keep_queue(queue);
                    log::info!(
                        "orangu-server: [kv] device pages — {:.2} GiB across {} layers",
                        pool.device_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                        pool.layers().len(),
                    );
                }
            }
            log::info!(
                "orangu-server: [kv] paged cache — {} pages of {page_tokens} tokens ({} tokens total, {:.2} GiB host), policy {:?}",
                pool.num_pages(),
                pool.token_capacity(),
                pool.host_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                pool.policy(),
            );
            if let Some(wgpu) = backend.as_wgpu() {
                wgpu.report_device_memory("vulkan");
            }
            let index = engine::prefix_index::PrefixIndex::new(page_tokens);
            let pool = Arc::new(pool);
            release_idle_device_pages(&pool);
            Some((pool, Arc::new(index)))
        })
        .flatten();
    if host_formats.is_some() && paged_kv.is_none() {
        log::warn!(
            "orangu-server: [kv] kv_cache has no effect here: only a paged cache has sealed pages"
        );
    }
    // What one contiguous request may hold on the device, now that both the
    // weights and the pool's own device pages are placed — see
    // `engine::generate::set_kv_device_token_ceiling`. A request's answer is
    // cut to fit under this, and a prompt that leaves no room under it is
    // refused with an error rather than allowed to grow its mirror until the
    // driver resets the card.
    //
    // `None` unless every part of the sum is known: no device, unknown VRAM,
    // or a model whose KV geometry gives no per-token cost all mean "nothing
    // to bound by", and a bound invented from a missing number would refuse
    // requests this device can serve.
    let kv_ceiling = match paged_kv.as_ref() {
        // With a pool, one request may hold what the pool holds — no more.
        //
        // Not arithmetic on what is left after the pool's own pages, which is
        // the number that looks right and measures wrong. That subtraction
        // reads as roughly three times the pool, and a device measured this
        // way is reliably lost well before reaching it: VRAM sits within a few
        // percent of full through any sizeable request, and what kills it is
        // not an allocation that fails but a submission that stalls while the
        // driver pages, until its reset timeout expires and the context is
        // torn down. Headroom that the driver needs to keep working is not
        // headroom a KV cache may spend.
        //
        // The pool's own capacity is already this deployment's answer to "how
        // much KV working set fits here", derived from *this machine's* device
        // headroom and this model's KV geometry by `KvPool::pages_within` —
        // so this scales with the card rather than being a number written down
        // for one of them. Holding a single request to it says the same thing
        // about one request, and stays inside the range that measured stable.
        Some((pool, _)) => Some(pool.token_capacity()),
        // Without a pool there is nothing else on the device competing for
        // this, and the arithmetic is what it has always been.
        None => footprint
            .as_ref()
            .filter(|_| backend.as_wgpu().is_some())
            .and_then(|footprint| {
                let headroom = backend
                    .as_wgpu()
                    .and_then(|wgpu| footprint.headroom_on(wgpu.device_in_use()))?;
                footprint.kv_tokens_in(headroom)
            }),
    };
    // Said out loud, because the report above has just quoted a much larger
    // number — the room the weights leave — and an operator reading only that
    // one would be surprised by a refusal at a quarter of it.
    if let Some(tokens) = kv_ceiling {
        log::info!(
            "orangu-server: [kv] one request may hold up to {tokens} tokens of context; \
             an answer stops there, and a longer prompt is refused rather than risking the device"
        );
        let q8_on_device = backend
            .as_wgpu()
            .is_some_and(|wgpu| wgpu.kv_storage().k != engine::kv_rows::RowFormat::Q8_0);
        let q8_on_host = model.reads_rows_only_through_attention()
            && (q8_on_device || (backend.is_cpu() && host_formats.is_none()));
        let host_limits = paged_kv.as_ref().is_some_and(|(pool, _)| {
            engine::kv_pool::KvPool::pages_in(
                host_kv_budget,
                pool.layers(),
                pool.page_tokens(),
                pool.host_formats(),
            ) <= pool.num_pages()
        });
        let advice = small_context_advice(host_limits, q8_on_host, q8_on_device);
        if let Some(warning) = small_context_warning(tokens, model.config().n_ctx_train, advice) {
            log::warn!("{warning}");
        }
    }
    engine::generate::set_kv_device_token_ceiling(kv_ceiling);
    http::compaction::set_default(conf.context_compaction);

    if engine::kv_pool::paged_kv_enabled() && !paged_supported {
        log::info!(
            "orangu-server: [kv] paged cache off — this device's attention \
             kernels (GQA or flash split) have no paged form yet"
        );
    } else if engine::kv_pool::paged_kv_enabled() && paged_kv.is_none() && !encoder_only {
        // Said out loud rather than silently falling back: an operator who
        // asked for the pool and did not get one should learn it here, not
        // from a hit rate that never moves.
        log::warn!(
            "orangu-server: [kv] paged cache on but the memory budget does not hold one page; running with per-request caches"
        );
    }

    // Durable version of that pool (`ORANGU_PREFIX_CACHE_DIR=<dir>`), so a
    // conversation survives a restart instead of re-prefilling. On a model
    // whose experts stream, a re-prefill is not just recomputed attention: it
    // re-reads every expert the replayed positions touched, which is the
    // dominant cost. Separately opt-in from the pool itself because a snapshot
    // is a whole `KvCache` per entry — hundreds of MB at real context lengths,
    // and nobody should discover that by finding their disk full.
    //
    // The fingerprint is `slot_store`'s, so a snapshot can never be read back
    // for a different model: that would match on token ids and answer from
    // another model's state, which is plausible-looking rather than obviously
    // broken.
    let prefix_cache_dir = std::env::var_os("ORANGU_PREFIX_CACHE_DIR")
        .filter(|_| prefix_cache.is_some())
        .map(std::path::PathBuf::from);
    let prefix_fingerprint = engine::slot_store::SlotStore::fingerprint(
        &architecture,
        &model_label,
        &model.new_kv_cache(1).structure_tag(),
    );
    http::public_net::set_private_allowed(conf.fetch_private);
    // What earlier runs of this model reused, to warm after serving starts.
    let warm_prefixes = (!partial
        && engine::warm_prefixes::enabled(conf.prefix_warmup)
        && role.allows_generation())
    .then(|| engine::warm_prefixes::path_for(&prefix_fingerprint))
    .flatten()
    .map(|path| engine::warm_prefixes::init(path, &prefix_fingerprint));
    if let (Some(pool), Some(dir)) = (prefix_cache.as_ref(), prefix_cache_dir.as_ref()) {
        let loaded = pool.load_from(dir, &prefix_fingerprint);
        if loaded > 0 {
            log::info!(
                "orangu-server: prefix cache restored {loaded} entries from {}",
                dir.display()
            );
        }
    }

    // Durable per-slot KV-cache persistence (`engine::slot_store`), backing
    // the `POST /slots/{id}?action=save|restore` endpoints. **On by default**;
    // set `ORANGU_NO_SLOT_SAVE` to disable it. Reuse of a restored prefix goes
    // through the same `copy_prefix_from` path the (opt-in) `ORANGU_PREFIX_CACHE`
    // pool uses; the opt-out exists for the same reason that pool is cautious —
    // a bug in prefix matching would silently produce a *wrong* generation, not
    // just a slow one — but persistence is only ever exercised when a client
    // explicitly saves/restores a slot, so it stays dormant unless used. The
    // `<fingerprint>` directory component ties every saved file to this exact
    // model architecture, label, and KV structure, so a snapshot can never be
    // restored into a different model. `None` here (disabled, or `$HOME`
    // unresolvable) makes the endpoints report "not supported," matching a
    // llama.cpp server started without `--slot-save-path` — which is exactly
    // what the orangu client already degrades against.
    let slot_store = (!crate::engine::env::flag_on("ORANGU_NO_SLOT_SAVE"))
        .then(|| {
            let structure_tag = model.new_kv_cache(1).structure_tag();
            let fingerprint = engine::slot_store::SlotStore::fingerprint(
                &architecture,
                &model_label,
                &structure_tag,
            );
            engine::slot_store::SlotStore::new(slots.total(), fingerprint).map(Arc::new)
        })
        .flatten();

    // The served model's own multi-token-prediction head: the one in its
    // file, else one that shipped beside its weights. Nothing asks for it: a
    // head is part of the model's own release, `orangu-server download`
    // fetches it with the weights, and the only reason it is not simply
    // always on is that most models have none. `ORANGU_NO_MTP` turns it off —
    // the control arm an A/B of drafting needs, and the way out if a head
    // ever costs more than it saves.
    let head_source = dflash_head.map(HeadSource::Beside).or_else(|| {
        if carries_mtp_head(&loaded) {
            // Where this model's passes export no state for a head to read,
            // there is nothing to attach and nothing wrong with the file.
            model.mtp_state_width().map(|_| HeadSource::Within)
        } else {
            mtp_head_path(&weights_source).map(HeadSource::Beside)
        }
    });
    let mtp = match head_source {
        Some(source) if !crate::engine::env::flag_on("ORANGU_NO_MTP") => {
            // Set when the head was left untimed on a cold start, so the log
            // does not call it slower.
            let untimed = std::cell::Cell::new(false);
            let attach = || -> Result<Option<engine::generate::MtpDraft>> {
                let head = load_mtp_head(
                    &source,
                    &weights_source,
                    model.as_ref(),
                    &backend,
                    head_draft_tokens(model.as_ref(), &conf),
                )?;
                // Same probe, same reason as the draft-model pair below:
                // verification is one multi-position forward, and an
                // architecture that cannot run one would fail every
                // generation rather than fail to start. The state-exporting
                // form specifically, because that is the one a head's
                // verification actually calls — probing the other would
                // answer a question nobody asked.
                supports_multi_position_with_states(model.as_ref(), &architecture)?;
                // A head in the model's own file came with the model rather
                // than being put beside it, so it has to earn its place,
                // unless a draft length was asked for. So does one whose
                // model's verify costs far more than a step.
                if (matches!(source, HeadSource::Within) || head.head.drafts_by_confidence())
                    && !draft_tokens_set(&conf)
                {
                    let longest = head.tokens;
                    // Kept per model, device and build like the kernel
                    // choices: the probe runs a dozen passes over the whole
                    // model. 0 keeps "decode without the head".
                    let what = format!("mtp-draft-{longest}");
                    let key = engine::probe_cache::model_key();
                    let kept = key
                        .and_then(|k| engine::probe_cache::count(&what, k))
                        .filter(|&n| n <= longest);
                    let tokens = match kept {
                        Some(n) => (n > 0).then_some(n),
                        // Timed on a model still on storage, the head would
                        // be judged by the disk; this run decodes without it.
                        None if engine::probe_cache::cold_start() => {
                            untimed.set(true);
                            None
                        }
                        None => {
                            let (tokens, warm) = engine::head_probe::draft_length(
                                model.as_ref(),
                                head.head.as_ref(),
                                longest,
                            )
                            .context("timing the draft head")?;
                            if let Some(k) = key {
                                if warm {
                                    engine::probe_cache::keep_count(
                                        &what,
                                        k,
                                        tokens.unwrap_or(0),
                                        &[],
                                    );
                                } else {
                                    log::info!(
                                        "orangu-server: [adapt] multi-token-prediction head: not \
                                         kept in the probe cache — its timed rounds read the \
                                         model from storage, so the next start measures it again"
                                    );
                                }
                            }
                            tokens
                        }
                    };
                    return Ok(tokens.map(|tokens| engine::generate::MtpDraft { tokens, ..head }));
                }
                Ok(Some(head))
            };
            match attach() {
                Ok(None) if untimed.get() => {
                    log::info!(
                        "orangu-server: multi-token-prediction head {} not used on this start: \
                         the model is still being read from storage, so it was not timed; a \
                         start with the model in memory times it",
                        source.label()
                    );
                    None
                }
                Ok(None) => {
                    log::info!(
                        "orangu-server: multi-token-prediction head {} not used: decoding \
                         without it is faster on this machine",
                        source.label()
                    );
                    None
                }
                Ok(Some(head)) => {
                    log::info!(
                        "orangu-server: multi-token-prediction head {} attached ({} drafted \
                         tokens per verification)",
                        head.label,
                        head.tokens
                    );
                    Some(Arc::new(head))
                }
                // **Never fatal.** A head is a speed-up over a path that
                // works without it, so nothing about one failing is a reason
                // to refuse to serve the model it belongs to. Said out loud,
                // though: a silently absent head is a feature nobody can
                // tell from a slow one.
                Err(err) => {
                    log::warn!(
                        "orangu-server: multi-token-prediction head {} not attached: {err:#}",
                        source.label()
                    );
                    None
                }
            }
        }
        _ => None,
    };

    // `[workers]`: this process's place in a tree of nodes sharing one
    // model (`crate::workers`). With the section it listens for a parent;
    // with workers of its own, and a model that can be split, it plans the
    // layers over them and serves through a `DelegatingModel`. The slot
    // store stays: a slot's retained conversation hands its session on the
    // workers to the slot's next request (`KvCache::take_remote_prefix`),
    // so a chat's next turn prefills only what is new. The prefix pool is
    // on unless `ORANGU_PREFIX_CACHE=0`: each entry keeps a session of its
    // own on every worker, which a worker makes room for beside the two per
    // slot and keeps until this node drops the entry — oldest first, when a
    // worker has no room for a prompt (`DelegatingModel::attach_prefix_cache`).
    // Paged KV is off: the pages are this process's alone. A draft model
    // stays: its rollbacks go through the cache, which reaches the workers.
    let (model, prefix_cache, slot_store, paged_kv, mtp, draft, warm_prefixes, switch) = match &conf
        .workers
    {
        Some(workers_conf) => {
            let quant = quantization
                .clone()
                .or_else(|| model_label.rsplit_once(':').map(|(_, tag)| tag.to_string()))
                .unwrap_or_else(|| workers::identity::quantization_of(weights_source.path()));
            let n_ctx = requested_context(args.context, conf.context)
                .unwrap_or(model.config().n_ctx_train)
                .min(model.config().n_ctx_train);
            // The metrics listener's effective address, as `main` binds
            // it below: what this node reports as its scrape target.
            let metrics_host = match conf.metrics_host_explicit {
                true => conf.metrics_host.as_str(),
                false => args.listen.host.as_deref().unwrap_or(&conf.host),
            };
            // One kept on this machine is no target for anybody else.
            let metrics_reachable =
                conf.metrics_access.allow_open || !config::is_public_host(metrics_host);
            let metrics_port = match metrics_reachable {
                true => args.listen.metrics.unwrap_or(conf.metrics),
                false => 0,
            };
            let node = start_workers_node(
                workers_conf,
                &model,
                // The very mapping the model reads through: the node lets go
                // of the pages of layers its plan moves elsewhere, which a
                // second mapping of the same file could not do for this one.
                loaded,
                &backend,
                &model_label,
                &quant,
                n_ctx,
                slots.total(),
                conf.prompt_weights,
                &backend_label,
                metrics_host,
                metrics_port,
                (args.listen.port.unwrap_or(conf.port), conf.tls.is_some()),
                // A picture or video model's text encoder is not split:
                // such a node serves only as a worker.
                image.is_none() && video.is_none(),
                // The file it runs, for nodes of its channel that fetch the
                // model in part: not a picture or video model's encoder.
                match &weights_source {
                    ModelSource::File(path) if image.is_none() && video.is_none() => {
                        Some(path.as_path())
                    }
                    _ => None,
                },
            )?;
            workers::node::set_global(node.clone());
            match node.delegating_model() {
                // Generation and embeddings both; a picture or video
                // model's text encoder is not split.
                Some(delegating) if image.is_none() && video.is_none() => {
                    // A draft model runs here, beside the embedding and the
                    // head, and its guesses are checked in one multi-position
                    // forward through the tree, rolled back where they miss —
                    // both of which reach the workers. An MTP head reads the
                    // last layer's hidden state at every position, which a
                    // tree does not bring back. While the plan uses no
                    // worker the model's own paths serve (`ServingSwitch`),
                    // and those keep the head.
                    if mtp.is_some() {
                        log::info!(
                            "orangu-server: the multi-token-prediction head drafts while this \
                             node serves alone; while [workers] spreads the model over other \
                             nodes it is set aside, and a draft_model drafts instead"
                        );
                    }
                    // The model alone, with what the tree turns off, for `POST
                    // /props` to switch to.
                    let switch = Arc::new(engine::generate::ServingSwitch::new(
                        engine::generate::Serving {
                            model,
                            mtp,
                            prefix_cache,
                            paged_kv,
                        },
                    ));
                    workers::node::attach_serving(switch.clone());
                    let tree_prefix_cache = crate::engine::env::flag_on_unless_disabled(
                        "ORANGU_PREFIX_CACHE",
                    )
                    .then(|| {
                        Arc::new(engine::prefix_cache::PrefixCache::new(PREFIX_CACHE_ENTRIES))
                    });
                    if let Some(pool) = &tree_prefix_cache {
                        delegating.attach_prefix_cache(pool);
                    }
                    let delegating: Arc<dyn ModelForward> = delegating;
                    (
                        delegating,
                        tree_prefix_cache,
                        slot_store,
                        None,
                        None,
                        draft,
                        None,
                        Some(switch),
                    )
                }
                _ => (
                    model,
                    prefix_cache,
                    slot_store,
                    paged_kv,
                    mtp,
                    draft,
                    warm_prefixes,
                    None,
                ),
            }
        }
        None => (
            model,
            prefix_cache,
            slot_store,
            paged_kv,
            mtp,
            draft,
            warm_prefixes,
            None,
        ),
    };

    // Slots a coordinator saved when it swapped this model out, back before
    // the prefix warm-up starts: the warm-up then fills its prefix from the
    // restored conversation instead of prefilling it.
    if let Some(prefix) = std::env::var("ORANGU_SLOT_RESTORE")
        .ok()
        .filter(|p| !p.is_empty() && p != "0")
        && let Some(store) = &slot_store
    {
        let restored = store.restore_all(&prefix);
        if let Some((pool, index)) = &paged_kv {
            match store.restore_pool(pool, index, &format!("{prefix}-pool.bin")) {
                Ok(0) => {}
                Ok(pages) => engine::adapt::note(
                    "pool restore",
                    format!("{pages} page(s) of {} tokens", pool.page_tokens()),
                    format!("from the {prefix}-pool.bin file a swap saved"),
                ),
                Err(err) => log::warn!("orangu-server: the pool was not restored: {err}"),
            }
        }
        let tokens: usize = restored.iter().sum();
        if tokens > 0 {
            engine::adapt::note(
                "slot restore",
                format!(
                    "{tokens} tokens across {} slot(s)",
                    restored.iter().filter(|&&n| n > 0).count()
                ),
                format!("from the {prefix}-<slot>.bin files a swap saved"),
            );
        }
    }
    let recurrent = model.new_kv_cache(1).has_recurrent();
    let delegates = switch.is_some();
    let vision = load_vision(
        &source,
        &conf,
        architecture_key.as_deref(),
        model.config().n_embd,
        &tokenizer,
        &backend,
    )?;
    let speech = speech.map(Arc::new);
    let tts = tts_loaded;
    // Start-up's reads are done: later ones are not recorded as reads made
    // before a tuning profile was installed.
    engine::backend::tuning_profile::settled();
    let engine = Arc::new(Engine {
        paged_kv: paged_kv.clone(),
        metrics: Arc::new(engine::metrics::ServerMetrics::new()),
        model,
        draft,
        mtp,
        tokenizer,
        recurrent,
        chat_template: chat_template_source
            .clone()
            .map(|source| Arc::new(engine::chat_template::ChatTemplate::new(source))),
        chat_template_source,
        slots,
        prefix_cache,
        decode_batcher: Arc::new(engine::decode_batch::DecodeBatcher::new()),
        slot_store,
        role,
        reasoning_effort,
        // Progress is for a console someone is watching: a file gets each
        // request's completed line and nothing in between, and a daemon on
        // the console has `/dev/null` for a stdout.
        live_stats: conf.log.is_console() && !args.daemon,
        context_shift: conf.context_shift,
        image,
        video,
        audio: tts,
        speech,
        vision,
        switch,
    });

    // `all` (the default) and its `*` alias become `0.0.0.0` here — see
    // `config::resolve_bind_host`; every other value is a literal address
    // `bind` gets as written.
    // Bound here, *after* the model is loaded, which is what lets a failed
    // handover fall back: the overwhelmingly common failure — this model
    // cannot be loaded — happens above, with the descriptors handed over by
    // the previous image still untouched and ready to be passed on again.
    //
    // `adopt_or_bind`, not `bind`: on a handover these sockets are already
    // listening and were kept open across the exec, so the port is never
    // released and nothing can take it in between. On an ordinary start
    // there is nothing to adopt and it binds.
    let (api_listener, web_listener, metrics_listener) = bind_listeners(&args.listen, &conf)?;

    if args.daemon {
        daemon::ready().context("failed to start as a daemon")?;
    }

    if let ModelSource::File(path) = &source
        && workers::fetch::partial().is_none()
    {
        // Only a completely prepared server counts as use. Resolution alone
        // (`show`, `plan`, shell completion), or a load that later fails to
        // build its backend or bind its listener, must not change the date.
        if let Err(err) = orangu::model_registry::record_used(&model_label, path) {
            log::warn!("warning: could not update ~/.orangu/models: {err:#}");
        }
    }

    // Read the model files ahead, in the background, so any idle time
    // before the first requests becomes the read rather than leaving it to
    // their page faults — on a slow disk, minutes of a cold first request.
    if reads_through_mappings && let Some(bytes) = engine::page_cache::prefetch_registered() {
        log::info!(
            "orangu-server: reading the model files ahead ({}) while idle",
            orangu::format::format_bytes(bytes)
        );
    }
    // The text encoder's weights reach their device on first use. Placed
    // here, once the server answers, a cold disk's minute of reading is idle
    // time rather than start-up; a picture asked for meanwhile waits for it.
    if let Some(image) = engine.image.clone() {
        std::thread::Builder::new()
            .name("encoder-warm".to_string())
            .spawn(move || {
                let started = std::time::Instant::now();
                match image.warm_encoder() {
                    Ok(()) => log::info!(
                        "orangu-server: [image] text encoder ready in {:.1}s",
                        started.elapsed().as_secs_f64()
                    ),
                    Err(err) => {
                        log::warn!("orangu-server: [image] text encoder warm-up failed: {err:#}")
                    }
                }
            })
            .context("starting the text encoder warm-up")?;
    }

    Ok(Prepared {
        workers_banner: workers_banner(&conf),
        api_key: conf.api_key.clone(),
        web_password: conf.web_password().map(str::to_string),
        web_keycloak: conf.web_access.keycloak.clone(),
        web_allowed_hosts: conf.web_access.allowed_hosts.clone(),
        metrics_allowed_hosts: metrics_allowed_hosts(&conf),
        api_data: conf.api_data.clone(),
        virtual_models,
        web_search: conf.web_search.clone(),
        code_execution: conf.code_execution.clone(),
        tls: conf.tls.clone(),
        engine,
        // The tree's pool holds rows on the workers, which a snapshot
        // cannot carry.
        prefix_cache_snapshot: prefix_cache_dir
            .filter(|_| !delegates)
            .map(|dir| (dir, prefix_fingerprint)),
        warm_prefixes,
        model_label,
        quantization,
        architecture,
        backend_label,
        model_path: path,
        models_dir: conf.models,
        config_path,
        listen_override: reexec::Listen {
            host: args.listen.host.clone(),
            api: args.listen.port,
            web: args.listen.web,
            metrics: args.listen.metrics,
        },
        role,
        reexec: conf.reexec,
        delete: conf.delete,
        download: conf.download,
        bundle: match source {
            ModelSource::Embedded(bundle) => Some(bundle),
            ModelSource::File(_) => None,
        },
        mcp_servers: conf.mcp_servers,
        gpu_tuning,
        gpu_tuning_summary,
        wgpu_backend,
        workspace,
        api_listener,
        web_listener,
        metrics_listener,
    })
}

/// What [`prepare`] hands [`prepare_audio`] once it knows the model is a
/// speech generator or a speech-to-text model.
struct AudioStart<'a> {
    listen: &'a ListenFlags,
    daemon: bool,
    threads_flag: Option<&'a str>,
    conf: config::ServerConfiguration,
    source: ModelSource,
    path: PathBuf,
    model_label: String,
    quantization: Option<String>,
    config_path: Option<PathBuf>,
    role: config::Role,
    reasoning_effort: Option<String>,
    workspace: PathBuf,
}

/// [`prepare`] for a `qwen3tts` or a speech-to-text model, with the other
/// of the two when `tts` or `speech` names one: loaded on the CPU — a
/// speech step is one row through each layer, which the CPU runs ahead of
/// a device's per-call cost — and the engine around them, whose `model` is
/// a placeholder the text endpoints never reach.
fn prepare_audio(start: AudioStart<'_>) -> Result<Prepared> {
    let AudioStart {
        listen,
        daemon,
        threads_flag,
        conf,
        source,
        path,
        model_label,
        quantization,
        config_path,
        role,
        reasoning_effort,
        workspace,
    } = start;
    if let ModelSource::Embedded(_) = &source {
        bail!(
            "a speech model cannot be bundled: it is read from its own file, and a qwen3tts \
             model needs its codec and voices beside it"
        );
    }
    let threads = configure_cpu_threads(threads_flag, conf.threads)?;
    log::info!(
        "orangu-server: speech models run on {} CPU worker(s)",
        match threads {
            WorkerPool::Sized(n) | WorkerPool::BigCores(n) => n,
            WorkerPool::Default => rayon::current_num_threads(),
        }
    );
    let gguf = source.gguf()?;
    let named = orangu::model_spec::architecture_of(&gguf);
    let hears = named
        .as_deref()
        .is_some_and(engine::speech::is_speech_architecture);
    let (pipeline, speech) = if hears {
        let served = load_speech_from(&path, model_label.clone())?;
        (load_tts(&conf)?, Some(Arc::new(served)))
    } else {
        (
            Some(load_tts_from(&conf, &path)?),
            load_speech(&conf)?.map(Arc::new),
        )
    };
    let reads_text = named.as_deref() != Some(engine::speech::tinyasr::ARCH);
    let tokenizer = if reads_text {
        Tokenizer::from_gguf(&gguf)
    } else {
        Tokenizer::empty()
    };
    let tokenizer = Arc::new(tokenizer.context("building tokenizer")?);
    let loaded = if hears {
        LoadedModel::open_companion(&path)
    } else {
        LoadedModel::open(&path)
    }
    .context("reading the speech model's shape")?;
    let architecture = named.unwrap_or_else(|| loaded.config.architecture.clone());
    let model: Arc<dyn ModelForward> = Arc::new(engine::audio::placeholder::Placeholder::new(
        loaded.config.clone(),
    ));
    drop(loaded);
    // Start-up's reads are done: later ones are not recorded as reads made
    // before a tuning profile was installed.
    engine::backend::tuning_profile::settled();
    let engine = Arc::new(Engine {
        paged_kv: None,
        metrics: Arc::new(engine::metrics::ServerMetrics::new()),
        model,
        draft: None,
        mtp: None,
        tokenizer,
        recurrent: false,
        chat_template: None,
        chat_template_source: None,
        slots: SlotPool::with_queue_limit(conf.slots, conf.queue_limit),
        prefix_cache: None,
        decode_batcher: Arc::new(engine::decode_batch::DecodeBatcher::new()),
        slot_store: None,
        role,
        reasoning_effort,
        live_stats: conf.log.is_console() && !daemon,
        context_shift: conf.context_shift,
        image: None,
        video: None,
        audio: pipeline,
        speech,
        vision: None,
        switch: None,
    });
    let (api_listener, web_listener, metrics_listener) = bind_listeners(listen, &conf)?;
    if daemon {
        daemon::ready().context("failed to start as a daemon")?;
    }
    if let Err(err) = orangu::model_registry::record_used(&model_label, &path) {
        log::warn!("warning: could not update ~/.orangu/models: {err:#}");
    }
    Ok(Prepared {
        workers_banner: None,
        api_key: conf.api_key.clone(),
        web_password: conf.web_password().map(str::to_string),
        web_keycloak: conf.web_access.keycloak.clone(),
        web_allowed_hosts: conf.web_access.allowed_hosts.clone(),
        metrics_allowed_hosts: metrics_allowed_hosts(&conf),
        api_data: conf.api_data.clone(),
        virtual_models: Vec::new(),
        web_search: conf.web_search.clone(),
        code_execution: conf.code_execution.clone(),
        tls: conf.tls.clone(),
        engine,
        prefix_cache_snapshot: None,
        warm_prefixes: None,
        model_label,
        quantization,
        architecture,
        backend_label: "CPU".to_string(),
        model_path: path,
        models_dir: conf.models,
        config_path,
        listen_override: reexec::Listen {
            host: listen.host.clone(),
            api: listen.port,
            web: listen.web,
            metrics: listen.metrics,
        },
        role,
        reexec: conf.reexec,
        delete: conf.delete,
        download: conf.download,
        bundle: None,
        mcp_servers: conf.mcp_servers,
        gpu_tuning: None,
        gpu_tuning_summary: None,
        wgpu_backend: None,
        workspace,
        api_listener,
        web_listener,
        metrics_listener,
    })
}

/// Binds (or, on a handover, adopts) the API's listener, the web console's
/// and the metrics listener — the addresses `--host`/`--port`/`--web`/
/// `--metrics` name over the configuration's.
fn bind_listeners(
    listen: &ListenFlags,
    conf: &config::ServerConfiguration,
) -> Result<(
    std::net::TcpListener,
    Option<std::net::TcpListener>,
    Option<std::net::TcpListener>,
)> {
    let inherited = reexec::inherited();
    // `--host`/`--port`/`--web` override whatever the config file (or, for a
    // bundle, `config::bundled_configuration`) resolved to. Where to listen is
    // the setting that is routinely per-*run* rather than per-machine — a
    // second server alongside one already on 8100, a port a firewall happens
    // to allow, a bundle that should be reachable from the LAN for one
    // afternoon — and for a bundle there may be no config file to edit at all.
    let host = listen.host.as_deref().unwrap_or(&conf.host);
    // The console follows `--host` only when it was following the API's
    // address anyway. A config that deliberately put it somewhere else keeps
    // it there — see `ServerConfiguration::web_host_explicit`; exposing the
    // API must never be a way to expose the console by accident.
    let web_host = match conf.web_host_explicit {
        true => conf.web_host.as_str(),
        false => host,
    };
    let bind_host = config::resolve_bind_host(host);
    let api_port = listen.port.unwrap_or(conf.port);
    let web_port = listen.web.unwrap_or(conf.web);
    let api_addr = format!("{bind_host}:{api_port}");
    let api_listener = reexec::adopt_or_bind(inherited.api, &api_addr)?;
    api_listener
        .set_nonblocking(true)
        .with_context(|| format!("failed to configure listener on {api_addr}"))?;

    let web_listener = if web_port != 0 {
        // `[web].host` when it names one, else the API's own — see
        // `ServerConfiguration::web_host`.
        let web_bind = config::resolve_bind_host(web_host);
        let open = conf.web_may_be_public();
        let listener = bind_guarded(inherited.web, web_bind, web_port, open)?;
        if !open && config::is_public_host(web_bind) {
            log::warn!(
                "orangu-server: the web console has no password, so only this machine can reach \
                 it: set [web].password or [keycloak] (or allow_open = yes) to serve it on {web_bind}"
            );
        }
        listener
            .set_nonblocking(true)
            .with_context(|| format!("failed to configure web UI listener on port {web_port}"))?;
        Some(listener)
    } else {
        None
    };

    // `[prometheus].port`/`--metrics`. `0` (the default) binds nothing.
    // Like the console, it follows `--host` only when `[prometheus].host` was
    // not set explicitly.
    let metrics_host = match conf.metrics_host_explicit {
        true => conf.metrics_host.as_str(),
        false => host,
    };
    let metrics_port = listen.metrics.unwrap_or(conf.metrics);
    let metrics_listener = if metrics_port != 0 {
        let metrics_bind = config::resolve_bind_host(metrics_host);
        let open = conf.metrics_access.allow_open;
        let listener = bind_guarded(inherited.metrics, metrics_bind, metrics_port, open)?;
        if !open && config::is_public_host(metrics_bind) {
            log::warn!(
                "orangu-server: the metrics port checks no key, so only this machine can reach \
                 it: set [prometheus].allow_open = yes to serve it on {metrics_bind}"
            );
        }
        listener.set_nonblocking(true).with_context(|| {
            format!("failed to configure metrics listener on port {metrics_port}")
        })?;
        Some(listener)
    } else {
        None
    };
    Ok((api_listener, web_listener, metrics_listener))
}

/// `[prometheus].allowed_hosts`, and `[workers].advertise_host`: the name this
/// node tells scrapers to call it by has to be one it answers to.
fn metrics_allowed_hosts(conf: &config::ServerConfiguration) -> Vec<String> {
    let advertised = conf
        .workers
        .as_ref()
        .and_then(|workers| workers.advertise_host.clone());
    conf.metrics_access
        .allowed_hosts
        .iter()
        .cloned()
        .chain(advertised)
        .collect()
}

/// Binds (or adopts) a listener that must not be reachable from other
/// machines unless `open`. When it isn't, and `host` would make it so, it is
/// served to this machine alone rather than failing a start whose API is
/// fine.
fn bind_guarded(
    inherited: Option<i32>,
    host: &str,
    port: u16,
    open: bool,
) -> Result<std::net::TcpListener> {
    let loopback = format!("{}:{port}", config::BUNDLED_HOST);
    let addr = match !open && config::is_public_host(host) {
        true => loopback.clone(),
        false => format!("{host}:{port}"),
    };
    let listener = reexec::adopt_or_bind(inherited, &addr)?;
    // An adopted listener is bound where the process before this one put it,
    // under the config of that time.
    if !open && !listener.local_addr()?.ip().is_loopback() {
        drop(listener);
        return reexec::adopt_or_bind(None, &loopback);
    }
    Ok(listener)
}

/// The root directory the server operates in: the `-w`/`--workspace`
/// argument, or (`None`) the current working directory — the same default
/// `orangu`'s own `--workspace` has, resolved by the same shared
/// [`orangu::workspaces::resolve_workspace_root`]: made absolute against the
/// current directory and normalized.
///
/// Unlike `orangu` — which resolves a workspace it is about to open a session
/// on, and would report a bad path at its first tool call anyway — a server
/// hands its root to requests it hasn't received yet, so a typo would only
/// surface much later, in whatever feature happens to use it first. Hence the
/// directory check here, at startup, while there's still a terminal to report
/// it on.
fn resolve_workspace(cli: Option<PathBuf>) -> Result<PathBuf> {
    let workspace = orangu::workspaces::resolve_workspace_root(cli)?;
    if !workspace.is_dir() {
        bail!(
            "workspace {} does not exist or is not a directory",
            workspace.display()
        );
    }
    Ok(workspace)
}

/// Whether a model label already names a tag of its own — the
/// `<user>/<model>:<quant>` spelling `--model` accepts (see
/// [`orangu::model_spec::ModelGroup::matches_label`]) — so the startup banner
/// appends the resolved quantization to a bare label only, never producing
/// `user/model:Q4_K_M:Q4_K_M`. Looked for in the last path segment rather
/// than the whole string, so a `:` somewhere in a directory name along a
/// model *path* isn't read as a tag.
fn label_carries_tag(label: &str) -> bool {
    label
        .rsplit(['/', '\\'])
        .next()
        .is_some_and(|last| last.contains(':'))
}

/// A bound listener's raw descriptor, for [`reexec::Handover`]. Zero on a
/// platform with no descriptors — where `Handover` is never built anyway,
/// since [`reexec::supported`] is `false` there.
fn listener_fd(listener: &tokio::net::TcpListener) -> i32 {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        listener.as_raw_fd()
    }
    #[cfg(not(unix))]
    {
        let _ = listener;
        0
    }
}

/// Whether the configuration file or `ORANGU_SPEC_DRAFT` sets how many
/// tokens a draft has.
fn draft_tokens_set(conf: &ServerConfiguration) -> bool {
    conf.draft_tokens_set || std::env::var_os("ORANGU_SPEC_DRAFT").is_some()
}

/// How many tokens a model's own head drafts: [`draft_tokens`] where
/// `ORANGU_SPEC_DRAFT` or the file sets it, the model's preferred length
/// (`ModelForward::head_draft_tokens`) otherwise.
fn head_draft_tokens(model: &dyn ModelForward, conf: &ServerConfiguration) -> usize {
    let set = draft_tokens_set(conf);
    match model.head_draft_tokens() {
        Some(n) if !set => n,
        _ => draft_tokens(conf.draft_tokens),
    }
}

/// How many tokens the draft proposes per verification: the config key,
/// overridden for one run by `ORANGU_SPEC_DRAFT` — the variable the
/// prompt-lookup path already used, kept so a sweep of drafting depth reads
/// the same whichever drafter is in play.
fn draft_tokens(configured: usize) -> usize {
    std::env::var("ORANGU_SPEC_DRAFT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(configured)
}

/// Runs `load` on a thread named `name`, for [`join_load`].
fn spawn_load<T: Send + 'static>(
    name: &str,
    load: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<std::thread::JoinHandle<Result<T>>> {
    std::thread::Builder::new()
        .name(name.to_string())
        .spawn(load)
        .with_context(|| format!("starting {name}"))
}

/// What a [`spawn_load`] thread loaded, its error as this start's own.
fn join_load<T>(handle: std::thread::JoinHandle<Result<T>>, what: &str) -> Result<T> {
    handle
        .join()
        .map_err(|_| anyhow!("loading {what} panicked"))?
}

/// `[orangu-server].speech`, on the CPU until [`place_speech_encoder`]
/// moves its encoder.
fn load_speech(conf: &config::ServerConfiguration) -> Result<Option<engine::speech::Served>> {
    let Some(spec) = conf.speech.as_deref() else {
        return Ok(None);
    };
    let (path, label) = orangu::model_spec::resolve_load_target(&conf.models, spec)
        .with_context(|| format!("resolving speech model '{spec}'"))?;
    load_speech_from(&path, label).map(Some)
}

fn load_speech_from(path: &Path, name: String) -> Result<engine::speech::Served> {
    let started = std::time::Instant::now();
    let backend: Arc<dyn Backend> = Arc::new(engine::backend::CpuBackend);
    let served = engine::speech::Served::load(path, name, backend)
        .context("loading the speech-to-text model")?;
    log::info!(
        "orangu-server: speech {} ({}, {} languages) loaded in {:.1} s",
        served.name,
        served.family(),
        served.languages().len(),
        started.elapsed().as_secs_f64()
    );
    Ok(served)
}

/// Moves `speech`'s encoder onto the chat model's device when it fits there
/// ([`speech_encoder_fits`]) and runs faster than on the CPU, and logs where
/// it runs. Its device bytes, or zero on the CPU.
fn place_speech_encoder(
    speech: &mut engine::speech::Served,
    backend: &Arc<dyn Backend>,
    backend_label: &str,
    kv: Option<&KvSizing>,
    serves: &KvServes,
) -> u64 {
    let needs = speech.encoder_footprint();
    let unsupported: Vec<String> = needs
        .types
        .iter()
        .filter(|&&t| !backend.supports_type(t))
        .map(|&t| ggml_type_name(t))
        .collect();
    let placed = if speech.encoder_needs_cpu() {
        Err(format!("a {} model runs there whole", speech.family()))
    } else if backend.is_host() {
        Err("the chat model runs on the CPU".to_string())
    } else if !unsupported.is_empty() {
        Err(format!(
            "{backend_label} has no kernel for its {} weights",
            unsupported.join(", ")
        ))
    } else if backend.split_device(0).is_some() {
        Err("the chat model is spread over several devices".to_string())
    } else {
        match (backend.as_wgpu(), kv) {
            (Some(wgpu), Some(kv)) => {
                speech_encoder_fits(kv, serves, needs.device_bytes()).and_then(|()| {
                    // A software rasterizer is only ever named, to run the device's path.
                    if wgpu.device_in_use().class == DeviceClass::Software {
                        return Ok(());
                    }
                    let (on_device, on_cpu) = speech.time_encoder_linear(backend.as_ref());
                    if on_device < on_cpu {
                        Ok(())
                    } else {
                        Err(format!(
                            "{backend_label} takes {:.1} ms for one of its linears and the CPU \
                             {:.1} ms",
                            on_device.as_secs_f64() * 1e3,
                            on_cpu.as_secs_f64() * 1e3
                        ))
                    }
                })
            }
            (Some(_), None) => Err(format!("{backend_label} does not report its memory")),
            _ => Err(format!("{backend_label} has no memory plan to count it in")),
        }
    };
    match placed {
        Ok(()) => {
            speech.run_encoder_on(backend.clone());
            log::info!(
                "orangu-server: speech encoder on {backend_label}: {} of weights, {} working",
                orangu::format::format_bytes(needs.weights),
                orangu::format::format_bytes(needs.working),
            );
            needs.device_bytes()
        }
        Err(why) => {
            log::info!("orangu-server: speech encoder on the CPU: {why}");
            0
        }
    }
}

/// What the server is set to hold in its device KV.
struct KvServes {
    slots: usize,
    /// One slot's windowed-layer rings.
    rings: u64,
    /// The configured context's pages, when one is configured.
    context: u64,
    /// KV bytes a step of the served model takes, and of its draft.
    steps: (u64, u64),
}

impl KvServes {
    /// The part of a device KV budget of `before` bytes that the slots and
    /// the context it serves rest on.
    fn needs(&self, before: u64) -> u64 {
        let slots = slots_that_fit(self.slots, self.rings, Some(before)) as u64;
        let rings = self.rings.saturating_mul(slots);
        let (target, draft) = self.steps;
        let pages = match (self.context, target) {
            (0, _) => 0,
            (context, 0) => context + rings,
            (context, _) => ((context + rings) as u128 * (target + draft) as u128)
                .div_ceil(target as u128) as u64,
        };
        pages.max(rings.saturating_mul(2)).min(before)
    }
}

/// Whether `encoder` device bytes fit beside the chat model with its KV
/// budget still holding every slot and the configured context it held
/// without them. `Err` says why not.
fn speech_encoder_fits(kv: &KvSizing, serves: &KvServes, encoder: u64) -> Result<(), String> {
    let needed = serves.needs(kv.budget(0)).max(kv.share());
    let free = kv.headroom.saturating_sub(kv.scratch);
    let free = kv.driver_leaves(0).map_or(free, |driver| driver.min(free));
    let room = free.saturating_sub(needed);
    if encoder <= room {
        Ok(())
    } else {
        Err(format!(
            "it needs {} of device memory and {} is left beside the chat model and its KV cache",
            orangu::format::format_bytes(encoder),
            orangu::format::format_bytes(room)
        ))
    }
}

/// `[orangu-server].tts`, with its codec and voices.
fn load_tts(conf: &config::ServerConfiguration) -> Result<Option<Arc<engine::audio::Pipeline>>> {
    let Some(spec) = conf.tts.as_deref() else {
        return Ok(None);
    };
    let (path, _) = orangu::model_spec::resolve_load_target(&conf.models, spec)
        .with_context(|| format!("resolving tts model '{spec}'"))?;
    load_tts_from(conf, &path).map(Some)
}

/// The `qwen3tts` model in `path`: its codec and voices found, the talker,
/// code predictor and codec loaded into `engine::audio::Pipeline`.
fn load_tts_from(
    conf: &config::ServerConfiguration,
    path: &Path,
) -> Result<Arc<engine::audio::Pipeline>> {
    if conf.codec.is_none() && conf.voices.is_none() {
        orangu::model_download::download_audio_companions(&conf.models, path, None)?;
    }
    let companions = engine::audio::Companions::locate(
        &conf.models,
        conf.codec.as_deref(),
        conf.voices.as_deref(),
    )?;
    log::info!(
        "orangu-server: qwen3tts codec {}",
        companions.codec.display()
    );
    for pack in &companions.voices {
        log::info!("orangu-server: qwen3tts voice pack {}", pack.display());
    }
    let started = std::time::Instant::now();
    let backend: Arc<dyn Backend> = Arc::new(engine::backend::CpuBackend);
    let pipeline = Arc::new(
        engine::audio::Pipeline::load(path, companions, backend, conf.audio.clone())
            .context("loading the speech model")?,
    );
    log::info!(
        "orangu-server: qwen3tts talker {} layers, code predictor {} layers; {} voice(s): {}; \
         {} Hz, {:.1} frames a second; loaded in {:.1} s",
        pipeline.talker_layers(),
        pipeline.predictor_layers(),
        pipeline.voices().len(),
        pipeline
            .voices()
            .iter()
            .map(|v| v.name.as_str())
            .collect::<Vec<_>>()
            .join(", "),
        pipeline.sample_rate(),
        pipeline.frame_rate(),
        started.elapsed().as_secs_f64(),
    );
    Ok(pipeline)
}

/// Loads the draft half of a speculative pair.
///
/// The vocabulary check is the whole reason this is not two lines. A draft
/// model proposes *token ids*, and the target verifies them against its own
/// logits — so two models whose id 1234 means different text do not fail, they
/// agree at chance and produce a slower version of the right answer, or agree
/// spuriously and produce a wrong one. There is no symptom to notice. Checked
/// once here, against the token strings rather than only the vocabulary size,
/// because two tokenizers of the same size that disagree about what is in them
/// is exactly the case a size comparison passes.
fn load_draft_model(
    models_dir: &Path,
    spec: &str,
    tokens: usize,
    target_tokenizer: &Tokenizer,
    backend: &Arc<dyn Backend>,
    backend_label: &str,
) -> Result<(
    engine::generate::DraftModel,
    Option<engine::footprint::DeviceFootprint>,
)> {
    let (path, label) = orangu::model_spec::resolve_load_target(models_dir, spec)
        .with_context(|| format!("resolving draft model '{spec}'"))?;
    let gguf = GgufFile::open(&path)?;
    let draft_tokenizer = Tokenizer::from_gguf(&gguf).context("building draft tokenizer")?;
    if let Some(mismatch) = vocabulary_mismatch(target_tokenizer, &draft_tokenizer) {
        bail!(
            "draft model {label} does not share the served model's vocabulary ({mismatch}). \
             Speculation compares token ids between the two, so a pair that disagrees about \
             what an id means produces wrong or needlessly slow output with nothing to see"
        );
    }
    let loaded = engine::loader::LoadedModel::open(&path).context("loading draft weights")?;
    // The same backend as the target: a draft is only worth having if it runs
    // where the target runs, and a pair split across a device boundary would
    // pay a transfer per drafted token. No device split either — a draft small
    // enough to be worth drafting with is small enough to place whole.
    let unsupported = engine::backend::unsupported_tensor_types(loaded.tensor_types(), &**backend);
    if !unsupported.is_empty() {
        bail!(
            "backend {backend_label} has no kernel for the draft model's tensor type(s) {}",
            unsupported.join(", ")
        );
    }
    let model = build_model(&loaded, backend).context("building draft model")?;
    // One sequence: the pool's pages are shared by the slots, and so is the
    // context the draft's caches follow.
    let footprint = backend.as_wgpu().map(|wgpu| {
        engine::footprint::DeviceFootprint::measure(
            &loaded,
            &model.new_kv_cache(1),
            Some(wgpu.kv_storage()),
            1,
        )
    });
    Ok((
        engine::generate::DraftModel {
            model,
            tokens,
            label,
        },
        footprint,
    ))
}

/// The vision tower for a `gemma4` model: `conf.vision` when it names one
/// (absolute or under `models`; `none` for none), else the `mmproj-*.gguf` beside the model — in its
/// directory, the one above, or a sibling revision's — whose projection is
/// the model's width. `None` for every other architecture.
fn load_vision(
    source: &ModelSource,
    conf: &config::ServerConfiguration,
    architecture: Option<&str>,
    n_embd: usize,
    tokenizer: &Tokenizer,
    backend: &Arc<dyn Backend>,
) -> Result<Option<Arc<engine::vision::Vision>>> {
    use engine::vision::Encoder;
    let (models_dir, vision) = (&conf.models, conf.vision.as_deref());
    if architecture != Some("gemma4") || vision == Some("none") {
        return Ok(None);
    }
    let path = match vision {
        Some(path) => {
            let path = PathBuf::from(path);
            let path = if path.is_absolute() {
                path
            } else {
                models_dir.join(path)
            };
            match Encoder::projector_width(&path) {
                Some(width) if width == n_embd => path,
                Some(width) => bail!(
                    "vision {} writes width {width}, not the model's {n_embd}",
                    path.display()
                ),
                None => bail!(
                    "vision {} is not a gemma-4 vision projector",
                    path.display()
                ),
            }
        }
        None => {
            let ModelSource::File(model) = source else {
                return Ok(None);
            };
            let mut dirs: Vec<PathBuf> =
                model.parent().into_iter().map(Path::to_path_buf).collect();
            dirs.extend(model.parent().and_then(Path::parent).map(Path::to_path_buf));
            dirs.extend(sibling_snapshot_dirs(model));
            let found = dirs
                .iter()
                .filter_map(|dir| std::fs::read_dir(dir).ok())
                .flatten()
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("mmproj") && n.ends_with(".gguf"))
                })
                .find(|p| Encoder::projector_width(p) == Some(n_embd));
            match found {
                Some(path) => path,
                None => {
                    log::info!(
                        "orangu-server: no vision projector beside the model — pictures are \
                         refused; `orangu-server download` fetches the mmproj with the model"
                    );
                    return Ok(None);
                }
            }
        }
    };
    let encoder = Encoder::load(&path, backend.clone(), conf.vision_tokens)?;
    let vision = engine::vision::Vision::new(encoder, &path, tokenizer)?;
    log::info!(
        "orangu-server: vision {} (up to {} tokens a picture)",
        path.display(),
        vision.max_tokens()
    );
    Ok(Some(Arc::new(vision)))
}

/// Every `snapshots/<commit>/` directory of the hub-cache repository `path`
/// belongs to, or empty when it is not in one.
fn sibling_snapshot_dirs(path: &Path) -> Vec<PathBuf> {
    let snapshots = path
        .ancestors()
        .find(|a| a.file_name().is_some_and(|n| n == "snapshots"));
    let Some(snapshots) = snapshots else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(snapshots) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|p| p.is_dir())
        .collect();
    // Deterministic, so two starts of one server pick the same head.
    dirs.sort();
    dirs
}

/// Whether `path` names a multi-token-prediction head — the `mtp-` prefix
/// the released heads carry, matching what `orangu::model_download` keeps out
/// of "the model" when it downloads them.
fn is_mtp_head_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(str::to_lowercase)
        .is_some_and(|name| name.starts_with("mtp-") && name.ends_with(".gguf"))
}

/// The multi-token-prediction head that ships beside `source`'s weights, if
/// one is there.
///
/// Looked for in an `MTP/` directory beside the model's own, which is where
/// the released heads sit — `orangu-server download` puts them there because
/// that is the layout the repository has. A bundled model carries one file
/// and no sidecars, so it never has a head.
///
/// **Sibling revisions are searched too**, and that is not thoroughness for
/// its own sake: a model downloaded before this server could use a head sits
/// in an older `snapshots/<commit>/` that has no `MTP/` at all, and the head
/// a later download fetched lands in a new one. The two revisions share the
/// same content-addressed blobs, so this is the same file either way — and a
/// head that belongs to a different model is refused on its dimensions
/// rather than run. Without this the symptom is a server that starts, serves
/// correctly, and is quietly slower, which is the one failure mode a draft
/// head can have.
///
/// The best of several is the one the download would have chosen: a
/// `shared-` head over a self-contained one, then the smaller file. Both
/// draft identically; the shared one borrows the served model's token
/// embedding and output projection instead of carrying its own.
fn mtp_head_path(source: &ModelSource) -> Option<PathBuf> {
    let ModelSource::File(path) = source else {
        return None;
    };
    let dir = path.parent()?;
    // The model sits in a per-quantization directory inside the snapshot;
    // the heads sit in `MTP/` beside it. An unsharded, un-nested layout has
    // the model in the snapshot root, so look there too.
    let mut candidates = vec![dir.join("MTP"), dir.parent()?.join("MTP")];
    candidates.extend(
        sibling_snapshot_dirs(path)
            .into_iter()
            .map(|d| d.join("MTP")),
    );
    // Or in the snapshot root itself — only where that is what the directory
    // is: in a folder of unrelated models a head may be another one's.
    candidates.extend(
        [Some(dir), dir.parent()]
            .into_iter()
            .flatten()
            .filter(|d| {
                d.parent()
                    .and_then(|up| up.file_name())
                    .is_some_and(|name| name == "snapshots")
            })
            .map(Path::to_path_buf),
    );
    let mut heads: Vec<PathBuf> = candidates
        .iter()
        .filter_map(|dir| std::fs::read_dir(dir).ok())
        .flatten()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|p| is_mtp_head_file(p))
        .collect();
    heads.sort_by_key(|p| {
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_lowercase();
        // `false` sorts first, so the preferred half is the negation.
        (
            !name.contains("shared-"),
            std::fs::metadata(p).map(|m| m.len()).unwrap_or(u64::MAX),
        )
    });
    heads.into_iter().next()
}

/// Where a multi-token-prediction head's tensors are.
enum HeadSource {
    /// The last block of the served model's own file or shard set.
    Within,
    /// A file of its own beside the model.
    Beside(PathBuf),
}

impl HeadSource {
    fn label(&self) -> String {
        match self {
            HeadSource::Within => "in the model's own file".to_string(),
            HeadSource::Beside(path) => path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("mtp head")
                .to_string(),
        }
    }
}

/// Whether the served model's own file holds a multi-token-prediction head:
/// it declares one, and the projection every head starts with is there.
fn carries_mtp_head(loaded: &LoadedModel) -> bool {
    loaded
        .draft_block_start()
        .is_some_and(|block| loaded.has_tensor(&format!("blk.{block}.nextn.eh_proj.weight")))
}

/// Loads the head `source` names against `model`, which it drafts for and
/// `weights` holds.
///
/// No vocabulary check of its own and no second backend, unlike
/// [`load_draft_model`]: a head predicts through the served model's output
/// projection (borrowing it outright, on a `shared-` export), so there are
/// not two vocabularies here to disagree.
fn load_mtp_head(
    source: &HeadSource,
    weights: &ModelSource,
    model: &dyn ModelForward,
    backend: &Arc<dyn Backend>,
    tokens: usize,
) -> Result<engine::generate::MtpDraft> {
    let loaded = match source {
        HeadSource::Within => weights.load(),
        HeadSource::Beside(path) => LoadedModel::open_head(path),
    }
    .context("loading draft head weights")?;
    let unsupported = engine::backend::unsupported_tensor_types(loaded.tensor_types(), &**backend);
    if !unsupported.is_empty() {
        bail!(
            "the selected backend has no kernel for the draft head's tensor type(s) {}",
            unsupported.join(", ")
        );
    }
    let head = model.load_mtp_head(&loaded, backend)?;
    let label = source.label();
    Ok(engine::generate::MtpDraft {
        head,
        tokens,
        label,
    })
}

/// [`supports_multi_position`] for the forward a draft head's verification
/// takes — the one that exports the hidden state the head reads back.
fn supports_multi_position_with_states(model: &dyn ModelForward, label: &str) -> Result<()> {
    let mut cache = model.new_kv_cache(1);
    model
        .forward_all_logits_with_states(&mut cache, &[0], 0, 0)
        .with_context(|| {
            format!(
                "{label} cannot be paired with a multi-token-prediction head: verifying a draft \
                 is one multi-position forward that also exports the head's input state, and \
                 this architecture has no such path"
            )
        })?;
    Ok(())
}

/// Refuses a model that cannot run a multi-position forward.
///
/// Probed rather than declared, because `ModelForward::forward_all_logits` is
/// a defaulted trait method — there is nothing to ask a type about, only
/// something to try. Two tokens through it cost a single forward at startup
/// and answer the question for certain, which beats a hand-kept list of which
/// architectures implement it going quietly out of date.
///
/// Through [`ModelForward::forward_verify`], the call a pair actually makes,
/// so the probe places on the device exactly the weights speculation goes on
/// to read. A probe down another path places that path's own layout of them
/// (the separate projections a fused one replaces) and keeps it for the
/// server's life, which on a card the pair already fills pushes the rest of
/// the process into host memory.
fn supports_multi_position(model: &dyn ModelForward, label: &str) -> Result<()> {
    let mut cache = model.new_kv_cache(2);
    // Token 0 exists in every vocabulary; what comes back is discarded.
    model
        .forward_verify(&mut cache, &[0, 0], 0, 0)
        .with_context(|| {
            format!(
                "{label} cannot be used in a speculative pair: speculation verifies several \
                 positions in one forward, and this architecture has no multi-position path"
            )
        })?;
    Ok(())
}

/// How two tokenizers differ, or `None` when they agree.
///
/// Compares the token strings themselves, not a count: the failure worth
/// catching is two vocabularies of identical size whose contents diverge,
/// which is what a same-family model at a different scale can easily be.
fn vocabulary_mismatch(target: &Tokenizer, draft: &Tokenizer) -> Option<String> {
    if target.vocab_size() != draft.vocab_size() {
        return Some(format!(
            "{} tokens against the served model's {}",
            draft.vocab_size(),
            target.vocab_size()
        ));
    }
    let differing = (0..target.vocab_size() as u32)
        .find(|&id| target.token_text(id) != draft.token_text(id))?;
    Some(format!(
        "same size, but token {differing} is {:?} in the draft and {:?} in the served model",
        draft.token_text(differing).unwrap_or_default(),
        target.token_text(differing).unwrap_or_default()
    ))
}

/// Builds the architecture's `ModelForward` from a loaded checkpoint.
///
/// One function rather than an inline `match`, because a speculative pair
/// loads two models and the second must go through exactly the same
/// construction as the first — an architecture reachable as the served model
/// but not as a draft would be a gap nothing announced.
/// One startup-banner deployment gate: `Yes` when it is configured, `No`
/// when it is not.
///
/// Just the value, on every start, whatever the bind — the banner is a
/// table of what this server resolved, and a row that sometimes carries
/// advice is not a table. What to do about a `No` is in the manual, under
/// `api_key` and `tls_cert`/`tls_key`; the line directly above these two is
/// the bound address, which is the other half of the question and is
/// already on screen.
fn gate(configured: bool) -> &'static str {
    if configured { "Yes" } else { "No" }
}

/// Whether the decode kernels and the prompts' GEMMs take the integer dot,
/// each timed rather than taken from the driver's word
/// (`VulkanBackend::decode_mmvq`, `VulkanBackend::prefill_mmq`): a few
/// decode steps, or a prompt pass, each way, alternating, the faster kept —
/// and kept for later starts of this build on this device and file
/// (`engine::probe_cache`). The integer dot keeps a tie.
fn choose_integer_dot(model: &Arc<dyn engine::arch::ModelForward>, path: &Path) {
    /// How close the float kernels must be for the integer GEMM to keep a
    /// prompt: two kernels this close are one result, and each rounds
    /// differently, so a choice that flipped between them would change a
    /// build's replies for nothing.
    const PROMPT_TIE: f64 = 1.02;
    /// The same for the decode kernels, narrower: the probe ranks the
    /// families as served decode does, but its gap is a fraction of the
    /// served one, so a wider margin keeps a slower integer dot on a model
    /// where the two time close.
    const DECODE_TIE: f64 = 1.01;
    let Some(vulkan) = model.vulkan_backend() else {
        return;
    };
    if !engine::decode_backend::enabled() {
        return;
    }
    let key = engine::backend::tuning_profile::device_key()
        .and_then(|device| engine::probe_cache::key(device, path));
    /// The rows of the verify pass a decode that drafts is timed on beside
    /// its one-token step: the narrow kernels the choice switches serve
    /// both, and the two can rank the families differently.
    const VERIFY_WIDTH: usize = 4;
    let verifies = engine::generate::verifies_drafts(model.as_ref());
    /// One kernel-family choice: its probe-cache name, the log's name for
    /// it, whether it may be chosen, how to set it and how to time it.
    struct Choice<'a> {
        what: &'static str,
        layer: &'static str,
        /// How much slower the integer dot may time and still be kept.
        tie: f64,
        tunable: bool,
        set: &'a dyn Fn(bool),
        time: &'a dyn Fn() -> Option<f64>,
    }
    let choices = [
        Choice {
            what: "i8",
            layer: "decode kernels",
            tie: DECODE_TIE,
            tunable: vulkan.integer_dot_decode_tunable(),
            set: &|on| vulkan.set_integer_dot_decode(on),
            // The fastest step, not the median: see `fastest_step_seconds`.
            // A model that verifies drafts adds its fastest verify-shaped
            // pass, so a family that ties on one row and loses on several
            // is not chosen on the tie.
            time: &|| {
                let step = engine::decode_backend::fastest_step_seconds(model)?;
                if !verifies {
                    return Some(step);
                }
                // A model with no multi-row forward (prompt lookup is
                // turned off for it later in start-up) is timed on its step.
                Some(
                    step + engine::decode_backend::fastest_pass_seconds(model, VERIFY_WIDTH)
                        .unwrap_or(0.0),
                )
            },
        },
        Choice {
            what: "mmq",
            layer: "prompt kernels",
            tie: PROMPT_TIE,
            tunable: vulkan.integer_dot_prefill_tunable(),
            set: &|on| vulkan.set_integer_dot_prefill(on),
            // The integer-dot GEMM's own token tile, not the narrow probe's
            // width: what decides a prompt is how its chunks run.
            time: &|| engine::prefill_backend::seconds_per_prompt_pass_of(model, 128),
        },
    ];
    for Choice {
        what,
        layer,
        tie,
        tunable,
        set,
        time,
    } in choices
    {
        if !tunable {
            continue;
        }
        if let Some(on) = key
            .as_deref()
            .and_then(|k| engine::probe_cache::choice(what, k))
        {
            set(on);
            engine::adapt::note(
                layer,
                if on { "integer dot" } else { "float" }.to_string(),
                "measured at an earlier start, kept in the probe cache".to_string(),
            );
            continue;
        }
        // One untimed pass first, on the integer dot. Where it had to read
        // the weights from storage, a timing now would rank the families by
        // the order they faulted the model in, not by their kernels: the
        // integer dot, which keeps a tie, serves this run, and a start that
        // finds the weights in memory times the two.
        if engine::probe_cache::cold_start() {
            set(true);
            engine::adapt::note(
                layer,
                "integer dot".to_string(),
                engine::probe_cache::COLD_START_REASON.to_string(),
            );
            continue;
        }
        let warm_up = engine::probe_cache::ReadWatch::start();
        set(true);
        let _ = time();
        if !warm_up.warm() {
            engine::probe_cache::note_cold_start();
            engine::adapt::note(
                layer,
                "integer dot".to_string(),
                format!(
                    "not timed: a first pass read {} from storage, so a timing would \
                     measure the disk; a start with the model in memory times it",
                    orangu::format::format_bytes(warm_up.read().unwrap_or(0))
                ),
            );
            continue;
        }
        let reads = engine::probe_cache::ReadWatch::start();
        let (on_s, off_s) = timed_arms(&mut |on| {
            set(on);
            time()
        });
        if !on_s.is_finite() || !off_s.is_finite() {
            set(true);
            continue;
        }
        let on = on_s <= off_s * tie;
        set(on);
        if let Some(k) = key.as_deref() {
            reads.keep_if_warm(layer, || {
                engine::probe_cache::keep_choice(what, k, on, on_s, off_s)
            });
        }
        engine::adapt::note(
            layer,
            if on { "integer dot" } else { "float" }.to_string(),
            format!(
                "{} took {:.1} ms on the integer dot, {:.1} ms on the float kernels",
                if what == "i8" && verifies {
                    "a one-token decode step and a 4-token verify pass"
                } else if what == "i8" {
                    "a one-token decode step"
                } else {
                    "a prompt pass"
                },
                on_s * 1e3,
                off_s * 1e3
            ),
        );
    }
}

/// Times the two arms of a start-up choice, `on` and off, and answers the best
/// of each, in seconds.
///
/// **The arms take turns going first.** A device's clock is still rising when a
/// probe starts, so whichever runs first reads slow: with one fixed order and one
/// round, the same kernel read 20% faster on nearly every build of one model and
/// 19% slower on another, and that reading was kept for the life of the build. So
/// the second round runs the other way about, and rounds that disagree on the
/// winner get two more.
///
/// A second round is skipped only where a first has clearly decided and rounds
/// are expensive, as a prompt pass on a slow device is.
fn timed_arms(time: &mut dyn FnMut(bool) -> Option<f64>) -> (f64, f64) {
    /// A win this large needs no second look, where the look is costly.
    const CLEAR_WIN: f64 = 1.15;
    /// What a round may take and still be repeated regardless, in seconds.
    const CHEAP_ROUND: f64 = 4.0;
    const MOST_ROUNDS: usize = 4;
    let (mut on_best, mut off_best) = (f64::INFINITY, f64::INFINITY);
    let mut winners = Vec::with_capacity(MOST_ROUNDS);
    for round in 0..MOST_ROUNDS {
        let (mut on_s, mut off_s) = (f64::INFINITY, f64::INFINITY);
        let order = if round % 2 == 0 {
            [true, false]
        } else {
            [false, true]
        };
        for on in order {
            if let Some(seconds) = time(on) {
                *(if on { &mut on_s } else { &mut off_s }) = seconds;
            }
        }
        on_best = on_best.min(on_s);
        off_best = off_best.min(off_s);
        if !on_s.is_finite() || !off_s.is_finite() {
            break;
        }
        winners.push(on_s <= off_s);
        let clear = on_s.max(off_s) / on_s.min(off_s) > CLEAR_WIN;
        if round == 0 && clear && on_s + off_s > CHEAP_ROUND {
            break;
        }
        if round == 1 && winners[0] == winners[1] {
            break;
        }
    }
    (on_best, off_best)
}

/// The short-row `Q4_K` form's rows a slot, `0` for off
/// (`VulkanBackend::set_q4k_short_rows`), timed rather than fixed: which is
/// fastest moves with the device. A verify-sized and a prompt-sized pass
/// each way, alternating, two rounds, the least total kept — and kept for
/// later starts, like [`choose_integer_dot`]'s. The count in force untimed
/// (the first built) is kept unless another is clearly faster.
fn choose_q4k_short_rows(model: &Arc<dyn engine::arch::ModelForward>, path: &Path) {
    /// How much faster another count must be to replace the first.
    const CLEAR_WIN: f64 = 1.03;
    /// The widths timed: a verify's, and a prompt's within the form's reach.
    const WIDTHS: [usize; 2] = [5, 38];
    const WHAT: &str = "q4k-short";
    let Some(vulkan) = model.vulkan_backend() else {
        return;
    };
    let choices = vulkan.q4k_short_rows_choices();
    if choices.is_empty() || !engine::decode_backend::enabled() {
        return;
    }
    let describe = |rows: usize| {
        if rows == 0 {
            "off".to_string()
        } else {
            format!("{rows} rows a slot")
        }
    };
    let key = engine::backend::tuning_profile::device_key()
        .and_then(|device| engine::probe_cache::key(device, path));
    if let Some(rows) = key
        .as_deref()
        .and_then(|k| engine::probe_cache::count(WHAT, k))
        .filter(|rows| choices.contains(rows))
    {
        vulkan.set_q4k_short_rows(rows);
        engine::adapt::note(
            "short-row Q4_K",
            describe(rows),
            "measured at an earlier start, kept in the probe cache".to_string(),
        );
        return;
    }
    if engine::probe_cache::cold_start() {
        // The count built first, as the timing's own default below.
        let rows = choices.get(1).copied().unwrap_or(choices[0]);
        vulkan.set_q4k_short_rows(rows);
        engine::adapt::note(
            "short-row Q4_K",
            describe(rows),
            engine::probe_cache::COLD_START_REASON.to_string(),
        );
        return;
    }
    let mut best = vec![f64::INFINITY; choices.len()];
    let reads = engine::probe_cache::ReadWatch::start();
    for _ in 0..2 {
        for (i, &rows) in choices.iter().enumerate() {
            vulkan.set_q4k_short_rows(rows);
            let total: Option<f64> = WIDTHS
                .iter()
                .map(|&n| engine::prefill_backend::seconds_per_prompt_pass_of(model, n))
                .sum();
            if let Some(s) = total {
                best[i] = best[i].min(s);
            }
        }
    }
    // The untimed default: the first count built.
    let default = choices[1];
    let default_s = best[1];
    let (fastest, fastest_s) = choices
        .iter()
        .zip(&best)
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|(&r, &s)| (r, s))
        .unwrap_or((default, default_s));
    if !fastest_s.is_finite() {
        vulkan.set_q4k_short_rows(default);
        return;
    }
    let rows = if default_s <= fastest_s * CLEAR_WIN {
        default
    } else {
        fastest
    };
    vulkan.set_q4k_short_rows(rows);
    let timings: Vec<(usize, f64)> = choices.iter().copied().zip(best.iter().copied()).collect();
    if let Some(k) = key.as_deref() {
        reads.keep_if_warm("short-row Q4_K", || {
            engine::probe_cache::keep_count(WHAT, k, rows, &timings)
        });
    }
    engine::adapt::note(
        "short-row Q4_K",
        describe(rows),
        format!(
            "passes of {} tokens took {}",
            WIDTHS.map(|n| n.to_string()).join(" and "),
            timings
                .iter()
                .map(|&(r, s)| format!("{:.1} ms {}", s * 1e3, describe(r)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    );
}

/// The prompt GEMM's widest token tile (`VulkanBackend::set_mmq_toks_cap`),
/// timed rather than fixed: whether a 64-token tile runs a wide prompt faster
/// than the widest one the padding rule prefers moves with the device. A
/// pass wide enough to take the widest tile each way,
/// alternating, a second round only when close, the faster kept — and kept
/// for later starts, like [`choose_q4k_short_rows`]'s. Not timed where such a
/// pass is slow, since this runs at start-up; the adapter's cap stays.
fn choose_mmq_toks_cap(model: &Arc<dyn engine::arch::ModelForward>, path: &Path) {
    /// How much faster 64 must be to replace the widest tile.
    const CLEAR_WIN: f64 = 1.03;
    /// The width timed: wide enough that the rule takes the widest tile.
    const WIDTH: usize = 1024;
    /// The longest a timed pass may be predicted to take.
    const PASS_BUDGET_S: f64 = 1.5;
    const WHAT: &str = "mmq-toks";
    let Some(vulkan) = model.vulkan_backend() else {
        return;
    };
    let choices = vulkan.mmq_toks_cap_choices();
    if choices.is_empty() {
        return;
    }
    let key = engine::backend::tuning_profile::device_key()
        .and_then(|device| engine::probe_cache::key(device, path));
    if let Some(cap) = key
        .as_deref()
        .and_then(|k| engine::probe_cache::count(WHAT, k))
        .filter(|cap| choices.contains(&(*cap as u32)))
    {
        vulkan.set_mmq_toks_cap(cap as u32);
        engine::adapt::note(
            "prompt GEMM tile",
            format!("up to {cap} tokens"),
            "measured at an earlier start, kept in the probe cache".to_string(),
        );
        return;
    }
    // Priced from a narrow pass: the wide one on a slow device would cost
    // more start-up than the tile could ever return to it.
    if engine::probe_cache::cold_start() {
        vulkan.set_mmq_toks_cap(choices[0]);
        engine::adapt::note(
            "prompt GEMM tile",
            format!("up to {} tokens", choices[0]),
            engine::probe_cache::COLD_START_REASON.to_string(),
        );
        return;
    }
    let reads = engine::probe_cache::ReadWatch::start();
    let Some(narrow) = engine::prefill_backend::seconds_per_prompt_pass_of(model, WIDTH / 8) else {
        return;
    };
    if narrow * 8.0 > PASS_BUDGET_S {
        // Kept like a timed choice: the narrow pass is a prompt pass over
        // the whole model, which the next start would otherwise pay again
        // for the same answer.
        if let Some(k) = key.as_deref() {
            reads.keep_if_warm("prompt GEMM tile", || {
                engine::probe_cache::keep_count(WHAT, k, choices[0] as usize, &[])
            });
        }
        engine::adapt::note(
            "prompt GEMM tile",
            format!("up to {} tokens", choices[0]),
            format!(
                "not timed: a {WIDTH}-token pass would take about {:.1} s",
                narrow * 8.0
            ),
        );
        return;
    }
    let mut best = vec![f64::INFINITY; choices.len()];
    for round in 0..2 {
        if round == 1 && best[0].max(best[1]) / best[0].min(best[1]) > CLEAR_WIN {
            break;
        }
        for (i, &cap) in choices.iter().enumerate() {
            vulkan.set_mmq_toks_cap(cap);
            if let Some(s) = engine::prefill_backend::seconds_per_prompt_pass_of(model, WIDTH) {
                best[i] = best[i].min(s);
            }
        }
    }
    if !best.iter().all(|s| s.is_finite()) {
        vulkan.set_mmq_toks_cap(choices[0]);
        return;
    }
    let cap = if best[0] <= best[1] * CLEAR_WIN {
        choices[0]
    } else {
        choices[1]
    };
    vulkan.set_mmq_toks_cap(cap);
    let timings: Vec<(usize, f64)> = choices
        .iter()
        .map(|&c| c as usize)
        .zip(best.iter().copied())
        .collect();
    if let Some(k) = key.as_deref() {
        reads.keep_if_warm("prompt GEMM tile", || {
            engine::probe_cache::keep_count(WHAT, k, cap as usize, &timings)
        });
    }
    engine::adapt::note(
        "prompt GEMM tile",
        format!("up to {cap} tokens"),
        format!(
            "a {WIDTH}-token pass took {}",
            timings
                .iter()
                .map(|&(c, s)| format!("{:.1} ms with tiles up to {c}", s * 1e3))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    );
}

/// Seconds per one-token decode step of `model` on the cores, in the faster
/// of the CPU pools (`engine::cpu_pools`) — which becomes the decode pool —
/// or in the one pool there is.
fn decode_seconds_in_best_pool(model: &Arc<dyn ModelForward>) -> Option<f64> {
    if !engine::cpu_pools::available() {
        return engine::decode_backend::seconds_per_token(model);
    }
    let mut best: Option<f64> = None;
    engine::cpu_pools::choose_decode("a one-token decode step", |pool| {
        let s =
            engine::cpu_pools::in_pool(pool, || engine::decode_backend::seconds_per_token(model));
        if let Some(s) = s {
            best = Some(best.map_or(s, |b| b.min(s)));
        }
        s
    });
    best
}

fn build_model(
    loaded: &engine::loader::LoadedModel,
    backend: &Arc<dyn Backend>,
) -> Result<Arc<dyn ModelForward>> {
    engine::build::model(loaded, backend)
}

/// Starts this process's [`workers::node::Node`] from its `[workers]`
/// section: its listener on `host:port`, and — when it has workers of its
/// own — its plan over them.
#[allow(clippy::too_many_arguments)]
/// This machine's processors, as a `[workers]` node reports them to its
/// parent: the CPU, every GPU, and an NPU — marked where this node's
/// layers run.
fn node_devices(backend: &Arc<dyn Backend>, backend_label: &str) -> Vec<workers::protocol::Device> {
    use workers::protocol::Device;
    let cpu = orangu::hardware::detect_cpu();
    // Every kind of core, where they differ: a big.LITTLE part is not its
    // first core's name.
    let classes = orangu::hardware::core_classes();
    let cpu_name = if classes.len() > 1 && classes.iter().all(|c| c.name.is_some()) {
        classes
            .iter()
            .map(|c| format!("{} × {}", c.cores.len(), c.name.unwrap_or("cores")))
            .collect::<Vec<_>>()
            .join(" + ")
    } else {
        cpu.brand.trim().to_string()
    };
    let in_use = backend
        .as_wgpu()
        .map(|wgpu| wgpu.device_in_use().name.clone());
    let mut devices = vec![Device {
        kind: "cpu".to_string(),
        name: cpu_name,
        cores: cpu.logical_cores as u32,
        memory_bytes: cpu.total_memory_bytes,
        in_use: backend.is_cpu() || engine::prefill_backend::prompts_on_cpu() == Some(true),
    }];
    for gpu in orangu::hardware::detect_gpus(cpu.total_memory_bytes) {
        devices.push(Device {
            kind: "gpu".to_string(),
            in_use: in_use.as_deref() == Some(gpu.name.as_str()),
            name: gpu.name,
            cores: 0,
            memory_bytes: gpu.vram_total_bytes.unwrap_or(0),
        });
    }
    if let Some(npu) = orangu::npu::detect_npu_inventory() {
        devices.push(Device {
            kind: "npu".to_string(),
            name: format!("{} {}", npu.vendor, npu.target),
            cores: npu.cores,
            memory_bytes: 0,
            in_use: is_npu(backend_label),
        });
    }
    devices
}

/// Whether the backend `select_backend` labelled is the NPU (`NPU/…`).
fn is_npu(backend_label: &str) -> bool {
    backend_label.starts_with("NPU/")
}

/// The banner's `Workers` row: the channel (`[workers].name`) and the
/// address the worker listener binds (`[workers].host`/`port`), as
/// `primary @ http://0.0.0.0:8400`. Without a channel only the address.
fn workers_banner(conf: &config::ServerConfiguration) -> Option<String> {
    let workers = conf.workers.as_ref()?;
    let scheme = if workers.tls.is_some() {
        "https"
    } else {
        "http"
    };
    let address = format!(
        "{scheme}://{}:{}",
        config::resolve_bind_host(&workers.host),
        workers.port
    );
    Some(match &workers.name {
        Some(name) => format!("{name} @ {address}"),
        None => address,
    })
}

/// Where a node looks for the rest of its channel: `[workers].network`. Or —
/// `ORANGU_WORKERS_PEERS`, a comma-separated `host:port` list — just those
/// addresses, for nodes that share one machine on different ports.
fn workers_scan(workers_conf: &config::WorkersConfiguration) -> Result<workers::node::Scan> {
    let Some(peers) = std::env::var("ORANGU_WORKERS_PEERS")
        .ok()
        .filter(|v| !v.trim().is_empty())
    else {
        return Ok(workers::node::Scan {
            port: workers_conf.port,
            networks: Some(workers_conf.network.clone()),
            peers: Vec::new(),
        });
    };
    let peers = workers::channel::parse_peers(&peers, workers_conf.port)
        .with_context(|| format!("ORANGU_WORKERS_PEERS: '{peers}'"))?;
    log::info!(
        "orangu-server: [workers] probing only ORANGU_WORKERS_PEERS: {}",
        peers.join(", ")
    );
    Ok(workers::node::Scan {
        port: workers_conf.port,
        networks: None,
        peers,
    })
}

/// TLS for `[workers]`, when configured.
fn workers_tls(
    workers_conf: &config::WorkersConfiguration,
) -> Result<Option<workers::transport::Tls>> {
    workers::transport::Tls::from_paths(
        workers_conf
            .tls
            .as_ref()
            .map(|(cert, key)| (cert.as_path(), key.as_path())),
        workers_conf.tls_ca.as_deref(),
    )
    .context("setting up TLS for [workers]")
}

/// How a node fetching its model in part reaches its channel before its
/// node starts: as the node will.
fn workers_reach(workers_conf: &config::WorkersConfiguration) -> Result<workers::fetch::Reach> {
    Ok(workers::fetch::Reach {
        channel: workers_conf.name.clone(),
        secret: workers_conf.secret.clone(),
        tls: workers_tls(workers_conf)?,
        scan: workers_scan(workers_conf)?,
    })
}

/// This node's memory budget for weights, capped by
/// `ORANGU_WORKERS_BUDGET_MIB` when set — to have a node that could hold a
/// model behave as one that cannot.
fn workers_budget_cap(budget: u64) -> Result<u64> {
    match std::env::var("ORANGU_WORKERS_BUDGET_MIB") {
        Ok(value) if !value.trim().is_empty() && value.trim() != "0" => {
            let mib: u64 = value
                .trim()
                .parse()
                .with_context(|| format!("ORANGU_WORKERS_BUDGET_MIB: '{value}' is not a number"))?;
            let capped = budget.min(mib << 20);
            log::info!(
                "orangu-server: [workers] budget capped at {mib} MiB (ORANGU_WORKERS_BUDGET_MIB)"
            );
            Ok(capped)
        }
        _ => Ok(budget),
    }
}

#[allow(clippy::too_many_arguments)]
fn start_workers_node(
    workers_conf: &config::WorkersConfiguration,
    model: &Arc<dyn ModelForward>,
    loaded: engine::loader::LoadedModel,
    backend: &Arc<dyn Backend>,
    label: &str,
    quant: &str,
    n_ctx: usize,
    slots: usize,
    prompt_weights: engine::prompt_weights::PromptWeights,
    backend_label: &str,
    metrics_host: &str,
    metrics_port: u16,
    (api_port, api_tls): (u16, bool),
    split: bool,
    serve_file: Option<&Path>,
) -> Result<Arc<workers::node::Node>> {
    let host = config::resolve_bind_host(&workers_conf.host);
    if workers_conf.secret.is_none()
        && host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| !ip.is_loopback())
    {
        log::warn!(
            "orangu-server: the [workers] listener on {host}:{} has no secret: any machine that \
             can reach it can use this node as a worker. Set [workers].secret on every node.",
            workers_conf.port
        );
    }
    let hostname = sysinfo::System::host_name().unwrap_or_else(|_| "node".to_string());
    // The address this node reports to its parent as "scrape me here":
    // the metrics listener's address unless the listener listens on all
    // interfaces (`0.0.0.0`), which nobody can call, so then an explicit
    // override, else the machine's name. No listener (port 0) reports
    // nothing.
    let metrics_endpoint = (metrics_port != 0).then(|| {
        let host = workers_conf
            .advertise_host
            .clone()
            .filter(|h| !config::resolve_bind_host(h).eq_ignore_ascii_case("0.0.0.0"))
            .unwrap_or_else(|| {
                if config::resolve_bind_host(metrics_host).eq_ignore_ascii_case("0.0.0.0") {
                    hostname.clone()
                } else {
                    metrics_host.to_string()
                }
            });
        (host, metrics_port)
    });
    let settings = workers::node::NodeSettings {
        name: format!("{hostname}:{}", workers_conf.port),
        listen: Some(format!("{host}:{}", workers_conf.port)),
        workers: Vec::new(),
        standby: Vec::new(),
        channel: workers_conf.name.clone(),
        scan: workers_scan(workers_conf)?,
        scan_every: workers_conf.scan,
        release: workers_conf.release,
        api_port,
        api_tls,
        secret: workers_conf.secret.clone(),
        activations: workers_conf.activations,
        timeout: workers_conf.timeout,
        connect_timeout: workers_conf.connect_timeout,
        local_layers: workers_conf.local_layers,
        n_ctx,
        slots,
        label: label.to_string(),
        quant: quant.to_string(),
        capacity: {
            let device_bytes = backend
                .as_wgpu()
                .and_then(|wgpu| wgpu.device_in_use().vram_total_bytes)
                .unwrap_or(0);
            let host_bytes = orangu::hardware::detect_cpu().total_memory_bytes;
            workers::protocol::Capacity {
                backend: if backend.is_cpu() {
                    "cpu"
                } else if is_npu(backend_label) {
                    "npu"
                } else {
                    "gpu"
                }
                .to_string(),
                device_bytes,
                host_bytes,
                budget_bytes: workers_budget_cap(workers::plan::budget(device_bytes, host_bytes))?,
                setups: vec![workers::protocol::NodeSetup {
                    name: format!("{hostname}:{}", workers_conf.port),
                    devices: node_devices(backend, backend_label),
                    ..Default::default()
                }],
                ..Default::default()
            }
        },
        shares: workers_conf.shares,
        head: workers_conf.head,
        divide: workers::divide::Mode::from_env(),
        split,
        maintenance: std::time::Duration::from_secs(5),
        parent_silence: workers::node::PARENT_SILENCE,
        readmit: std::time::Duration::from_secs(30),
        tls: workers_tls(workers_conf)?,
        metrics_endpoint,
        prompt_weights,
        prefix_root: home::home_dir().map(|home| home.join(".orangu/server")),
        serve_file: serve_file.map(Path::to_path_buf),
    };
    let held = workers::clock::start();
    if held > 0 {
        log::info!(
            "orangu-server: [workers] {held} cores are held at full clock while a request runs \
             (idle-priority spinners, ORANGU_WORKERS_CLOCK=1)"
        );
    }
    workers::node::Node::start(settings, model.clone(), loaded)
}

async fn serve(prepared: Prepared) -> Result<()> {
    // A `--daemon` watchdog started this server after the last one ended
    // (`daemon`): said in the log, where a detached server can be read.
    if let Ok(reason) = std::env::var("ORANGU_LAST_CRASH") {
        log::warn!("orangu-server: started again by its watchdog; the last server {reason}");
    }
    let Prepared {
        api_key,
        web_password,
        web_keycloak,
        web_allowed_hosts,
        metrics_allowed_hosts,
        api_data,
        virtual_models,
        web_search,
        code_execution,
        tls,
        engine,
        prefix_cache_snapshot,
        warm_prefixes,
        model_label,
        quantization,
        architecture,
        backend_label,
        model_path,
        models_dir,
        config_path,
        listen_override,
        role,
        reexec: reexec_allowed,
        delete: delete_allowed,
        download: download_allowed,
        bundle,
        mcp_servers,
        gpu_tuning,
        gpu_tuning_summary,
        wgpu_backend,
        workspace,
        api_listener,
        web_listener,
        metrics_listener,
        workers_banner,
    } = prepared;

    // A handle to the pool taken before `engine` is moved into the router's
    // state, so the snapshot can still be written once serving has stopped.
    let prefix_cache_for_snapshot = engine.prefix_cache.clone();
    let engine_for_warmup = engine.clone();

    let listener = tokio::net::TcpListener::from_std(api_listener)
        .context("failed to attach listener to the async runtime")?;
    // Loaded before anything is served, so a bad certificate is a startup
    // failure naming the file rather than a server that came up in the clear.
    let tls_config = match &tls {
        Some((cert, key)) => Some(tls::server_config(&tls::TlsPaths {
            cert: cert.clone(),
            key: key.clone(),
        })?),
        None => None,
    };
    let scheme = if tls_config.is_some() {
        "https"
    } else {
        "http"
    };
    let web_listener = match web_listener {
        Some(l) => Some(
            tokio::net::TcpListener::from_std(l)
                .context("failed to attach web UI listener to the async runtime")?,
        ),
        None => None,
    };
    let metrics_listener = match metrics_listener {
        Some(l) => Some(
            tokio::net::TcpListener::from_std(l)
                .context("failed to attach metrics listener to the async runtime")?,
        ),
        None => None,
    };

    // How the model is *named* to a human — `MODEL:QUANT`, so which of a
    // repo's quantizations is actually loaded is visible at a glance. Kept
    // apart from `model_label`, which is this server's model *id* on the API
    // (`/v1/models`, every response's `model` field) and in the slot-store
    // fingerprint, and so has to stay exactly the string it was resolved
    // from. Shared by the startup banner and the web UI, which say the same
    // thing about the same process.
    let model_display = match &quantization {
        Some(quant) => format!("{model_label}:{quant}"),
        None => model_label.clone(),
    };

    // Captured before `api_key` moves into `AppState`, for the exposure note
    // further down.
    let has_api_key = api_key.is_some();
    let virtual_models_banner: Vec<String> = virtual_models
        .iter()
        .map(|served| served.banner())
        .collect();
    let web_api_key = api_key.clone();
    let web_virtual_models = virtual_models.clone();
    let (shutdown_tx, mut shutdown_rx) = tokio::sync::mpsc::channel::<()>(1);
    let state = Arc::new(http::AppState {
        engine: engine.clone(),
        api_key,
        model_label: model_label.clone(),
        architecture: architecture.clone(),
        backend_label: backend_label.clone(),
        gpu_tuning,
        wgpu_backend: wgpu_backend.clone(),
        workspace: workspace.clone(),
        started_at: std::time::Instant::now(),
        process_metrics: Arc::new(engine::metrics::ProcessMetrics::new()),
        shutdown_tx,
        api_data,
        virtual_models,
        web_search,
        code_execution,
    });
    http::anthropic::batches::resume(state.clone());
    http::anthropic::sessions::resume_workflows(state.clone());
    http::anthropic::deployments::start_scheduler(state.clone());
    // Cloned before `build_router` consumes `state`, for `build_metrics_router` below.
    let metrics_state = state.clone();
    let process_metrics = state.process_metrics.clone();
    let app = http::build_router(state);

    // The banner, through the logger: on a console it prints as it always
    // did, and a file gets it too — what a daemon serves, and where, is the
    // first thing anyone opening its log wants to know. A daemon on the
    // console logs nothing, having nowhere to.
    {
        let os = orangu::os::detect();
        let cpu = orangu::hardware::detect_cpu();
        let gpus = orangu::hardware::detect_gpus(cpu.total_memory_bytes);
        let npu = orangu::npu::detect_npu_inventory();
        let power = orangu::hardware::detect_power();
        // Line by line rather than as one record: a file stamps each line,
        // and a report that is one record would carry one stamp on its
        // first line and none on the rest.
        for line in orangu::hardware::format_report(&os, &cpu, &gpus, npu.as_ref(), &power).lines()
        {
            log::info!("{line}");
        }
        log::info!("");
        log::info!(
            "Model      {model_display} ({architecture} arch, {backend_label}, {} layers, {} ctx)",
            // Trunk layers, not `block_count`. On a file carrying a
            // multi-token-prediction block the two differ, and the banner
            // must name what the forward pass runs — `Qwen3.8-27B` declares
            // 65 blocks and runs 64.
            engine.model.n_trunk_layer(),
            engine.model.config().n_ctx_train,
        );
        // The role, under the model, because it is the other half of "what
        // will this server do with my request": it decides the sampling
        // defaults, whether reasoning is suppressed, and whether the
        // generation endpoints answer at all. Without it on the banner the
        // only way to tell a `--review` server from an `--all` one was to
        // send a request and read the answer.
        //
        // A coordinator can name a different role per request
        // (`x-orangu-role`), so this is what the *process* was started as and
        // what a request that names nothing gets. A request served under
        // another role says so on its own completion line.
        log::info!("Mode       {}", role.label());
        // Speculation changes how fast an answer arrives and never what it
        // says, so it belongs on the banner rather than in a note: it is a
        // property of this server worth seeing beside the model, and a pair
        // whose acceptance is poor is a configuration to notice, not a fault
        // to warn about.
        if let Some(draft) = &engine.draft {
            log::info!(
                "Draft      {} ({} arch, {} layers, {} tokens/step)",
                draft.label,
                draft.model.config().architecture,
                draft.model.n_trunk_layer(),
                draft.tokens,
            );
        }
        // Which kernels the device actually got, on the line under the device
        // that got them. A decode number is only comparable against another
        // one taken with the same kernels, and on a GPU whose defaults were
        // tuned elsewhere that is not something to assume — see
        // `VulkanBackend::tuning_report` for the full picture `/props`
        // carries.
        //
        // On a backend with no kernel selection to make, the same row says
        // what it runs instead of one (`Backend::reduced_surface`). The row
        // is never silent on a GPU: an absent line is what let a `--device
        // cuda:0` run look like a full-path run in every number taken from
        // it.
        if let Some(summary) = &gpu_tuning_summary {
            log::info!("Kernels    {summary}");
        }
        // Where the weights came from, when the answer isn't a file somebody
        // can point at: this binary is the model. Worth a line of its own —
        // it explains both why no models directory was needed and why the
        // executable is the size it is.
        if let Some(bundle) = bundle {
            log::info!(
                "Bundled    {} embedded in {}",
                orangu::format::format_bytes(bundle.bytes),
                bundle.exe.display()
            );
        }
        for served in &virtual_models_banner {
            log::info!("Virtual    {served}");
        }
        match &web_listener {
            Some(l) => log::info!("UI         {scheme}://{}", l.local_addr()?),
            None => log::info!("UI         disabled"),
        }
        // The bound address, not the configured `host`: `all` says nothing
        // about where to point a client, `0.0.0.0:8100` does.
        log::info!("API        {scheme}://{}", listener.local_addr()?);
        // Plain `http`, never `scheme`: this listener has no TLS of its own.
        match &metrics_listener {
            Some(l) => println!("Metrics    http://{}/metrics", l.local_addr()?),
            None => println!("Metrics    disabled"),
        }
        match &workers_banner {
            Some(row) => log::info!("Workers    {row}"),
            None => log::info!("Workers    disabled"),
        }
        // The two deployment gates, on the two lines under the address they
        // are gates on, and printed on *every* start rather than only on the
        // ones where they are missing. A row that always has a value is a
        // thing a reader can check; a warning that appears conditionally is
        // a thing they learn to expect the absence of. What a `No` costs and
        // how to answer it is documented, not reprinted here — see `gate`.
        log::info!("API key    {}", gate(has_api_key));
        if web_listener.is_some() {
            log::info!(
                "UI sign-in {}",
                gate(web_password.is_some() || web_keycloak.is_some())
            );
        }
        log::info!("TLS        {}", gate(tls_config.is_some()));
        log::info!("Speech     {}", gate(engine.speech.is_some()));
        log::info!("TTS        {}", gate(engine.audio.is_some()));
        log::info!("Workspace  {}", workspace.display());
        // The governor is a *state*, not a finding: it has an answer on
        // every machine, and `Performance` is as worth seeing as anything
        // else — it is what makes the throughput numbers below it
        // comparable. See `hardware::cpu_governor`.
        if let Some(governor) = orangu::hardware::cpu_governor() {
            log::info!("Frequency  {governor}");
        }
        // What is left as a `Note` is *conditions* — on battery, or already
        // near a critical temperature. Neither has a command as an answer,
        // and both explain a slow number that would otherwise look like the
        // engine's fault. The machine *settings* that used to print here are
        // documented instead: the CPU governor is the `Frequency` row above,
        // and GPU power levels are in the manual, where a line per card does
        // not have to be reprinted on every start.
        for advisory in orangu::hardware::power_advisories(&power) {
            log::info!("Note       {advisory}");
        }
    }

    // How this process loads another model: the web console's model manager,
    // and a [workers] node told by its parent to run the parent's model
    // — which needs it with or without a console.
    let handover = (reexec_allowed && reexec::supported())
        .then(|| {
            reexec::Handover::new(
                config_path.clone(),
                listen_override.clone(),
                workspace.clone(),
                role,
                // The spec this process would be started with again. For
                // an embedded model that is the reserved
                // `bundle::EMBEDDED_SPEC`, not its label: the label names
                // a Hugging Face repo, and a fallback that went to the
                // network for a model already inside the file it is
                // falling back into would fail exactly when the network
                // is what's missing.
                match bundle {
                    Some(_) => bundle::EMBEDDED_SPEC.to_string(),
                    None => model_label.clone(),
                },
                reexec::InheritedFds {
                    api: Some(listener_fd(&listener)),
                    web: web_listener.as_ref().map(listener_fd),
                    metrics: metrics_listener.as_ref().map(listener_fd),
                },
            )
            .map(Arc::new)
            .map_err(|err| {
                log::info!("Note       model loading from the web console is unavailable: {err:#}");
            })
            .ok()
        })
        .flatten();
    if let Some(handover) = &handover {
        workers::node::attach_handover(handover.clone());
    }

    if let Some(web_listener) = web_listener {
        // Captured here because this is the last point where both listeners
        // and every resolved setting are in hand at once. Raw descriptor
        // numbers only — the listeners themselves are about to be moved into
        // `axum::serve` and stay open for the life of the process, which is
        // exactly as long as a handover could need them.
        //
        // `None` when the config turned it off, or on a platform with no
        // `execve`; the model manager reads that and disables its Load
        // button rather than offering something that would only refuse.
        // The file the MCP pane writes: `--config`, else the default search's
        // — the same resolution `load_config` made, minus a bundle's
        // built-in answers, which are no file to write.
        let config_file = config_path
            .clone()
            .or_else(default_server_config_path)
            .filter(|path| path.is_file());
        // Resolved here, once, from the tree this server was rooted at: a
        // code block downloaded out of a reply is a file for *that* project,
        // so it carries that project's licence or none. See
        // `WebState::project_licence` for why it is not read per render.
        let project_licence = orangu::license::Project::detect(&workspace);
        let web_addr = web_listener.local_addr()?;
        let asks = web_password.is_some() || web_keycloak.is_some();
        let session_key = if asks {
            web::auth::load_key().unwrap_or_else(|err| {
                log::warn!(
                    "orangu-server: console sign-ins will not outlast this process: {err:#}"
                );
                rand::random()
            })
        } else {
            rand::random()
        };
        if web_keycloak
            .as_ref()
            .is_some_and(|k| k.admin_role.is_none())
        {
            log::warn!(
                "orangu-server: [keycloak].admin_role is not set, so nobody who signs in through \
                 Keycloak can load models or change this server's settings"
            );
        }
        let open_to_network = !asks && !web_addr.ip().is_loopback();
        if open_to_network {
            log::warn!(
                "orangu-server: the web console on {web_addr} has no password: anyone who can \
                 reach it can read its chats and change this server"
            );
        }
        let access = Arc::new(web::auth::Access::new(
            web_password,
            web_keycloak,
            session_key,
            &web_allowed_hosts,
            web_addr.port(),
            tls_config.is_some(),
        ));
        let web_state = Arc::new(web::WebState {
            engine,
            api_key: web_api_key,
            project_licence,
            model_display,
            architecture,
            backend_label,
            model_path,
            models_dir,
            workspace,
            version: orangu::build_info::id(),
            jobs: Default::default(),
            catalog: Default::default(),
            handover,
            can_delete: delete_allowed,
            can_download: download_allowed,
            bundled: bundle.is_some(),
            loading: Default::default(),
            mcp_servers: std::sync::Mutex::new(mcp_servers),
            config_file,
            virtual_models: web_virtual_models,
            access,
            open_to_network,
        });
        let web_app = http::count_requests(web::build_router(web_state), process_metrics);
        // Not joined: when `serve` returns (any shutdown path below), the
        // tokio Runtime it's driven by is dropped right after in `main`,
        // which cancels every still-running spawned task, this one
        // included — the same abrupt-stop behavior the primary API
        // listener gets from losing the `tokio::select!` race below.
        //
        // The peer address is what wrong passwords are counted by.
        let web_app = web_app.into_make_service_with_connect_info::<std::net::SocketAddr>();
        let web_tls = tls_config.clone();
        tokio::spawn(async move {
            let _ = match web_tls {
                Some(config) => {
                    axum::serve(
                        tls::TlsListener::new(web_listener, config).with_connect_info(),
                        web_app,
                    )
                    .await
                }
                None => axum::serve(web_listener, web_app).await,
            };
        });
    }

    if let Some(metrics_listener) = metrics_listener {
        let metrics_app = web::auth::protect_hosts(
            http::build_metrics_router(metrics_state),
            Arc::new(web::auth::Hosts::new(
                config::PROMETHEUS_SECTION,
                &metrics_allowed_hosts,
            )),
        );
        // Fire-and-forget, same reasoning as the web console's listener just
        // above: this task is cancelled for free when the runtime is dropped
        // at shutdown, alongside every other spawned task.
        tokio::spawn(async move {
            let _ = axum::serve(metrics_listener, metrics_app).await;
        });
    }

    // One `select!` and one shutdown path either way — the TLS listener is an
    // `axum::serve::Listener` like the plain one, so only the listener changes.
    let service = app.into_make_service_with_connect_info::<std::net::SocketAddr>();
    // The prefixes earlier runs reused, prefilled in the background while
    // the listener is already taking requests (`engine::warm_prefixes`).
    match warm_prefixes {
        Some(prefixes) => {
            tokio::spawn(engine::warm_prefixes::warm_up(engine_for_warmup, prefixes));
        }
        None => engine::adapt::note(
            "prefix warm-up",
            "off",
            "prefix_warmup = off, or a role that generates nothing",
        ),
    }
    let serve_api = async move {
        match tls_config {
            Some(config) => axum::serve(
                tls::TlsListener::new(listener, config).with_connect_info(),
                service,
            )
            .await
            .context("server error"),
            None => axum::serve(listener, service).await.context("server error"),
        }
    };
    tokio::select! {
        result = serve_api => {
            result?;
        }
        _ = tokio::signal::ctrl_c() => {
            log::info!("shutting down");
        }
        _ = shutdown_rx.recv() => {
            log::info!("received shutdown request, shutting down");
        }
        // A real terminal Ctrl+C also delivers SIGINT, so this branch races
        // tokio::signal::ctrl_c() above for the exact same event — tokio::
        // select! picks whichever's ready essentially at random, so this
        // must print the same message rather than staying silent, or the
        // "shutting down" line only shows up on half of all Ctrl+Cs.
        _ = wait_for_sigint() => {
            log::info!("shutting down");
        }
        // What `kill` and a service manager send: the same way out, so what
        // is kept on the way — the prefix caches — is kept.
        _ = wait_for_sigterm() => {
            log::info!("shutting down");
        }
    }

    // A picture in flight runs on a blocking thread the runtime joins on the
    // way out; told now, it stops at its next transformer block or VAE
    // layer — seconds — instead of its next step, minutes at 1024 px.
    engine::image::request_shutdown();

    // **Before anything else on the way out**, and in this order.
    //
    // Two different things can be inside the vendor library when a Ctrl+C
    // arrives, and leaving either there while `main` returns runs the
    // library's static destructors underneath it — `pure virtual method
    // called`, then `terminate called without an active exception`.
    //
    // The preparation thread comes first because it is the one that can
    // still be *building* a service: probing widths, compiling, binding
    // graphs. During a first run there is no service yet, so the call below
    // would find nothing and return, which is exactly how that abort
    // survived having a shutdown at all. See `npu_tool::stop_preparation`.
    npu_tool::stop_preparation();
    // Then the service itself, whose device thread owns vendor C++ objects
    // and lives in a `OnceLock` static that Rust never drops. See
    // `orangu::npu_ffn::shutdown`.
    orangu::npu_ffn::shutdown();

    // Written on the way out rather than after every turn: a snapshot is a
    // whole `KvCache` per entry, and paying that on each request would cost
    // more than the re-prefill it saves on any model small enough to hold.
    // The trade-off inverts on a streaming model, and if it ever needs to be
    // taken per turn, `save_to` is already crash-safe (temp file, rename).
    if let (Some(pool), Some((dir, fingerprint))) = (
        prefix_cache_for_snapshot.as_ref(),
        prefix_cache_snapshot.as_ref(),
    ) {
        match pool.save_to(dir, fingerprint) {
            Ok(n) => log::info!("prefix cache saved {n} entries to {}", dir.display()),
            // A snapshot that could not be written costs a cold start next
            // time, which is exactly the status quo — never a failed exit.
            Err(err) => log::warn!("orangu-server: prefix cache not saved: {err}"),
        }
    }
    // A `[workers]` tree's prefix pool, saved on every node of the tree.
    workers::node::save_prefixes_on_exit();

    Ok(())
}

/// The configuration for this run: the file `--config` names, else the one
/// the default search finds, else — **only for a bundled binary** — the
/// built-in answers [`config::bundled_configuration`] holds.
///
/// That last case is the whole point of a bundle. An ordinary
/// `orangu-server` has nothing to serve and nowhere to look for one without
/// being told, so a missing config file is a plain error and always has
/// been; a bundled one is carrying its model, and needs a config file for
/// nothing but the things it already has defaults for.
fn load_config(
    explicit: Option<PathBuf>,
    cli_role: Option<config::Role>,
    daemon: bool,
) -> Result<ServerConfiguration> {
    let path = match explicit.or_else(default_server_config_path) {
        Some(path) => path,
        None => {
            let bundle = bundle::embedded().ok_or_else(|| {
                anyhow!(
                    "Missing config file; pass --config or add ./orangu-server.conf or ~/.orangu/orangu-server.conf (see --init)"
                )
            })?;
            return Ok(config::bundled_configuration(
                default_models_dir(),
                cli_role.unwrap_or(bundle.role),
                &bundle.listen,
            ));
        }
    };
    load_server_configuration(&path, cli_role, daemon)
        .with_context(|| format!("loading {}", path.display()))
}

/// Where models live for a run with no config file to say: the Hugging Face
/// hub cache, the same directory `--init` offers first and the one a
/// `huggingface-cli`/`llama.cpp` download already went to. `./models` only
/// when there is no home directory to hang it off, which is a broken
/// environment rather than a supported layout — an empty listing there is
/// still a better answer than refusing to start.
fn default_models_dir() -> PathBuf {
    init::huggingface_cache_dir().unwrap_or_else(|| PathBuf::from("models"))
}

/// `[orangu-server].models` when a config file can be found and read, and
/// [`default_models_dir`] otherwise — for `bundle`, which needs somewhere to
/// resolve and fetch a model spec but no configuration of its own.
fn models_dir_or_default(config_arg: Option<PathBuf>) -> PathBuf {
    load_config(config_arg, None, false)
        .map(|conf| conf.models)
        .unwrap_or_else(|_| default_models_dir())
}

fn metadata_string(gguf: &GgufFile, key: &str) -> Option<String> {
    gguf.metadata.iter().find_map(|(k, v)| {
        (k == key).then_some(v).and_then(|v| match v {
            GgufValue::String(s) => Some(s.clone()),
            _ => None,
        })
    })
}

/// The architecture, and whether this build can load it, for each group in
/// `groups` (aligned by index) — judged from each group's representative
/// file's own header (cheap: metadata + tensor directory, no tensor data),
/// for the `SUPPORTED` column of the `list` table and the model pickers.
/// `engine::loader::model_load_support` owns the actual judgement — which
/// can be stricter than the architecture string alone when a header-
/// detectable blocker exists — and this only maps its result onto the
/// lib-side `ModelSupport`
/// that `format_groups` renders. A file that can't even be opened is reported
/// unsupported with no architecture.
pub(crate) fn model_support(
    groups: &[orangu::model_spec::ModelGroup],
) -> Vec<orangu::model_spec::ModelSupport> {
    groups
        .iter()
        .map(|group| {
            // Every shard, not just the representative: a split model's
            // later shards carry their own tensor directory, and can use a
            // quantization shard 1 never does. Headers only — no tensor
            // data is read, and the summary open leaves the vocabulary
            // unread too: the architecture and the tensor types are all
            // the question needs.
            let mut architecture = None;
            let mut unsupported_quant = None;
            let mut virtual_on = None;
            let mut virtual_name = None;
            for path in &group.paths {
                let Ok(gguf) = GgufFile::open_summary(path) else {
                    continue;
                };
                if virtual_on.is_none()
                    && let Some(base) = orangu::virtual_model::base_of(&gguf)
                {
                    virtual_on = Some(base.to_string());
                    virtual_name = orangu::virtual_model::VirtualModel::from_gguf(&gguf)
                        .ok()
                        .map(|model| model.name);
                }
                let (arch, bad_quant) = engine::loader::model_load_support(&gguf);
                architecture = architecture.or(arch);
                unsupported_quant = unsupported_quant.or(bad_quant);
            }
            let supported = architecture.as_deref().is_some_and(|arch| {
                engine::loader::resolve_arch_family(arch).is_ok()
                    || engine::speech::is_speech_architecture(arch)
            });
            let required = config::Role::required_by(architecture.as_deref());
            let companion_of = architecture
                .as_deref()
                .and_then(orangu::model_spec::companion_of);
            orangu::model_spec::ModelSupport {
                architecture,
                supported,
                unsupported_quant,
                image: required == Some(config::Role::Image),
                video: required == Some(config::Role::Video),
                audio: required == Some(config::Role::Audio),
                companion_of,
                virtual_on,
                virtual_name,
            }
        })
        .collect()
}

/// Runs one of the GGUF-inventory subcommands (`system`/`suggest`/`list`/
/// `show`/`download`) to completion and returns — none of these load a
/// model or bind a listener, so there's no `tokio` runtime involved, unlike
/// [`serve`]. `system`/`suggest` don't even need a config file (they only
/// ever look at the local machine's own hardware, plus — for `system` — the
/// models directory a config names, if there is one); `list`/`show`/
/// `download` resolve against the same `[orangu-server].models` directory the
/// serving path uses, via the same [`load_config`] — `cli_role`/`daemon` are
/// passed as `None`/`false` since neither matters to a subcommand that never
/// serves anything.
fn run_command(
    config_arg: Option<PathBuf>,
    cli_role: Option<config::Role>,
    cli_listen: &ListenFlags,
    command: Command,
) -> Result<()> {
    match command {
        Command::System => {
            let mut os = orangu::os::detect();
            // Best-effort, unlike every other subcommand's `load_config?`:
            // `system` reports the machine, and has to keep working on one
            // with no config file at all (the first thing run after an
            // install, and what a bug report is asked for). A config that
            // is there adds the models directory's disk use and the room
            // left for the next download; one that isn't just leaves those
            // lines out.
            os.models = load_config(config_arg, None, false)
                .ok()
                .and_then(|conf| orangu::os::detect_model_storage(&conf.models));
            let cpu = orangu::hardware::detect_cpu();
            let gpus = orangu::hardware::detect_gpus(cpu.total_memory_bytes);
            let npu = orangu::npu::detect_npu_inventory();
            let power = orangu::hardware::detect_power();
            print!(
                "{}",
                orangu::hardware::format_report(&os, &cpu, &gpus, npu.as_ref(), &power)
            );
            Ok(())
        }
        Command::Suggest {
            sort: Some(SuggestSort::Best),
        } => {
            let conf = load_config(config_arg, None, false)?;
            let mut os = orangu::os::detect();
            os.models = orangu::os::detect_model_storage(&conf.models);
            let models = orangu::model_spec::scan_models_dir(&conf.models)?;
            let groups = orangu::model_spec::group_models(&models);
            let support = model_support(&groups);
            let cpu = orangu::hardware::detect_cpu();
            let gpus = orangu::hardware::detect_gpus(cpu.total_memory_bytes);
            let npu = orangu::npu::detect_npu_inventory();
            let ranking = best::rank_installed(&groups, &support, &conf, &cpu, &gpus);
            print!(
                "{}",
                best::format_top(&os, &cpu, &gpus, npu.as_ref(), &groups, &support, &ranking)
            );
            Ok(())
        }
        Command::Suggest { sort: None } => {
            let mut os = orangu::os::detect();
            // Same best-effort load as `system`, and for the same reason:
            // a machine with no config file still gets a suggestion, and
            // one with a config gets the models directory measured. Without
            // this the report claimed the machine had no models directory
            // while `list` was printing the models sitting in it.
            os.models = load_config(config_arg, None, false)
                .ok()
                .and_then(|conf| orangu::os::detect_model_storage(&conf.models));
            let cpu = orangu::hardware::detect_cpu();
            let gpus = orangu::hardware::detect_gpus(cpu.total_memory_bytes);
            let npu = orangu::npu::detect_npu_inventory();
            // This machine's own kernels, measured once per device and kept.
            let rates = speed::rates();
            print!(
                "{}",
                suggest::format_suggestion(&os, &cpu, &gpus, npu.as_ref(), &rates)
            );
            Ok(())
        }
        Command::List { sort } => {
            let conf = load_config(config_arg, None, false)?;
            let models = orangu::model_spec::scan_models_dir(&conf.models)?;
            let groups = orangu::model_spec::group_models(&models);
            let latest_commits = check_for_updates(&groups);
            let support = model_support(&groups);
            let last_used = orangu::model_registry::last_used_for(
                groups.iter().map(|group| group.paths.as_slice()),
            );
            let ranking = (sort == Some(ListSort::Best)).then(|| {
                let cpu = orangu::hardware::detect_cpu();
                let gpus = orangu::hardware::detect_gpus(cpu.total_memory_bytes);
                best::rank_installed(&groups, &support, &conf, &cpu, &gpus)
            });
            let order = match &ranking {
                Some(ranking) => ranking.order.clone(),
                None => list_order(&groups, &last_used, sort),
            };
            print!(
                "{}",
                orangu::model_spec::format_groups_in_view(
                    &groups,
                    &conf.models,
                    &latest_commits,
                    &support,
                    dimming(orangu::model_spec::Dimming::Unsupported),
                    orangu::model_spec::ListView {
                        last_used: Some(&last_used),
                        ranking: ranking.as_ref().map(|ranking| ranking.cells.as_slice()),
                        order: &order,
                    },
                )
            );
            Ok(())
        }
        Command::Plan { file, deep, json } => {
            let conf = load_config(config_arg, None, false)?;
            let path = match file {
                Some(spec) => orangu::model_spec::resolve_show_target(&conf.models, &spec)?,
                None => select_model_for_show(&conf.models)?,
            };
            let plan = engine::plan::analyze(&path)?;
            let cpu = orangu::hardware::detect_cpu();
            let gpus = orangu::hardware::detect_gpus(cpu.total_memory_bytes);
            // Everything the plan assumed, checked. A plan is only worth
            // acting on if the files it described are actually there and
            // this build can actually read them.
            let mut problems = Vec::new();
            let mut shard_count = 0;
            if deep {
                let gguf = GgufFile::open(&path)?;
                let shards = engine::loader::shard_paths(&path, &gguf)?;
                shard_count = shards.len();
                for shard in &shards {
                    match std::fs::metadata(shard) {
                        Ok(meta) if meta.len() > 0 => {}
                        Ok(_) => problems.push(format!("{} is empty", shard.display())),
                        Err(err) => problems.push(format!("{}: {err}", shard.display())),
                    }
                }
                if let Err(err) = engine::loader::resolve_arch_family(&plan.architecture) {
                    problems.push(format!("architecture: {err}"));
                }
            }
            if json {
                // Against the machine's *total* memory, not what is free: the
                // caller is typically about to stop another model to make
                // room, and what it needs to know is whether any amount of
                // room would do. Each card is checked on its own — see
                // `fit_plan` — and the KV cache is counted for every slot.
                let context = requested_context(None, conf.context);
                let kv_elements = context
                    .filter(|_| deep)
                    .and_then(|context| kv_elements_at(&path, context))
                    .unwrap_or(0);
                let on_device = !matches!(conf.backend, config::BackendPreference::Cpu);
                let cards: Vec<(String, u64)> = gpus
                    .iter()
                    .filter(|_| on_device)
                    .filter(|g| g.memory_kind == orangu::hardware::MemoryKind::Dedicated)
                    .filter_map(|g| Some((g.name.clone(), g.vram_total_bytes?)))
                    .collect();
                let fit = fit_plan(&FitInputs {
                    dense: plan.dense_bytes,
                    device_weights: plan.device_bytes.min(plan.dense_bytes),
                    kv_elements,
                    slots: conf.slots as u64,
                    host_pool: engine::backend::env_tuning_value(
                        "ORANGU_KV_POOL_BYTES",
                        default_host_kv_pool_bytes(cpu.total_memory_bytes),
                        "a positive byte count",
                        |v: u64| v > 0,
                    ),
                    cards: &cards,
                    speech: if cards.is_empty() {
                        0
                    } else {
                        match load_speech(&conf) {
                            Ok(speech) => speech
                                .filter(|s| !s.encoder_needs_cpu())
                                .map_or(0, |s| s.encoder_footprint().device_bytes()),
                            Err(err) => {
                                problems.push(format!("speech: {err:#}"));
                                0
                            }
                        }
                    },
                });
                let kv_bytes = fit.kv_device + fit.kv_host;
                let device_memory_bytes: u64 = cards.iter().map(|(_, b)| b).sum();
                // The card this profile's server lands on: the one its
                // `device` names, else the largest.
                let card_bytes = match &conf.device {
                    engine::backend::device::DeviceRequest::Name(name) => {
                        let name = name.to_lowercase();
                        cards
                            .iter()
                            .find(|(card, _)| card.to_lowercase().contains(&name))
                            .map(|(_, b)| *b)
                    }
                    _ => cards.iter().map(|(_, b)| *b).max(),
                };
                let needs_bytes = fit.device_needs + fit.host_needs;
                let capacity_bytes = cpu.total_memory_bytes + device_memory_bytes;
                let runs = problems.is_empty() && fit.memory_needs <= cpu.total_memory_bytes;
                if fit.memory_needs > cpu.total_memory_bytes {
                    problems.push(format!(
                        "it needs {} of this machine's memory ({}) — the weights the cards \
                         cannot hold{}, and the KV cache for {} slot(s){}",
                        orangu::format::format_bytes(fit.memory_needs),
                        orangu::format::format_bytes(cpu.total_memory_bytes),
                        if fit.overflow > 0 {
                            format!(
                                " ({} past the cards)",
                                orangu::format::format_bytes(fit.overflow)
                            )
                        } else {
                            String::new()
                        },
                        conf.slots,
                        context
                            .map(|c| format!(" at {c} tokens of context"))
                            .unwrap_or_default(),
                    ));
                }
                println!(
                    "{}",
                    serde_json::json!({
                        "model": path.display().to_string(),
                        "architecture": plan.architecture,
                        "total_bytes": plan.total_bytes,
                        "dense_bytes": plan.dense_bytes,
                        "device_bytes": plan.device_bytes,
                        "memory_bytes": cpu.total_memory_bytes,
                        "device_memory_bytes": device_memory_bytes,
                        "card_bytes": card_bytes,
                        "context": context,
                        "slots": conf.slots,
                        "kv_bytes": kv_bytes,
                        "kv_device_bytes": fit.kv_device,
                        "kv_host_bytes": fit.kv_host,
                        "kv_bytes_per_token": kv_elements_per_token(&path).map(|elements| {
                            engine::plan::kv_footprints(elements)
                                .into_iter()
                                .map(|(name, bytes)| (name.to_string(), bytes))
                                .collect::<std::collections::BTreeMap<_, _>>()
                        }),
                        "devices": fit.placed.iter().map(|(name, memory, placed)| serde_json::json!({
                            "name": name,
                            "memory_bytes": memory,
                            "placed_bytes": placed,
                        })).collect::<Vec<_>>(),
                        "device_needs_bytes": fit.device_needs,
                        "host_needs_bytes": fit.host_needs,
                        "memory_needs_bytes": fit.memory_needs,
                        "speech_device_bytes": fit.speech_device,
                        "needs_bytes": needs_bytes,
                        "capacity_bytes": capacity_bytes,
                        "checked": deep,
                        "runs": runs,
                        "problems": problems,
                    })
                );
                return Ok(());
            }
            print!(
                "{}",
                engine::plan::format_plan(
                    &plan,
                    cpu.available_memory_bytes,
                    plan_device(&gpus).as_ref().map(|(n, v)| (n.as_str(), *v)),
                )
            );
            if let Some(elements) = kv_elements_per_token(&path) {
                let context = requested_context(None, conf.context).unwrap_or(PLAN_KV_CONTEXT);
                print!(
                    "{}",
                    engine::plan::format_kv_footprints(elements * context as u64, context)
                );
                if matches!(
                    conf.backend,
                    config::BackendPreference::Cuda
                        | config::BackendPreference::OpenCl
                        | config::BackendPreference::Rocm
                ) {
                    println!("           kv_cache has no effect on this backend");
                }
            }
            if deep {
                if problems.is_empty() {
                    println!("Check      {shard_count} shard(s) readable, architecture supported");
                } else {
                    for problem in &problems {
                        println!("Problem    {problem}");
                    }
                    anyhow::bail!("{} problem(s) found", problems.len());
                }
            }
            Ok(())
        }
        Command::Show {
            file,
            full,
            tensors,
            path: paths_only,
        } => {
            let conf = load_config(config_arg, None, false)?;
            let path = match file {
                Some(spec) => orangu::model_spec::resolve_show_target(&conf.models, &spec)?,
                None => select_model_for_show(&conf.models)?,
            };
            let gguf = GgufFile::open(&path)?;
            if paths_only {
                for shard in engine::loader::shard_paths(&path, &gguf)? {
                    println!("{}", shard.display());
                }
                return Ok(());
            }
            print!("{}", format_show(&gguf, full, tensors));
            Ok(())
        }
        Command::NpuCompile {
            file,
            tokens,
            blocks,
            limit,
            force,
        } => {
            let conf = load_config(config_arg, None, false)?;
            let path = match file {
                Some(spec) => orangu::model_spec::resolve_show_target(&conf.models, &spec)?,
                None => select_model_for_show(&conf.models)?,
            };
            npu_tool::compile(&path, tokens, blocks.as_deref(), force, limit)
        }
        Command::NpuRun {
            file,
            tokens,
            blocks,
            repeats,
            limit,
        } => {
            let conf = load_config(config_arg, None, false)?;
            let path = match file {
                Some(spec) => orangu::model_spec::resolve_show_target(&conf.models, &spec)?,
                None => select_model_for_show(&conf.models)?,
            };
            npu_tool::run(&path, tokens, blocks.as_deref(), repeats, limit)
        }
        Command::NpuAttn {
            file,
            tokens,
            layer,
            run,
            artifact,
        } => {
            let conf = load_config(config_arg, None, false)?;
            let path = match file {
                Some(spec) => orangu::model_spec::resolve_show_target(&conf.models, &spec)?,
                None => select_model_for_show(&conf.models)?,
            };
            npu_tool::attn_probe(&path, tokens, layer, run, Path::new(&artifact))
        }
        Command::NpuHead {
            file,
            tokens,
            run,
            artifact,
        } => {
            let conf = load_config(config_arg, None, false)?;
            let path = match file {
                Some(spec) => orangu::model_spec::resolve_show_target(&conf.models, &spec)?,
                None => select_model_for_show(&conf.models)?,
            };
            npu_tool::head_probe(&path, tokens, run, Path::new(&artifact))
        }
        Command::Download {
            repo,
            yes,
            with_drafter,
        } => {
            let config_path = config_arg
                .clone()
                .or_else(config::default_server_config_path);
            let conf = load_config(config_arg, None, false)?;
            let repo = orangu::model_catalogue::with_catalogue_quant(
                orangu::model_download::strip_hub_url(&repo),
            );
            if !plan_before_download(&repo, yes)? {
                println!("Nothing downloaded.");
                return Ok(());
            }
            let path = orangu::model_download::download_model(&conf.models, &repo)?;
            println!("Downloaded to {}", path.display());
            if with_drafter {
                download_catalogue_drafter(&conf.models, &repo, &path, config_path.as_deref())?;
            }
            Ok(())
        }
        Command::Delete { model, yes } => {
            let conf = load_config(config_arg, None, false)?;
            let group = match model {
                Some(spec) => orangu::model_spec::resolve_delete_target(&conf.models, &spec)?,
                None => select_model_group(&conf.models, "delete")?,
            };
            let plural = if group.paths.len() == 1 { "" } else { "s" };
            // The quantization is named explicitly, not just the label: two
            // quantizations of one repo now share a `MODEL` cell (`QUANT` is
            // what tells them apart in `list`), so the label alone wouldn't
            // say which of them this irreversible step is about to remove.
            let quant = group
                .quantization
                .as_deref()
                .map(|quant| format!("{quant}, "))
                .unwrap_or_default();
            if !yes {
                let confirmed = confirm(&format!(
                    "Delete '{}' ({quant}{} file{plural}, {}) from {}? [y/N]: ",
                    group.label,
                    group.paths.len(),
                    orangu::format::format_bytes(group.size_bytes),
                    conf.models.display(),
                ))?;
                if !confirmed {
                    println!("Aborted. Nothing deleted.");
                    return Ok(());
                }
            }
            orangu::model_spec::delete_model(&conf.models, &group)?;
            println!(
                "Deleted '{}' ({quant}{} file{plural}, {})",
                group.label,
                group.paths.len(),
                orangu::format::format_bytes(group.size_bytes),
            );
            Ok(())
        }
        Command::Refresh { model, all, yes } => {
            let conf = load_config(config_arg, None, false)?;
            refresh::run(&conf.models, model, all, yes)
        }
        Command::Verify { model, all } => {
            let conf = load_config(config_arg, None, false)?;
            let group = match model {
                _ if all => None,
                Some(spec) => Some(orangu::model_spec::resolve_delete_target(
                    &conf.models,
                    &spec,
                )?),
                None => Some(select_model_group(&conf.models, "verify")?),
            };
            verify::run(&conf.models, group)
        }
        Command::Bundle {
            model,
            output,
            binary,
            yes,
            roles,
            listen,
        } => bundle::run(bundle::Request {
            // Unlike every other subcommand, a missing config file is not an
            // error here: `bundle` exists to produce a server for a machine
            // that has none, and is quite reasonably run on one. The models
            // directory is only where a spec is resolved and downloaded, and
            // the default download location is a fine answer for that.
            models_dir: models_dir_or_default(config_arg),
            model,
            // After the subcommand first, since that is where it reads most
            // naturally (`bundle <model> --code`); before it still works, so
            // a habit formed on the serving flags carries over.
            role: roles.role().or(cli_role),
            // Same precedence as the role: after the subcommand first, then
            // before it — so `bundle --host all` and `--host all bundle`
            // both bake the address in.
            listen: listen.or(cli_listen).bundled(),
            output,
            binary,
            yes,
        }),
        Command::Prune { identifier, yes } => prune::run(identifier, yes),
        Command::Encrypt { url } => encrypt::run(&url),
        Command::Transcribe {
            model,
            audio,
            language,
            full_window,
        } => transcribe(&model, &audio, language.as_deref(), full_window),
    }
}

/// `transcribe`: one WAV file through a speech-to-text model on the CPU,
/// the text on stdout and the timings on stderr.
fn transcribe(model: &Path, audio: &Path, language: Option<&str>, full_window: bool) -> Result<()> {
    let started = std::time::Instant::now();
    let model = engine::speech::load(model, Arc::new(engine::backend::CpuBackend))?;
    let loaded = started.elapsed();
    let bytes = std::fs::read(audio).with_context(|| format!("reading {}", audio.display()))?;
    let samples = engine::speech::wav::decode(&bytes)
        .with_context(|| format!("decoding {}", audio.display()))?;
    let options = engine::speech::Options {
        language: language.map(str::to_string),
        full_windows: full_window,
    };
    let t = model.transcribe(&samples, &options)?;
    println!("{}", t.text);
    eprintln!(
        "{}, language {}, {:.1}s of audio; load {:.2}s, mel {:.2}s, encode {:.2}s, decode {:.2}s ({} tokens)",
        model.family(),
        t.language,
        t.seconds,
        loaded.as_secs_f32(),
        t.timings.mel.as_secs_f32(),
        t.timings.encode.as_secs_f32(),
        t.timings.decode.as_secs_f32(),
        t.timings.tokens
    );
    let stages: Vec<String> = t
        .timings
        .stages
        .iter()
        .map(|(s, d)| format!("{s} {:.2}s", d.as_secs_f32()))
        .collect();
    eprintln!(
        "encoder ({} positions): {}",
        t.timings.positions,
        stages.join(", ")
    );
    Ok(())
}

/// Display order for `list`. Indices always refer to the canonical,
/// alphabetically grouped inventory, which is also the order numeric model
/// resolution uses. A sorted table can therefore move a row without changing
/// its `NR`.
fn list_order(
    groups: &[orangu::model_spec::ModelGroup],
    last_used: &[Option<u64>],
    sort: Option<ListSort>,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..groups.len()).collect();
    match sort {
        // `Best` weighs the machine as well; `best::rank_installed` orders it.
        None | Some(ListSort::Best) => {}
        Some(ListSort::Size) => {
            order.sort_by_key(|&index| std::cmp::Reverse(groups[index].size_bytes));
        }
        Some(ListSort::LastUsed) => {
            order.sort_by(|&left, &right| last_used[right].cmp(&last_used[left]));
        }
    }
    order
}

/// The latest downloadable state for every distinct Hugging Face repo
/// `groups` came from - deduped by repo id, so a repo with several `:quant`
/// rows costs one lookup, not one per row. Shared by `list` (which marks
/// rows `(Refresh)` only when that row's own files changed) and `refresh`
/// (which greys the ones that did not), so the two always agree on what is
/// stale. Failures are swallowed per repo by
/// [`orangu::model_download::latest_repo_updates`] itself: an unreachable
/// Hub yields an empty map, never an error.
pub(crate) fn check_for_updates(
    groups: &[orangu::model_spec::ModelGroup],
) -> std::collections::HashMap<String, orangu::model_download::RepoUpdateInfo> {
    let repos: Vec<String> = groups
        .iter()
        .filter_map(|g| g.hf_repo.clone())
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();
    orangu::model_download::latest_repo_updates(&repos)
}

/// `mode` when stdout is a terminal, [`Dimming::Off`] when it isn't — every
/// caller that prints `list`'s table wants exactly this. Redirected or piped
/// output stays escape-free, which is what the shell-completion scripts
/// parsing it by column depend on.
///
/// [`Dimming::Off`]: orangu::model_spec::Dimming::Off
pub(crate) fn dimming(mode: orangu::model_spec::Dimming) -> orangu::model_spec::Dimming {
    if std::io::stdout().is_terminal() {
        mode
    } else {
        orangu::model_spec::Dimming::Off
    }
}

/// Lists every `.gguf` model under `models_dir` (the same table `list`
/// prints) and prompts for an `NR`, for `show` invoked with no file
/// argument. Returns the chosen model's representative path — the same one
/// `resolve_show_target`'s own NR resolution would give an explicit `NR`
/// argument, so both paths into `show` end up looking at exactly the same
/// file.
fn select_model_for_show(models_dir: &Path) -> Result<PathBuf> {
    let models = orangu::model_spec::scan_models_dir(models_dir)
        .with_context(|| format!("scanning {}", models_dir.display()))?;
    let groups = orangu::model_spec::group_models(&models);
    if groups.is_empty() {
        bail!("no .gguf models found under {}", models_dir.display());
    }
    print!(
        "{}",
        orangu::model_spec::format_groups(
            &groups,
            models_dir,
            &Default::default(),
            &model_support(&groups),
            dimming(orangu::model_spec::Dimming::Unsupported),
        )
    );

    print!("\nSelect a model (NR): ");
    std::io::stdout().flush().ok();
    let mut input = String::new();
    std::io::stdin()
        .read_line(&mut input)
        .context("failed to read model selection")?;
    let nr: usize = input
        .trim()
        .parse()
        .with_context(|| format!("'{}' is not a number", input.trim()))?;
    let count = groups.len();
    nr.checked_sub(1)
        .and_then(|index| groups.into_iter().nth(index))
        .map(|group| group.representative_path)
        .ok_or_else(|| anyhow!("no model with NR {nr} ({count} model(s) listed)"))
}

/// Lists every `.gguf` model under `models_dir` (the same table `list`
/// prints) and prompts for an `NR`, for `delete` and `verify` invoked with
/// no model argument; `action` is which. Returns the chosen model's full
/// `ModelGroup` — every shard, not just the representative one — so the
/// caller acts on all of them.
fn select_model_group(models_dir: &Path, action: &str) -> Result<orangu::model_spec::ModelGroup> {
    let models = orangu::model_spec::scan_models_dir(models_dir)
        .with_context(|| format!("scanning {}", models_dir.display()))?;
    let groups = orangu::model_spec::group_models(&models);
    if groups.is_empty() {
        bail!("no .gguf models found under {}", models_dir.display());
    }
    print!(
        "{}",
        orangu::model_spec::format_groups(
            &groups,
            models_dir,
            &Default::default(),
            &model_support(&groups),
            dimming(orangu::model_spec::Dimming::Unsupported),
        )
    );

    print!("\nSelect a model to {action} (NR): ");
    std::io::stdout().flush().ok();
    let mut input = String::new();
    std::io::stdin()
        .read_line(&mut input)
        .context("failed to read model selection")?;
    let nr: usize = input
        .trim()
        .parse()
        .with_context(|| format!("'{}' is not a number", input.trim()))?;
    let count = groups.len();
    nr.checked_sub(1)
        .and_then(|index| groups.into_iter().nth(index))
        .ok_or_else(|| anyhow!("no model with NR {nr} ({count} model(s) listed)"))
}

/// The context `plan` prices a KV cache at when none is configured.
const PLAN_KV_CONTEXT: usize = 8192;

/// The `f32` elements of KV one token takes in host pages for the model at
/// `path`, or `None` if it has no such cache to price.
fn kv_elements_per_token(path: &std::path::Path) -> Option<u64> {
    let loaded = engine::loader::LoadedModel::open(path).ok()?;
    Some(engine::arch::kv_host_elements_per_token(&loaded) as u64).filter(|&elements| elements > 0)
}

/// The KV cache of the model at `path` for `context` tokens, at two bytes an
/// element, the least any storage takes.
/// KV elements one sequence of `context` tokens holds.
fn kv_elements_at(path: &std::path::Path, context: usize) -> Option<u64> {
    let loaded = engine::loader::LoadedModel::open(path).ok()?;
    Some(
        engine::arch::kv_elements_per_token(&loaded) as u64 * context as u64
            + engine::arch::kv_fixed_elements(&loaded, context) as u64,
    )
}

/// Gives the KV pool's device pages back to the driver after the server has
/// sat idle for `ORANGU_KV_DEVICE_IDLE_S` seconds (300 unless set; `0`
/// never), checked every few seconds on a thread of its own that ends with
/// the pool. The pages are built again on the next request
/// (`KvPool::device_pages`).
fn release_idle_device_pages(pool: &Arc<engine::kv_pool::KvPool>) {
    let seconds = engine::backend::env_tuning_value(
        "ORANGU_KV_DEVICE_IDLE_S",
        300u64,
        "a whole number of seconds",
        |_| true,
    );
    if seconds == 0 || pool.device_bytes() == 0 {
        return;
    }
    let idle = std::time::Duration::from_secs(seconds);
    let pool = Arc::downgrade(pool);
    let _ = std::thread::Builder::new()
        .name("kv-idle".to_string())
        .spawn(move || {
            let tick = (idle / 10).clamp(
                std::time::Duration::from_secs(1),
                std::time::Duration::from_secs(30),
            );
            loop {
                std::thread::sleep(tick);
                let Some(pool) = pool.upgrade() else {
                    return;
                };
                pool.release_idle_device(idle);
            }
        });
}

/// One sequence's KV cache at `context`, at two bytes an element — the least
/// any storage takes.
fn kv_bytes_at(path: &std::path::Path, context: usize) -> Option<u64> {
    kv_elements_at(path, context).map(|elements| elements * 2)
}

/// The dedicated cards' memory a model can use beside the machine's own: none
/// on the CPU backend.
fn device_memory_bytes(
    conf: &config::ServerConfiguration,
    gpus: &[orangu::hardware::GpuInfo],
) -> u64 {
    if matches!(conf.backend, config::BackendPreference::Cpu) {
        return 0;
    }
    gpus.iter()
        .filter(|g| g.memory_kind == orangu::hardware::MemoryKind::Dedicated)
        .filter_map(|g| g.vram_total_bytes)
        .sum()
}

/// What `plan --json` weighs a model's fit from.
struct FitInputs<'a> {
    /// Weights every token touches.
    dense: u64,
    /// Of those, the ones a device backend uploads.
    device_weights: u64,
    /// KV elements of one sequence at the configured context.
    kv_elements: u64,
    slots: u64,
    /// The host KV pool's budget.
    host_pool: u64,
    /// The dedicated cards a device backend places on, and their memory;
    /// empty on the CPU backend.
    cards: &'a [(String, u64)],
    /// The speech encoder's device bytes: on a card only where the model
    /// leaves room for them, never in its place.
    speech: u64,
}

/// Where a model's bytes go, device by device.
#[derive(Debug, PartialEq)]
struct FitPlan {
    /// KV on the cards: every slot's full context at two bytes an element.
    kv_device: u64,
    /// KV in host memory: the pool's `f32` rows for every slot's full
    /// context, up to the pool's budget.
    kv_host: u64,
    /// What wants a card: its weights and its KV.
    device_needs: u64,
    /// What lives in host memory whatever the cards hold.
    host_needs: u64,
    /// Each card: its name, memory and what is placed on it.
    placed: Vec<(String, u64, u64)>,
    /// What wanted a card and found none with room: it runs from host
    /// memory, as a model that overflows its card does.
    overflow: u64,
    /// Host memory needed in all.
    memory_needs: u64,
    /// The speech encoder's bytes a card took; zero when it runs on the CPU.
    speech_device: u64,
}

/// Places a model card by card rather than against one pooled number: the
/// weights a device backend uploads and their KV fill each card in turn, what
/// is left over runs from host memory beside the weights no card takes and
/// the host pool, and only host memory decides whether it runs. A pooled sum
/// let a card's free bytes stand in for host memory a host-only tensor needed.
fn fit_plan(inputs: &FitInputs<'_>) -> FitPlan {
    let on_device = !inputs.cards.is_empty();
    let all_slots = inputs.kv_elements.saturating_mul(inputs.slots);
    let kv_device = if on_device {
        all_slots.saturating_mul(2)
    } else {
        0
    };
    let kv_host = all_slots.saturating_mul(4).min(inputs.host_pool);
    let device_weights = if on_device { inputs.device_weights } else { 0 };
    let device_needs = device_weights + kv_device;
    let host_needs = inputs.dense.saturating_sub(device_weights) + kv_host;
    let mut left = device_needs;
    let mut placed: Vec<(String, u64, u64)> = inputs
        .cards
        .iter()
        .map(|(name, memory)| {
            let here = left.min(*memory);
            left -= here;
            (name.clone(), *memory, here)
        })
        .collect();
    let speech_card = placed
        .iter_mut()
        .find(|(_, memory, here)| inputs.speech > 0 && memory - *here >= inputs.speech);
    let speech_device = speech_card.map_or(0, |(_, _, here)| {
        *here += inputs.speech;
        inputs.speech
    });
    FitPlan {
        speech_device,
        kv_device,
        kv_host,
        device_needs,
        host_needs,
        placed,
        overflow: left,
        memory_needs: host_needs + left,
    }
}

/// The format of values that differs from the keys', from the config file or
/// from `ORANGU_KV_CACHE_VALUES` for one run.
fn kv_values(conf: &config::ServerConfiguration) -> Option<config::KvValues> {
    engine::backend::tuning_profile::env_var("ORANGU_KV_CACHE_VALUES")
        .ok()
        .and_then(|raw| config::KvValues::parse(&raw))
        .or(conf.kv_cache_values)
}

/// Refuses values a device does not store rather than quietly storing something
/// else: they are the keys' format, or `q4_0` beside `f16` or `q8_0` keys.
fn kv_values_fit_device(
    values: Option<config::KvValues>,
    storage: engine::backend::vulkan_shaders::KvStorage,
) -> Result<()> {
    match values.map(config::KvValues::row_format) {
        Some(wanted) if wanted != storage.v => anyhow::bail!(
            "kv_cache_values = {} does not go with these keys on a GPU: it stores values as the \
             keys are, or as q4_0 beside f16 or q8_0 keys",
            wanted.tag()
        ),
        _ => Ok(()),
    }
}

/// Below this many tokens, one coding-agent request can fill its context.
const SMALL_CONTEXT: usize = 16 * 1024;

/// What raises a small request limit here: `q8_0` where it shrinks the copy of
/// the cache whose memory sets the limit.
fn small_context_advice(host_limits: bool, q8_on_host: bool, q8_on_device: bool) -> &'static str {
    let q8_helps = if host_limits {
        q8_on_host
    } else {
        q8_on_device
    };
    if q8_helps {
        "; kv_cache = q8_0 makes the cache smaller and so raises this, at a small cost in quality"
    } else if host_limits {
        "; host memory sets this limit, and a larger ORANGU_KV_POOL_BYTES raises it"
    } else {
        ""
    }
}

/// The startup warning for a request limit that is small because of memory,
/// not because of the model.
fn small_context_warning(limit: usize, n_ctx_train: usize, advice: &str) -> Option<String> {
    if limit >= SMALL_CONTEXT.min(n_ctx_train) {
        return None;
    }
    Some(format!(
        "orangu-server: [kv] {limit} tokens per request is small: long prompts are refused and \
         long replies cut off{advice}"
    ))
}

/// What sealed host pages hold beside a device that keeps its own in
/// `storage`, or `None` for `f32`.
fn device_kv_formats(
    storage: engine::backend::vulkan_shaders::KvStorage,
) -> Option<engine::kv_pool::HostFormats> {
    (storage != engine::backend::vulkan_shaders::KvStorage::F32).then_some(
        engine::kv_pool::HostFormats {
            k: storage.k,
            v: storage.v,
        },
    )
}

/// What the CPU backend's sealed pages should hold, or `None` for `f32`.
fn host_kv_formats(
    conf: &config::ServerConfiguration,
    on_cpu: bool,
) -> Option<engine::kv_pool::HostFormats> {
    if !on_cpu {
        return None;
    }
    let keys = engine::backend::tuning_profile::env_var("ORANGU_KV_CACHE")
        .ok()
        .and_then(|raw| config::KvCache::parse(&raw))
        .unwrap_or(conf.kv_cache);
    let k = keys.row_format();
    let formats = engine::kv_pool::HostFormats {
        k,
        v: kv_values(conf).map_or(k, config::KvValues::row_format),
    };
    let plain = engine::kv_rows::RowFormat::F32;
    (formats.k != plain || formats.v != plain).then_some(formats)
}

/// Plans a `download` target against this machine **before** fetching it,
/// and answers whether the download should go ahead.
///
/// A GGUF file states what it needs in its tensor table, and the table sits
/// at the front of the file, so `engine::plan` can answer "what would this
/// cost to run here" from a few hundred kilobytes of each shard's header
/// rather than from the model. That is the whole reason to do this before
/// the download instead of after it: the answer arrives while it can still
/// change the decision, in seconds, against a repo that may be hundreds of
/// gigabytes.
///
/// Only a model that **cannot run here** stops to ask. The test is
/// `Plan::dense_fits_in` — the same one the printed verdict is written from,
/// so the prompt can never contradict the report above it. A model whose
/// experts do not fit does *not* prompt: those stream from disk, so that
/// model is slow rather than broken, and a warning there would be crying
/// wolf on the case orangu is specifically built to handle.
///
/// Planning is a courtesy and never a gate. Every failure — no network, a
/// rate limit, a private repo, a header this build cannot parse — returns
/// `true` and lets the download proceed. The one thing this must not do is
/// turn a working download into a failure because the advisory step ahead
/// of it did not work.
/// The `ggml_type`s the banner names as the kernels this model decodes
/// through, most common first.
///
/// Floats are excluded **when the file has anything else**, because on a
/// quantized model they carry the norms and biases and would otherwise
/// outnumber the type the weight bytes are actually in.
///
/// They are counted when they are all there is. A `BF16` or `F16` file has no
/// quantized tensors at all, so the unconditional exclusion left the set empty
/// and the banner read `Kernels none` — which says "this build has no kernel
/// for your model" to a reader, when the truth is the opposite. The rule was
/// right about its own case and wrong about the case it did not consider.
///
/// Ordered by count and then by type id, so two runs of the same file print
/// the same line rather than following `HashMap` iteration order.
fn dominant_tensor_types<'a>(tensors: impl Iterator<Item = (&'a str, u32)>) -> Vec<u32> {
    let is_float = |ty: u32| {
        ty == engine::quant::GGML_TYPE_F32
            || ty == engine::quant::GGML_TYPE_F16
            || ty == engine::quant::GGML_TYPE_BF16
    };
    let mut quantized: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    let mut floats: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for (_, ty) in tensors {
        *if is_float(ty) {
            &mut floats
        } else {
            &mut quantized
        }
        .entry(ty)
        .or_default() += 1;
    }
    let counts = if quantized.is_empty() {
        floats
    } else {
        quantized
    };
    let mut types: Vec<(u32, usize)> = counts.into_iter().collect();
    types.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    types.into_iter().map(|(ty, _)| ty).collect()
}

fn plan_before_download(repo: &str, yes: bool) -> Result<bool> {
    // Resolution failures are silent on purpose. Everything that can go
    // wrong here — the repo missing, the token rejected, no file matching
    // the `:quant` — is something `download_model` is about to hit while
    // making the very same two Hub calls, and reporting it twice tells the
    // user nothing the second line didn't. A *plan* failure below is
    // different: the download will sail past a header this build cannot
    // parse, so nothing else would ever mention it.
    let Ok(model) = orangu::model_download::resolve_remote_model(repo) else {
        return Ok(true);
    };
    let plan = match engine::plan::analyze_shards(model.headers()) {
        Ok(plan) => plan,
        Err(err) => {
            eprintln!("orangu-server: could not plan {repo} before downloading: {err}");
            return Ok(true);
        }
    };

    let cpu = orangu::hardware::detect_cpu();
    let gpus = orangu::hardware::detect_gpus(cpu.total_memory_bytes);
    println!(
        "Download   {} · {} · {}",
        repo,
        model.commit.chars().take(7).collect::<String>(),
        orangu::format::format_bytes(model.total_bytes()),
    );
    print!(
        "{}",
        engine::plan::format_plan(
            &plan,
            cpu.available_memory_bytes,
            plan_device(&gpus).as_ref().map(|(n, v)| (n.as_str(), *v)),
        )
    );

    if plan.dense_fits_in(cpu.available_memory_bytes) || yes {
        return Ok(true);
    }
    confirm(
        "\nThis model is larger than this machine's RAM and will stream from disk, which is slow. Download anyway? [y/N]: ",
    )
}

/// The GPU a plan should be judged against — the one the server would load
/// onto — as `(name, capacity)`, or `None` on a machine with no dedicated
/// card.
///
/// The largest *dedicated* GPU, which is `suggest`'s own
/// `largest_dedicated_gpu` rather than a second rule, and which agrees with
/// what `engine::backend::device`'s preference order picks: discrete
/// outranks integrated, so on a laptop with both, the 4 GiB discrete card is
/// the target even though the integrated one reports far more.
///
/// That last point is the whole reason this is not a one-liner. The obvious
/// spelling — the largest `vram_total_bytes` over every GPU — reads an
/// integrated GPU's *shared* pool, which is all of system RAM, and so
/// reports 62 GiB of "VRAM" on a machine whose real ceiling is 4 GiB. It
/// also double-counts: that memory is already on the RAM line beside it.
fn plan_device(gpus: &[orangu::hardware::GpuInfo]) -> Option<(String, u64)> {
    let gpu = suggest::largest_dedicated_gpu(gpus)?;
    Some((gpu.name.clone(), gpu.vram_total_bytes?))
}

/// Reads a Yes/No confirmation from stdin, defaulting to No on an empty
/// entry or unrecognized input — `delete` (and `prune`, `crate::prune`) is
/// destructive, so anything but an explicit "y"/"yes" leaves the model(s)/
/// session(s) untouched. A closed stdin (EOF) also reads as an empty line
/// here, so a non-interactive invocation without `--yes` safely deletes
/// nothing rather than hanging or guessing.
pub(crate) fn confirm(prompt: &str) -> Result<bool> {
    print!("{prompt}");
    std::io::stdout().flush().ok();
    let mut line = String::new();
    std::io::stdin()
        .read_line(&mut line)
        .context("failed to read confirmation")?;
    Ok(matches!(line.trim().to_lowercase().as_str(), "y" | "yes"))
}

pub(crate) fn format_show(gguf: &GgufFile, full: bool, tensors: bool) -> String {
    let preview_limit = if full {
        usize::MAX
    } else {
        DEFAULT_ARRAY_PREVIEW
    };

    let mut out = String::new();
    out.push_str(&format!("GGUF version   : {}\n", gguf.version));
    out.push_str(&format!("Metadata pairs : {}\n", gguf.metadata.len()));
    out.push_str(&format!("Tensors        : {}\n", gguf.tensors.len()));
    out.push_str(&format!("Alignment      : {} bytes\n", gguf.alignment));
    out.push_str(&format!("Data offset    : {} bytes\n", gguf.data_offset));

    out.push_str("\nMetadata\n");
    let key_width = gguf
        .metadata
        .iter()
        .map(|(k, _)| k.len())
        .max()
        .unwrap_or(0);
    for (key, value) in &gguf.metadata {
        out.push_str(&format!(
            "  {key:<key_width$} = {}\n",
            value.display(preview_limit)
        ));
    }

    if tensors {
        out.push_str("\nTensors\n");
        let name_width = gguf.tensors.iter().map(|t| t.name.len()).max().unwrap_or(0);
        let type_width = gguf
            .tensors
            .iter()
            .map(|t| ggml_type_name(t.ggml_type).len())
            .max()
            .unwrap_or(0);
        for tensor in &gguf.tensors {
            out.push_str(&format!(
                "  {:<name_width$}  {:<type_width$}  {}  (offset {})\n",
                tensor.name,
                ggml_type_name(tensor.ggml_type),
                tensor.shape(),
                tensor.offset
            ));
        }
    }

    out
}

/// Lists every `.gguf` model under `models_dir` (the same table
/// `orangu-server list` prints, `LAST_USED` and `SUPPORTED` columns and all
/// — models this build can't load are shown greyed rather than hidden: a
/// user can still pick one and will hit the same clear "not yet supported"
/// error `prepare` gives for any other unsupported model) and prompts for an
/// `NR`, for `orangu-server` invoked with no model argument. Returns the
/// chosen model's file path and its display label.
///
/// The one thing not carried over from `list` is the `(Refresh)` marker:
/// that costs a Hugging Face round trip per repo, and this table is on the
/// path to starting a server, not to maintaining the models directory.
///
/// A directory holding exactly one model ([`init::sole_model`], shared with
/// the `--init` wizard's own `model` prompt) skips the `NR` prompt entirely
/// and goes straight on to the caller's role prompt.
/// What the startup picker settled on: the file to serve, the label to
/// call it by, and whether it is a picture or video generator — known from the
/// table's own `SUPPORTED` column, so the caller can skip the role prompt
/// for a model whose role is not a choice (`Role::fixed_by_model`).
struct SelectedModel {
    path: PathBuf,
    label: String,
    /// Whether the model fixes its own role — a picture or video generator,
    /// whose role is never prompted for.
    generator: bool,
}

/// The role a model has to be served in, reconciled with the one asked
/// for.
///
/// `image` and `video` are the model's own role rather than the operator's
/// choice: a `qwen_image` (or `ltxv`) file (`Role::required_by`) comes up in it whatever `role`
/// was resolved to so far, and refuses any *explicit* other role — the
/// CLI flag (`cli_role`), or under `--daemon` the config file's `role` key
/// (`config_role`), which is the flag's stand-in when there is no terminal
/// to pass one on. The other way round, `--image` or `--video` (or `role =
/// image`/`video`) on a language model is refused too: there is no picture
/// or video pipeline to run it in. A language model with no explicit role keeps whatever `role` the
/// prompt or the default gave it.
fn fix_role_for_model(
    role: config::Role,
    cli_role: Option<config::Role>,
    config_role: Option<config::Role>,
    model_label: &str,
    architecture: Option<&str>,
) -> Result<config::Role> {
    let required = config::Role::required_by(architecture);
    let explicit = cli_role.or(config_role);
    match (required, explicit) {
        (Some(required), Some(asked)) if asked != required => {
            let how = match cli_role {
                Some(_) => format!("--{}", asked.label()),
                None => format!("[{}].role = {}", config::SERVER_SECTION, asked.label()),
            };
            let or_pass = match required {
                config::Role::Audio => String::new(),
                other => format!(" or pass --{}", other.label()),
            };
            bail!(
                "{model_label} is a {} model, which is only served in the {} role; \
                 drop {how}{or_pass}",
                architecture.unwrap_or("picture"),
                required.label(),
            )
        }
        (Some(required), _) => Ok(required),
        (None, _) if role.fixed_by_model() => {
            let how = match cli_role {
                Some(_) => format!("--{}", role.label()),
                None => format!("[{}].role = {}", config::SERVER_SECTION, role.label()),
            };
            let (serves, kind) = match role {
                config::Role::Video => ("video generators (ltxv)", "a video"),
                config::Role::Audio => ("speech models (qwen3tts, speech to text)", "a speech"),
                _ => (
                    "picture generators (qwen_image, qwen_image_2_1, flux2_klein, moss_image, \
                     minimax_h3_image)",
                    "an image",
                ),
            };
            bail!(
                "{how} serves {serves} only, and {model_label} is a {} model; pick {kind} model \
                 or another role",
                architecture.unwrap_or("language")
            )
        }
        (None, _) => Ok(role),
    }
}

fn select_model_interactively(
    models_dir: &Path,
    configured: Option<&str>,
    role: Option<config::Role>,
) -> Result<SelectedModel> {
    let models = orangu::model_spec::scan_models_dir(models_dir)
        .with_context(|| format!("scanning {}", models_dir.display()))?;
    let mut groups = orangu::model_spec::group_models(&models);
    if groups.is_empty() {
        bail!(
            "no .gguf models found under {}; download one first (e.g. `orangu-server download <user>/<model>`) or pass one directly: orangu-server <model>",
            models_dir.display()
        );
    }

    // Which rows the flag that was given can serve: `--image` the picture
    // generators, `--video` the video generators, any other flag the language models, and no flag at all
    // everything this build loads — the role is settled by the pick then,
    // fixed for an image model and prompted for otherwise.
    let mode = match role {
        Some(config::Role::Image) => orangu::model_spec::Dimming::ImageModels,
        Some(config::Role::Video) => orangu::model_spec::Dimming::VideoModels,
        Some(config::Role::Audio) => orangu::model_spec::Dimming::AudioModels,
        Some(_) => orangu::model_spec::Dimming::TextModels,
        None => orangu::model_spec::Dimming::Unsupported,
    };
    let mut support = model_support(&groups);
    let mut filtered = false;
    // A generator flag lists only the models it can serve: a picture,
    // video or speech model is what was asked for, and the language
    // models around it are not a choice.
    if let Some(kind) = match mode {
        orangu::model_spec::Dimming::ImageModels => Some("image"),
        orangu::model_spec::Dimming::VideoModels => Some("video"),
        orangu::model_spec::Dimming::AudioModels => Some("speech"),
        _ => None,
    } {
        let (kept_groups, kept_support): (Vec<_>, Vec<_>) = groups
            .into_iter()
            .zip(support)
            .filter(|(_, support)| support.selectable(mode))
            .unzip();
        groups = kept_groups;
        support = kept_support;
        filtered = true;
        if groups.is_empty() {
            bail!(
                "no {kind} models found under {}; download one first (e.g. `orangu-server \
                 download <user>/<model>`) or pass one directly: orangu-server --{} <model>",
                models_dir.display(),
                role.unwrap_or_default().label()
            );
        }
    }
    let last_used =
        orangu::model_registry::last_used_for(groups.iter().map(|group| group.paths.as_slice()));
    print!(
        "{}",
        orangu::model_spec::format_groups_with_last_used(
            &groups,
            models_dir,
            &Default::default(),
            &support,
            dimming(mode),
            Some(&last_used),
        )
    );
    // A greyed row is not on offer: the table said so, and the message
    // says why in the same words the role flag's own help does.
    let check = |index: usize, group: &orangu::model_spec::ModelGroup| -> Result<bool> {
        let support = &support[index];
        if support.loadable() && !support.selectable(mode) {
            let asked = role.unwrap_or_default();
            let (kind, why) = if support.image {
                (
                    "an image",
                    "an image model is only served in the image role (--image, or no role flag)",
                )
            } else if support.video {
                (
                    "a video",
                    "a video model is only served in the video role (--video, or no role flag)",
                )
            } else if support.audio {
                (
                    "a speech",
                    "a speech model is only served in the audio role (no role flag)",
                )
            } else if asked == config::Role::Video {
                ("a language", "--video serves video models only")
            } else if asked == config::Role::Audio {
                ("a language", "the audio role serves speech models only")
            } else {
                ("a language", "--image serves image models only")
            };
            bail!(
                "{} is {kind} model, which the {} role does not serve; {why}",
                group.label,
                asked.label(),
            );
        }
        Ok(support.image || support.video || support.audio)
    };

    // A single listed model is not a choice — take it and move straight on
    // to the role prompt, rather than asking for the only NR on offer. The
    // table above is still printed: it's what names the model being taken,
    // and whether this build supports it at all. Echoed in the same
    // `key: value` shape as the `role [all]: ` prompt that follows, matching
    // how `--init` echoes the same decision.
    if let Some(only) = init::sole_model(&groups) {
        let generator = check(0, only)?;
        println!("\nmodel: {}", only.label);
        return Ok(SelectedModel {
            path: only.representative_path.clone(),
            label: only.label.clone(),
            generator,
        });
    }

    // `[orangu-server].model`, as the `NR` of the row it names — the prompt
    // asks for a number, so that is the form to pre-select it in. A config
    // naming a model that isn't installed has no row to point at; its spec
    // is offered as written instead, and Enter fetches it exactly as
    // `orangu-server <spec>` would. Unless the flag rules that model out:
    // `--image` with a language model configured (the usual config, and
    // the usual way to ask for a picture) pre-selects the first picture
    // model instead, and a language-model flag with a picture model
    // configured the first language model — Enter on a greyed row would
    // only be refused by `check` below.
    let default = configured.and_then(|spec| match init::nr_of(&groups, spec) {
        Some(nr) if support[nr - 1].selectable(mode) => Some(nr.to_string()),
        Some(_) => None,
        // Not listed: under a generator flag, a model of another kind (the
        // usual language model) that the filter left out; otherwise a spec
        // still to fetch.
        None if filtered => None,
        None => Some(spec.to_string()),
    });
    // Otherwise the most recently used row the flag can serve, then its
    // first.
    let default = default.or_else(|| {
        (mode != orangu::model_spec::Dimming::Unsupported)
            .then(|| {
                let selectable = || {
                    support
                        .iter()
                        .enumerate()
                        .filter(|(_, support)| support.selectable(mode))
                        .map(|(index, _)| index)
                };
                selectable()
                    .filter_map(|index| last_used[index].map(|at| (at, index)))
                    .max_by_key(|&(at, index)| (at, std::cmp::Reverse(index)))
                    .map(|(_, index)| index)
                    .or_else(|| selectable().next())
                    .map(|index| (index + 1).to_string())
            })
            .flatten()
    });
    let answer = init::prompt_model_nr(&groups, default.as_deref())?;
    // Enter on the ghost leaves the line blank; put the value that was
    // actually taken back on it, so the transcript says what was chosen.
    init::echo_answer("Model: ", &answer);

    // An `NR` is answered straight out of the table already in hand. Anything
    // else — a label, a path, a repo still to fetch — goes through the same
    // resolution the positional argument uses, so the prompt accepts
    // everything that does.
    if let Ok(nr) = answer.parse::<usize>() {
        let index = nr
            .checked_sub(1)
            .filter(|index| *index < groups.len())
            .ok_or_else(|| anyhow!("no model with NR {nr} ({} model(s) listed)", groups.len()))?;
        let group = &groups[index];
        let generator = check(index, group)?;
        return Ok(SelectedModel {
            path: group.representative_path.clone(),
            label: group.label.clone(),
            generator,
        });
    }
    let (path, label) = orangu::model_spec::resolve_load_target(models_dir, &answer)
        .with_context(|| format!("resolving model '{answer}'"))?;
    // Not a row, so not in `support`: judged from its own header, the same
    // way `prepare` judges a model named on the command line.
    let generator = GgufFile::open_summary(&path)
        .ok()
        .and_then(|gguf| orangu::model_spec::architecture_of(&gguf))
        .and_then(|arch| config::Role::required_by(Some(&arch)))
        .is_some();
    Ok(SelectedModel {
        path,
        label,
        generator,
    })
}

/// Ctrl+C (`tokio::signal::ctrl_c`) already covers `SIGINT` on Unix in
/// practice, but this listens for it explicitly too so a plain `kill
/// -INT <pid>` (not delivered via a controlling terminal) is unambiguously
/// covered on every platform this binary ships for.
#[cfg(unix)]
async fn wait_for_sigint() {
    use tokio::signal::unix::{SignalKind, signal};
    match signal(SignalKind::interrupt()) {
        Ok(mut sig) => {
            sig.recv().await;
        }
        Err(_) => std::future::pending::<()>().await,
    }
}

#[cfg(not(unix))]
async fn wait_for_sigint() {
    std::future::pending::<()>().await
}

/// `SIGTERM`, as `kill` and a service manager send it.
#[cfg(unix)]
async fn wait_for_sigterm() {
    use tokio::signal::unix::{SignalKind, signal};
    match signal(SignalKind::terminate()) {
        Ok(mut sig) => {
            sig.recv().await;
        }
        Err(_) => std::future::pending::<()>().await,
    }
}

#[cfg(not(unix))]
async fn wait_for_sigterm() {
    std::future::pending::<()>().await
}

/// Retries `init` a few times with a short backoff before giving up.
///
/// `VulkanBackend::try_init` can transiently return `None` — its
/// `request_adapter`/`request_device` fail intermittently right after a prior
/// process released the GPU (the driver hasn't finished tearing the previous
/// context down), which surfaces as a flaky "no usable Vulkan adapter" at
/// startup. Retrying (silently) means a transient race doesn't sink the whole
/// server; the caller prints a single error if this still returns `None`. A
/// genuine absence of a device also returns `None`, only a little later — each
/// attempt is fast when there's no adapter.
///
/// Generic over the constructor rather than hardcoding `VulkanBackend` because
/// `MetalBackend` comes up through the same `wgpu` machinery and so has the
/// same transient-failure window.
fn init_gpu_with_retry<B>(init: impl Fn() -> Option<B>) -> Option<B> {
    const ATTEMPTS: usize = 4;
    for attempt in 1..=ATTEMPTS {
        if let Some(backend) = init() {
            return Some(backend);
        }
        if attempt < ATTEMPTS {
            std::thread::sleep(std::time::Duration::from_millis(700));
        }
    }
    None
}

/// The CPU's own name, for a device list that has to name it beside the
/// GPUs — the brand string when `sysinfo` has one, `"CPU"` otherwise.
fn cpu_label() -> String {
    let brand = orangu::hardware::detect_cpu().brand;
    if brand.trim().is_empty() {
        "CPU".to_string()
    } else {
        brand
    }
}

/// The CPU's line in the startup device inventory, so one block covers
/// every processor in the machine rather than only the GPUs.
///
/// `role` says what it is doing in this run — running the model, holding
/// the layers that did not fit a device, or nothing. The last is worth a
/// line too: on a machine whose GPU is doing the work, the CPU's core count
/// and instruction set are still what the tokenizer, the sampler and (on a
/// split model) attention run on.
fn cpu_inventory(role: &str, pool: WorkerPool) -> String {
    let cpu = orangu::hardware::detect_cpu();
    let mut detail = Vec::new();
    match cpu.physical_cores {
        Some(cores) => detail.push(format!("{cores} cores / {} threads", cpu.logical_cores)),
        None => detail.push(format!("{} threads", cpu.logical_cores)),
    }
    // The widest `int8` kernel `engine::vecdot` will actually dispatch to,
    // which is what decides the CPU matmul's speed — not the full feature
    // list, which belongs in the `system` report. Asked of the module that
    // does the dispatching, so the line cannot say `i8mm` on a core whose
    // `smmla` failed its self-test and runs `sdot`.
    detail.push(engine::vecdot::int8_kernel_label().to_string());
    detail.push(format!(
        "{} RAM",
        orangu::format::format_bytes(cpu.total_memory_bytes)
    ));
    detail.push(match pool {
        WorkerPool::BigCores(threads) => format!(
            "{threads} worker threads on the big cores ({} little left to the OS)",
            cpu.logical_cores.saturating_sub(threads)
        ),
        WorkerPool::Sized(threads) => format!("{threads} worker threads"),
        WorkerPool::Default => match orangu::hardware::big_cores() {
            // Said, because it is part of what a number from this machine
            // means: the little cores run the same tasks at a third of the
            // speed, and a tail on one of them is a wait on all the others.
            Some(big) => format!(
                "{} worker threads (default: {} big + {} little cores)",
                cpu.logical_cores,
                big.len(),
                cpu.logical_cores.saturating_sub(big.len())
            ),
            None => format!("{} worker threads (default)", cpu.logical_cores),
        },
    });
    format!(
        "orangu-server: [cpu] {} [{}] {role}",
        cpu_label(),
        detail.join(", ")
    )
}

/// One line for the NPU, or `None` on a machine that has none.
///
/// **Reported at startup, next to the CPU and GPU**, which it was not: the
/// device's only mention was `npu_ffn`'s own line, and that one cannot
/// appear until the background preparation has captured activations and
/// compiled blocks — minutes on a cold cache, and never at all on a model
/// whose blocks the accuracy gate refuses. An operator watching a server
/// come up therefore saw a CPU and a GPU and no NPU, with nothing to say
/// whether the machine had one, whether it had been switched off, or
/// whether it was still working.
///
/// So this says what is *present* and what is about to be attempted; the
/// later line says what came of it. `role` carries the second half, since
/// whether the device will be asked at all is the caller's configuration
/// rather than anything the probe can see.
/// Whether this process can open an NPU's device node.
///
/// Mirrors `engine::backend::rknpu`'s own check — deliberately duplicated
/// rather than shared, because that one gates *work* and this one gates a
/// *sentence*, and a banner must not be able to make the backend's decision
/// for it.
fn npu_node_is_openable(node: &std::path::Path) -> bool {
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(node)
        .is_ok()
}

fn npu_inventory(role: &str) -> Option<String> {
    let npu = orangu::npu::detect_npu_inventory()?;
    let cores = match npu.cores {
        1 => "1 core".to_string(),
        cores => format!("{cores} cores"),
    };
    // The caller's `role` is about the feed-forward precompile pipeline,
    // which is a NOE pipeline. An RKNPU is reached a different way
    // entirely — `engine::backend::rknpu`, selected as `backend` — so it
    // gets its own second half rather than one that would read as a plan
    // for it. Stated as availability and not as use, because this line is
    // built before a backend is chosen: whether the device *was* chosen is
    // on the banner's `Model` row and in `RknpuBackend`'s own bring-up line.
    let role = match npu.stack {
        orangu::npu::NpuStack::Noe => role,
        // Reachability, not just presence. The device node is `root:render`
        // on a stock image, so a server run by a user outside that group sees
        // an NPU it cannot open — and the two vendor runtimes report that as
        // either two lines of C library stderr or a segmentation fault, both
        // of which read as a broken install rather than as a permission. The
        // one thing the operator can act on is which group to join, so say
        // that.
        orangu::npu::NpuStack::Rknpu => match &npu.render_node {
            Some(node) if !npu_node_is_openable(node) => &format!(
                "— present but unreachable ({} is not readable by this user)",
                node.display()
            ),
            _ => "— available as backend = npu",
        },
    };
    Some(format!(
        "orangu-server: [npu] {} {} [{cores}] {role}",
        npu.vendor, npu.target
    ))
}

/// Sizes the worker pool every CPU path in this process shares.
///
/// One pool, set once, before anything parallel runs: `CpuBackend`'s
/// matmul, the MoE expert loop (`engine::arch::project_expert`) and the
/// per-expert fan-out all go through `rayon`'s global pool, so the knob
/// belongs there rather than on any one of them.
///
/// `None` — the default — leaves rayon's own choice (one worker per logical
/// core) untouched, so a config that says nothing about threads keeps
/// exactly the behaviour it had. Returns what was applied, for the
/// inventory line.
fn configure_cpu_threads(flag: Option<&str>, configured: Option<usize>) -> Result<WorkerPool> {
    let requested = match flag {
        Some(raw) => Some(
            raw.trim()
                .parse::<usize>()
                .map_err(|_| anyhow!("--threads {raw:?} is not a number"))?,
        ),
        None => match std::env::var("ORANGU_THREADS") {
            Ok(raw) => Some(
                raw.trim()
                    .parse::<usize>()
                    .map_err(|_| anyhow!("ORANGU_THREADS={raw:?} is not a number"))?,
            ),
            Err(_) => configured,
        },
    };
    let Some(threads) = requested else {
        // Nothing asked for: rayon's one worker per logical core — also on
        // a machine with big and little cores, where the measured answer
        // is not what the microbenchmark suggested. `ORANGU_EXPERT_BIG_CORES=1`
        // opts into one worker per big core, kept on the big cluster; see
        // `hardware::big_cores` for what that gains and costs.
        let pinned = orangu::hardware::big_cores()
            .filter(|_| std::env::var("ORANGU_EXPERT_BIG_CORES").is_ok_and(|v| v.trim() == "1"));
        let Some(cores) = pinned else {
            // Every core for the global pool, and beside it the pools a
            // request runs inside: every core, and the big ones for the
            // phases that measure faster there (`engine::cpu_pools`).
            engine::cpu_pools::init(
                std::thread::available_parallelism().map_or(1, usize::from),
                orangu::hardware::big_cores(),
                pin_to_cores,
            );
            return Ok(WorkerPool::Default);
        };
        let threads = cores.len();
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .start_handler(move |_| pin_to_cores(&cores))
            .build_global()
            .map_err(|err| anyhow!("could not size the worker pool to {threads} threads: {err}"))?;
        return Ok(WorkerPool::BigCores(threads));
    };
    if threads == 0 {
        bail!("threads must be at least 1 (leave it unset for one worker per logical core)");
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .map_err(|err| anyhow!("could not size the worker pool to {threads} threads: {err}"))?;
    Ok(WorkerPool::Sized(threads))
}

/// How [`configure_cpu_threads`] sized the pool, for the inventory line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkerPool {
    /// Nothing asked, nothing detected: rayon's one worker per logical core.
    Default,
    /// `--threads`/`ORANGU_THREADS`/`[orangu-server].threads`, as given.
    Sized(usize),
    /// `ORANGU_EXPERT_BIG_CORES=1` on a machine with big and little cores:
    /// one worker per big core, kept on the big cluster.
    BigCores(usize),
}

/// Restricts the calling thread to `cores` — the big cluster, so a rayon
/// worker never lands on a little core and becomes the tail every other
/// worker waits for. The set, not one core each: within the cluster the OS
/// still balances. A failure is ignored: the worker then runs wherever the
/// OS puts it, which is exactly the situation without this call.
#[cfg(target_os = "linux")]
fn pin_to_cores(cores: &[usize]) {
    // Safety: `cpu_set_t` is plain data that `CPU_ZERO`/`CPU_SET` initialise
    // before it is read, and `sched_setaffinity(0, ...)` acts on the calling
    // thread only.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &core in cores {
            if core < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(core, &mut set);
            }
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_to_cores(_cores: &[usize]) {}

/// Chooses which routed experts a device holds, and records it on the model
/// so `LoadedModel::expert_matrix` can stamp each tensor.
///
/// Only when `ORANGU_GPU_EXPERTS=1` asked for the tier at all — without it
/// every expert stays on the host path and this does nothing.
///
/// **This is what bounds the tier.** `VulkanBackend::weight_buffer`'s arena
/// never evicts, so an expert that reaches the device stays there; choosing
/// the resident set up front is the only thing standing between a tier and
/// unbounded VRAM growth. `engine::expert_tier::plan` does the choosing —
/// whole experts, hottest first, fastest device first — and heat is uniform
/// here because a routing profile belongs to a session and this runs before
/// the first token. That makes this the floor a tier achieves, which is
/// what the startup projection has always reported.
/// Returns whether a tier was actually stamped onto the model. Every early
/// return here is a reason there is no tier, and the projection printed later
/// has to agree with that — the two lines sit three screens apart in the
/// startup output and a reader who believes the wrong one debugs the wrong
/// half of the engine.
fn plan_expert_tier(
    loaded: &mut engine::loader::LoadedModel,
    backend: &dyn Backend,
    weights_device_bytes: u64,
) -> bool {
    if !engine::arch::gpu_experts() {
        return false;
    }
    // Streaming makes a resident tier redundant *and* harmful: it holds
    // whatever this call needs in a bounded region that rewinds, so a fixed
    // subset admitted up front only takes VRAM the streaming region and the
    // KV cache then cannot have. Measured with both on, the card sat at
    // capacity.
    if engine::arch::expert_streaming() {
        log::info!(
            "orangu-server: [{}] expert weights stream per batch; no resident tier is planned",
            backend.as_wgpu().map_or("cpu", |w| w.api_tag()),
        );
        return false;
    }
    let Some(wgpu) = backend.as_wgpu() else {
        return false;
    };
    let Some(total) = wgpu.device_in_use().vram_total_bytes else {
        // A device that will not say how big it is cannot be given a
        // budget, and guessing one is how an arena silently overruns.
        return false;
    };
    let tensors = loaded.expert_tensors();
    if tensors.is_empty() {
        return false;
    }
    // Half the headroom after the dense weights, leaving the rest for the
    // KV cache and the transient arenas — the same reservation the startup
    // projection reports against, and for the same reason it cannot be
    // computed exactly here.
    let budget = total.saturating_sub(weights_device_bytes) / 2;

    // Real routing heat when a previous session left one
    // (`ORANGU_EXPERT_USAGE`), by size otherwise. The difference is not
    // marginal: colibri measured the same tier 3-5x apart depending on
    // which of the two filled it, and this tier holds only about half the
    // experts, so the choice of *which* half is most of its value.
    let learned = engine::expert_store::learned_heat();
    let mut heat = Vec::new();
    for (name, n_expert, bytes) in &tensors {
        let key: std::sync::Arc<str> = std::sync::Arc::from(name.as_str());
        for expert in 0..*n_expert {
            heat.push(engine::expert_tier::ExpertHeat {
                bytes: *bytes,
                // Zero for an expert no history mentions. `expert_tier::
                // plan` still admits those once the hot ones are placed —
                // unused VRAM serves nobody — they simply cannot displace
                // one routing actually asked for.
                heat: learned.get(&(key.clone(), expert)).copied().unwrap_or(0) as u64,
            });
        }
    }
    let profiled = heat.iter().any(|e| e.heat > 0);
    let plan = engine::expert_tier::plan(&heat, &[budget]);

    let mut residency = std::collections::HashMap::new();
    let mut at = 0usize;
    for (name, n_expert, _) in &tensors {
        let flags: std::sync::Arc<[bool]> = plan.device_of[at..at + n_expert]
            .iter()
            .map(Option::is_some)
            .collect();
        residency.insert(name.clone(), flags);
        at += n_expert;
    }
    // Before anything is stamped onto the model: a tier that cannot pay is
    // not merely useless, it is VRAM taken from the KV cache and the
    // transient arenas, which on a small card is the ceiling everything else
    // runs into. Declining is a decision worth printing with its number, not
    // a silent no-op.
    let floor = engine::expert_tier::coverage_floor();
    if !engine::expert_tier::worth_building(plan.coverage(), floor) {
        log::info!(
            "orangu-server: [{}] expert tier declined: the budget of {} would cover only \
             {:.1}% of recorded routing, under the {:.0}% floor — that VRAM goes to the KV \
             cache and the arenas instead. Set ORANGU_EXPERT_TIER_FLOOR=<percent> to override.",
            wgpu.api_tag(),
            orangu::format::format_bytes(plan.resident_bytes()),
            plan.coverage().unwrap_or(0.0) * 100.0,
            floor * 100.0,
        );
        return false;
    }
    log::info!(
        "orangu-server: [{}] expert tier: {} of {} experts on device ({}), filled by {}",
        wgpu.api_tag(),
        plan.resident_count(),
        heat.len(),
        orangu::format::format_bytes(plan.resident_bytes()),
        // Which of the two filled it is the thing that decides what the
        // tier is worth, so it is on the line rather than inferable.
        match (profiled, plan.coverage()) {
            (true, Some(coverage)) => format!(
                "measured routing heat ({:.1}% of recorded selections)",
                coverage * 100.0
            ),
            _ => "size (no routing profile — set ORANGU_EXPERT_USAGE)".to_string(),
        },
    );
    loaded.set_expert_residency(residency);
    true
}

/// What a device-resident expert tier in this device's free VRAM would
/// hold — empty for a dense model, which has no routed experts at all.
///
/// Sizes every expert from the model's own `*_exps.weight` tensors and the
/// architecture's `expert_count`, so the figure is this model's rather than
/// a class of model's. Heat is uniform: orangu's routing profile lives in
/// `engine::expert_store`'s sidecar and belongs to a *session*, while this
/// runs before the first token — so the projection reports the floor a tier
/// would achieve, and says that a real profile does better.
fn expert_tier_projection(
    loaded: &engine::loader::LoadedModel,
    footprint: &engine::footprint::DeviceFootprint,
    wgpu: &VulkanBackend,
    active: bool,
) -> Vec<String> {
    let expert_bytes = footprint.weights_host_bytes;
    if expert_bytes == 0 {
        return Vec::new();
    }
    let n_expert = loaded.metadata_u64("expert_count").unwrap_or(0) as usize;
    // The unit is `(tensor, expert)`, matching `engine::expert_store`'s own
    // granularity: GGUF keeps one layer's gate/up/down experts in three
    // separate stacked tensors, so a "seat" in a tier is one expert of one
    // of them. Sized from each tensor's real `expert_bytes` rather than by
    // dividing a total, since the three stacks of a layer are not the same
    // size as each other.
    let stacks: Vec<String> = loaded
        .tensor_sizes()
        .filter(|(name, _)| name.ends_with("_exps.weight"))
        .map(|(name, _)| name.to_string())
        .collect();
    if n_expert == 0 || stacks.is_empty() {
        return Vec::new();
    }
    let mut heat = Vec::with_capacity(n_expert * stacks.len());
    for name in &stacks {
        let Ok(stacked) = loaded.expert_matrix(name) else {
            return Vec::new();
        };
        heat.extend(std::iter::repeat_n(
            engine::expert_tier::ExpertHeat {
                bytes: stacked.expert_bytes(),
                heat: 1,
            },
            stacked.n_expert,
        ));
    }
    let headroom = footprint
        .headroom_on(wgpu.device_in_use())
        .unwrap_or(0)
        // The same headroom the KV cache and the transient arenas draw on,
        // so a tier cannot be projected into memory the model is already
        // going to need. Half is a deliberately conservative split, and it
        // is a projection either way.
        / 2;
    let slots = heat.len();
    let plan = engine::expert_tier::plan(&heat, &[headroom]);
    // Whether the tier this projects is the one actually running — passed in
    // from `plan_expert_tier`'s own outcome rather than re-derived from
    // `gpu_experts()`. The knob being on is no longer sufficient: a tier
    // under the coverage floor is declined with the knob set, and reading the
    // knob here printed "the tier above is active" directly beneath "expert
    // tier declined".
    engine::expert_tier::projection(wgpu.api_tag(), &plan, slots, true, active)
}

/// Spreads the model across the selected devices when asked to, wrapping
/// the already-built head backend rather than replacing it.
///
/// Runs *after* `select_backend`, not inside it, and the split is decided
/// from what that returned: the chosen backend still holds the device set
/// it selected from, so nothing has to be enumerated twice or threaded
/// through. The head device's backend is reused as-is — element 0 of the
/// wrapper — so a split costs one extra bring-up per additional device and
/// no rework of the first.
///
/// Only the `wgpu` backends can be split. `CudaBackend`/`OpenClBackend`/
/// `RocmBackend` are matmul-only implementations that no NVIDIA/OpenCL/ROCm
/// hardware has verified during development; giving them an untested
/// multi-device path would be a worse answer than not offering one, so a
/// split asked for on those is refused with that said out loud.
/// Whether the weights will not fit the device the backend selected.
///
/// The trigger for the automatic overflow split above. `false` for a non-wgpu
/// backend (nothing to overflow *from* — the CPU path already holds whatever
/// RAM and the page cache can between them) and `false` for a device that does
/// not report its size, which is the "unknown is not zero" rule the rest of
/// the capacity code follows.
/// The share of the device headroom the KV pool's pages take, in percent
/// (`ORANGU_KV_DEVICE_SHARE`; the rest is the prefill's transient scratch
/// and the streaming region's growth). See the pool's sizing for how the
/// default was measured.
/// `download --with-drafter`: the drafter the catalogue pairs with `spec`'s
/// repo, fetched beside it — a draft model into the models directory, an
/// MTP head from the model's own repo. A draft model is also written into
/// the configuration at `config` as `draft_model`, when that configuration
/// serves this repo and names no draft model yet; otherwise the line to add
/// is printed.
///
/// A repo the catalogue does not list may be a fine-tune of one it does: the
/// file names its base (`general.base_model.*`), and when that base is a
/// catalogue entry with a draft model, the drafter is reused — but only once
/// the fine-tune's vocabulary is the base's and a sample of its weights
/// still agrees with the base's ([`fine_tune_of`]). A model the catalogue
/// cannot pair says so and fetches nothing.
fn download_catalogue_drafter(
    models: &std::path::Path,
    spec: &str,
    local: &std::path::Path,
    config: Option<&std::path::Path>,
) -> Result<()> {
    use orangu::model_catalogue::Drafter;
    let repo = spec.split(':').next().unwrap_or(spec);
    match orangu::model_catalogue::entry_for(repo).and_then(|e| e.drafter) {
        Some(Drafter::Model(draft)) => {
            let path = orangu::model_download::download_model(models, draft)?;
            println!("Downloaded the drafter to {}", path.display());
            configure_draft_model(config, repo, draft)?;
        }
        Some(Drafter::MtpHead(file)) => {
            let path = orangu::model_download::download_repo_file(models, repo, file, None)?;
            println!("Downloaded the MTP head to {}", path.display());
            println!("The server attaches it from beside the model.");
        }
        None => match fine_tune_of(local)? {
            FineTune::Of(base, Drafter::Model(draft)) => {
                println!(
                    "{repo} is a fine-tune of {} (its weights still agree with the base's); \
                     reusing that model's drafter.",
                    base.repo
                );
                let path = orangu::model_download::download_model(models, draft)?;
                println!("Downloaded the drafter to {}", path.display());
                configure_draft_model(config, repo, draft)?;
            }
            FineTune::Of(base, Drafter::MtpHead(_)) => println!(
                "{repo} is a fine-tune of {}, whose drafter is a head trained on the base's \
                 own states and not reused; prompt lookup drafts for it.",
                base.repo
            ),
            FineTune::Diverged(base, why) => println!(
                "{repo} names {} as its base, but {why}; its drafter is not reused, and \
                 prompt lookup drafts for it.",
                base.repo
            ),
            FineTune::NoBase => {
                println!("The catalogue pairs no drafter with {repo}; prompt lookup drafts for it.")
            }
        },
    }
    Ok(())
}

/// What [`fine_tune_of`] found.
enum FineTune {
    /// A fine-tune of this catalogue entry, which drafts with this.
    Of(
        &'static orangu::model_catalogue::CatalogueEntry,
        orangu::model_catalogue::Drafter,
    ),
    /// It names this entry as its base, and the reason not to trust that.
    Diverged(&'static orangu::model_catalogue::CatalogueEntry, String),
    /// It names no catalogue entry with a drafter as its base.
    NoBase,
}

/// How closely a fine-tune's weight sample has to follow its base's for the
/// base's drafter to be reused: the Pearson correlation of the two. The same
/// weights at two quantizations sit near 1, a fine-tune a little lower, and
/// an unrelated model of the same shape near 0.
const FINE_TUNE_AGREEMENT: f64 = 0.9;

/// Elements of the sampled tensor compared — a multiple of every block size.
const FINE_TUNE_SAMPLE: u64 = 8192;

/// Whether the model at `local` is a fine-tune of a catalogue entry whose
/// drafter it can reuse: its `general.base_model.*` names the entry, its
/// vocabulary is the entry's, and the first elements of a middle layer's
/// query projection correlate with the entry's file on the Hub at
/// [`FINE_TUNE_AGREEMENT`]. A drafter predicts the base's next token; a
/// model whose weights moved far from the base predicts other ones, and a
/// renamed model of the same shape is not a fine-tune at all.
fn fine_tune_of(local: &std::path::Path) -> Result<FineTune> {
    let gguf = GgufFile::open(local)?;
    let Some(base) = catalogue_base(&gguf) else {
        return Ok(FineTune::NoBase);
    };
    let Some(drafter) = base.drafter else {
        return Ok(FineTune::NoBase);
    };
    let diverged = |why: String| Ok(FineTune::Diverged(base, why));
    let arch = gguf
        .metadata
        .iter()
        .find(|(k, _)| k == "general.architecture")
        .and_then(|(_, v)| match v {
            orangu::gguf::GgufValue::String(s) => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_default();
    let layers = gguf
        .metadata
        .iter()
        .find(|(k, _)| *k == format!("{arch}.block_count"))
        .and_then(|(_, v)| v.as_u64())
        .unwrap_or(0);
    let name = format!("blk.{}.attn_q.weight", layers / 2);
    let Some(mine) = gguf.tensors.iter().find(|t| t.name == name) else {
        return diverged(format!("it has no {name} to compare"));
    };
    let remote = orangu::model_download::resolve_remote_model(&base.spec())?;
    // As many bytes as the widest type takes, so any type's sample fits.
    let want = engine::quant::tensor_byte_size(engine::quant::GGML_TYPE_F32, FINE_TUNE_SAMPLE)?;
    let Some((header, theirs, bytes)) = remote.tensor_prefix(&name, want)? else {
        return diverged(format!("the base has no {name}"));
    };
    if theirs.dims != mine.dims {
        return diverged(format!(
            "{name} is {:?} here and {:?} in the base",
            mine.dims, theirs.dims
        ));
    }
    let base_tokenizer = Tokenizer::from_gguf(&header).context("the base's tokenizer")?;
    let own_tokenizer = Tokenizer::from_gguf(&gguf).context("the fine-tune's tokenizer")?;
    if let Some(mismatch) = vocabulary_mismatch(&base_tokenizer, &own_tokenizer) {
        return diverged(format!("its vocabulary differs ({mismatch})"));
    }
    let count = FINE_TUNE_SAMPLE.min(mine.element_count());
    let theirs = engine::quant::dequantize(
        theirs.ggml_type,
        &bytes[..engine::quant::tensor_byte_size(theirs.ggml_type, count)? as usize],
        count as usize,
    )?;
    let mut own = vec![0u8; engine::quant::tensor_byte_size(mine.ggml_type, count)? as usize];
    {
        use std::io::{Read, Seek};
        let mut file = std::fs::File::open(local)?;
        file.seek(std::io::SeekFrom::Start(gguf.data_offset + mine.offset))?;
        file.read_exact(&mut own)?;
    }
    let own = engine::quant::dequantize(mine.ggml_type, &own, count as usize)?;
    let agreement = correlation(&own, &theirs);
    if agreement < FINE_TUNE_AGREEMENT {
        return diverged(format!(
            "a sample of its {name} correlates {agreement:.2} with the base's (under \
             {FINE_TUNE_AGREEMENT})"
        ));
    }
    Ok(FineTune::Of(base, drafter))
}

/// The catalogue entry a file's `general.base_model.*` names, matched on the
/// model's name — the base is usually the original repo, and the catalogue
/// lists a quantizer's copy of it (`Qwen/Qwen3-4B` → `unsloth/Qwen3-4B-GGUF`).
fn catalogue_base(gguf: &GgufFile) -> Option<&'static orangu::model_catalogue::CatalogueEntry> {
    let named: Vec<String> = gguf
        .metadata
        .iter()
        .filter(|(k, _)| {
            k.starts_with("general.base_model.")
                && (k.ends_with(".repo_url") || k.ends_with(".name"))
        })
        .filter_map(|(_, v)| match v {
            orangu::gguf::GgufValue::String(s) => Some(model_stem(s)),
            _ => None,
        })
        .collect();
    orangu::model_catalogue::CATALOGUE
        .iter()
        .find(|e| named.iter().any(|n| *n == model_stem(e.repo)))
}

/// A model's name with its owner, a `-GGUF` suffix and case taken off:
/// `https://huggingface.co/Qwen/Qwen3-4B` and `unsloth/Qwen3-4B-GGUF` are
/// both `qwen3-4b`.
fn model_stem(name: &str) -> String {
    let last = name
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or(name);
    let lower = last.trim().to_ascii_lowercase();
    lower.strip_suffix("-gguf").unwrap_or(&lower).to_string()
}

/// The Pearson correlation of two equally long samples; 0 where either is
/// flat.
fn correlation(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mean = |x: &[f32]| x[..n].iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
    let (ma, mb) = (mean(a), mean(b));
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a[..n].iter().zip(&b[..n]) {
        let (x, y) = (f64::from(x) - ma, f64::from(y) - mb);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    if aa == 0.0 || bb == 0.0 {
        0.0
    } else {
        ab / (aa * bb).sqrt()
    }
}

/// Writes `draft_model = draft` into the configuration at `config` when it
/// serves `repo` and names no draft model yet, and says what it did.
fn configure_draft_model(config: Option<&std::path::Path>, repo: &str, draft: &str) -> Result<()> {
    let line = format!("draft_model = {draft}");
    let Some(path) = config else {
        println!("Add `{line}` to [orangu-server] to draft with it.");
        return Ok(());
    };
    let contents = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read configuration {}", path.display()))?;
    match config::with_draft_model(&contents, repo, draft)
        .with_context(|| format!("failed to parse configuration {}", path.display()))?
    {
        config::DraftModelEdit::Written(updated) => {
            std::fs::write(path, updated)
                .with_context(|| format!("failed to write configuration {}", path.display()))?;
            println!("Wrote `{line}` to [orangu-server] in {}.", path.display());
        }
        config::DraftModelEdit::AlreadySet(set) if set == draft => {
            println!("{} already drafts with it.", path.display());
        }
        config::DraftModelEdit::AlreadySet(set) => println!(
            "{} already sets `draft_model = {set}`; left as it is. Set `{line}` to draft \
             with this one.",
            path.display()
        ),
        config::DraftModelEdit::OtherModel(_) => println!(
            "{} does not serve {repo}; add `{line}` to [orangu-server] where it does.",
            path.display()
        ),
    }
    Ok(())
}

/// What the device's KV is sized from, beside the weights of the chat model
/// and its draft. See the paged pool's sizing in `serve` for why each part
/// is there.
struct KvSizing {
    /// Device memory past the weights and the reserved bytes.
    headroom: u64,
    /// The driver's memory budget and what this process holds of it.
    driver: Option<(u64, u64)>,
    /// The weights to be placed, with the arena's padding.
    planned: u64,
    reserved: u64,
    /// The prefill's.
    scratch: u64,
}

impl KvSizing {
    /// `None` without a device or a footprint.
    fn of(
        wgpu: Option<&engine::backend::VulkanBackend>,
        footprint: Option<&DeviceFootprint>,
        draft_footprint: Option<&DeviceFootprint>,
    ) -> Option<Self> {
        let wgpu = wgpu?;
        let footprint = footprint?;
        // A draft model's weights sit on the same card, with the
        // arena's padding, for the server's life.
        let draft_weights = draft_footprint.map_or(0, |d| d.weights_device_bytes * 105 / 100);
        // `ORANGU_KV_DEVICE_BUDGET=0` keeps the quarter alone, the
        // control arm of a sweep.
        let budget_rule = engine::env::flag_on_unless_disabled("ORANGU_KV_DEVICE_BUDGET");
        Some(Self {
            headroom: footprint
                .headroom_on(wgpu.device_in_use())?
                .saturating_sub(draft_weights),
            driver: wgpu.device_local_budget().filter(|_| budget_rule),
            // The weights are placed on first use, so what is held now
            // is not yet them; the plan, with the arena's padding, is.
            planned: footprint.weights_device_bytes * 105 / 100 + draft_weights,
            reserved: footprint.reserved_device_bytes,
            scratch: kv_pool_scratch_reserve_bytes(),
        })
    }

    /// The least the KV gets: a quarter of the headroom
    /// (`ORANGU_KV_DEVICE_SHARE`), whatever the speech encoder takes.
    fn share(&self) -> u64 {
        self.headroom * kv_device_share_percent() / 100
    }

    /// What the driver's budget leaves with `encoder` bytes of speech
    /// encoder on the device.
    fn driver_leaves(&self, encoder: u64) -> Option<u64> {
        let (budget, usage) = self.driver?;
        Some(kv_pages_from_budget(
            budget,
            usage,
            self.planned + encoder,
            self.reserved,
            self.scratch,
        ))
    }

    /// The device bytes the KV may take: its share, or what the driver's
    /// budget leaves where that is more.
    fn budget(&self, encoder: u64) -> u64 {
        self.driver_leaves(encoder).unwrap_or(0).max(self.share())
    }

    fn report(&self, encoder: u64) {
        let (Some((budget, usage)), Some(from_budget)) = (self.driver, self.driver_leaves(encoder))
        else {
            return;
        };
        if from_budget > self.share() {
            log::info!(
                "orangu-server: [kv] device pages sized from the driver's budget: {} of {} \
                 after {} of weights ({} held now) and {} of reserve",
                orangu::format::format_bytes(from_budget),
                orangu::format::format_bytes(budget),
                orangu::format::format_bytes(self.planned + encoder),
                orangu::format::format_bytes(usage),
                orangu::format::format_bytes(self.reserved + self.scratch),
            );
        }
    }
}

/// How many of `slots` fit a device whose KV may take `budget` bytes, when
/// every slot holds `per_slot` bytes of its own whatever its context (the
/// windowed layers' rings). Their rings may take half the budget, so the
/// other half is left for context; never fewer than one slot.
fn slots_that_fit(slots: usize, per_slot: u64, budget: Option<u64>) -> usize {
    match budget {
        Some(budget) if per_slot > 0 => slots.min((budget / 2 / per_slot) as usize).max(1),
        _ => slots,
    }
}

fn kv_device_share_percent() -> u64 {
    engine::backend::env_tuning_value(
        "ORANGU_KV_DEVICE_SHARE",
        25u64,
        "a percentage from 1 to 95",
        |v: u64| (1..=95).contains(&v),
    )
}

/// The device bytes the KV pages may take out of the driver's `budget`:
/// what is left after this process's weights (`planned`, placed or not),
/// the bytes `reserved` for the streaming region and other tenants, and
/// `scratch`, the prefill's. What the process `usage` already holds counts
/// in place of the weights and scratch when it is more: the prefill's
/// scratch is held for reuse once a pass has run — the start-up probes run
/// them — so it is then part of `usage`, and counted once.
fn kv_pages_from_budget(budget: u64, usage: u64, planned: u64, reserved: u64, scratch: u64) -> u64 {
    budget
        .saturating_sub(usage.max(planned + scratch))
        .saturating_sub(reserved)
}

/// Device memory kept out of the KV pool, and out of a requested context's
/// placement, for what a prefill allocates as it runs — the chunk's pooled
/// regions, the K/V readback stage, the attention scratch — with room over
/// what a 512-token chunk was measured to take, so the card is never at
/// its last page (after which the driver moves pages out and never back).
/// `ORANGU_KV_POOL_RESERVE_MIB` overrides it for a sweep.
fn kv_pool_scratch_reserve_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        engine::backend::env_tuning_value(
            "ORANGU_KV_POOL_RESERVE_MIB",
            448u64,
            "a size in MiB",
            |v: u64| v > 0,
        ) * 1024
            * 1024
    })
}

/// Host memory the paged KV pool may take by default: an eighth of the
/// machine's RAM, never less than two gigabytes.
///
/// A fraction of *total* memory rather than of what is free. What is free
/// at startup is not this process's to spend — the page cache holding the
/// model is counted as free and is doing real work — and a pool sized from
/// it would grow on an idle machine and shrink on a busy one, which makes
/// two runs of the same benchmark incomparable for reasons nothing
/// reports. Total memory is a property of the machine, so the pool is the
/// same size every run on it, and larger on a larger machine — which the
/// flat two gigabytes this replaced was not: on a 62 GiB box it held a
/// 26B model to 4736 tokens of context while the card had room for far
/// more.
fn default_host_kv_pool_bytes(total_ram: u64) -> u64 {
    (total_ram / 8).max(2 * 1024 * 1024 * 1024)
}

/// The context one request must fit on the device: `--context`, then
/// `ORANGU_CONTEXT`, then `[orangu-server].context`; `None` leaves the
/// placement to the weights alone.
/// The context tiers below `requested`, largest first, down to
/// [`MIN_USABLE_CONTEXT`]: powers of two and the halfway steps between them
/// (2048, 3072, 4096, 6144, 8192, 12288, …), so a tier lost to a small card
/// costs at most a third of the context rather than half.
fn context_tiers_below(requested: usize) -> impl Iterator<Item = usize> {
    let mut tiers = Vec::new();
    let mut power = MIN_USABLE_CONTEXT;
    while power < requested {
        tiers.push(power);
        let half_step = power + power / 2;
        if half_step < requested {
            tiers.push(half_step);
        }
        power *= 2;
    }
    tiers.into_iter().rev()
}

/// The fewest tokens of context a model on a device must leave room for when
/// none was asked for: a short conversation's worth.
const MIN_USABLE_CONTEXT: usize = 2048;

fn requested_context(flag: Option<usize>, configured: Option<usize>) -> Option<usize> {
    flag.or_else(|| {
        std::env::var("ORANGU_CONTEXT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
    })
    .or(configured)
}

/// What the head device holds back from a split's weights, and why: the
/// requested context's KV cache and scratch, and a picture model's
/// transformer — whichever apply, summed.
fn head_reserve(context: Option<u64>, transformer: Option<u64>) -> Option<(u64, &'static str)> {
    match (context, transformer) {
        (None, None) => None,
        (Some(kv), None) => Some((kv, "the requested context and its scratch")),
        (None, Some(t)) => Some((t, "the picture transformer, which runs every step")),
        (Some(kv), Some(t)) => Some((
            kv + t,
            "the requested context and its scratch, and the picture transformer",
        )),
    }
}

fn overflows_selected_device(backend: &dyn Backend, weights_bytes: u64) -> bool {
    backend
        .as_wgpu()
        .and_then(|wgpu| wgpu.device_in_use().vram_total_bytes)
        .is_some_and(|total| weights_bytes > total)
}

/// Where [`choose_image_device`] sends a split's picture transformer.
struct ImageDeviceChoice {
    /// The split device that ran the transformer's linear fastest, or
    /// `None` when the CPU beat every one of them.
    device: Option<usize>,
    /// The winner's calibrated rate, for the wait estimate.
    token_passes_per_second: f64,
}

/// Times one of the picture transformer's linears on every GPU of `split`
/// and on the CPU ([`engine::image::calibrate`]), and picks the fastest —
/// logging each, so the choice can be read off the startup log. A device
/// with no kernel for one of the transformer's tensor types is skipped.
fn choose_image_device(
    transformer: &LoadedModel,
    backend: &dyn Backend,
    split: &SplitReport,
) -> Result<ImageDeviceChoice> {
    let mut best: Option<(usize, engine::image::Calibration)> = None;
    let mut cpu: Option<engine::image::Calibration> = None;
    let mut timings = Vec::new();
    for index in 0..split.plan.per_device_layers.len() {
        let Some(device) = backend.split_device(index) else {
            continue;
        };
        let Some(wgpu) = device.as_wgpu() else {
            continue;
        };
        if !engine::backend::unsupported_tensor_types(transformer.tensor_types(), device).is_empty()
        {
            continue;
        }
        let cal = engine::image::calibrate(transformer, Some(device))?;
        let time = cal.device.expect("a device was offered");
        timings.push(format!(
            "{} {:.0} ms",
            wgpu.device_in_use().name,
            time.as_secs_f64() * 1e3
        ));
        if cpu.is_none() {
            cpu = Some(cal);
        }
        if best
            .as_ref()
            .is_none_or(|(_, b)| time < b.device.expect("a device was offered"))
        {
            best = Some((index, cal));
        }
    }
    let cpu = match cpu {
        Some(cal) => cal,
        None => engine::image::calibrate(transformer, None)?,
    };
    timings.push(format!("cpu {:.0} ms", cpu.cpu.as_secs_f64() * 1e3));
    let choice = match best {
        Some((index, cal)) if cal.device.is_some_and(|device| device < cpu.cpu) => {
            ImageDeviceChoice {
                device: Some(index),
                token_passes_per_second: cal.token_passes_per_second(),
            }
        }
        _ => {
            let mut cpu_only = cpu;
            cpu_only.device = None;
            ImageDeviceChoice {
                device: None,
                token_passes_per_second: cpu_only.token_passes_per_second(),
            }
        }
    };
    let winner = match choice.device {
        Some(index) => backend
            .split_device(index)
            .and_then(|device| device.as_wgpu())
            .map_or_else(
                || format!("device {index}"),
                |w| w.device_in_use().name.clone(),
            ),
        None => "the CPU".to_string(),
    };
    log::info!(
        "orangu-server: [image] transformer placement: {} — {winner}",
        timings.join(", ")
    );
    Ok(choice)
}

/// Whether a device, by name, should be given layers at all.
type WorthLayers<'a> = dyn Fn(&str, &dyn Backend) -> bool + 'a;

/// The largest two-dimensional weight inside a numbered layer, by bytes —
/// what a split probe times as one layer's representative linear. Stacked
/// expert tensors are not matrices and are skipped.
fn largest_layer_linear(weights: &LoadedModel) -> Option<String> {
    weights
        .resident_tensor_sizes()
        .filter(|(name, _)| name.starts_with("blk."))
        .filter(|(name, _)| weights.matrix(name).is_ok())
        .max_by_key(|&(_, bytes)| bytes)
        .map(|(name, _)| name.to_string())
}

/// `w` over `n_tokens` rows on `device` and on the CPU: `(device, cpu)`,
/// each the fastest of five runs after one untimed one.
fn time_linear_best(
    w: &engine::loader::QuantMatrix,
    device: &dyn Backend,
    n_tokens: usize,
) -> (std::time::Duration, std::time::Duration) {
    let x: Vec<f32> = (0..n_tokens * w.in_dim)
        .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.031)
        .collect();
    let time = |backend: &dyn Backend| {
        let op = engine::backend::MatmulOp { x: &x, n_tokens, w };
        let _ = backend.matmul_batch(std::slice::from_ref(&op));
        (0..5)
            .map(|_| {
                let started = std::time::Instant::now();
                let _ = backend.matmul_batch(std::slice::from_ref(&op));
                started.elapsed()
            })
            .min()
            .unwrap_or_default()
    };
    (time(device), time(&CpuBackend))
}

#[allow(clippy::too_many_arguments)]
fn apply_device_split(
    backend: Arc<dyn Backend>,
    label: String,
    mode: &SplitMode,
    per_layer_bytes: &[u64],
    weights_bytes: u64,
    host_table_bytes: u64,
    head_reserve_bytes: Option<(u64, &'static str)>,
    worth_layers: Option<&WorthLayers<'_>>,
) -> Result<(Arc<dyn Backend>, String, Option<SplitReport>)> {
    /// The share of a device's memory a fill-in-order placement will put
    /// weights into, leaving the rest for the KV cache and the transient
    /// compute buffers.
    ///
    /// A heuristic, and the only one here. It cannot be computed: the KV
    /// geometry needs a built model, and the model cannot be built until
    /// placement is decided, since building it is what stamps each tensor's
    /// device. Explicit ratios exist for anyone who wants to set the
    /// boundary exactly, and the footprint report says afterwards how much
    /// headroom the choice actually left.
    const WEIGHTS_SHARE_OF_DEVICE: f64 = 0.8;

    if mode.is_off() {
        return Ok((backend, label, None));
    }
    let Some(wgpu) = backend.as_wgpu() else {
        bail!(
            "device_split = {mode}, but {label} cannot be split — only the wgpu backends \
             (vulkan, metal, dx12) place layers across devices. Use device_split = off, or \
             a backend that can."
        );
    };
    let set = wgpu.device_set();
    // What each device actually has, for the report — as distinct from the
    // reduced budget the fill plans against below. Showing the budget would
    // make a device look over-subscribed when it is merely holding back
    // room for the KV cache.
    let reported_capacities: Vec<Option<u64>> = set.iter().map(|c| c.vram_total_bytes).collect();
    let mut device_classes: Vec<DeviceClass> = set.iter().map(|c| c.class).collect();
    // Planned against what the card has **left**, not what it has: memory
    // other processes hold at start is not coming back, and a plan that
    // ignores it puts the last layers into a card that then pages them
    // per token. What is held is reported, so a slow split can be read
    // against the card's other tenants.
    let mut capacities: Vec<Option<u64>> = set
        .iter()
        .map(|c| {
            let total = c.vram_total_bytes?;
            let used = c.vram_used_bytes().unwrap_or(0).min(total);
            if used > 0 {
                eprintln!(
                    "orangu-server: [{}] {}: {} of {} already in use by other processes; \
                     planning against the rest",
                    wgpu.api_tag(),
                    c.name,
                    orangu::format::format_bytes(used),
                    orangu::format::format_bytes(total)
                );
            }
            Some(((total - used) as f64 * WEIGHTS_SHARE_OF_DEVICE) as u64)
        })
        .collect();
    // A requested context replaces the head card's share heuristic with
    // the bytes that context needs: what is left after them is what the
    // weights may take.
    if let (Some((reserve, reason)), Some(Some(head))) =
        (head_reserve_bytes, capacities.first_mut())
    {
        let free = set
            .first()
            .and_then(|c| {
                Some(
                    c.vram_total_bytes? - c.vram_used_bytes().unwrap_or(0).min(c.vram_total_bytes?),
                )
            })
            .unwrap_or(*head);
        *head = free.saturating_sub(reserve);
        log::info!(
            "orangu-server: [{}] the head device plans against {} after {} for {reason}",
            wgpu.api_tag(),
            orangu::format::format_bytes(*head),
            orangu::format::format_bytes(reserve)
        );
    }
    // The first device pays for every tensor outside a numbered layer —
    // token embeddings, the output norm, `lm_head` — because that is where
    // `LoadedModel::device_for_tensor` puts them. Charging it only for the
    // layers it was given would overfill it by their size, which on a
    // large-vocabulary model is gigabytes: a live Kimi-K3 fill put 4.96 GiB
    // of weights on a card budgeted for 3.20 GiB before this line existed.
    // The embedding table is not charged where only the host reads it
    // (`LoadedModel::host_read_table_bytes`): it never reaches the card. The
    // region host layers stream through does, and takes its size out of that
    // room first.
    let streams =
        matches!(mode, SplitMode::Cpu) && engine::backend::multi::host_stream_min_tokens() > 0;
    let region = if streams {
        engine::backend::vulkan::expert_stream_bytes()
    } else {
        0
    };
    let non_layer_bytes = weights_bytes
        .saturating_sub(per_layer_bytes.iter().sum::<u64>())
        .saturating_sub(host_table_bytes.saturating_sub(region));
    if let Some(head) = capacities.first_mut().and_then(Option::as_mut) {
        *head = head.saturating_sub(non_layer_bytes);
    }
    let backends_bit = wgpu.backends_bit();
    let api = wgpu.api_tag().to_string();
    // Indices and names first, then drop the borrow: the head backend is
    // about to be moved into the wrapper, and `set` borrows from it.
    let indices: Vec<usize> = set.iter().map(|c| c.index).collect();
    let mut names: Vec<String> = set.iter().map(|c| c.name.clone()).collect();
    drop(set);

    // The host as the last device: unbounded, because its memory is system
    // RAM and the weights are mapped there already. It therefore takes
    // exactly what the devices could not hold, which is the whole point of
    // `SplitMode::Cpu` and is why it is a fill rather than a share.
    let overflow_to_cpu = matches!(mode, SplitMode::Cpu);
    let mut reported_capacities = reported_capacities;
    if overflow_to_cpu {
        capacities.push(None);
        reported_capacities.push(None);
        names.push(cpu_label());
        // The host tier is not a GPU at all; classed as software so the
        // placement note never mistakes it for a card worth preferring.
        device_classes.push(DeviceClass::Software);
    }

    // Every device but the head is brought up here, before the plan, when
    // a device has to earn its layers: it can only be timed once it is up.
    // A device the plan gives no layers to is still brought up: the wrapper
    // indexes by position, and skipping one would shift every later
    // device's weights onto the wrong card.
    let bring_up = |position: usize, index: usize| -> Result<VulkanBackend> {
        init_gpu_with_retry(|| VulkanBackend::try_init_selected(backends_bit, &[index])).ok_or_else(
            || {
                anyhow!(
                    "device_split = {mode}, but device {index} ({}) could not be brought up \
                     (device or pipeline creation failed)",
                    names[position]
                )
            },
        )
    };
    let mut early: Vec<VulkanBackend> = Vec::new();
    // Only where the host takes what the devices do not: a device left out
    // there hands its layers to the CPU, which this check found faster. An
    // explicit ratio is honoured as given.
    if let Some(worth) = worth_layers.filter(|_| overflow_to_cpu) {
        if !worth(&names[0], backend.as_ref()) {
            capacities[0] = Some(0);
        }
        for (position, &index) in indices.iter().enumerate().skip(1) {
            let extra = bring_up(position, index)?;
            if !worth(&names[position], &extra) {
                capacities[position] = Some(0);
            }
            early.push(extra);
        }
    }

    let Some(plan) = placement::plan(mode, per_layer_bytes, &capacities, weights_bytes) else {
        return Ok((backend, label, None));
    };

    let mut devices: Vec<Arc<dyn Backend>> = Vec::with_capacity(capacities.len());
    // Captured per device as each one is brought up. After the loop the
    // backends are behind the wrapper and `as_wgpu` answers `None`, so this is
    // the only point at which each device can still be asked how it stores a
    // KV cache — which is what turns a layer count into a byte figure.
    let mut kv_storage: Vec<Option<KvStorage>> = vec![Some(wgpu.kv_storage())];
    devices.push(backend);
    let mut early = early.into_iter();
    for (position, &index) in indices.iter().enumerate().skip(1) {
        // `indices` holds only the wgpu devices; the host entry appended to
        // `capacities`/`names` above has no adapter to bring up.
        let extra = match early.next() {
            Some(extra) => extra,
            None => bring_up(position, index)?,
        };
        kv_storage.push(Some(extra.kv_storage()));
        devices.push(Arc::new(extra));
    }

    if overflow_to_cpu {
        // The host tier has no GPU KV mirror, which is a different answer
        // from "not measured" and is what `None` says here.
        kv_storage.push(None);
        devices.push(Arc::new(CpuBackend));
    }
    let label = format!(
        "{label} + {} more ({} devices, split)",
        devices.len() - 1,
        devices.len()
    );
    Ok((
        Arc::new(MultiDeviceBackend::new(devices)),
        label,
        Some(SplitReport {
            api,
            plan,
            device_names: names,
            device_capacities: reported_capacities,
            device_classes,
            device_kv_storage: kv_storage,
        }),
    ))
}

/// Everything a split run has to be able to say about itself afterwards.
///
/// Carried out of `apply_device_split` because nothing else can reconstruct
/// it: once the per-device backends are behind a `MultiDeviceBackend`,
/// `Backend::as_wgpu` answers `None` by design and the device metadata is no
/// longer reachable. Without this, splitting a model would *lose* the
/// device reporting that P0 exists to provide.
struct SplitReport {
    api: String,
    plan: SplitPlan,
    device_names: Vec<String>,
    device_capacities: Vec<Option<u64>>,
    /// What each device *is* — discrete, integrated, software. Carried
    /// alongside the capacities because shares are proportional to reported
    /// memory, and an integrated device reports system RAM: the two numbers
    /// are not the same quantity, and comparing them is how the largest share
    /// ends up on the slowest card. See [`Self::placement_note`].
    device_classes: Vec<DeviceClass>,
    /// How each device stores its KV mirror, captured while the concrete
    /// backends were still in hand. `None` for the host overflow tier, which
    /// has no GPU mirror at all.
    ///
    /// Read per device rather than once from the head, because it is a
    /// property of each device's own negotiated features — and taken here for
    /// the same reason the capacities are: after the wrapper is built there is
    /// nothing left to ask.
    device_kv_storage: Vec<Option<KvStorage>>,
}

impl SplitReport {
    /// A warning when the split handed its largest share to an integrated
    /// device while a discrete one was in the set.
    ///
    /// Shares are proportional to each device's *reported* memory, which is
    /// the right rule for a set of discrete cards and a trap on a laptop: an
    /// integrated GPU reports system RAM, so it can advertise five times a
    /// discrete card's VRAM while being several times slower. The result is a
    /// split that assigns most of the model to the slowest device — and
    /// nothing about the layer ranges says so, because "20 layers on Radeon
    /// Graphics" looks like a bigger card getting more work.
    ///
    /// Measured on this shape (24-layer model, 4 GiB discrete card beside an
    /// integrated GPU reporting 21 GiB): the memory-proportional split gave
    /// 4 layers to the discrete card and 20 to the integrated one, and
    /// reversing that with an explicit ratio was 1.4x faster at one stream
    /// and 2.0x at four. That is larger than anything the split itself buys
    /// back, so it is worth a line rather than a doc paragraph nobody reads
    /// at the moment it applies.
    ///
    /// Named as a *possible* improvement, not a misconfiguration: the
    /// integrated device may genuinely be the one with room, which is the
    /// whole reason the split exists.
    fn placement_note(&self) -> Option<String> {
        let (largest, _) = self
            .plan
            .per_device_layers
            .iter()
            .enumerate()
            .max_by_key(|&(index, layers)| (layers, std::cmp::Reverse(index)))?;
        if self.device_classes.get(largest) != Some(&DeviceClass::Integrated) {
            return None;
        }
        let discrete = self
            .device_classes
            .iter()
            .position(|class| *class == DeviceClass::Discrete)?;
        Some(format!(
            "orangu-server: [{}] most layers ({}) went to {}, which is integrated — shares are \
             proportional to reported memory, and an integrated device reports system RAM rather \
             than dedicated VRAM. If {} has the room, an explicit device_split ratio favouring it \
             is usually faster.",
            self.api,
            self.plan
                .per_device_layers
                .get(largest)
                .copied()
                .unwrap_or(0),
            self.device_names
                .get(largest)
                .cloned()
                .unwrap_or_else(|| format!("device {largest}")),
            self.device_names
                .get(discrete)
                .cloned()
                .unwrap_or_else(|| format!("device {discrete}")),
        ))
    }

    /// The startup lines: the layer ranges, what each device holds against
    /// what it has, and what the split costs.
    ///
    /// The cost is stated on the same screen as the split itself, because
    /// it is large and counter-intuitive: spreading a model across two
    /// cards makes it *slower* per token, not faster, and the reason to do
    /// it is that a model too big for one card runs at all.
    fn lines(&self, footprints: &[DeviceFootprint]) -> Vec<String> {
        let api = &self.api;
        let mut lines = vec![format!(
            "orangu-server: [{api}] split: {}",
            self.plan.describe(&self.device_names)
        )];
        for (device, footprint) in footprints.iter().enumerate() {
            let total = self.device_capacities.get(device).copied().flatten();
            let capacity = match total {
                Some(total) => format!(" of {}", orangu::format::format_bytes(total)),
                None => String::new(),
            };
            lines.push(format!(
                "orangu-server: [{api}] {}: {} weights{capacity}, {} layer{}",
                self.device_names
                    .get(device)
                    .cloned()
                    .unwrap_or_else(|| format!("device {device}")),
                orangu::format::format_bytes(footprint.weights_device_bytes),
                self.plan
                    .per_device_layers
                    .get(device)
                    .copied()
                    .unwrap_or(0),
                if self.plan.per_device_layers.get(device) == Some(&1) {
                    ""
                } else {
                    "s"
                },
            ));
            // What is left on that card, and what it buys — the question a
            // split is chosen to answer, and the one a layer count alone
            // cannot: two cards holding the same number of layers can have
            // wildly different KV shares, and a card can be full of weights
            // with no room left for the context the operator wants.
            if let Some(headroom) = footprint.headroom_in(total) {
                let mut line = format!(
                    "orangu-server: [{api}] {}: {} free after weights",
                    self.device_names
                        .get(device)
                        .cloned()
                        .unwrap_or_else(|| format!("device {device}")),
                    orangu::format::format_bytes(headroom)
                );
                if let (Some(tokens), Some(storage)) =
                    (footprint.kv_tokens_in(headroom), footprint.kv_storage)
                {
                    let ceiling = footprint.n_ctx_train.saturating_mul(footprint.slots);
                    let layers = self
                        .plan
                        .per_device_layers
                        .get(device)
                        .copied()
                        .unwrap_or(0);
                    let plural = if layers == 1 { "" } else { "s" };
                    // Two devices whose headroom both exceeds the ceiling
                    // would otherwise print the *same* capped number and look
                    // alike, when what they have is 918k tokens of room
                    // against 724k. Saying the ceiling binds is both shorter
                    // and the thing an operator can act on: a device that
                    // holds the whole context needs no further arithmetic.
                    if tokens >= ceiling {
                        line.push_str(&format!(
                            " — room for the full {ceiling}-token context in {storage:?} KV \
                             for its {layers} layer{plural}"
                        ));
                    } else {
                        line.push_str(&format!(
                            " — about {tokens} tokens of {storage:?} KV for its \
                             {layers} layer{plural}"
                        ));
                    }
                }
                lines.push(line);
            }
            if let Some(shortfall) = footprint.shortfall_in(total) {
                lines.push(format!(
                    "orangu-server: [{api}] {}: the weights placed here are {} larger than \
                     the device — the driver will page them on every token. Give this device \
                     a smaller share (device_split = <ratios>) or add a device.",
                    self.device_names
                        .get(device)
                        .cloned()
                        .unwrap_or_else(|| format!("device {device}")),
                    orangu::format::format_bytes(shortfall)
                ));
            }
        }
        lines.push(format!(
            "orangu-server: [{api}] a split model keeps its per-layer GPU work — fused \
             attention, fused FFN, the device-side KV cache — but gives up the whole-step \
             decode submission, which cannot span devices, and the hidden state crosses \
             the bus {} time{} per token. It buys capacity, not speed.",
            self.plan.boundaries(),
            if self.plan.boundaries() == 1 { "" } else { "s" }
        ));
        lines.extend(self.placement_note());
        lines
    }

    /// The same thing for `/props`, standing in for the tuning report a
    /// split run has no single device to produce.
    ///
    /// Each device carries a `footprint` under the same field names the
    /// single-device report uses (`DeviceFootprint::to_json_in`), so a reader
    /// parses one shape whether the run used one card or four.
    fn to_json(
        &self,
        footprints: &[DeviceFootprint],
        weights_host_bytes: u64,
    ) -> serde_json::Value {
        serde_json::json!({
            "api": self.api,
            "split": true,
            "boundaries_per_token": self.plan.boundaries(),
            // Once, at the top: routed experts are in system RAM and on no
            // device, so per-device footprints report zero for them and this
            // is where the total belongs.
            "weights_host_bytes": weights_host_bytes,
            "devices": self
                .device_names
                .iter()
                .enumerate()
                .map(|(device, name)| serde_json::json!({
                    "name": name,
                    "total_bytes": self.device_capacities.get(device).copied().flatten(),
                    "weights_bytes": footprints
                        .get(device)
                        .map_or(0, |f| f.weights_device_bytes),
                    "layers": self.plan.per_device_layers.get(device).copied().unwrap_or(0),
                    "footprint": footprints.get(device).map(|f| {
                        f.to_json_in(self.device_capacities.get(device).copied().flatten())
                    }),
                }))
                .collect::<Vec<_>>(),
        })
    }

    /// One [`DeviceFootprint`] per device: what the plan placed there, and
    /// what that device's own layers cost in KV.
    fn footprints(
        &self,
        model: &LoadedModel,
        probe: &KvCache,
        slots: usize,
    ) -> Vec<DeviceFootprint> {
        let weights = DeviceFootprint::weights_per_device(model, self.device_names.len());
        (0..self.device_names.len())
            .map(|device| {
                DeviceFootprint::for_split_device(
                    &model.config,
                    probe,
                    self.device_kv_storage.get(device).copied().flatten(),
                    slots,
                    weights.get(device).copied().unwrap_or(0),
                    &self.plan.layer_device,
                    device,
                )
            })
            .collect()
    }
}

/// How the model should be spread: `--device-split` if given, then
/// `ORANGU_DEVICE_SPLIT`, then `[orangu-server].device_split`.
///
/// Same precedence as `requested_device`, and validated the same way — a
/// value that isn't a mode or a ratio list is an error rather than a silent
/// `off`, since silently not splitting is exactly the outcome somebody
/// setting this is trying to avoid.
fn requested_split(flag: Option<&str>, configured: &SplitMode) -> Result<SplitMode> {
    let raw = match flag {
        Some(raw) => Some(raw.to_string()),
        None => std::env::var("ORANGU_DEVICE_SPLIT").ok(),
    };
    match raw {
        Some(raw) => {
            SplitMode::parse(&raw).map_err(|err| anyhow!("device split {raw:?} is invalid: {err}"))
        }
        None => Ok(configured.clone()),
    }
}

/// The device the operator asked for: `ORANGU_DEVICE` if set, otherwise
/// `[orangu-server].device`, otherwise the ranking policy.
///
/// The environment wins so a benchmark sweep can walk a machine's cards
/// without rewriting the config file between runs — the same precedence
/// every other `ORANGU_*` tuning knob has. A malformed value can't be
/// rejected here (see `config`'s own note on the key): "device 2" is only
/// wrong once a driver has been asked what it has.
fn requested_device(flag: Option<&str>, configured: &DeviceRequest) -> DeviceRequest {
    if let Some(raw) = flag {
        return DeviceRequest::parse(raw);
    }
    match std::env::var("ORANGU_DEVICE") {
        Ok(raw) => DeviceRequest::parse(&raw),
        Err(_) => configured.clone(),
    }
}

/// Enumeration under the same short retry [`init_gpu_with_retry`] applies
/// to bring-up.
///
/// A `wgpu` driver that has just had a context torn down by an exiting
/// process can briefly report *no* adapters, not merely fail to create a
/// device on one — and enumeration used to sit inside the retried call
/// (`request_adapter` both chose and created). Splitting selection out
/// ahead of bring-up would have quietly dropped that protection, turning a
/// restart race into "no device was found" on a machine that has one.
///
/// Costs nothing where there is genuinely no driver beyond the wait the
/// previous code already paid there: four fast failures and 2.1s of
/// backoff.
fn devices_with_retry(enumerate: impl Fn() -> Vec<DeviceCandidate>) -> Vec<DeviceCandidate> {
    init_gpu_with_retry(|| {
        let devices = enumerate();
        (!devices.is_empty()).then_some(devices)
    })
    .unwrap_or_default()
}

/// Applies `request` to one backend's enumerated devices and prints the
/// inventory — returning the selected *enumeration indices*, best first.
///
/// Under `auto` that is every hardware device the backend reported, ranked;
/// under an explicit index or name it is exactly one. One device runs the
/// model either way (the head), which is why the inventory says which of
/// the selected ones is idle rather than implying all of them are working.
///
/// Printing happens here, unconditionally, rather than at the call sites:
/// these lines are what make a later measurement attributable to a device,
/// and they are worth nothing if they have to be switched on before the run
/// they describe. They are also the only place a second, idle card on the
/// machine becomes visible.
///
/// Shared by all five backends — the policy is the same whether the device
/// list came from `wgpu`, CUDA, OpenCL or HIP, and each of those knowing
/// only how to *enumerate* is what keeps it that way.
fn choose_device(
    api: &str,
    candidates: &[DeviceCandidate],
    request: &DeviceRequest,
) -> std::result::Result<Vec<usize>, DeviceError> {
    match device::select_all(candidates, request) {
        Ok(selected) => {
            for line in device::inventory(api, candidates, &selected) {
                log::info!("{line}");
            }
            let head = selected[0];
            if candidates[head].class.is_software() {
                log::warn!(
                    "orangu-server: [{api}] {} is a software rasterizer — this runs the GPU \
                     code path on the CPU, and orangu's own CPU backend is faster. It was \
                     asked for explicitly, so it is being used.",
                    candidates[head].name
                );
            }
            Ok(selected.iter().map(|&p| candidates[p].index).collect())
        }
        // A machine with no driver for this API is the ordinary case under
        // `auto` and says nothing. A machine that has devices and still
        // can't offer one — the software-rasterizer-only case — is
        // surprising, and stays silent forever unless it is said here.
        Err(err) => {
            if !candidates.is_empty() && err.kind == DeviceErrorKind::Absent {
                log::warn!("orangu-server: [{api}] {err}");
            }
            Err(err)
        }
    }
}

/// Picks the `Backend` the forward pass runs on, per `[orangu-server].
/// backend` (`auto`/`cpu`/`vulkan`/`metal`/`cuda`/`opencl`/`rocm`, see
/// `config::BackendPreference`) and `device` (`[orangu-server].device` or
/// `ORANGU_DEVICE`, see `engine::backend::device`), and a label for the
/// startup banner (e.g.
/// `"CPU/AVX2"`, `"Vulkan/AMD Radeon RX 5500M (RADV NAVI14)"` or
/// `"Metal/Apple M1 Pro (Metal)"`). `auto`
/// tries every GPU backend compiled into this build, preferring the most
/// mature one first (`VulkanBackend`, the one with real fused/GPU-
/// resident optimizations — see its module doc), then falls back to the
/// CPU backend if none found one; every other named backend fails loudly
/// instead of falling back, since GPU inference was asked for explicitly.
/// `rocm` additionally fails loudly (a clear "rebuild with `--features
/// rocm`" message, not a panic) when this binary wasn't built with that
/// Cargo feature — see `engine::backend::rocm`'s module doc for why it's
/// the one opt-in backend (`cuda`/`opencl`/`vulkan`/`metal` are always
/// compiled in).
///
/// On Apple targets `auto` tries **Metal first**. Not a preference: macOS
/// ships no Vulkan driver at all, so leading with Vulkan there is four
/// retry rounds of guaranteed failure (2.1s of startup latency) before
/// reaching the API the machine actually has — and `MetalBackend` is the
/// same engine and the same kernels as `VulkanBackend`, so nothing is
/// given up by preferring it. Vulkan stays in the chain behind it for a
/// Mac running MoltenVK.
///
/// On Windows `auto` additionally tries **DX12 behind Vulkan**. It is the
/// same `wgpu` engine and the same WGSL kernels again (`naga` emits HLSL
/// instead of SPIR-V), so it reaches every fused path `engine::arch` asks
/// for through `Backend::as_wgpu` — which is why it goes ahead of the
/// matmul-only CUDA and OpenCL backends rather than after them. Behind
/// Vulkan because that is the API this engine was tuned on. Its value is
/// the machine with a working D3D12 driver and no Vulkan ICD, which until
/// now ran on the CPU without ever saying why.
///
/// `device` is applied to *whichever* backend answers, and a backend can
/// only answer by satisfying it — so a named device is never silently
/// swapped for another one. Under `auto`, a request no backend in the
/// chain could satisfy is an error at the end of the chain rather than a
/// fall-back to the CPU.
fn select_backend(
    preference: BackendPreference,
    device: &DeviceRequest,
) -> Result<(Arc<dyn Backend>, String)> {
    // Metal is an Apple API and `wgpu` compiles its Metal backend only for
    // Apple targets, so `Backends::METAL` matches nothing anywhere else.
    // Elsewhere, `auto` therefore skips it rather than paying an adapter
    // request that cannot succeed, and an explicit `backend = metal` says
    // *that* rather than "no device found" after 2.1s of retry backoff for
    // a device that was never going to appear.
    const HAS_METAL: bool = cfg!(target_vendor = "apple");
    // The same argument for Direct3D 12, which `wgpu` compiles only for
    // Windows.
    const HAS_DX12: bool = cfg!(windows);
    const VULKAN: wgpu::Backends = wgpu::Backends::VULKAN;
    const DX12: wgpu::Backends = wgpu::Backends::DX12;

    let cpu = || -> (Arc<dyn Backend>, String) {
        let label = if is_x86_feature_detected() {
            "CPU/AVX2"
        } else {
            "CPU"
        };
        (Arc::new(CpuBackend), label.to_string())
    };
    // Turns a device-selection failure into the message an explicitly-named
    // backend fails with. The `DeviceError` already carries the whole device
    // list, which is the part that makes the message actionable.
    let named = |api: &str, err: DeviceError| {
        anyhow!(
            "[{}].backend = {api}, but {err}",
            config::SERVER_SECTION,
            err = err
        )
    };
    // Bring-up failed *after* a device was successfully chosen: the driver
    // or pipeline creation refused, which is a different problem from not
    // finding a device and must not be reported as one.
    let unusable = |api: &str, index: usize| {
        anyhow!(
            "[{}].backend = {api}, but device {index} could not be brought up \
             (device or pipeline creation failed)",
            config::SERVER_SECTION
        )
    };

    match preference {
        BackendPreference::Cpu => Ok(cpu()),
        BackendPreference::Vulkan => {
            let selected = choose_device(
                "vulkan",
                &devices_with_retry(|| VulkanBackend::devices(VULKAN)),
                device,
            )
            .map_err(|err| named("vulkan", err))?;
            let backend =
                init_gpu_with_retry(|| VulkanBackend::try_init_selected(VULKAN, &selected))
                    .ok_or_else(|| unusable("vulkan", selected[0]))?;
            let label = format!("Vulkan/{}", backend.adapter_name);
            Ok((Arc::new(backend), label))
        }
        BackendPreference::Metal if !HAS_METAL => Err(anyhow!(
            "[{}].backend = metal, but Metal is an Apple API and this build is not \
             running on macOS",
            config::SERVER_SECTION
        )),
        BackendPreference::Metal => {
            let selected =
                choose_device("metal", &devices_with_retry(MetalBackend::devices), device)
                    .map_err(|err| named("metal", err))?;
            let backend = init_gpu_with_retry(|| MetalBackend::try_init_selected(&selected))
                .ok_or_else(|| unusable("metal", selected[0]))?;
            let label = format!("Metal/{}", backend.device_name());
            Ok((Arc::new(backend), label))
        }
        BackendPreference::Dx12 if !HAS_DX12 => Err(anyhow!(
            "[{}].backend = dx12, but Direct3D 12 is a Windows API and this build is \
             not running on Windows",
            config::SERVER_SECTION
        )),
        BackendPreference::Dx12 => {
            let selected = choose_device(
                "dx12",
                &devices_with_retry(|| VulkanBackend::devices(DX12)),
                device,
            )
            .map_err(|err| named("dx12", err))?;
            let backend = init_gpu_with_retry(|| VulkanBackend::try_init_selected(DX12, &selected))
                .ok_or_else(|| unusable("dx12", selected[0]))?;
            let label = format!("DX12/{}", backend.adapter_name);
            Ok((Arc::new(backend), label))
        }
        BackendPreference::Cuda => {
            let index = choose_device("cuda", &CudaBackend::devices(), device)
                .map_err(|err| named("cuda", err))?[0];
            let backend =
                CudaBackend::try_init_index(index).ok_or_else(|| unusable("cuda", index))?;
            let label = format!("CUDA/{}", backend.device_name);
            Ok((Arc::new(backend), label))
        }
        BackendPreference::OpenCl => {
            use engine::backend::OpenClBackend;
            let index = choose_device("opencl", &OpenClBackend::devices(), device)
                .map_err(|err| named("opencl", err))?[0];
            let backend =
                OpenClBackend::try_init_index(index).ok_or_else(|| unusable("opencl", index))?;
            let label = format!("OpenCL/{}", backend.device_name);
            Ok((Arc::new(backend), label))
        }
        BackendPreference::Rocm => {
            #[cfg(feature = "rocm")]
            {
                use engine::backend::RocmBackend;
                let index = choose_device("rocm", &RocmBackend::devices(), device)
                    .map_err(|err| named("rocm", err))?[0];
                let backend =
                    RocmBackend::try_init_index(index).ok_or_else(|| unusable("rocm", index))?;
                let label = format!("ROCm/{}", backend.device_name);
                Ok((Arc::new(backend), label))
            }
            #[cfg(not(feature = "rocm"))]
            {
                Err(anyhow!(
                    "[{}].backend = rocm, but this build of orangu-server was compiled without \
                     the \"rocm\" Cargo feature (rebuild with `--features rocm`)",
                    config::SERVER_SECTION
                ))
            }
        }
        // Runnable on exactly one stack. `RknpuBackend::devices()` is
        // empty on a machine whose NPU is a NOE/Zhouyi part — that runtime
        // executes whole graphs compiled ahead of time and has no
        // per-operation entry point for the forward pass to call — and
        // `choose_device` turns that into the error below, which names
        // which of "no NPU", "no NPU backend" and "an NPU of the other
        // kind" this machine is. An operator who has just seen the device
        // in `orangu-server system` needs that distinction.
        BackendPreference::Npu => {
            use engine::backend::RknpuBackend;
            let index = choose_device("npu", &RknpuBackend::devices(), device)
                .map_err(|err| named("npu", err))?[0];
            let backend =
                RknpuBackend::try_init_index(index).ok_or_else(|| unusable("npu", index))?;
            let label = format!("NPU/{}", backend.device_name);
            Ok((Arc::new(backend), label))
        }
        BackendPreference::Auto => {
            // An explicitly requested device that an API in this chain
            // *has* devices for but doesn't offer. Remembered rather than
            // raised on the spot: the next API along may be the one that
            // has it, and only the end of the chain knows that none did.
            //
            // What this must never become is a silent fall-through. A
            // backend can only succeed below by satisfying `device`, so
            // reaching the CPU fallback with a request outstanding means
            // the named device was nowhere — which is an error, not a
            // reason to quietly measure something else.
            let mut rejected: Option<DeviceError> = None;
            let mut remember = |err: DeviceError| {
                if err.kind == DeviceErrorKind::Rejected && rejected.is_none() {
                    rejected = Some(err);
                }
            };

            // **First, ahead of every GPU.** An NPU is the most
            // specialized processor on a board that has one, and on the
            // SoCs that carry one it is also the fastest at a large
            // matmul — an RK3588's three NPU cores against four
            // Cortex-A55s is not a close contest at prefill widths.
            //
            // Safe to put first precisely because it is not all-or-nothing:
            // `RknpuBackend` answers the shapes the device can take and
            // hands every other one to `CpuBackend`, so preferring it
            // cannot strand a model whose weights the device would refuse.
            // On a machine with both an NPU and a real GPU this is still
            // the right default — and `backend = vulkan` overrides it —
            // but it is the ordering that deserves revisiting first if a
            // board ever has a fast discrete card beside a small NPU.
            {
                use engine::backend::RknpuBackend;
                match choose_device("npu", &RknpuBackend::devices(), device) {
                    Ok(selected) => {
                        if let Some(backend) = RknpuBackend::try_init_index(selected[0]) {
                            let label = format!("NPU/{}", backend.device_name);
                            return Ok((Arc::new(backend), label));
                        }
                    }
                    Err(err) => remember(err),
                }
            }
            // Ahead of Vulkan, and only where it can succeed at all — see
            // this function's doc comment for both halves of that.
            if HAS_METAL {
                match choose_device("metal", &devices_with_retry(MetalBackend::devices), device) {
                    Ok(selected) => {
                        if let Some(backend) =
                            init_gpu_with_retry(|| MetalBackend::try_init_selected(&selected))
                        {
                            let label = format!("Metal/{}", backend.device_name());
                            return Ok((Arc::new(backend), label));
                        }
                    }
                    Err(err) => remember(err),
                }
            }
            match choose_device(
                "vulkan",
                &devices_with_retry(|| VulkanBackend::devices(VULKAN)),
                device,
            ) {
                Ok(selected) => {
                    if let Some(backend) =
                        init_gpu_with_retry(|| VulkanBackend::try_init_selected(VULKAN, &selected))
                    {
                        let label = format!("Vulkan/{}", backend.adapter_name);
                        return Ok((Arc::new(backend), label));
                    }
                }
                Err(err) => remember(err),
            }
            // Behind Vulkan, and only on Windows — see this function's doc
            // comment. Before CUDA/OpenCL because it reaches the same fused
            // `wgpu` engine those two don't have.
            if HAS_DX12 {
                match choose_device(
                    "dx12",
                    &devices_with_retry(|| VulkanBackend::devices(DX12)),
                    device,
                ) {
                    Ok(selected) => {
                        if let Some(backend) = init_gpu_with_retry(|| {
                            VulkanBackend::try_init_selected(DX12, &selected)
                        }) {
                            let label = format!("DX12/{}", backend.adapter_name);
                            return Ok((Arc::new(backend), label));
                        }
                    }
                    Err(err) => remember(err),
                }
            }
            match choose_device("cuda", &CudaBackend::devices(), device) {
                Ok(selected) => {
                    if let Some(backend) = CudaBackend::try_init_index(selected[0]) {
                        let label = format!("CUDA/{}", backend.device_name);
                        return Ok((Arc::new(backend), label));
                    }
                }
                Err(err) => remember(err),
            }
            {
                use engine::backend::OpenClBackend;
                match choose_device("opencl", &OpenClBackend::devices(), device) {
                    Ok(selected) => {
                        if let Some(backend) = OpenClBackend::try_init_index(selected[0]) {
                            let label = format!("OpenCL/{}", backend.device_name);
                            return Ok((Arc::new(backend), label));
                        }
                    }
                    Err(err) => remember(err),
                }
            }
            #[cfg(feature = "rocm")]
            {
                use engine::backend::RocmBackend;
                match choose_device("rocm", &RocmBackend::devices(), device) {
                    Ok(selected) => {
                        if let Some(backend) = RocmBackend::try_init_index(selected[0]) {
                            let label = format!("ROCm/{}", backend.device_name);
                            return Ok((Arc::new(backend), label));
                        }
                    }
                    Err(err) => remember(err),
                }
            }
            if let Some(err) = rejected {
                // The qualifier goes in front: `DeviceError`'s message ends
                // with the multi-line device listing, and anything appended
                // after it reads as part of the last device's line.
                return Err(anyhow!(
                    "no backend on this machine could satisfy device = {device}: {err}",
                    device = device,
                    err = err
                ));
            }
            if !device.is_auto() {
                return Err(anyhow!(
                    "device = {device}, but no GPU backend on this machine reported any \
                     device to match it against",
                ));
            }
            Ok(cpu())
        }
    }
}

fn is_x86_feature_detected() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(test)]
mod timed_arms_tests {
    use super::timed_arms;

    /// A clock that rises through the probe: each timing reads slower the
    /// earlier it comes, whichever arm it is.
    fn ramping(on_cost: f64, off_cost: f64) -> (f64, f64, usize) {
        let mut calls = 0usize;
        let (on, off) = timed_arms(&mut |on| {
            let warmth = 1.0 + 0.5 / (1.0 + calls as f64).powi(2);
            calls += 1;
            Some(if on { on_cost } else { off_cost } * warmth)
        });
        (on, off, calls)
    }

    /// With the arm first timed on a cold card, a fixed order made the better
    /// kernel lose. Taking turns gives each arm a warm reading.
    #[test]
    fn the_arm_that_goes_first_is_not_held_to_a_cold_clock() {
        let (on, off, _) = ramping(0.09, 0.10);
        assert!(on < off, "the faster kernel lost: {on} against {off}");
        let (on, off, _) = ramping(0.10, 0.09);
        assert!(off < on, "the faster kernel lost: {on} against {off}");
    }

    #[test]
    fn rounds_that_agree_end_at_two_and_rounds_that_disagree_go_on() {
        let mut calls = 0;
        timed_arms(&mut |on| {
            calls += 1;
            Some(if on { 1.0 } else { 2.0 } * 0.01)
        });
        assert_eq!(calls, 4, "two rounds of two arms");

        // A first round read the wrong way, then the truth.
        let mut calls = 0;
        let (on, off) = timed_arms(&mut |on| {
            calls += 1;
            let wrong = calls <= 2;
            Some(if on == wrong { 0.02 } else { 0.01 })
        });
        assert_eq!(calls, 8, "two more rounds to settle it");
        assert_eq!((on, off), (0.01, 0.01));
    }

    /// A prompt pass on a slow device takes seconds: a clear answer stops there.
    #[test]
    fn a_clear_answer_stops_early_only_where_rounds_are_costly() {
        let mut calls = 0;
        timed_arms(&mut |on| {
            calls += 1;
            Some(if on { 5.0 } else { 10.0 })
        });
        assert_eq!(calls, 2);
    }

    #[test]
    fn an_arm_that_cannot_be_timed_ends_the_probe() {
        let mut calls = 0;
        let (on, off) = timed_arms(&mut |on| {
            calls += 1;
            on.then_some(0.01)
        });
        assert_eq!(calls, 2);
        assert_eq!(on, 0.01);
        assert!(off.is_infinite());
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_small_request_limit_is_warned_about_with_advice_that_applies() {
        use super::{small_context_advice as advice, small_context_warning as warning};
        let text = warning(12288, 131072, "; advice").unwrap();
        assert!(text.contains("12288") && text.ends_with("; advice"));
        assert_eq!(warning(16384, 131072, ""), None);
        // The model's own context, not memory.
        assert_eq!(warning(8192, 8192, ""), None);
        assert!(warning(4096, 8192, "").is_some());

        // The card sets the limit.
        assert!(advice(false, false, true).contains("q8_0"));
        assert_eq!(advice(false, false, false), "");
        // Host memory sets it, for a model whose host pages q8_0 shrinks and
        // for one whose host pages stay `f32`.
        assert!(advice(true, true, false).contains("q8_0"));
        let host = advice(true, false, true);
        assert!(host.contains("ORANGU_KV_POOL_BYTES") && !host.contains("q8_0"));
    }

    use super::{
        ListSort, SuggestSort, dominant_tensor_types, kv_pages_from_budget, list_order,
        slots_that_fit,
    };
    use crate::engine::quant::{GGML_TYPE_BF16, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K};
    use clap::Parser;
    use orangu::model_spec::ModelGroup;
    use std::path::PathBuf;

    /// The server's own drafter vocabulary check on real files, for choosing
    /// catalogue pairings: `ORANGU_TEST_PAIRS="target.gguf=draft.gguf;…"`.
    #[test]
    #[ignore]
    fn catalogue_pairings_share_a_vocabulary() {
        let pairs = std::env::var("ORANGU_TEST_PAIRS").unwrap_or_default();
        for pair in pairs.split(';').filter(|p| !p.is_empty()) {
            let (target, draft) = pair.split_once('=').expect("target=draft");
            let open = |p: &str| {
                let gguf = orangu::gguf::GgufFile::open(std::path::Path::new(p)).unwrap();
                crate::engine::tokenizer::Tokenizer::from_gguf(&gguf).unwrap()
            };
            let verdict = super::vocabulary_mismatch(&open(target), &open(draft));
            eprintln!(
                "{target}\n  {draft}\n  -> {}",
                verdict.as_deref().unwrap_or("same vocabulary")
            );
        }
    }

    /// A card is filled before anything spills to host memory; what no card
    /// takes stays in host memory however much card room is free; and the
    /// KV cache is every slot's.
    #[test]
    fn a_fit_places_card_by_card_and_counts_every_slot() {
        const GB: u64 = 1 << 30;
        let card = [("card".to_string(), 4 * GB)];
        let inputs = super::FitInputs {
            dense: 6 * GB,
            device_weights: 5 * GB,
            kv_elements: GB / 8,
            slots: 4,
            host_pool: GB,
            cards: &card,
            speech: 0,
        };
        let fit = super::fit_plan(&inputs);
        assert_eq!(fit.kv_device, GB, "4 slots × 1/8 G elements × 2 bytes");
        assert_eq!(fit.kv_host, GB, "capped at the pool's budget");
        assert_eq!(fit.device_needs, 6 * GB);
        assert_eq!(
            fit.host_needs,
            2 * GB,
            "1 G of host-only weights and the pool"
        );
        assert_eq!(fit.placed, [("card".to_string(), 4 * GB, 4 * GB)]);
        assert_eq!(fit.overflow, 2 * GB);
        assert_eq!(fit.memory_needs, 4 * GB);
        // The CPU backend: no card, everything in host memory.
        let cpu = super::fit_plan(&super::FitInputs {
            cards: &[],
            ..inputs
        });
        assert_eq!((cpu.kv_device, cpu.device_needs, cpu.overflow), (0, 0, 0));
        assert_eq!(cpu.memory_needs, 6 * GB + GB);
        // Two cards share what one could not hold.
        let two = [("a".to_string(), 4 * GB), ("b".to_string(), 4 * GB)];
        let split = super::fit_plan(&super::FitInputs {
            cards: &two,
            ..inputs
        });
        assert_eq!(split.overflow, 0);
        assert_eq!(split.placed[1].2, 2 * GB);
        assert_eq!(split.memory_needs, 2 * GB);
    }

    /// The speech encoder takes a card only where the model and its KV cache
    /// leave room for it, and never moves a layer of the model.
    #[test]
    fn the_speech_encoder_never_takes_a_layers_place() {
        const GB: u64 = 1 << 30;
        let card = [("card".to_string(), 4 * GB)];
        let inputs = super::FitInputs {
            dense: 3 * GB,
            device_weights: 3 * GB,
            kv_elements: 0,
            slots: 1,
            host_pool: GB,
            cards: &card,
            speech: GB / 2,
        };
        let fit = super::fit_plan(&inputs);
        assert_eq!(fit.speech_device, GB / 2);
        assert_eq!(fit.placed, [("card".to_string(), 4 * GB, 3 * GB + GB / 2)]);
        assert_eq!(fit.overflow, 0);
        let too_big = super::fit_plan(&super::FitInputs {
            speech: 2 * GB,
            ..inputs
        });
        assert_eq!(too_big.speech_device, 0);
        assert_eq!(too_big.placed[0].2, 3 * GB);
        let overflowing = super::fit_plan(&super::FitInputs {
            dense: 6 * GB,
            device_weights: 6 * GB,
            ..inputs
        });
        let without = super::fit_plan(&super::FitInputs {
            dense: 6 * GB,
            device_weights: 6 * GB,
            speech: 0,
            ..inputs
        });
        assert_eq!(overflowing.speech_device, 0);
        assert_eq!(overflowing, without);
        let two = [("a".to_string(), 3 * GB), ("b".to_string(), 4 * GB)];
        let second = super::fit_plan(&super::FitInputs {
            dense: 4 * GB,
            device_weights: 4 * GB,
            cards: &two,
            ..inputs
        });
        assert_eq!(second.speech_device, GB / 2);
        assert_eq!(second.placed[1].2, GB + GB / 2);
    }

    /// The encoder is taken only where the KV budget, sized with it there,
    /// still holds the context and the slots it held without it.
    #[test]
    fn the_speech_encoder_shortens_no_context_and_drops_no_slot() {
        use super::{KvServes, KvSizing, speech_encoder_fits as fits};
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let gib = |n: f64| (n * GIB as f64) as u64;
        let card = |budget: Option<f64>| KvSizing {
            headroom: gib(8.0) - gib(4.4),
            driver: budget.map(|b| (gib(b), 0)),
            planned: gib(4.4) * 105 / 100,
            reserved: 0,
            scratch: 448 * MIB,
        };
        let serves = |context: f64| KvServes {
            slots: 4,
            rings: 0,
            context: gib(context),
            steps: (MIB, 0),
        };
        let encoder = gib(0.6);

        // 8 GiB with 7.2 of budget: 2 GiB of context fits, but not beside it.
        let kv = card(Some(7.2));
        assert!(kv.budget(0) >= gib(2.0) && kv.budget(encoder) < gib(2.0));
        assert!(fits(&kv, &serves(2.0), encoder).is_err());
        assert!(fits(&kv, &serves(1.5), encoder).is_ok());
        assert!(kv.budget(encoder) >= gib(1.5));
        // A draft's cache follows the context, so the pages need more.
        let drafted = KvServes {
            steps: (MIB, MIB / 4),
            ..serves(1.5)
        };
        assert!(fits(&kv, &drafted, encoder).is_err());

        // No driver budget: the share is the same with the encoder there.
        let kv = card(None);
        assert_eq!(kv.budget(encoder), kv.budget(0));
        assert!(fits(&kv, &serves(0.5), encoder).is_ok());
        assert!(fits(&kv, &serves(0.5), gib(2.5)).is_err());

        // Rings may take half the budget: four slots of 256 MiB need 2 GiB.
        let kv = card(Some(7.2));
        let ringed = KvServes {
            rings: 256 * MIB,
            ..serves(0.0)
        };
        assert_eq!(slots_that_fit(4, ringed.rings, Some(kv.budget(0))), 4);
        assert_eq!(slots_that_fit(4, ringed.rings, Some(kv.budget(encoder))), 3);
        assert!(fits(&kv, &ringed, encoder).is_err());

        // A budget the share already overruns has no room for it.
        assert!(fits(&card(Some(5.2)), &serves(0.0), MIB).is_err());
    }

    /// The tiers below a context step down by halves and the halfway points
    /// between them, and stop at the least usable context.
    #[test]
    fn context_tiers_step_down_to_the_least_usable() {
        let tiers: Vec<usize> = super::context_tiers_below(32768).collect();
        assert_eq!(tiers, [24576, 16384, 12288, 8192, 6144, 4096, 3072, 2048]);
        let odd: Vec<usize> = super::context_tiers_below(20000).collect();
        assert_eq!(odd[..3], [16384, 12288, 8192]);
        assert!(super::context_tiers_below(2048).next().is_none());
        assert!(super::context_tiers_below(1000).next().is_none());
    }

    /// A fine-tune names its base by the original repo; the catalogue lists
    /// a quantizer's copy of it. Both come down to the model's own name.
    #[test]
    fn a_fine_tune_finds_its_catalogue_base_by_name() {
        assert_eq!(
            super::model_stem("https://huggingface.co/Qwen/Qwen3-4B"),
            "qwen3-4b"
        );
        assert_eq!(super::model_stem("unsloth/Qwen3-4B-GGUF"), "qwen3-4b");
        assert_eq!(super::model_stem("Qwen3 4B"), "qwen3 4b");
        let gguf = |key: &str, value: &str| orangu::gguf::GgufFile {
            version: 3,
            metadata: vec![(
                key.to_string(),
                orangu::gguf::GgufValue::String(value.to_string()),
            )],
            tensors: vec![],
            alignment: 32,
            data_offset: 0,
        };
        let base = super::catalogue_base(&gguf(
            "general.base_model.0.repo_url",
            "https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct",
        ));
        assert_eq!(
            base.map(|e| e.repo),
            Some("bartowski/Llama-3.2-3B-Instruct-GGUF")
        );
        assert!(super::catalogue_base(&gguf("general.base_model.0.name", "Unknown-7B")).is_none());
        assert!(super::catalogue_base(&gguf("general.name", "Qwen3-4B")).is_none());
    }

    /// The weight sample's measure: the same weights quantized coarsely
    /// still agree, a model that moved a little still agrees, and an
    /// unrelated one does not.
    #[test]
    fn a_weight_sample_agrees_only_with_its_own_weights() {
        let base: Vec<f32> = (0..8192)
            .map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let coarse: Vec<f32> = base.iter().map(|v| (v * 8.0).round() / 8.0).collect();
        let tuned: Vec<f32> = base
            .iter()
            .enumerate()
            .map(|(i, v)| v + 0.15 * (((i * 31) % 17) as f32 / 8.0 - 1.0))
            .collect();
        let other: Vec<f32> = (0..8192)
            .map(|i| ((i * 104_729) % 997) as f32 / 498.5 - 1.0)
            .collect();
        assert!(super::correlation(&base, &coarse) > 0.99);
        assert!(super::correlation(&base, &tuned) > super::FINE_TUNE_AGREEMENT);
        assert!(super::correlation(&base, &other).abs() < 0.2);
        assert_eq!(super::correlation(&base, &[0.0; 8192]), 0.0);
    }

    /// The KV pages come out the same whether the start-up probes ran — the
    /// weights placed and the prefill's scratch held — or the pool is sized
    /// before either is on the card: the held scratch is the reserve's, not
    /// a second claim beside it.
    #[test]
    fn kv_pages_from_the_budget_count_held_scratch_once() {
        const MIB: u64 = 1024 * 1024;
        let (budget, planned, reserved, scratch) = (3700 * MIB, 2000 * MIB, 10 * MIB, 450 * MIB);
        let before = kv_pages_from_budget(budget, 0, planned, reserved, scratch);
        assert_eq!(before, 1240 * MIB);
        let probed = kv_pages_from_budget(budget, 2450 * MIB, planned, reserved, scratch);
        assert_eq!(probed, before, "the held scratch was taken out twice");
        // More held than the plan and the reserve: something else of this
        // process's is on the card, and it is not the pages' to take.
        let more = kv_pages_from_budget(budget, 2600 * MIB, planned, reserved, scratch);
        assert_eq!(more, 1090 * MIB);
    }

    /// A 26B-A4B on a 4 GiB card: four slots' rings (~400 MiB each) were
    /// more than the whole 649 MiB budget, leaving every request no context.
    #[test]
    fn slots_whose_rings_overrun_the_budget_are_cut_to_fit() {
        const MIB: u64 = 1024 * 1024;
        assert_eq!(slots_that_fit(4, 402 * MIB, Some(649 * MIB)), 1);
        assert_eq!(slots_that_fit(4, 100 * MIB, Some(649 * MIB)), 3);
        assert_eq!(slots_that_fit(4, 10 * MIB, Some(649 * MIB)), 4);
        // Never none, and nothing to fit without rings or a device.
        assert_eq!(slots_that_fit(4, 2000 * MIB, Some(649 * MIB)), 1);
        assert_eq!(slots_that_fit(4, 0, Some(649 * MIB)), 4);
        assert_eq!(slots_that_fit(4, 402 * MIB, None), 4);
    }

    fn listed_group(label: &str, size_bytes: u64) -> ModelGroup {
        ModelGroup {
            label: label.to_string(),
            size_bytes,
            quantization: None,
            errors: Vec::new(),
            representative_path: PathBuf::from(format!("{label}.gguf")),
            paths: Vec::new(),
            hf_repo: None,
            local_commit: None,
        }
    }

    #[test]
    fn list_sort_orders_descending_without_changing_canonical_indices() {
        let groups = [
            listed_group("a", 20),
            listed_group("b", 30),
            listed_group("c", 10),
        ];
        let last_used = [Some(10), None, Some(20)];

        assert_eq!(
            list_order(&groups, &last_used, Some(ListSort::Size)),
            vec![1, 0, 2]
        );
        assert_eq!(
            list_order(&groups, &last_used, Some(ListSort::LastUsed)),
            vec![2, 0, 1]
        );
        assert_eq!(list_order(&groups, &last_used, None), vec![0, 1, 2]);
    }

    #[test]
    fn clap_accepts_suggest_sort_best_only() {
        let args = Args::try_parse_from(["orangu-server", "suggest", "--sort", "best"]).unwrap();
        assert!(matches!(
            args.command,
            Some(Command::Suggest {
                sort: Some(SuggestSort::Best)
            })
        ));
        assert!(Args::try_parse_from(["orangu-server", "suggest", "--sort", "size"]).is_err());
    }

    #[test]
    fn clap_accepts_every_list_sort_field() {
        for (value, expected) in [
            ("size", ListSort::Size),
            ("last-used", ListSort::LastUsed),
            ("best", ListSort::Best),
        ] {
            let args = Args::try_parse_from(["orangu-server", "list", "--sort", value]).unwrap();
            assert!(matches!(
                args.command,
                Some(Command::List { sort: Some(actual) }) if actual == expected
            ));
        }
    }

    #[test]
    fn clap_parses_refresh_all_as_a_refresh_option() {
        let args = Args::try_parse_from(["orangu-server", "refresh", "--all"]).unwrap();
        assert!(matches!(
            args.command,
            Some(Command::Refresh {
                model: None,
                all: true,
                yes: false,
            })
        ));
    }

    #[test]
    fn clap_rejects_refresh_all_with_a_model() {
        assert!(Args::try_parse_from(["orangu-server", "refresh", "1", "--all"]).is_err());
    }

    /// On a quantized file the floats are norms and biases and must not
    /// outnumber the type the weight bytes are in.
    #[test]
    fn clap_takes_a_model_or_all_for_verify() {
        let parse = |args: &[&str]| Args::try_parse_from(args).map(|args| args.command);
        assert!(matches!(
            parse(&["orangu-server", "verify", "--all"]),
            Ok(Some(Command::Verify {
                model: None,
                all: true
            }))
        ));
        assert!(matches!(
            parse(&["orangu-server", "verify", "2"]),
            Ok(Some(Command::Verify { model: Some(model), all: false })) if model == "2"
        ));
        assert!(parse(&["orangu-server", "verify", "2", "--all"]).is_err());
    }

    #[test]
    fn floats_are_excluded_while_the_file_has_quantized_tensors() {
        let tensors = vec![
            ("blk.0.attn_norm.weight", GGML_TYPE_F32),
            ("blk.1.attn_norm.weight", GGML_TYPE_F32),
            ("blk.2.attn_norm.weight", GGML_TYPE_F32),
            ("blk.0.ffn_down.weight", GGML_TYPE_Q4_K),
            ("blk.1.ffn_down.weight", GGML_TYPE_Q4_K),
            ("output.weight", GGML_TYPE_Q6_K),
        ];
        assert_eq!(
            dominant_tensor_types(tensors.into_iter()),
            vec![GGML_TYPE_Q4_K, GGML_TYPE_Q6_K],
            "the three F32 norms must not lead the line"
        );
    }

    /// The reported bug: a `BF16` file has no quantized tensor at all, so
    /// excluding floats unconditionally emptied the set and the banner read
    /// `Kernels none` on a model the backend decodes perfectly well.
    #[test]
    fn a_float_only_model_reports_its_float_type_rather_than_nothing() {
        let tensors = vec![
            ("blk.0.attn_norm.weight", GGML_TYPE_F32),
            ("blk.0.ffn_down.weight", GGML_TYPE_BF16),
            ("blk.1.ffn_down.weight", GGML_TYPE_BF16),
            ("token_embd.weight", GGML_TYPE_BF16),
        ];
        assert_eq!(
            dominant_tensor_types(tensors.into_iter()),
            vec![GGML_TYPE_BF16, GGML_TYPE_F32],
            "a BF16 model decodes through BF16 kernels, not through none"
        );
    }

    /// An empty file is still empty — the fallback adds a case, it does not
    /// invent a type.
    #[test]
    fn no_tensors_means_no_types() {
        assert!(dominant_tensor_types(std::iter::empty()).is_empty());
    }

    /// Ties break on type id so the banner is byte-identical across runs.
    #[test]
    fn equal_counts_order_by_type_id() {
        let tensors = vec![("a", GGML_TYPE_Q6_K), ("b", GGML_TYPE_Q4_K)];
        let out = dominant_tensor_types(tensors.into_iter());
        assert_eq!(
            out,
            vec![
                GGML_TYPE_Q4_K.min(GGML_TYPE_Q6_K),
                GGML_TYPE_Q4_K.max(GGML_TYPE_Q6_K)
            ]
        );
    }

    use super::{
        Args, Command, DeviceClass, SplitReport, gate, head_reserve, label_carries_tag,
        resolve_model_spec, resolve_workspace, terminal_title,
    };
    use crate::engine::placement::SplitPlan;

    /// The head device holds back the requested context and a picture
    /// model's transformer together, summed, and the log line names what
    /// it held back for; nothing to hold back is no reserve at all.
    #[test]
    fn the_head_reserve_sums_the_context_and_the_picture_transformer() {
        assert_eq!(head_reserve(None, None), None);
        let (kv, why) = head_reserve(Some(300), None).unwrap();
        assert_eq!(kv, 300);
        assert!(why.contains("context") && !why.contains("transformer"));
        let (t, why) = head_reserve(None, Some(4000)).unwrap();
        assert_eq!(t, 4000);
        assert!(why.contains("transformer") && !why.contains("context"));
        let (both, why) = head_reserve(Some(300), Some(4000)).unwrap();
        assert_eq!(both, 4300);
        assert!(why.contains("context") && why.contains("transformer"));
    }

    /// A deployment-gate row is a value and nothing else — the banner is a
    /// table, and a cell that sometimes grows a sentence of advice is what
    /// stops it being one. The advice lives in the manual.
    #[test]
    fn a_deployment_gate_row_is_only_yes_or_no() {
        assert_eq!(gate(true), "Yes");
        assert_eq!(gate(false), "No");
    }

    fn report(layers: &[usize], classes: &[DeviceClass]) -> SplitReport {
        SplitReport {
            api: "vulkan".to_string(),
            plan: SplitPlan {
                per_device_layers: layers.to_vec(),
                layer_device: layers
                    .iter()
                    .enumerate()
                    .flat_map(|(device, n)| std::iter::repeat_n(device, *n))
                    .collect(),
            },
            device_names: (0..classes.len()).map(|i| format!("dev{i}")).collect(),
            device_capacities: vec![None; classes.len()],
            device_classes: classes.to_vec(),
            device_kv_storage: vec![None; classes.len()],
        }
    }

    /// The trap the note exists for: shares are proportional to reported
    /// memory, an integrated GPU reports system RAM, and so the largest share
    /// lands on the slowest device while the layer ranges look unremarkable.
    #[test]
    fn the_placement_note_fires_when_the_integrated_device_took_the_most_layers() {
        let note = report(&[4, 20], &[DeviceClass::Discrete, DeviceClass::Integrated])
            .placement_note()
            .expect("integrated device holds the most layers");
        assert!(note.contains("integrated"), "{note}");
        assert!(
            note.contains("dev1"),
            "names the device that took them: {note}"
        );
        assert!(
            note.contains("dev0"),
            "names the discrete alternative: {note}"
        );
    }

    /// Silent when the split already favours the discrete card — the note is
    /// advice, and advice that fires when nothing is wrong is noise that
    /// teaches operators to ignore the line.
    #[test]
    fn the_placement_note_is_silent_when_the_split_already_favours_the_discrete_card() {
        assert!(
            report(&[20, 4], &[DeviceClass::Discrete, DeviceClass::Integrated])
                .placement_note()
                .is_none()
        );
    }

    /// Silent with no discrete device to move work to: on a machine whose
    /// only GPU is integrated, "prefer the discrete one" is not advice.
    #[test]
    fn the_placement_note_is_silent_without_a_discrete_alternative() {
        assert!(
            report(
                &[12, 12],
                &[DeviceClass::Integrated, DeviceClass::Integrated]
            )
            .placement_note()
            .is_none()
        );
    }

    /// Every subcommand clap parses has a `mode()` name for the terminal
    /// title, spelled exactly the way the user typed it — the title is only
    /// useful if `orangu-server download` says `download`.
    #[test]
    fn terminal_title_names_every_subcommand() {
        use clap::CommandFactory;

        let modes = [
            Command::System.mode(),
            Command::Suggest { sort: None }.mode(),
            Command::List { sort: None }.mode(),
            Command::Plan {
                file: None,
                deep: false,
                json: false,
            }
            .mode(),
            Command::Show {
                file: None,
                full: false,
                tensors: false,
                path: false,
            }
            .mode(),
            Command::Download {
                repo: String::new(),
                yes: false,
                with_drafter: false,
            }
            .mode(),
            Command::Delete {
                model: None,
                yes: false,
            }
            .mode(),
            Command::Refresh {
                model: None,
                all: false,
                yes: false,
            }
            .mode(),
            Command::Verify {
                model: None,
                all: false,
            }
            .mode(),
            Command::Bundle {
                model: None,
                output: None,
                binary: None,
                yes: false,
                roles: Default::default(),
                listen: Default::default(),
            }
            .mode(),
            Command::Prune {
                identifier: None,
                yes: false,
            }
            .mode(),
            Command::Encrypt { url: String::new() }.mode(),
        ];
        // Hidden subcommands are excluded, here and in the completion test
        // below, and for the same reason: both are about the surface an
        // operator sees. `npu-compile`/`npu-run` are how the server re-runs
        // itself across a process boundary the NPU stack forces on it — they
        // have no terminal title to name and no business in a Tab menu.
        let parsed: Vec<String> = Args::command()
            .get_subcommands()
            .filter(|sub| !sub.is_hide_set())
            .map(|sub| sub.get_name().to_string())
            .collect();

        assert_eq!(
            modes.len(),
            parsed.len(),
            "mode() covers {modes:?}, clap parses {parsed:?}"
        );
        for name in &parsed {
            assert!(
                modes.contains(&name.as_str()),
                "subcommand {name} has no matching mode(): {modes:?}"
            );
        }
    }

    /// The subcommand names a completion script actually *offers*, as
    /// opposed to merely mentions.
    ///
    /// The distinction is the whole point of the test below. A description
    /// string can contain a subcommand's name — `--deep`'s reads "Also
    /// verify plan's shards and architecture" — so a substring search over
    /// the script passes while Tab still offers nothing, which is precisely
    /// the bug being guarded against. Each of these parses the one
    /// construct that puts a word in front of the user.
    fn offered_subcommands(shell: &str, script: &str) -> Vec<String> {
        match shell {
            // One `compgen -W "$(_orangu_server_models) <names...>"` list.
            "bash" => {
                let marker = "_orangu_server_models) ";
                let start = script.find(marker).expect("bash subcommand list") + marker.len();
                let rest = &script[start..];
                let end = rest.find('"').expect("unterminated bash word list");
                rest[..end].split_whitespace().map(String::from).collect()
            }
            // `_values` entries, each `'<name>[description]'`.
            "zsh" => script
                .lines()
                .filter_map(|line| {
                    let line = line.trim_start().strip_prefix('\'')?;
                    Some(line[..line.find('[')?].to_string())
                })
                .collect(),
            // `complete ... '__fish_use_subcommand' -a <name> -d '...'`.
            "fish" => script
                .lines()
                .filter(|line| line.contains("'__fish_use_subcommand'"))
                .filter_map(|line| {
                    let after = line.split(" -a ").nth(1)?;
                    Some(after.split_whitespace().next()?.to_string())
                })
                .collect(),
            // The `$subcommands = @(` array, one `@('<name>', '...')` per line.
            "powershell" => {
                let marker = "$subcommands = @(";
                let start = script.find(marker).expect("powershell subcommand list") + marker.len();
                script[start..]
                    .lines()
                    .take_while(|line| line.trim() != ")")
                    .filter_map(|line| {
                        let entry = line.trim_start().strip_prefix("@('")?;
                        Some(entry[..entry.find('\'')?].to_string())
                    })
                    .collect()
            }
            other => panic!("no parser for {other}"),
        }
    }

    /// Every flag clap parses is offered by all three hand-written
    /// completion scripts — see `orangu::shell_completions::unoffered`.
    #[test]
    fn every_flag_is_offered_by_every_completion_script() {
        use clap::CommandFactory;
        let missing = super::shell_completions::unoffered(
            &super::Args::command(),
            &super::COMPLETION_SCRIPTS,
        );
        assert!(missing.is_empty(), "not offered: {missing:?}");
    }

    /// Every subcommand clap parses is offered by all three completion
    /// scripts.
    ///
    /// Written because `plan` was not: it was added to clap and to the
    /// terminal title, and `shell.rs` — three hand-written scripts with no
    /// generator behind them — was never updated, so the one command whose
    /// entire purpose is answering a question *before* you commit to a
    /// download was the one command Tab would not offer. Nothing else in the
    /// tree connects clap to those scripts, and a shell script has no
    /// compiler to notice.
    #[test]
    fn every_subcommand_is_offered_by_every_completion_script() {
        use clap::CommandFactory;

        let parsed: Vec<String> = Args::command()
            .get_subcommands()
            .filter(|sub| !sub.is_hide_set())
            .map(|sub| sub.get_name().to_string())
            .collect();

        for (shell, script) in [
            ("bash", crate::shell::BASH),
            ("zsh", crate::shell::ZSH),
            ("fish", crate::shell::FISH),
            ("powershell", crate::shell::POWERSHELL),
        ] {
            let offered = offered_subcommands(shell, script);
            for name in &parsed {
                assert!(
                    offered.contains(name),
                    "the {shell} completion script does not offer `{name}` — it offers {offered:?}"
                );
            }
        }
    }

    /// The parsers above must be able to fail, or the test they serve is
    /// decoration. Each is handed its own script with one subcommand's
    /// *offer* removed while every mention of the name stays put, which is
    /// exactly the shape the real bug had.
    #[test]
    fn the_completion_parsers_notice_a_missing_offer() {
        for (shell, script, remove) in [
            ("bash", crate::shell::BASH, "show plan download"),
            (
                "zsh",
                crate::shell::ZSH,
                "'plan[Report what a model needs to run here, without loading it]' \\",
            ),
            (
                "fish",
                crate::shell::FISH,
                "complete -c orangu-server -n '__fish_use_subcommand' -a plan     -d 'Report what a model needs to run here, without loading it'",
            ),
            (
                "powershell",
                crate::shell::POWERSHELL,
                "        @('plan', 'Report what a model needs to run here, without loading it'),",
            ),
        ] {
            assert!(
                script.contains(remove),
                "{shell}: the text this test removes is no longer in the script"
            );
            let replacement = if shell == "bash" { "show download" } else { "" };
            let crippled = script.replace(remove, replacement);
            // The name survives elsewhere — in `--deep`'s description, and
            // in the argument-completion lines — so a substring search would
            // still pass here. The parser must not.
            assert!(
                crippled.contains("plan"),
                "{shell}: nothing left to fool a substring search"
            );
            assert!(
                !offered_subcommands(shell, &crippled).contains(&"plan".to_string()),
                "{shell}: the parser still reports `plan` as offered after its offer was removed"
            );
        }
    }

    #[test]
    fn the_title_is_the_binary_then_the_mode() {
        assert_eq!(
            terminal_title(
                Command::Download {
                    repo: String::new(),
                    yes: false,
                    with_drafter: false,
                }
                .mode()
            ),
            "orangu-server download"
        );
        assert_eq!(terminal_title("prune"), "orangu-server prune");
    }

    #[test]
    fn workspace_defaults_to_the_current_directory() {
        let current_dir = std::env::current_dir().expect("current directory");

        assert_eq!(resolve_workspace(None).expect("workspace"), current_dir);
    }

    /// The argument is resolved the same way `orangu`'s own is: made
    /// absolute against the current directory and normalized.
    #[test]
    fn the_argument_is_normalized() {
        let dir = tempfile::tempdir().expect("workspace");
        let with_detour = dir.path().join("sub").join("..");

        let resolved = resolve_workspace(Some(with_detour)).expect("workspace");

        assert_eq!(resolved, dir.path());
    }

    #[test]
    fn a_workspace_that_is_not_a_directory_is_rejected() {
        let dir = tempfile::tempdir().expect("workspace");
        let file = dir.path().join("orangu-server.conf");
        std::fs::write(&file, "[orangu-server]\n").expect("write file");

        let err = resolve_workspace(Some(file)).expect_err("not a directory");
        assert!(
            err.to_string().contains("not a directory"),
            "unexpected error: {err:#}"
        );

        let err =
            resolve_workspace(Some(dir.path().join("missing"))).expect_err("missing directory");
        assert!(
            err.to_string().contains("does not exist"),
            "unexpected error: {err:#}"
        );
    }

    /// The banner appends the resolved quantization to a bare label, but a
    /// label that already names a tag keeps exactly the spelling it was
    /// started with.
    #[test]
    fn only_a_bare_label_gets_the_quantization_appended() {
        assert!(!label_carries_tag("unsloth/gemma-4-E2B-it-GGUF"));
        assert!(!label_carries_tag("gemma-4-E2B-it-Q4_K_M.gguf"));
        assert!(label_carries_tag("unsloth/gemma-4-E2B-it-GGUF:Q4_K_M"));
        // A `:` above the file itself is part of a directory name, not a tag.
        assert!(!label_carries_tag("/mnt/models:old/gemma-4-E2B-it.gguf"));
    }

    /// `orangu-server 84` names a *position* in `list`'s output, not a model.
    /// The label resolution keeps has to be the model's own `MODEL` name, or
    /// the number is what the startup banner, `/v1/models`, every response's
    /// `model` field and the web console header all report as the model.
    #[test]
    fn an_nr_spec_is_labelled_with_the_models_own_name() {
        let dir = tempfile::tempdir().expect("models directory");
        write_minimal_gguf(&dir.path().join("Llama-3.2-3B-Instruct-Q4_K_M.gguf"));

        let (source, label) = resolve_model_spec(dir.path(), "1", None).expect("resolved");

        assert_eq!(label, "Llama-3.2-3B-Instruct-Q4_K_M");
        assert!(
            source.path().ends_with("Llama-3.2-3B-Instruct-Q4_K_M.gguf"),
            "{:?}",
            source.path()
        );
    }

    /// A `MODEL` name is already the id it resolves to, so it survives
    /// unchanged — the fix for the `NR` case must not rewrite what was
    /// spelled correctly to begin with.
    #[test]
    fn a_model_name_spec_is_kept_as_written() {
        let dir = tempfile::tempdir().expect("models directory");
        write_minimal_gguf(&dir.path().join("Llama-3.2-3B-Instruct-Q4_K_M.gguf"));

        let (_, label) =
            resolve_model_spec(dir.path(), "Llama-3.2-3B-Instruct-Q4_K_M", None).expect("resolved");

        assert_eq!(label, "Llama-3.2-3B-Instruct-Q4_K_M");
    }

    /// Writes a minimal GGUF — enough header for the models-directory scan
    /// behind `resolve_model_spec` to count it as a model.
    fn write_minimal_gguf(path: &std::path::Path) {
        use std::io::Write;

        let architecture = "llama";
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&1u64.to_le_bytes()); // metadata_kv_count
        let key = "general.architecture";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key.as_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        buf.extend_from_slice(&(architecture.len() as u64).to_le_bytes());
        buf.extend_from_slice(architecture.as_bytes());
        std::fs::File::create(path)
            .expect("create gguf")
            .write_all(&buf)
            .expect("write gguf");
    }
}
